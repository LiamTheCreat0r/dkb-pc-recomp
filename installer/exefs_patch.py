"""Code patches from mods (docs/mods.md, "Code patches (exefs)"), applied to the ExeFS before the lifter runs.

A mod's `exefs` folders hold IPS, IPS32 and IPSwitch (.pchtxt) patches in the formats Switch emulators load. The
semantics follow Eden's `PatchManager::PatchNSO`, `CollectPatches`, `PatchIPS` and `IPSwitchCompiler` (eden core/file_sys,
as in refs/eglantine): an offset counts from the start of the NSO header-plus-image, so the code starts at 0x100; a patch
belongs to the module whose build id equals the one in its name (or `@nsobid-` line), both padded with zeros to 64 digits;
patches apply in mod order. This file is our own code written from that behaviour.

Differences, on purpose: a write outside the module's segments (past the image, in a gap between segments, in .bss, or
across two segments) is not clipped but refuses the whole patch file, and so does a write that changes an instruction
word recomp/patches-*.txt patches (the generator checks that word and would stop).

Two things carry a patch into the game. The lifter reads a copy of the ExeFS whose modules have the writes in
(uncompressed segments, in a folder the caller owns; the user's ExeFS is never touched). The game's guest memory is
loaded from the original ExeFS, so apply() also returns every write as (module, image offset, bytes) for
gen/exefs_patches.json, which tools/build_game.py bakes into modules.c and runtime/loader.c load_module writes into the
guest image after the ExeFS hash check.
"""
import hashlib
import json
import os
import re
import shutil
import struct
from pathlib import Path

from .events import render

HEADER = 0x100
MODULES = ('main', 'sdk')   # the modules setup compiles (--modules of gen.py and build_game.py)
MAX_PATCH_BYTES = 16 << 20   # a bigger patch file is skipped
FORMAT = 'exefs-patch-2'   # part of patch_key: bump it when what a patch set builds changes


class PatchError(ValueError):
    pass


# ---- the formats
def parse_ips(data):
    """[(offset, bytes)] of an IPS ("PATCH", 3-byte offsets, "EOF") or IPS32 ("IPS32", 4-byte offsets, "EEOF") file."""
    if data[:5] == b'PATCH':
        width, eof = 3, b'EOF'
    elif data[:5] == b'IPS32':
        width, eof = 4, b'EEOF'
    else:
        raise PatchError('not an IPS file')
    pos, out = 5, []
    while True:
        head = data[pos:pos + width]
        if len(head) < width:
            raise PatchError('no EOF marker')
        pos += width
        if head == eof:
            return out
        offset = int.from_bytes(head, 'big')
        if pos + 2 > len(data):
            raise PatchError('truncated record')
        size = int.from_bytes(data[pos:pos + 2], 'big')
        pos += 2
        if size == 0:   # run of one byte
            if pos + 3 > len(data):
                raise PatchError('truncated record')
            out.append((offset, data[pos + 2:pos + 3] * int.from_bytes(data[pos:pos + 2], 'big')))
            pos += 3
        else:
            if pos + size > len(data):
                raise PatchError('truncated record')
            out.append((offset, data[pos:pos + size]))
            pos += size


ESCAPES = {'a': 7, 'b': 8, 'e': 27, 'f': 12, 'n': 10, 'r': 13, 't': 9, 'v': 11}


def pchtxt_line(raw):
    """The line without leading space, trailing space and a comment (`//` or `#` outside quotes)."""
    line, quote, i = raw.lstrip(), '', 0
    while i < len(line):
        c = line[i]
        if c == '\\' and i + 1 < len(line):
            i += 2
            continue
        if c in '"\'':
            quote = '' if c == quote else quote or c
        elif not quote and c in '/#':
            break
        i += 1
    return line[:i].rstrip()


def parse_pchtxt(text):
    """(build id, [(offset, bytes)]) of a .pchtxt decoded as latin-1 (a string value then keeps its raw bytes): the
    build id is the `@nsobid-` one (first 64 digits, padded to 64; '' when absent), the writes those of the `@enabled`
    blocks, in order (a later write at the same offset replaces the earlier)."""
    bid, shift, blocks = '', 0, []
    for raw in re.split(r'[\r\n]+', text):
        line = pchtxt_line(raw)
        if not line:
            continue
        if line[0] == '@' and len(line) > 2:
            kind = line[1].lower()
            if kind == 'n':
                bid = line[8:].strip().upper()[:64].ljust(64, '0')
            elif kind == 's':
                break
            elif kind in 'ed':
                blocks.append((kind == 'e', {}))
            elif line.startswith('@flag offset_shift'):
                try:
                    shift = int(line[18:].split()[0], 0)
                except (ValueError, IndexError):
                    raise PatchError(f'bad offset_shift: {line}') from None
            continue   # @flag print_values, @little-endian, @big-endian and unknown flags change nothing here
        m = re.match(r'(?:0[xX])?([0-9a-fA-F]+)', line)
        if not blocks or not m:
            continue   # a line outside a block, or not a record: the emulators skip it too
        offset = int(m.group(1), 16) + shift
        quote = re.search(r'["\']', line)
        if quote:
            body, i = bytearray(), quote.end()
            while i < len(line) and line[i] != quote.group():
                if line[i] == '\\' and i + 1 < len(line):
                    body.append(ESCAPES.get(line[i + 1], ord(line[i + 1]) & 255))
                    i += 2
                else:
                    body.append(ord(line[i]) & 255)
                    i += 1
            blocks[-1][1][offset] = bytes(body)
        elif ' ' in line or '\t' in line:
            digits = re.split(r'\s', line)[-1]
            try:
                # bytes in the order written; an odd digit count drops the first digit, as Eden's parser does
                blocks[-1][1][offset] = bytes.fromhex(digits[len(digits) % 2:])
            except ValueError:
                raise PatchError(f'bad hex value: {line}') from None
    return bid, [w for enabled, records in blocks if enabled for w in records.items()]


# ---- which patches are active
def child(path, name):
    """The directory of that name in any case, or None."""
    try:
        return next((p for p in path.iterdir() if p.is_dir() and p.name.lower() == name), None)
    except OSError:
        return None


def ini_values(dest):
    """{key: value} of dkb.ini (totk.ini before it was renamed) as runtime/cfg.c cfg_load reads it: lines `key = value`
    with an optional dkb_ prefix, `#`, `;` and `[` lines skipped, surrounding double quotes dropped, an empty value
    ignored, and the last line of a repeated key winning."""
    for name in ('dkb.ini', 'totk.ini'):
        if (Path(dest) / name).is_file():
            text = (Path(dest) / name).read_text(encoding='utf-8-sig', errors='replace')
            break
    else:
        return {}
    out = {}
    for line in text.splitlines():
        line = line.strip()
        if line[:1] in ('', '#', ';', '[') or '=' not in line:
            continue
        key, value = (x.strip() for x in line.split('=', 1))
        key = key.lower().removeprefix('dkb_')
        if len(value) >= 2 and value[0] == value[-1] == '"':
            value = value[1:-1]
        if value:
            out[key] = value
    return out


def mods_in_priority_order(dest):
    """[(folder name, path)] of the enabled mods, lowest priority first: the order docs/mods.md describes (runtime/mods.c
    mods_scan): mods_order first, then the rest alphabetically; mods_disabled stay out. Both keys come from the
    environment (DKB_MODS_ORDER, DKB_MODS_DISABLED, which win as in the game) or dkb.ini. ponytail: a folder named like a
    RomFS top-level folder (the loose files) is taken for a mod here; it has no exefs folder, so nothing comes of it."""
    mods = Path(dest) / 'mods'
    try:
        names = sorted((p.name for p in mods.iterdir() if p.is_dir() and not p.name.startswith('.')), key=str.lower)
    except OSError:
        return []
    ini = ini_values(dest)

    def csv(key):
        value = os.environ.get('DKB_' + key.upper()) or ini.get(key, '')
        return [x.strip().lower() for x in value.split(',') if x.strip()]
    disabled, ordered = csv('mods_disabled'), []
    for want in csv('mods_order'):
        ordered += [n for n in names if n.lower() == want and n not in ordered]
    ordered += [n for n in names if n not in ordered]
    return [(n, mods / n) for n in reversed(ordered) if n.lower() not in disabled]


def patch_folders(mod):
    """The folders of a mod that hold patches: exefs, atmosphere/contents/<title>/exefs, contents/<title>/exefs and
    each atmosphere/exefs_patches/<name>."""
    out = []
    if (d := child(mod, 'exefs')):
        out.append(d)
    atmosphere = child(mod, 'atmosphere')
    for base in (child(atmosphere, 'contents') if atmosphere else None, child(mod, 'contents')):
        out += [e for t in sorted(base.iterdir()) if t.is_dir() and (e := child(t, 'exefs'))] if base else []
    if atmosphere and (d := child(atmosphere, 'exefs_patches')):
        out += sorted(p for p in d.iterdir() if p.is_dir())
    return out


def patch_files(dest, warn=None):
    """[(mod, relative path, file)] of every .ips and .pchtxt of the enabled mods, in the order they apply. warn(mod, file,
    detail) hears about a file that is skipped (over MAX_PATCH_BYTES) and about a whole NSO in an exefs folder."""
    out = []
    for name, mod in mods_in_priority_order(dest):
        files = []
        for d in patch_folders(mod):
            for f in d.iterdir():
                if not f.is_file():
                    continue
                if f.suffix.lower() in ('.ips', '.pchtxt'):
                    if f.stat().st_size > MAX_PATCH_BYTES:
                        warn and warn(name, f.relative_to(mod).as_posix(), 'the file is over 16 MiB')
                    else:
                        files.append(f)
                elif warn and re.fullmatch(r'main|sdk|rtld|subsdk\d', f.name.lower()):
                    warn(name, f.relative_to(mod).as_posix(),
                         'a whole replacement NSO is not supported; use an .ips or .pchtxt patch')
        out += [(name, f.relative_to(mod).as_posix(), f) for f in sorted(files, key=lambda f: f.as_posix().lower())]
    return out


def patch_key(dest):
    """Fingerprint of the active patch set (mods, files, contents, order), or None when there is none. A changed key
    means the C is generated and built again."""
    files = patch_files(dest)
    if not files:
        return None
    return hashlib.sha256(json.dumps([FORMAT, [(m, r, hashlib.sha256(f.read_bytes()).hexdigest())
                                               for m, r, f in files]]).encode()).hexdigest()


# ---- NSO
class Nso:
    """An NSO's header and decompressed segments, enough to patch the image and write it back."""

    def __init__(self, raw):
        if len(raw) < HEADER or raw[:4] != b'NSO0':
            raise PatchError('not an NSO')
        import lz4.block
        self.header = bytearray(raw[:HEADER])
        flags = struct.unpack_from('<I', raw, 0xC)[0]
        self.build_id = raw[0x40:0x60].hex().upper()
        self.segs = []   # (memory offset, bytearray): .text, .rodata, .data
        for i in range(3):
            file_off, mem_off, size = struct.unpack_from('<III', raw, 0x10 + i * 0x10)
            csize = struct.unpack_from('<I', raw, 0x60 + i * 4)[0]
            data = raw[file_off:file_off + (csize if flags >> i & 1 else size)]
            if flags >> i & 1:
                data = lz4.block.decompress(data, uncompressed_size=size)
            if len(data) != size:
                raise PatchError('segment lies outside the file')
            self.segs.append((mem_off, bytearray(data)))

    def locate(self, start, size):
        """(segment index, offset in it) of the image range, or None when it is not inside one segment's data."""
        for i, (mem_off, data) in enumerate(self.segs):
            if mem_off <= start and start + size <= mem_off + len(data):
                return i, start - mem_off
        return None

    def to_bytes(self):
        """The NSO with uncompressed segments: flags clear, segments one after the other from 0x100, sizes and the
        segment hashes (0xA0) of the data as it is now."""
        header, body, at = bytearray(self.header), b'', HEADER
        struct.pack_into('<I', header, 0xC, struct.unpack_from('<I', header, 0xC)[0] & ~7)
        for i, (mem_off, data) in enumerate(self.segs):
            struct.pack_into('<III', header, 0x10 + i * 0x10, at, mem_off, len(data))
            struct.pack_into('<I', header, 0x60 + i * 4, len(data))
            header[0xA0 + i * 0x20:0xC0 + i * 0x20] = hashlib.sha256(data).digest()
            body += data
            at += len(data)
        return bytes(header) + body


def table_sites(path):
    """{module: [offset]} of the words recomp/patches-*.txt patches or checks (site, guard, spin lines)."""
    out = {}
    for raw in Path(path).read_text(encoding='utf-8').splitlines():
        f = raw.split('#', 1)[0].split()
        try:
            if f[0] in ('site', 'guard'):
                out.setdefault(f[2], []).append(int(f[3], 16))
            elif f[0] == 'spin':
                out.setdefault(f[1], []).extend(int(x, 16) for x in f[2:])
        except (IndexError, ValueError):
            continue
    return out


def check_writes(nso, writes, sites):
    """None when the writes may apply, else the reason they are refused. sites are module offsets in .text."""
    text_off, text = nso.segs[0][0], nso.segs[0][1]
    for offset, data in writes:
        start = offset - HEADER
        if start < 0 or not data or start + len(data) > max(m + len(d) for m, d in nso.segs):
            return f'write at {offset:#x} ({len(data)} bytes) is outside the module image (code starts at 0x100)'
        if nso.locate(start, len(data)) is None:
            return f'write at {offset:#x} ({len(data)} bytes) is not inside one segment of the module'
        for site in sites:
            at = site - text_off
            if start < site + 4 and site < start + len(data) and 0 <= at <= len(text) - 4:
                new = bytearray(text[at:at + 4])
                for k in range(4):   # the word as the write leaves it
                    if start <= site + k < start + len(data):
                        new[k] = data[site + k - start]
                if new != text[at:at + 4]:
                    return (f'write at {offset:#x} changes the word at {site:#x}, which recomp/patches-*.txt patches '
                            f'or checks')
    return None


def apply(dest, exefs, out, table, reporter, modules=MODULES):
    """Apply the active patches of `modules` to a copy of exefs in `out` (an empty folder) and say what happened
    through reporter. Returns the writes that applied, [(module, image offset, bytes)] in order, empty when nothing did;
    `out` is then a full ExeFS whose patched modules have uncompressed segments."""
    def skip(mod, rel, detail):
        reporter.warning('warn.dkb_exefs_patch_skipped', mod=mod, file=rel, detail=detail)

    files = patch_files(dest, skip)
    mods = {f.name: Nso(f.read_bytes()) for f in sorted(Path(exefs).iterdir()) if f.is_file() and _magic(f) == b'NSO0'}
    sites = table_sites(table) if table and Path(table).is_file() else {}
    changed, applied = set(), []
    for mod, rel, f in files:
        try:
            if f.suffix.lower() == '.ips':
                bid, writes = f.name.split('.')[0].upper().ljust(64, '0'), parse_ips(f.read_bytes())
            else:
                bid, writes = parse_pchtxt(f.read_text(encoding='latin-1'))
        except PatchError as e:
            skip(mod, rel, str(e))
            continue
        name = next((n for n, nso in mods.items() if nso.build_id == bid), None) if bid else None
        if name is None:
            skip(mod, rel, 'its build id matches no module of this game version')
            continue
        if name not in modules:
            skip(mod, rel, f'it patches {name}, which setup does not compile (only {", ".join(modules)})')
            continue
        why = check_writes(mods[name], writes, sites.get(name, []))
        if why:
            skip(mod, rel, why)
            continue
        for offset, data in writes:
            start = offset - HEADER
            i, at = mods[name].locate(start, len(data))
            mods[name].segs[i][1][at:at + len(data)] = data
            applied.append((name, start, bytes(data)))
        changed.add(name)
        reporter.log(render(reporter.catalog, 'info.dkb_exefs_patch_applied',
                            {'mod': mod, 'file': rel, 'module': name, 'writes': len(writes),
                             'bytes': sum(len(d) for _, d in writes)}))
    if not changed:
        return []
    for f in Path(exefs).iterdir():
        if f.is_file():
            if f.name in changed:
                (Path(out) / f.name).write_bytes(mods[f.name].to_bytes())
            else:
                shutil.copyfile(f, Path(out) / f.name)
    return applied


def write_table(gen, applied):
    """gen/exefs_patches.json for tools/build_game.py read_mod_patches; removed when nothing applied."""
    path = Path(gen) / 'exefs_patches.json'
    if applied:
        path.write_text(json.dumps([{'module': m, 'offset': o, 'hex': d.hex()} for m, o, d in applied]),
                        encoding='utf-8')
    else:
        path.unlink(missing_ok=True)


def _magic(path):
    with open(path, 'rb') as f:
        return f.read(4)
