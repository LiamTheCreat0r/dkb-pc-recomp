"""Folder installer safety/resume tests with synthetic files and tiny stand-in build tools; no game or GPU."""
import contextlib
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from installer import bananza as b
from installer.events import Reporter
from installer.guilogic import Catalog, Form
from installer.layout import Layout

sys.path.insert(0, str(ROOT / 'tests'))
from nup_extract_check import build as build_nup  # noqa: E402  synthetic NUP containers


def symlinks_allowed():
    """Whether this account may create symbolic links: Windows allows it only with Developer Mode or administrator
    rights (WinError 1314 otherwise). The redirect tests below need them; the junction test does not."""
    with tempfile.TemporaryDirectory() as folder:
        try:
            (Path(folder) / 'link').symlink_to(Path(folder) / 'target')
            return True
        except OSError:
            return False


SYMLINKS = symlinks_allowed()
NO_SYMLINKS = 'this account may not create symbolic links (Windows: Developer Mode off and not administrator)'


def tree(folder):
    """A folder as the {name: bytes | tree} that build_nup takes."""
    return {p.name: tree(p) if p.is_dir() else p.read_bytes() for p in sorted(folder.iterdir())}


class InstallerTest(unittest.TestCase):
    def setUp(self):
        self.work = tempfile.TemporaryDirectory()
        self.addCleanup(self.work.cleanup)
        # The check step asks for the space a real install needs (about 13 GiB for these tiny files, since it adds
        # fixed headroom); the synthetic install writes kilobytes, so the free space of the test machine's temp disk
        # must not decide the result. A test that wants the space error patches disk_usage itself.
        roomy = patch.object(b.shutil, 'disk_usage', return_value=SimpleNamespace(free=1 << 50))
        roomy.start()
        self.addCleanup(roomy.stop)
        # The RenHDrum step fetches on every Windows setup; no test may reach the network, so the download is a
        # stand-in that writes one byte per file.
        def renhdrum_fetch(folder, progress=None):
            for _, name, _, _ in b.renhdrum.FILES:
                (Path(folder) / name).write_bytes(b'x')
        stand_in = [patch.object(b.renhdrum, 'fetch', side_effect=renhdrum_fetch),
                    patch.object(b.renhdrum, 'FILES', tuple((u, n, 1, h) for u, n, _, h in b.renhdrum.FILES))]
        for p in stand_in:
            p.start()
            self.addCleanup(p.stop)
        base = Path(self.work.name)
        self.root, self.exefs, self.romfs = base / 'source', base / 'dump exefs', base / 'dump romfs'
        self.dest, self.temp = base / 'installed [game]', base / 'temporary'
        self.calls = []
        for p in (self.root, self.exefs, self.romfs):
            p.mkdir()
        for name in ('main', 'sdk', 'rtld', 'main.npdm'):
            (self.exefs / name).write_bytes(('synthetic ' + name).encode())
        (self.romfs / 'folder').mkdir()
        (self.romfs / 'folder' / 'café.bin').write_bytes(b'synthetic resource' * 23)
        (self.romfs / 'other.bin').write_bytes(bytes(range(251)))
        for name in ('tools/data', 'recomp', 'runtime', 'llvm/bin', 'deps/include', 'deps/lib', 'bin'):
            (self.root / name).mkdir(parents=True, exist_ok=True)
        hashes = {p.name: b.sha256(p) for p in self.exefs.iterdir()}
        (self.root / 'tools/data/expected-dkb100.json').write_text(json.dumps({'exefs_sha256': hashes}))
        (self.root / 'runtime/nvn2_lower.cpp').write_text('// synthetic fixture')
        (self.root / 'recomp/patches-dkb100.txt').write_text('# synthetic patch table')
        (self.root / 'tools/build_xlate.py').write_text("def identity(): return 'synthetic-translator-id'\n")
        shutil.copyfile(ROOT / 'tools/dkb_pack_romfs.py', self.root / 'tools/dkb_pack_romfs.py')
        shutil.copyfile(ROOT / 'tools/dkb_shader_census.py', self.root / 'tools/dkb_shader_census.py')
        shutil.copyfile(ROOT / 'tools/extract_nup.py', self.root / 'tools/extract_nup.py')
        (self.root / 'tools/ultrawide_layout.py').write_text('# synthetic layout parser')
        (self.root / 'tools/dkb_wide_layout.py').write_text('''
import hashlib, pathlib, sys
a=sys.argv; out=pathlib.Path(a[a.index('--out')+1])
assert out.is_relative_to(pathlib.Path(a[a.index('--installer-workspace')+1])/'build')
for size in a[a.index('--presets')+1:]:
    for suffix in ('', '-hud-edges'):
        folder=out/('romfs-patches-'+size+suffix); folder.mkdir(parents=True)
        raw=('synthetic '+size+suffix).encode(); (folder/'resource.bin').write_bytes(raw)
        (folder/'manifest.tsv').write_text('resource.bin\\t%d\\t%s\\t%s\\n' %
                                          (len(raw), hashlib.sha256(raw).hexdigest(), '0'*64))
''')
        (self.root / 'tools/dkb_ps_prompts.py').write_text('''
import hashlib, pathlib, sys
a=sys.argv; out=pathlib.Path(a[a.index('--out')+1])
assert out.is_relative_to(pathlib.Path(a[a.index('--installer-workspace')+1])/'build')
opt=next(opt for opt in ('--xbox-keys', '--keys', '--layout') if opt in a)
assert a[a.index(opt)+1] in ('xbox','nintendo','senw','eswn','ABXY','ABYX','BAXY','BAYX')
out.mkdir(parents=True); raw=('synthetic '+a[a.index(opt)+1]).encode(); (out/'resource.bin').write_bytes(raw)
(out/'manifest.tsv').write_text('resource.bin\\t%d\\t%s\\t%s\\n' % (len(raw), hashlib.sha256(raw).hexdigest(), '0'*64))
''')
        (self.root / 'tools/romfs_index.py').write_text('# synthetic fixture')
        (self.root / 'recomp/gen.py').write_text('''
import json, pathlib, sys
a=sys.argv; out=pathlib.Path(a[a.index('--out')+1])
assert a[a.index('--modules')+1]=='main,sdk'
assert pathlib.Path(a[a.index('--patches')+1]).name=='patches-dkb100.txt'
out.mkdir(parents=True,exist_ok=True)
(out/'layout.json').write_text('{}'); (out/'patches.h').write_text('// synthetic')
for name in ('main','sdk'):
    (out/name).mkdir(exist_ok=True)
    (out/name/(name+'_0000.c')).write_text('// synthetic fixture, no game code')
    (out/name/'manifest.json').write_text(json.dumps({'chunks':[name+'_0000.c'],'stats':{'patched_sites':1}}))
''')
        (self.root / 'tools/build_game.py').write_text('''
import pathlib, sys
a=sys.argv; out=pathlib.Path(a[a.index('--out')+1]); out.mkdir(parents=True,exist_ok=True)
assert a[a.index('--version')+1]=='dkb100' and '--runtime-lib' not in a
assert '--full-build' in a and pathlib.Path(a[a.index('--expected')+1]).name=='expected-dkb100.json'
(out/('dkb.exe' if sys.platform=='win32' else 'dkb')).write_bytes(b'synthetic executable')
(out/'romfs-index.bin').write_bytes(b'synthetic index')
(out/'obj').mkdir(exist_ok=True)
(out/'obj/guest.o').write_bytes(b'synthetic object')
''')
        for name in ('clang' + b.EXE, 'ninja' + b.EXE):
            (self.root / ('llvm/bin' if name.startswith('clang') else 'bin') / name).write_bytes(b'synthetic tool')
        translator = self.root / 'bin' / ('dkb_xlate' + b.EXE)
        translator.write_bytes(b'synthetic translator')
        translator.with_suffix('.id').write_text('synthetic-translator-id\n')
        dlls = []
        if os.name == 'nt':
            for name in ('SDL3.dll', 'libopus-0.dll'):
                p = self.root / 'bin' / name
                p.write_bytes(b'synthetic runtime library')
                dlls.append(p)
        self.layout = Layout(root=self.root, dev=True, release='test', python=Path(sys.executable),
                             tools=self.root/'tools', recomp=self.root/'recomp', llvm=self.root/'llvm',
                             deps=self.root/'deps', runtime=self.root/'runtime', runtime_lib=self.root/'unused.a',
                             ninja=self.root/'bin'/('ninja'+b.EXE), hactool=self.root/'unused', xlate=translator,
                             dlls=tuple(dlls), temp=self.temp)
        self.options = SimpleNamespace(base=None, update=None, keys=None, jobs=2, lang='en-US', exefs=self.exefs,
                                       romfs=self.romfs, dest=self.dest, temp=self.temp, root=self.root, verify=False,
                                       package=self.root, toolchain=None, deps=None, ninja=None, dll_dir=None,
                                       translator=translator, dotnet=None)

    def run_install(self, fail=None):
        original = b.run_tool
        def tool(ctx, step, command, env=None, cwd=None, name=None):
            self.calls.append((step, list(map(str, command))))
            if fail:
                fail(ctx, step, command)
            if step == 'dkb_shaders':   # the census and the translation run for real only in a full install
                if str(command[-1]) == '--translate-shaders':
                    (ctx.dest / 'shader-cache').mkdir(exist_ok=True)
                return
            if step == 'dkb_verify':
                return
            return original(ctx, step, command, env, cwd, name)
        output = io.StringIO()
        with patch.object(b.layouts, 'find', return_value=self.layout), patch.object(b.Check, 'host'), \
                patch.object(b, 'run_tool', side_effect=tool), contextlib.redirect_stdout(output):
            code = b.main(self.options)
        return code, [json.loads(line) for line in output.getvalue().splitlines()]

    def host_warnings(self, **extra):
        host = dict(x86_64_v3=True, loader=True, devices=[{'name': 'gpu', 'api': [1, 3, 0]}], **extra)
        out = io.StringIO()
        ctx = SimpleNamespace(temp=self.temp, layout=self.layout, reporter=Reporter(out=out))
        with patch.object(b, 'run_tool'), patch.object(b.subprocess, 'run',
                                                       return_value=SimpleNamespace(stdout=json.dumps(host), returncode=0)):
            b.Check().host(ctx)   # a warning must not raise
        return [json.loads(line)['id'] for line in out.getvalue().splitlines() if json.loads(line)['type'] == 'warning']

    def check_space(self, dest_free, temp_free):
        """Run the check step's space test with the install folder and the temporary folder on two disks."""
        self.dest.mkdir()
        self.temp.mkdir()
        free = {self.dest: dest_free, self.temp: temp_free}
        real_stat = Path.stat
        def stat(path, **kw):
            if path in free:   # one device per folder, so the two needs are checked separately
                return SimpleNamespace(st_dev=1 if path == self.dest else 2, st_mode=real_stat(path, **kw).st_mode)
            return real_stat(path, **kw)
        ctx = SimpleNamespace(dest=self.dest, temp=self.temp, info={'romfs_size': 1 << 30},
                              reporter=Reporter(out=io.StringIO()))
        with patch.object(b.shutil, 'disk_usage', side_effect=lambda p: SimpleNamespace(free=free[Path(p)])), \
                patch.object(Path, 'stat', autospec=True, side_effect=stat), \
                self.assertRaises(b.InstallError) as error:
            b.Check().run(ctx)
        return error.exception

    def test_space_error_names_the_short_temporary_disk(self):
        # A player who moves only the install folder to a roomy disk must learn that the setup folder's disk is full.
        error = self.check_space(dest_free=1 << 40, temp_free=1 << 30)
        self.assertEqual(error.id, 'dkb.temp_disk_space')
        self.assertEqual(error.params['path'], str(self.temp))
        self.assertEqual((error.params['need'], error.params['free']), (11.0, 1.0))

    def test_space_error_names_the_short_install_disk(self):
        error = self.check_space(dest_free=1 << 30, temp_free=1 << 40)
        self.assertEqual(error.id, 'dkb.space')
        self.assertEqual(error.params['path'], str(self.dest))
        self.assertEqual((error.params['need'], error.params['free']), (4.0, 1.0))

    def test_low_commit_limit_warns_and_continues(self):
        self.assertEqual(self.host_warnings(commit_limit_gib=17.9), ['warn.low_commit_limit'])

    def test_enough_or_unknown_commit_limit_does_not_warn(self):
        self.assertEqual(self.host_warnings(commit_limit_gib=30.0), [])
        self.assertEqual(self.host_warnings(), [])

    def test_shell_special_temp_path_is_flagged(self):
        self.assertEqual(b.unsafe_temp_chars('/home/u/DKB (2)/build'), '()')
        self.assertEqual(b.unsafe_temp_chars('/home/u/DKB Recomp/build-1_x.y'), '')

    def test_invalid_base_writes_nothing(self):
        (self.exefs / 'main').write_bytes(b'unsupported update')
        code, events = self.run_install()
        self.assertEqual(code, 1)
        self.assertEqual(next(e['id'] for e in events if e['type']=='error'), 'dkb.exefs_invalid')
        self.assertFalse(self.dest.exists())
        self.assertFalse(self.temp.exists())

    def test_unrelated_destination_is_preserved(self):
        self.dest.mkdir()
        (self.dest / 'keep.txt').write_text('untouched')
        self.assertEqual(self.run_install()[0], 1)
        self.assertEqual((self.dest / 'keep.txt').read_text(), 'untouched')
        self.assertFalse(self.temp.exists())

    def test_overlap_and_unsupported_update_are_rejected(self):
        self.options.dest = self.exefs / 'output'
        self.assertEqual(self.run_install()[0], 1)
        self.assertFalse(self.options.dest.exists())
        self.options.dest = self.dest
        self.options.update = self.root / 'update.nsp'
        self.assertEqual(self.run_install()[0], 1)
        self.assertFalse(self.dest.exists())

    def test_unowned_temp_is_preserved(self):
        tag = b.hashlib.sha256(str(self.dest).lower().encode()).hexdigest()[:12]
        safe = ''.join(c if c.isascii() and (c.isalnum() or c in '._-') else '_' for c in self.dest.name)
        target = self.temp / f'dkb-{safe}-{tag}'
        target.mkdir(parents=True)
        (target / 'keep.txt').write_text('untouched')
        self.assertEqual(self.run_install()[0], 1)
        self.assertEqual((target / 'keep.txt').read_text(), 'untouched')
        self.assertFalse(self.dest.exists())

    def appimage_install(self):
        """A run as the AppImage runs it: APPIMAGE set, no --temp, and a layout without a temp folder."""
        self.options.temp = None
        self.layout = self.layout.__class__(**{**self.layout.__dict__, 'temp': None})
        return patch.dict(os.environ, {'APPIMAGE': '/tmp/DKB-Setup.AppImage'})

    def test_a_missing_temp_folder_is_replaced_by_the_work_folder(self):
        # RecompLauncher on Windows started the setup with TMP and TEMP naming no folder, and clang failed (#547)
        names = ('TMP', 'TEMP') if os.name == 'nt' else ('TMPDIR',)
        gone = str(self.dest.parent / 'no-such-folder')
        with patch.dict(os.environ, dict.fromkeys(names, gone)):
            b.fix_temp_env(self.dest)
            for n in names:
                self.assertEqual(os.environ[n], str(self.dest / 'tmp'))
                self.assertTrue(os.path.isdir(os.environ[n]))
            self.assertEqual(tempfile.gettempdir(), str(self.dest / 'tmp'))
        tempfile.tempdir = None
        with patch.dict(os.environ, dict.fromkeys(names, str(self.dest.parent))):   # a valid one is kept
            b.fix_temp_env(self.dest / 'other')
            self.assertEqual(os.environ[names[0]], str(self.dest.parent))

    def test_appimage_work_folder_lives_in_the_install_folder(self):
        with self.appimage_install():
            code, events = self.run_install()
            self.assertEqual(code, 0, events)
            folder = b.work_folder(self.dest.resolve(), None, None)
            self.assertEqual(folder.parent, self.dest.resolve() / '.dkb-setup')
            self.assertTrue((folder / b.OWNER).is_file())
            self.assertFalse((self.dest.parent / '.dkb-setup').exists())
            self.calls.clear()
            self.assertEqual(self.run_install()[0], 0)   # a resume does not trip over its own work folder
            self.assertEqual(self.calls, [])
            freed = b.clean(self.dest)[1]
            self.assertGreater(freed, 0)
            self.assertFalse(folder.exists())
            self.assertTrue((self.dest / 'dkb-install.json').is_file())
            self.assertEqual(self.run_install()[0], 0)
            removed, _ = b.uninstall(self.dest, keep_saves=False)
            self.assertIn(str(folder), removed)
            self.assertFalse(self.dest.exists())

    def test_appimage_still_refuses_a_temp_inside_the_install_folder(self):
        with self.appimage_install():
            self.options.temp = self.dest / 'work'
            self.assertEqual(self.run_install()[0], 1)
            self.assertFalse(self.dest.exists())

    def test_posix_appimage_with_prebuilt_translator_allows_brackets_in_install_folder(self):
        with patch.object(b, 'POSIX', True), self.appimage_install():
            code, events = self.run_install()
            self.assertEqual(code, 0, events)
            folder = b.work_folder(self.dest.resolve(), None, None)
            self.assertEqual(folder.parent, self.dest.resolve() / '.dkb-setup')
            self.assertTrue((folder / b.OWNER).is_file())
            self.assertTrue((self.dest / ('dkb' + b.EXE)).is_file())

    def test_posix_source_translator_build_rejects_unsafe_temp_parent_before_writes(self):
        missing_xlate = self.root / 'bin' / 'missing-xlate'
        missing_dotnet = self.root / 'toolchain' / 'dotnet' / 'missing-dotnet'
        self.options.translator = None
        self.options.dotnet = missing_dotnet
        self.layout = b.replace(self.layout, xlate=missing_xlate)

        with self.subTest(case='appimage-brackets-in-dest'):
            with patch.object(b, 'POSIX', True), patch.object(b.shutil, 'which', return_value=None), \
                    self.appimage_install():
                code, events = self.run_install()
            self.assertEqual(code, 1, events)
            error = next(e for e in events if e['type'] == 'error')
            self.assertEqual(error['id'], 'dkb.temp_unsafe_path')
            self.assertEqual(error['params']['path'], str(self.dest.resolve() / '.dkb-setup'))
            self.assertFalse(self.dest.exists())
            self.assertEqual(self.calls, [])

        with self.subTest(case='explicit-temp-with-parens'):
            unsafe_temp = Path(self.work.name) / 'work (2)'
            self.options.temp = unsafe_temp
            with patch.object(b, 'POSIX', True), patch.object(b.shutil, 'which', return_value=None):
                code, events = self.run_install()
            self.assertEqual(code, 1, events)
            error = next(e for e in events if e['type'] == 'error')
            self.assertEqual(error['id'], 'dkb.temp_unsafe_path')
            self.assertEqual(error['params']['path'], str(unsafe_temp.resolve()))
            self.assertFalse(self.dest.exists())
            self.assertFalse(unsafe_temp.exists())
            self.assertEqual(self.calls, [])

        with self.subTest(case='safe-temp-reaches-dotnet-check'):
            self.options.temp = self.temp
            with patch.object(b, 'POSIX', True), patch.object(b.shutil, 'which', return_value=None):
                code, events = self.run_install()
            self.assertEqual(code, 1, events)
            error = next(e for e in events if e['type'] == 'error')
            self.assertEqual(error['id'], 'dkb.dotnet_missing')
            self.assertFalse(self.dest.exists())
            self.assertFalse(self.temp.exists())

    def test_build_game_cmd_arg_quotes_posix_shell_metacharacters_and_escapes_ninja_dollars(self):
        import shlex
        sys.path.insert(0, str(ROOT / 'tools'))
        try:
            import build_game
        finally:
            sys.path.pop(0)

        with patch.object(build_game, 'WIN', False):
            self.assertEqual(build_game.cmd_arg('plain/path_1-a.c'), 'plain/path_1-a.c')
            samples = [
                '/tmp/installed [game]/.dkb-setup/dkb-x/build',
                '/tmp/DKB (2)/build',
                '/tmp/cost $100 [a]/build',
                "/tmp/don't $(rm) [x]/build",
            ]
            for raw in samples:
                quoted = build_game.cmd_arg(raw)
                # Every literal '$' must be doubled for Ninja before /bin/sh sees the command.
                self.assertEqual(quoted.count('$$'), raw.count('$'), raw)
                self.assertNotIn('$', quoted.replace('$$', ''), raw)
                # After Ninja unescapes '$$' -> '$', POSIX /bin/sh must recover the exact token.
                self.assertEqual(shlex.split(quoted.replace('$$', '$')), [raw], raw)

            rt = Path(self.work.name) / 'rt [v1]'
            gen = Path(self.work.name) / 'installed [game]' / 'gen'
            out = Path(self.work.name) / 'cost $100 (2)' / 'build'
            for folder in (rt, gen, out):
                folder.mkdir(parents=True)
            with patch.object(build_game, 'RUNTIME', rt), patch.object(build_game, 'DARWIN', False), \
                    patch.object(build_game, 'DEPS', None), patch.object(build_game, 'vma_include', return_value=rt):
                text = build_game.ninja_file(gen, out, {}, 2)[0]
            vars_by_name = dict(line.split(' = ', 1) for line in text.splitlines() if ' = ' in line)
            gen_tokens = shlex.split(vars_by_name['genflags'].replace('$$', '$'))
            rt_tokens = shlex.split(vars_by_name['rtflags'].replace('$$', '$'))
            ld_tokens = shlex.split(vars_by_name['ldflags'].replace('$$', '$'))
            self.assertIn(build_game.flag_path(rt), gen_tokens)
            self.assertIn(build_game.flag_path(gen), gen_tokens)
            self.assertIn(build_game.flag_path(out), rt_tokens)
            self.assertIn(f'-Map={build_game.flag_path(out / "dkb.map")}', ld_tokens)

        with patch.object(build_game, 'WIN', True):
            self.assertEqual(build_game.cmd_arg('plain/path'), 'plain/path')
            self.assertEqual(build_game.cmd_arg('C:/Program Files/dkb'), '"C:/Program Files/dkb"')
            self.assertEqual(build_game.cmd_arg('C:/a$b/c d'), '"C:/a$$b/c d"')
            self.assertEqual(build_game.cmd_arg('C:/a$b/cd'), 'C:/a$$b/cd')

    def test_outside_the_appimage_the_work_folder_stays_beside_the_install_folder(self):
        with patch.dict(os.environ):
            os.environ.pop('APPIMAGE', None)
            self.assertEqual(b.work_folder(self.dest.resolve(), None, None).parent,
                             self.dest.resolve().parent / '.dkb-setup')
            self.layout = self.layout.__class__(**{**self.layout.__dict__, 'temp': None})
            self.options.temp = self.dest / 'work'
            self.assertEqual(self.run_install()[0], 1)

    def test_setup_writes_only_to_the_install_and_work_folders(self):
        # The same idea as the CI job's empty HOME (.github/workflows/installer-tests.yml), as a test: the home, config,
        # cache and temp folders a tool could fall back on all point at one empty folder, which must stay empty (#402).
        home = Path(self.work.name) / 'home'
        home.mkdir()
        names = ('HOME', 'USERPROFILE', 'APPDATA', 'LOCALAPPDATA', 'XDG_CACHE_HOME', 'XDG_CONFIG_HOME', 'XDG_DATA_HOME',
                 'TMP', 'TEMP', 'TMPDIR')
        with patch.dict(os.environ, {n: str(home) for n in names}), patch.object(tempfile, 'tempdir', str(home)):
            code, events = self.run_install()
        self.assertEqual(code, 0, events)
        self.assertEqual(list(home.iterdir()), [])

    def test_clean_deletes_only_an_owned_work_folder(self):
        code, events = self.run_install()
        self.assertEqual(code, 0, events)
        folder = b.work_folder(self.dest.resolve(), self.temp, None)
        self.assertTrue(folder.is_dir())
        expected = b.folder_size(folder)
        before = tree(self.dest)
        out = io.StringIO()
        args = SimpleNamespace(dest=self.dest, temp=self.temp, root=self.root)
        with patch.object(b.layouts, 'find', return_value=self.layout), contextlib.redirect_stdout(out):
            self.assertEqual(b.clean_main(args), 0)
        self.assertEqual(json.loads(out.getvalue().splitlines()[-1])['bytes'], expected)
        self.assertFalse(folder.exists())
        self.assertEqual(tree(self.dest), before)
        with patch.object(b.layouts, 'find', return_value=self.layout), contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(b.clean_main(args), 1)   # nothing left to delete

    def test_clean_refuses_a_missing_or_wrong_owner_file(self):
        folder = b.work_folder(self.dest.resolve(), self.temp, None)
        folder.mkdir(parents=True)
        (folder / 'keep.txt').write_text('untouched')
        with self.assertRaises(b.InstallError):
            b.clean(self.dest, self.temp)
        (folder / b.OWNER).write_text(json.dumps({'game': b.GAME, 'destination': 'elsewhere', 'temporary': str(folder)}))
        with self.assertRaises(b.InstallError):
            b.clean(self.dest, self.temp)
        self.assertEqual((folder / 'keep.txt').read_text(), 'untouched')

    def installed_with_saves(self):
        code, events = self.run_install()
        self.assertEqual(code, 0, events)
        (self.dest / 'profile').mkdir()
        (self.dest / 'profile' / 'save.bin').write_text('save')
        (self.dest / 'dkb.ini').write_text('[x]')
        (self.dest / 'mods').mkdir()
        return b.work_folder(self.dest.resolve(), self.temp, None)

    def test_uninstall_keeps_saves_by_default(self):
        folder = self.installed_with_saves()
        removed, freed = b.uninstall(self.dest, self.temp)
        self.assertGreater(freed, 0)
        self.assertIn(str(folder), removed)
        self.assertFalse(folder.exists())
        self.assertEqual({p.name for p in self.dest.iterdir()}, {b.SAVES_OWNER, 'dkb.ini', 'mods', 'profile'})
        self.assertEqual((self.dest / 'profile' / 'save.bin').read_text(), 'save')

    def test_reinstall_after_keeping_saves_preserves_files_and_can_resume(self):
        self.installed_with_saves()
        (self.dest / 'mods').rmdir()
        mods = self.dest / 'Mods'
        mods.mkdir()
        mod = mods / 'personal.txt'
        mod.write_text('mod')
        setting = self.dest / 'dkb.ini'
        setting.write_text('music_volume = 37\n')
        b.uninstall(self.dest, self.temp)

        with patch.object(b.shutil, 'disk_usage', return_value=SimpleNamespace(free=0)):
            self.assertEqual(self.run_install()[0], 1)
        self.assertTrue((self.dest / b.SAVES_OWNER).is_file())
        self.assertFalse((self.dest / b.STATE).exists())
        self.assertFalse((self.dest / b.DEST_OWNER).exists())
        with self.assertRaises(b.InstallError) as error:
            b.uninstall(self.dest, self.temp, keep_saves=False)
        self.assertEqual(error.exception.id, 'dkb.uninstall_unowned')

        (self.dest / (b.STATE + '.tmp')).write_text('interrupted checkpoint')
        code, events = self.run_install()
        self.assertEqual(code, 0, events)
        self.assertTrue((self.dest / b.STATE).is_file())
        self.assertTrue((self.dest / b.DEST_OWNER).is_file())
        self.assertFalse((self.dest / b.SAVES_OWNER).exists())
        self.assertEqual((self.dest / 'profile' / 'save.bin').read_text(), 'save')
        self.assertEqual(mod.read_text(), 'mod')
        self.assertIn('music_volume = 37', setting.read_text())

        b.uninstall(self.dest, self.temp, keep_saves=False)
        self.assertFalse(self.dest.exists())

    def test_reinstall_resumes_after_first_checkpoint_before_owner_transition(self):
        self.installed_with_saves()
        b.uninstall(self.dest, self.temp)
        save = b.statefile.save
        pending_owner = self.dest / (b.DEST_OWNER + '.tmp')

        def interrupt(dest, state, name):
            if name == b.DEST_OWNER:
                pending_owner.write_text('partial owner')
                raise KeyboardInterrupt
            save(dest, state, name)

        with patch.object(b.statefile, 'save', side_effect=interrupt):
            self.assertEqual(self.run_install()[0], 3)
        self.assertTrue((self.dest / b.STATE).is_file())
        self.assertTrue((self.dest / b.SAVES_OWNER).is_file())
        self.assertTrue(pending_owner.is_file())

        code, events = self.run_install()
        self.assertEqual(code, 0, events)
        self.assertTrue((self.dest / b.DEST_OWNER).is_file())
        self.assertFalse((self.dest / b.SAVES_OWNER).exists())
        self.assertFalse(pending_owner.exists())
        self.assertEqual((self.dest / 'profile' / 'save.bin').read_text(), 'save')

    def test_reinstall_refuses_unrelated_content_and_unrecognized_markers(self):
        self.installed_with_saves()
        b.uninstall(self.dest, self.temp)
        unrelated = self.dest / 'unrelated.txt'
        unrelated.write_text('keep this')
        code, events = self.run_install()
        self.assertEqual(code, 1, events)
        self.assertIn('dkb.dest_unrelated', [e.get('id') for e in events])
        self.assertEqual(unrelated.read_text(), 'keep this')
        unrelated.unlink()

        marker = self.dest / b.SAVES_OWNER
        original = marker.read_bytes()
        marker.unlink()
        for name, contents in (('', b''), (b.SAVES_OWNER, b'[]'), (b.SAVES_OWNER.upper(), original)):
            with self.subTest(marker=name, contents=contents):
                if name:
                    (self.dest / name).write_bytes(contents)
                code, events = self.run_install()
                self.assertEqual(code, 1, events)
                self.assertIn('dkb.dest_unrelated', [e.get('id') for e in events])
                self.assertEqual((self.dest / 'profile' / 'save.bin').read_text(), 'save')
                if name:
                    (self.dest / name).unlink()

    def test_reinstall_requires_the_recorded_game_version(self):
        self.installed_with_saves()
        b.uninstall(self.dest, self.temp)
        self.update_fixture()
        code, events = self.run_install()
        self.assertEqual(code, 1, events)
        self.assertIn('dkb.dest_unrelated', [e.get('id') for e in events])
        self.assertFalse((self.dest / b.STATE).exists())
        self.assertEqual((self.dest / 'profile' / 'save.bin').read_text(), 'save')

    def test_uninstall_without_player_files_leaves_no_marker(self):
        with patch.object(b.shutil, 'disk_usage', return_value=SimpleNamespace(free=0)):
            self.assertEqual(self.run_install()[0], 1)
        b.uninstall(self.dest, self.temp)
        self.assertEqual(list(self.dest.iterdir()), [])

    def test_uninstall_keeps_ownership_until_install_files_are_removed(self):
        self.installed_with_saves()
        rmtree = shutil.rmtree

        def refuse_exefs(path):
            if path == self.dest.resolve() / 'exefs':
                raise PermissionError('ExeFS in use')
            return rmtree(path)

        with patch.object(b.shutil, 'rmtree', side_effect=refuse_exefs), self.assertRaises(PermissionError):
            b.uninstall(self.dest, self.temp)
        self.assertTrue((self.dest / b.STATE).is_file())
        self.assertTrue((self.dest / b.DEST_OWNER).is_file())
        b.uninstall(self.dest, self.temp)
        self.assertEqual({p.name for p in self.dest.iterdir()}, {b.SAVES_OWNER, 'dkb.ini', 'mods', 'profile'})

    def test_uninstall_can_delete_saves_too(self):
        folder = self.installed_with_saves()
        (self.dest / '.dkb-setup.lock').unlink(missing_ok=True)   # uninstall's own lock file must go too
        b.uninstall(self.dest, self.temp, keep_saves=False)
        self.assertFalse(folder.exists())
        self.assertFalse(self.dest.exists())

    def test_uninstall_refuses_a_folder_that_is_not_ours(self):
        self.dest.mkdir()
        (self.dest / 'mine.txt').write_text('mine')
        with self.assertRaises(b.InstallError):
            b.uninstall(self.dest, self.temp, keep_saves=False)
        self.assertEqual((self.dest / 'mine.txt').read_text(), 'mine')

    def test_uninstall_refuses_a_link_and_deletes_nothing(self):
        if not symlinks_allowed():
            self.skipTest('symlinks are not allowed here')
        folder = self.installed_with_saves()
        outside = Path(self.work.name) / 'outside'
        outside.mkdir()
        (outside / 'keep.txt').write_text('keep')
        (self.dest / 'shader-cache-link').symlink_to(outside, target_is_directory=True)
        with self.assertRaises(b.InstallError):
            b.uninstall(self.dest, self.temp)
        self.assertTrue(folder.is_dir())
        self.assertTrue((self.dest / 'dkb-install.json').is_file())
        self.assertEqual((outside / 'keep.txt').read_text(), 'keep')

    def test_fsr4_only_after_accept(self):
        # Without --fsr4 nothing is fetched; accept fetches into the install folder and records the release, which a
        # later setup keeps without asking again; a failed fetch warns and is tried again; off stops it.
        fetched = []
        def fetch(folder, progress=None, repo=None):
            fetched.append(Path(folder))
            for _, name, _, _ in (b.fsr4.LICENSE, *b.fsr4.FILES):
                (Path(folder) / name).write_bytes(b'x')
        sizes = [(path, name, 1, sha) for path, name, _, sha in (b.fsr4.LICENSE, *b.fsr4.FILES)]
        platform = patch.object(b, 'fsr4_platform', return_value=True)   # the step acts on Windows only
        platform.start()
        self.addCleanup(platform.stop)
        with patch.object(b.fsr4, 'fetch', side_effect=fetch), patch.object(b.fsr4, 'LICENSE', sizes[0]), \
                patch.object(b.fsr4, 'FILES', tuple(sizes[1:])):
            self.assertEqual(self.run_install()[0], 0)
            self.assertEqual(fetched, [])
            self.assertNotIn('fsr4', b.statefile.load(self.dest, b.STATE))
            self.options.fsr4 = 'accept'
            self.assertEqual(self.run_install()[0], 0)
            self.assertEqual(fetched, [self.dest])
            state = b.statefile.load(self.dest, b.STATE)
            self.assertEqual(state['fsr4'], b.fsr4.TAG)
            self.assertTrue(state['steps']['dkb_fsr4']['files'])
            self.options.fsr4 = None   # recorded: kept, nothing fetched again
            self.assertEqual(self.run_install()[0], 0)
            self.assertEqual(fetched, [self.dest])
            (self.dest / b.fsr4.FILES[1][1]).unlink()   # a file gone: fetched again
            self.assertEqual(self.run_install()[0], 0)
            self.assertEqual(len(fetched), 2)
            self.options.fsr4 = 'off'
            self.assertEqual(self.run_install()[0], 0)
            self.assertNotIn('fsr4', b.statefile.load(self.dest, b.STATE))
            self.assertEqual(len(fetched), 2)
        with patch.object(b.fsr4, 'fetch', side_effect=b.fsr4.FetchError('amd_fidelityfx_upscaler_vk.dll', 'offline')):
            self.options.fsr4 = 'accept'
            code, events = self.run_install()
            self.assertEqual(code, 0, events)
            self.assertIn('warn.dkb_fsr4_failed', [e.get('id') for e in events if e['type'] == 'warning'])
            self.assertFalse(b.statefile.load(self.dest, b.STATE)['steps']['dkb_fsr4']['files'])

    def test_renhdrum_fetched_without_asking(self):
        # No option: on Windows every setup fetches renhdrum.dll once and keeps it; a failed fetch warns, setup still
        # succeeds and the next setup tries again; elsewhere nothing is fetched.
        fetched = []
        def fetch(folder, progress=None):
            fetched.append(Path(folder))
            for _, name, _, _ in b.renhdrum.FILES:
                (Path(folder) / name).write_bytes(b'x')
        files = tuple((url, name, 1, sha) for url, name, _, sha in b.renhdrum.FILES)
        platform = patch.object(b, 'fsr4_platform', return_value=True)
        platform.start()
        self.addCleanup(platform.stop)
        with patch.object(b.renhdrum, 'fetch', side_effect=fetch), patch.object(b.renhdrum, 'FILES', files):
            self.assertEqual(self.run_install()[0], 0)
            self.assertEqual(fetched, [self.dest])
            self.assertTrue(b.statefile.load(self.dest, b.STATE)['steps']['dkb_renhdrum']['files'])
            self.assertEqual(self.run_install()[0], 0)
            self.assertEqual(fetched, [self.dest])   # recorded: nothing fetched again
            (self.dest / 'renhdrum.dll').unlink()
            self.assertEqual(self.run_install()[0], 0)
            self.assertEqual(len(fetched), 2)
        (self.dest / 'renhdrum.dll').unlink()
        offline = b.renhdrum.FetchError('renhdrum.dll', 'offline')
        with patch.object(b.renhdrum, 'fetch', side_effect=offline):
            code, events = self.run_install()
        self.assertEqual(code, 0, events)
        self.assertIn('warn.dkb_renhdrum_failed', [e.get('id') for e in events if e['type'] == 'warning'])
        self.assertFalse(b.statefile.load(self.dest, b.STATE)['steps']['dkb_renhdrum']['files'])

    def test_dlss_only_after_accept(self):
        # Without --dlss nothing is fetched; accept fetches into the install folder and records the release, which a
        # later setup keeps without asking again; a failed fetch warns and is tried again; off stops it.
        fetched = []
        def fetch(folder, progress=None, repo=None):
            fetched.append(Path(folder))
            for _, name, _, _ in (b.dlss.LICENSE, *b.dlss.FILES):
                (Path(folder) / name).write_bytes(b'x')
        sizes = [(path, name, 1, sha) for path, name, _, sha in (b.dlss.LICENSE, *b.dlss.FILES)]
        platform = patch.object(b, 'fsr4_platform', return_value=True)   # the step acts on Windows only
        platform.start()
        self.addCleanup(platform.stop)
        with patch.object(b.dlss, 'fetch', side_effect=fetch), patch.object(b.dlss, 'LICENSE', sizes[0]), \
                patch.object(b.dlss, 'FILES', tuple(sizes[1:])):
            self.assertEqual(self.run_install()[0], 0)
            self.assertEqual(fetched, [])
            self.assertNotIn('dlss', b.statefile.load(self.dest, b.STATE))
            self.options.dlss = 'accept'
            self.assertEqual(self.run_install()[0], 0)
            self.assertEqual(fetched, [self.dest])
            state = b.statefile.load(self.dest, b.STATE)
            self.assertEqual(state['dlss'], b.dlss.TAG)
            self.assertTrue(state['steps']['dkb_dlss']['files'])
            self.options.dlss = None   # recorded: kept, nothing fetched again
            self.assertEqual(self.run_install()[0], 0)
            self.assertEqual(fetched, [self.dest])
            (self.dest / b.dlss.FILES[0][1]).unlink()   # a file gone: fetched again
            code, events = self.run_install()
            self.assertEqual(code, 0, events)
            self.assertEqual(len(fetched), 2)
            self.options.dlss = 'off'
            self.assertEqual(self.run_install()[0], 0)
            self.assertNotIn('dlss', b.statefile.load(self.dest, b.STATE))
            self.assertEqual(len(fetched), 2)
        with patch.object(b.dlss, 'fetch', side_effect=b.dlss.FetchError('nvngx_dlss.dll', 'offline')):
            self.options.dlss = 'accept'
            code, events = self.run_install()
            self.assertEqual(code, 0, events)
            self.assertIn('warn.dkb_dlss_failed', [e.get('id') for e in events if e['type'] == 'warning'])
            self.assertFalse(b.statefile.load(self.dest, b.STATE)['steps']['dkb_dlss']['files'])

    def test_fresh_portable_install_and_resume(self):
        code, events = self.run_install()
        self.assertEqual(code, 0, events)
        state = b.statefile.load(self.dest, b.STATE)
        self.assertEqual(state['game'], 'dkb100')
        self.assertEqual(set(state['steps']), {'dkb_data','dkb_translator','lift','compile','dkb_shaders','dkb_wide','dkb_prompts','dkb_fsr4','dkb_dlss','dkb_renhdrum','dkb_verify'})
        self.assertEqual((self.dest/'exefs/main').read_bytes(), (self.exefs/'main').read_bytes())
        self.assertTrue((self.dest/('dkb'+b.EXE)).is_file())
        self.assertFalse((self.dest/'build.ninja').exists())
        self.assertFalse((self.dest/'totk-install.json').exists())
        self.calls.clear()
        code, events = self.run_install()
        self.assertEqual(code, 0, events)
        self.assertEqual(self.calls, [])
        self.assertEqual({e['step'] for e in events if e['type']=='step' and e['state']=='skipped'},
                         {'dkb_data','dkb_translator','lift','compile','dkb_shaders','dkb_wide','dkb_prompts','dkb_fsr4','dkb_dlss','dkb_renhdrum','dkb_verify'})

    def test_wide_presets_install_both_variants_and_repair_without_rebuild(self):
        self.assertEqual(self.run_install()[0], 0)
        for name in b.WIDE_FOLDERS:
            self.assertTrue((self.dest / name / 'manifest.tsv').is_file(), name)
        centered = self.dest / 'romfs-patches-3440x1440' / 'resource.bin'
        edges = self.dest / 'romfs-patches-3440x1440-hud-edges' / 'resource.bin'
        self.assertNotEqual(centered.read_bytes(), edges.read_bytes())
        for damage in ('resource', 'manifest'):
            with self.subTest(damage=damage):
                if damage == 'resource':
                    centered.write_bytes(b'X' * centered.stat().st_size)
                else:
                    (edges.parent / 'manifest.tsv').unlink()
                self.calls.clear()
                self.assertEqual(self.run_install()[0], 0)
                self.assertEqual([step for step, _ in self.calls], ['dkb_wide'])
                self.assertEqual(centered.read_bytes(), b'synthetic 3440x1440')

    def test_wide_tool_change_invalidates_only_overlays(self):
        self.assertEqual(self.run_install()[0], 0)
        ini = self.dest / 'dkb.ini'
        ini.write_text('[display]\noutput_res = 3440x1440\nhud_position = centered\n')
        settings = ini.read_bytes()
        parser = self.root / 'tools/ultrawide_layout.py'
        parser.write_text(parser.read_text() + '\n# parser change')
        self.calls.clear()
        self.assertEqual(self.run_install()[0], 0)
        self.assertEqual([step for step, _ in self.calls], ['dkb_wide'])
        self.assertEqual(ini.read_bytes(), settings)

    def test_interrupted_overlay_publication_is_repaired_on_resume(self):
        self.assertEqual(self.run_install()[0], 0)
        parser = self.root / 'tools/ultrawide_layout.py'
        parser.write_text(parser.read_text() + '\n# new layout version')
        original = b.copy_file
        def interrupt(source, dest):
            if dest == self.dest / 'romfs-patches-3440x1440' / 'manifest.tsv':
                raise KeyboardInterrupt
            original(source, dest)
        with patch.object(b, 'copy_file', side_effect=interrupt):
            self.assertEqual(self.run_install()[0], 3)
        self.calls.clear()
        self.assertEqual(self.run_install()[0], 0)
        self.assertEqual([step for step, _ in self.calls], ['dkb_wide'])

    def test_wide_destination_redirect_is_rejected_before_any_writer(self):
        self.assertEqual(self.run_install()[0], 0)
        name = self.dest / 'romfs-patches-3440x1440'
        real_linked = b.linked
        with patch.object(b, 'linked', side_effect=lambda path: path == name or real_linked(path)):
            self.calls.clear()
            code, events = self.run_install()
        self.assertEqual(code, 1)
        self.assertEqual(next(e['id'] for e in events if e['type'] == 'error'), 'dkb.path_link')
        self.assertEqual(self.calls, [])

    def test_failed_generation_does_not_publish_partial_overlays(self):
        self.assertEqual(self.run_install()[0], 0)
        before = {name: b.tree_key(self.dest / name) for name in b.WIDE_FOLDERS}
        generator = self.root / 'tools/dkb_wide_layout.py'
        generator.write_text(generator.read_text() + '\nraise SystemExit(1)\n')
        code, events = self.run_install()
        self.assertEqual(code, 0, events)
        self.assertIn('warn.dkb_wide_failed', [e.get('id') for e in events if e['type'] == 'warning'])
        record = b.statefile.load(self.dest, b.STATE)['steps']['dkb_wide']
        self.assertFalse(record['prepared'])
        self.assertNotIn('outputs', record)
        self.assertEqual({name: b.tree_key(self.dest / name) for name in b.WIDE_FOLDERS}, before)
        generator.write_text(generator.read_text().replace('raise SystemExit(1)', '# repaired'))
        self.calls.clear()
        self.assertEqual(self.run_install()[0], 0)
        self.assertEqual([step for step, _ in self.calls], ['dkb_wide'])

    def test_failed_wide_generation_finishes_fresh_16x9_install_without_overlays(self):
        template = self.root / 'dkb.ini.example'
        template.write_text('[display]\nultrawide = 0\noutput_res = 1920x1080\n')
        self.layout = b.replace(self.layout, ini_example=template)
        generator = self.root / 'tools/dkb_wide_layout.py'
        generator.write_text(generator.read_text() + '\nprint("synthetic unsupported layout")\nraise SystemExit(3)\n')
        code, events = self.run_install()
        self.assertEqual(code, 0, events)
        warning = next(e for e in events if e.get('id') == 'warn.dkb_wide_failed')
        self.assertEqual(warning['params']['code'], 3)
        self.assertIn('synthetic unsupported layout', Path(warning['params']['log']).read_text())
        self.assertFalse(any((self.dest / name).exists() for name in b.WIDE_FOLDERS))
        self.assertIn('dkb_verify', [step for step, _ in self.calls])
        self.assertTrue(b.statefile.load(self.dest, b.STATE)['steps']['dkb_verify']['selftest'])
        self.assertIn('output_res = 1920x1080', (self.dest / 'dkb.ini').read_text())
        workspace = next(self.temp.glob('dkb-*'))
        self.assertFalse((workspace / 'build').exists())

    def test_failed_wide_generation_retries_with_unchanged_inputs(self):
        def fail(ctx, step, command):
            if step == 'dkb_wide':
                raise b.InstallError('dkb.tool_failed', code=1, log='synthetic-wide.log')
        self.assertEqual(self.run_install(fail)[0], 0)
        self.calls.clear()
        self.assertEqual(self.run_install()[0], 0)
        self.assertEqual([step for step, _ in self.calls], ['dkb_wide'])
        self.assertTrue(all((self.dest / name / 'manifest.tsv').is_file() for name in b.WIDE_FOLDERS))

    def test_wide_generation_path_failure_still_stops_setup(self):
        def reject(ctx, step, command):
            if step == 'dkb_wide':
                raise b.InstallError('dkb.path_link', path='synthetic redirect')
        code, events = self.run_install(reject)
        self.assertEqual(code, 1, events)
        self.assertNotIn('warn.dkb_wide_failed', [e.get('id') for e in events])
        self.assertEqual(next(e['id'] for e in events if e['type'] == 'error'), 'dkb.path_link')
        self.assertNotIn('dkb_verify', [step for step, _ in self.calls])

    def test_wide_generation_cancellation_still_cancels_setup(self):
        def cancel(ctx, step, command):
            if step == 'dkb_wide':
                raise KeyboardInterrupt
        code, events = self.run_install(cancel)
        self.assertEqual(code, 3, events)
        self.assertNotIn('warn.dkb_wide_failed', [e.get('id') for e in events])
        self.assertNotIn('dkb_verify', [step for step, _ in self.calls])

    def test_real_layout_generator_publishes_validated_centered_and_edge_resources(self):
        self.check_real_layout_generator('dkb100')

    def test_updated_real_generator_uses_updated_dialog_and_title_archive(self):
        self.update_fixture()
        self.check_real_layout_generator('dkb458752')

    def check_real_layout_generator(self, version):
        try:
            from dkb_wide_layout_test import resource_files, unpack
        except ImportError as error:
            self.skipTest(str(error))
        for name in ('dkb_wide_layout.py', 'ultrawide_layout.py', 'romfs_index.py', 'check_content.py'):
            shutil.copyfile(ROOT / 'tools' / name, self.root / 'tools' / name)
        for name, raw in resource_files(version).items():
            path = self.romfs / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(raw)
        code, events = self.run_install()
        self.assertEqual(code, 0, events)
        for folder in b.WIDE_FOLDERS:
            manifest = self.dest / folder / 'manifest.tsv'
            if version == 'dkb458752':
                title_paths = {line.split('\t')[0] for line in manifest.read_text().splitlines()
                               if line.startswith('Effect/')}
                self.assertEqual(title_paths, {'Effect/static.Product.200.Nin_Ounce_NVN2.esetb.byml.zs'})
            for line in manifest.read_text().splitlines():
                if line.startswith('#'):
                    continue
                path, size, sha, original_sha = line.split('\t')
                resource = self.dest / folder / path
                self.assertEqual(resource.stat().st_size, int(size))
                self.assertEqual(b.sha256(resource), sha)
                self.assertEqual(b.sha256(self.romfs / path), original_sha)
        hud = 'Layout/HudStatus.Nin_Ounce_NVN2.blarc.zs'
        # Centered overlays need only change the backgrounds; edge overlays additionally move the HUD.
        self.assertFalse((self.dest / 'romfs-patches-3440x1440' / hud).exists())
        self.assertNotEqual(unpack((self.dest / 'romfs-patches-3440x1440-hud-edges' / hud).read_bytes()),
                            unpack((self.romfs / hud).read_bytes()))

    def test_release_contains_layout_generator_and_menu_presets_match(self):
        import ast
        import re
        text = (ROOT / 'tools/make_release.py').read_text(encoding='utf-8')
        constants = {n.targets[0].id: ast.literal_eval(n.value) for n in ast.parse(text).body
                     if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name) and
                     n.targets[0].id in ('TOOLS_FILES', 'DKB_TOOLS_FILES')}
        packaged = constants['TOOLS_FILES'] + constants['DKB_TOOLS_FILES']
        self.assertTrue({'dkb_wide_layout.py', 'ultrawide_layout.py', 'dkb_ps_prompts.py'} <= set(packaged))
        menu = (ROOT / 'runtime/ui/menu.cpp').read_text(encoding='utf-8')
        sizes = re.search(r'static const char \*const wide\[\] = \{([^}]+)\}', menu)
        self.assertIsNotNone(sizes)
        self.assertEqual(tuple(re.findall(r'"(\d+x\d+)"', sizes[1])), b.WIDE_SIZES)

    def test_library_warm_failure_does_not_fail_the_step(self):
        def crash(ctx, step, command):
            if str(command[-1]) == '--warm-shaders':
                raise b.InstallError('dkb.tool_failed', step=step, code=3221225477, log='warm.log')
        code, events = self.run_install(crash)
        self.assertEqual(code, 0, events)
        self.assertIn('warn.dkb_libraries_failed', [e.get('id') for e in events if e['type'] == 'warning'])
        record = b.statefile.load(self.dest, b.STATE)['steps']['dkb_shaders']
        self.assertTrue(record['prepared'])
        self.assertFalse(record['libraries'])
        self.calls.clear()
        self.assertEqual(self.run_install()[0], 0)
        self.assertEqual(self.calls, [], 'a retry must not run the crashing library build again')

    def test_shader_cache_is_packed(self):
        code, events = self.run_install()
        self.assertEqual(code, 0, events)
        self.assertTrue(any(str(c[-2]).endswith('pack_shader_cache.py') for _, c in self.calls), self.calls)

    def test_a_pack_failure_only_warns(self):
        def crash(ctx, step, command):
            if str(command[-2]).endswith('pack_shader_cache.py'):
                raise b.InstallError('dkb.tool_failed', step=step, code=1, log='pack.log')
        code, events = self.run_install(crash)
        self.assertEqual(code, 0, events)
        self.assertIn('warn.dkb_pack_failed', [e.get('id') for e in events if e['type'] == 'warning'])

    def test_library_warm_path_rejection_fails_the_step(self):
        def reject(ctx, step, command):
            if str(command[-1]) == '--warm-shaders':
                raise b.InstallError('dkb.path_link', path='warm.log')
        code, events = self.run_install(reject)
        self.assertEqual(code, 1)
        self.assertNotIn('dkb_shaders', b.statefile.load(self.dest, b.STATE)['steps'])

    def test_translation_failure_fails_the_step(self):
        def fail(ctx, step, command):
            if str(command[-1]) == '--translate-shaders':
                raise b.InstallError('dkb.tool_failed', step=step, code=1, log='translate.log')
        code, events = self.run_install(fail)
        self.assertEqual(code, 1)
        self.assertNotIn('dkb_shaders', b.statefile.load(self.dest, b.STATE)['steps'])
        self.assertNotIn('--warm-shaders', [c[-1] for _, c in self.calls])

    def test_cancel_before_compile_resumes_without_redoing_pack(self):
        def cancel(ctx, step, command):
            if step == 'compile':
                raise KeyboardInterrupt
        self.assertEqual(self.run_install(cancel)[0], 3)
        self.assertNotIn('compile', b.statefile.load(self.dest, b.STATE)['steps'])
        self.calls.clear()
        self.assertEqual(self.run_install()[0], 0)
        self.assertNotIn('dkb_data', [step for step, _ in self.calls])
        self.assertNotIn('lift', [step for step, _ in self.calls])

    def test_resume_recovers_sources_and_build_tools_from_state(self):
        self.assertEqual(self.run_install()[0], 0)
        self.options.exefs = self.options.romfs = self.options.translator = self.options.package = None
        self.calls.clear()
        code, events = self.run_install()
        self.assertEqual(code, 0, events)
        self.assertEqual(self.calls, [])

    def test_moved_source_folders_fall_back_to_the_install_folders_copy(self):
        self.assertEqual(self.run_install()[0], 0)
        shutil.move(self.romfs, self.root / 'moved romfs')
        shutil.move(self.exefs, self.root / 'moved exefs')
        # An explicit folder that is missing is still an error.
        self.options.exefs, self.options.romfs = self.exefs, self.romfs
        code, events = self.run_install()
        self.assertEqual(code, 1)
        self.assertIn('dkb.need_folders', [e.get('id') for e in events if e['type'] == 'error'])
        # Nothing given and the recorded folders gone: the copy in the install folder is verified where it is.
        self.options.exefs = self.options.romfs = None
        self.calls.clear()
        code, events = self.run_install()
        self.assertEqual(code, 0, events)
        self.assertEqual(self.calls, [])
        self.assertEqual(b.statefile.load(self.dest, b.STATE)['sources']['romfs'], str(self.romfs.resolve()))
        # A forced Data step checks the packed image and fails on a changed one.
        with (self.dest / 'romfs' / 'romfs.bin').open('r+b') as image:
            image.write(b'\xff')
        self.options.verify = True
        code, events = self.run_install()
        self.assertEqual(code, 1)

    def test_moved_source_folders_reject_changed_installed_romfs_index(self):
        self.assertEqual(self.run_install()[0], 0)
        self.romfs.rename(self.root / 'moved romfs')
        self.exefs.rename(self.root / 'moved exefs')
        self.options.exefs = self.options.romfs = None
        original = b.statefile.load(self.dest, b.STATE)['steps']['dkb_data']

        # Change a file's name without touching the packed image or the index's recorded image checksum.
        index = self.dest / 'romfs' / 'index.json'
        original_index = index.read_bytes()
        manifest = json.loads(original_index)
        manifest['files'][0]['path'] = 'renamed-resource.bin'
        index.write_text(json.dumps(manifest), encoding='utf-8')
        self.calls.clear()
        for verify in (False, True):
            with self.subTest(verify=verify):
                self.options.verify = verify
                code, events = self.run_install()
                self.assertEqual(code, 1, events)
                error = next(e for e in events if e['type'] == 'error')
                self.assertEqual(error['id'], 'dkb.input_changed')
                self.assertEqual(error['params']['path'], str(index.resolve()))
                self.assertEqual(b.statefile.load(self.dest, b.STATE)['steps']['dkb_data'], original)
                self.assertEqual(self.calls, [])

        index.write_bytes(original_index)
        code, events = self.run_install()
        self.assertEqual(code, 0, events)
        self.assertEqual(self.calls, [])

    def test_moved_source_folders_need_a_recorded_romfs_index_hash(self):
        self.assertEqual(self.run_install()[0], 0)
        self.romfs.rename(self.root / 'moved romfs')
        self.options.exefs = self.options.romfs = None
        state = b.statefile.load(self.dest, b.STATE)
        state['steps']['dkb_data'].pop('index_sha256')
        b.statefile.save(self.dest, state, b.STATE)

        code, events = self.run_install()
        self.assertEqual(code, 1, events)
        error = next(e for e in events if e['type'] == 'error')
        self.assertEqual(error['id'], 'dkb.input_changed')
        self.assertEqual(error['params']['path'], str(self.dest.resolve() / 'romfs' / 'index.json'))

    def test_concurrent_setup_lock_and_release(self):
        self.temp.mkdir()
        first = b.lock_temp(self.temp)
        try:
            with self.assertRaises(b.InstallError) as error:
                b.lock_temp(self.temp)
            self.assertEqual(error.exception.id, 'dkb.busy')
        finally:
            first.close()
        b.lock_temp(self.temp).close()

    def test_failure_before_first_checkpoint_resumes_owned_empty_destination(self):
        with patch.object(b.shutil, 'disk_usage', return_value=SimpleNamespace(free=0)):
            self.assertEqual(self.run_install()[0], 1)
        self.assertFalse((self.dest/b.STATE).exists())
        self.assertEqual(self.run_install()[0], 0)

    def test_destination_lock_also_covers_different_workspaces(self):
        self.assertEqual(self.run_install()[0], 0)
        lock = b.lock_temp(self.dest)
        try:
            self.options.temp = self.temp.parent / 'different workspace'
            code, events = self.run_install()
            self.assertEqual(code, 1)
            self.assertEqual(next(e['id'] for e in events if e['type']=='error'), 'dkb.busy')
        finally:
            lock.close()

    def cancelled_workspace(self):
        def cancel(ctx, step, command):
            if step == 'compile':
                raise KeyboardInterrupt
        self.assertEqual(self.run_install(cancel)[0], 3)
        return next(self.temp.glob('dkb-*'))

    @unittest.skipUnless(SYMLINKS, NO_SYMLINKS)
    def test_owned_workspace_directory_redirects_rejected_before_writers(self):
        workspace = self.cancelled_workspace()
        outside = Path(self.work.name) / 'outside workspace'
        outside.mkdir()
        (outside/'keep.txt').write_text('untouched')
        for relative in ('gen', 'build', 'xlate', 'logs', 'data', 'data/romfs',
                         'build/obj/runtime', 'xlate/ryujinx/src'):
            with self.subTest(relative=relative):
                link = workspace/relative
                if link.exists():
                    shutil.rmtree(link)
                link.parent.mkdir(parents=True, exist_ok=True)
                link.symlink_to(outside, target_is_directory=True)
                self.calls.clear()
                try:
                    code, events = self.run_install()
                    self.assertEqual(code, 1, events)
                    self.assertEqual(next(e['id'] for e in events if e['type']=='error'), 'dkb.path_link')
                    self.assertEqual(self.calls, [], 'a writer started before rejecting the redirected workspace')
                    self.assertEqual({p.name for p in outside.iterdir()}, {'keep.txt'})
                    self.assertEqual((outside/'keep.txt').read_text(), 'untouched')
                finally:
                    link.unlink()

    @unittest.skipUnless(SYMLINKS, NO_SYMLINKS)
    def test_owned_workspace_leaf_and_owner_links_rejected_before_writers(self):
        workspace = self.cancelled_workspace()
        outside = Path(self.work.name) / 'outside-file.txt'
        outside.write_text('untouched')
        for relative in ('gen/main/main_0000.c', 'logs/compile.log', b.OWNER):
            with self.subTest(relative=relative):
                link = workspace/relative
                old = link.read_bytes() if link.exists() else None
                if link.exists():
                    link.unlink()
                link.parent.mkdir(parents=True, exist_ok=True)
                link.symlink_to(outside)
                self.calls.clear()
                try:
                    code, events = self.run_install()
                    self.assertEqual(code, 1, events)
                    self.assertEqual(next(e['id'] for e in events if e['type']=='error'), 'dkb.path_link')
                    self.assertEqual(self.calls, [])
                    self.assertEqual(outside.read_text(), 'untouched')
                finally:
                    link.unlink()
                    if old is not None:
                        link.write_bytes(old)

    @unittest.skipUnless(SYMLINKS, NO_SYMLINKS)
    def test_managed_destination_redirect_rejected_before_writers(self):
        self.cancelled_workspace()
        outside = Path(self.work.name) / 'outside-exefs'
        shutil.move(self.dest/'exefs', outside)
        (self.dest/'exefs').symlink_to(outside, target_is_directory=True)
        self.calls.clear()
        code, events = self.run_install()
        self.assertEqual(code, 1, events)
        self.assertEqual(next(e['id'] for e in events if e['type']=='error'), 'dkb.path_link')
        self.assertEqual(self.calls, [])

    @unittest.skipUnless(SYMLINKS, NO_SYMLINKS)
    def test_subprocess_writer_rechecks_workspace_before_opening_log_or_spawning(self):
        workspace = self.cancelled_workspace()
        outside = Path(self.work.name)/'outside-writer'
        outside.mkdir()
        (workspace/'build').symlink_to(outside, target_is_directory=True)
        ctx = SimpleNamespace(temp=workspace, dest=self.dest, layout=self.layout, reporter=Reporter(out=io.StringIO()))
        with patch.object(b.subprocess, 'Popen') as child:
            with self.assertRaises(b.InstallError) as error:
                b.run_tool(ctx, 'compile', [sys.executable, '-c', 'raise AssertionError()'])
            self.assertEqual(error.exception.id, 'dkb.path_link')
            child.assert_not_called()
        self.assertEqual(list(outside.iterdir()), [])

    def test_elevation_required_is_a_friendly_error(self):
        ctx = SimpleNamespace(temp=Path(self.work.name)/'elev', dest=self.dest, layout=self.layout, reporter=Reporter(out=io.StringIO()))
        ctx.temp.mkdir()
        denied = OSError(0, 'The requested operation requires elevation')
        denied.winerror = 740
        with patch.object(b.subprocess, 'Popen', side_effect=denied):
            with self.assertRaises(b.InstallError) as error:
                b.run_tool(ctx, 'compile', [str(Path('x')/'dkb.exe'), '--selftest'])
        self.assertEqual((error.exception.id, error.exception.params), ('dkb.elevation_required', {'exe': 'dkb.exe'}))

    def test_native_directory_junction_is_rejected_without_following_it(self):
        workspace = self.cancelled_workspace()
        outside = Path(self.work.name)/'outside-junction'
        outside.mkdir()
        (outside/'keep.txt').write_text('untouched')
        junction = workspace/'build'
        if os.name == 'nt':
            literal = lambda p: "'" + str(p).replace("'", "''") + "'"
            command = 'New-Item -ItemType Junction -Path ' + literal(junction) + ' -Target ' + literal(outside)
            subprocess.run(['powershell.exe', '-NoProfile', '-NonInteractive', '-Command', command],
                           check=True, capture_output=True)
            self.assertTrue(junction.is_junction())
        else:
            junction.symlink_to(outside, target_is_directory=True)
        self.calls.clear()
        try:
            code, events = self.run_install()
            self.assertEqual(code, 1, events)
            self.assertEqual(next(e['id'] for e in events if e['type']=='error'), 'dkb.path_link')
            self.assertEqual(self.calls, [])
            self.assertEqual({p.name for p in outside.iterdir()}, {'keep.txt'})
        finally:
            if os.name == 'nt':
                junction.rmdir()
            else:
                junction.unlink()

    def test_changed_source_invalidates_data_and_downstream(self):
        self.assertEqual(self.run_install()[0], 0)
        (self.romfs/'other.bin').write_bytes(b'a changed source')
        self.calls.clear()
        self.assertEqual(self.run_install()[0], 0)
        self.assertEqual([step for step, _ in self.calls], ['dkb_data','lift','compile','dkb_shaders','dkb_shaders','dkb_shaders','dkb_wide']+['dkb_prompts']*11+['dkb_verify','dkb_verify'])

    def test_source_mutation_during_pack_is_not_installed(self):
        def mutate(ctx, step, command):
            if step == 'dkb_data':
                (self.romfs/'other.bin').write_bytes(b'changed after preflight')
        code, events = self.run_install(mutate)
        self.assertEqual(code, 1)
        self.assertEqual(next(e['id'] for e in events if e['type']=='error'), 'dkb.input_changed')
        self.assertFalse((self.dest/'romfs/romfs.bin').exists())

    def test_corrupt_installed_pack_is_repaired_with_verify(self):
        self.assertEqual(self.run_install()[0], 0)
        image = self.dest/'romfs/romfs.bin'
        with image.open('r+b') as f:
            f.write(b'bad')
        self.options.verify = True
        self.calls.clear()
        self.assertEqual(self.run_install()[0], 0)
        self.assertIn('dkb_data', [step for step, _ in self.calls])
        b.pack_manifest(self.dest/'romfs')

    def test_profile_survives_rebuild(self):
        self.assertEqual(self.run_install()[0], 0)
        (self.dest/'profile').mkdir()
        (self.dest/'profile/save.bin').write_bytes(b'synthetic user save')
        (self.root/'runtime/nvn2_lower.cpp').write_text('// changed synthetic runtime')
        self.assertEqual(self.run_install()[0], 0)
        self.assertEqual((self.dest/'profile/save.bin').read_bytes(), b'synthetic user save')

    def test_success_retains_generated_code_and_objects(self):
        self.update_fixture()   # only the update keeps generated code and objects
        self.assertEqual(self.run_install()[0], 0)
        workspace = next(self.temp.glob('dkb-*'))
        self.assertTrue((workspace/'gen/main/main_0000.c').is_file())
        self.assertEqual((workspace/'build/obj/guest.o').read_bytes(), b'synthetic object')
        self.assertFalse((workspace/'data').exists())
        self.assertFalse((workspace/'build/wide-overlays').exists())

    def test_base_install_removes_generated_code_and_objects(self):
        self.assertEqual(self.run_install()[0], 0)
        workspace = next(self.temp.glob('dkb-*'))
        self.assertFalse((workspace/'gen').exists() or (workspace/'build').exists())

    def test_runtime_change_reuses_generated_code_and_assets(self):
        self.update_fixture()   # only the update keeps generated code and objects
        self.assertEqual(self.run_install()[0], 0)
        workspace = next(self.temp.glob('dkb-*'))
        generated = workspace/'gen/main/main_0000.c'
        timestamp = generated.stat().st_mtime_ns
        (self.root/'runtime/nvn2_lower.cpp').write_text('// changed synthetic runtime')
        self.calls.clear()
        code, events = self.run_install()
        self.assertEqual(code, 0, events)
        self.assertEqual([step for step, _ in self.calls],
                         ['compile', 'dkb_shaders', 'dkb_shaders', 'dkb_shaders', 'dkb_verify', 'dkb_verify'])
        self.assertEqual(generated.stat().st_mtime_ns, timestamp)

    def update_fixture(self):
        hashes = {}
        for p in self.exefs.iterdir():
            p.write_bytes(b'updated ' + p.read_bytes())
            hashes[p.name] = b.sha256(p)
        (self.root / 'tools/data/expected-dkb458752.json').write_text(json.dumps({'exefs_sha256': hashes}))
        (self.root / 'recomp/patches-dkb458752.txt').write_text('# no controller proxy in this version')
        for relative in ('recomp/gen.py', 'tools/build_game.py'):
            p = self.root / relative
            text = p.read_text().replace('dkb100', 'dkb458752')
            if relative == 'recomp/gen.py':
                text = text.replace("'patched_sites':1", "'patched_sites':0")
            p.write_text(text)

    def test_update_has_separate_identity_and_no_base_patch_requirement(self):
        self.update_fixture()
        code, events = self.run_install()
        self.assertEqual(code, 0, events)
        self.assertEqual(b.statefile.load(self.dest, b.STATE)['game'], 'dkb458752')
        self.assertEqual(json.loads((self.dest / b.DEST_OWNER).read_text())['game'], 'dkb458752')
        self.calls.clear()
        self.options.exefs = self.options.romfs = None
        self.assertEqual(self.run_install()[0], 0)
        self.assertEqual(self.calls, [])

    def test_target_switch_cannot_overwrite_existing_base_install(self):
        self.assertEqual(self.run_install()[0], 0)
        receipt = (self.dest / b.STATE).read_bytes()
        self.update_fixture()
        self.calls.clear()
        self.assertEqual(self.run_install()[0], 1)
        self.assertEqual(self.calls, [])
        self.assertEqual((self.dest / b.STATE).read_bytes(), receipt)

    def test_base_still_requires_controller_patch(self):
        p = self.root / 'recomp/gen.py'
        p.write_text(p.read_text().replace("'patched_sites':1", "'patched_sites':0"))
        code, events = self.run_install()
        self.assertEqual(code, 1)
        self.assertEqual(next(e['id'] for e in events if e['type'] == 'error'), 'dkb.patches_missing')

    def test_mixed_update_exefs_is_rejected_before_writers(self):
        original_sdk = (self.exefs / 'sdk').read_bytes()
        self.update_fixture()
        (self.exefs / 'sdk').write_bytes(original_sdk)
        self.assertEqual(self.run_install()[0], 1)
        self.assertFalse(self.dest.exists())
        self.assertFalse(self.temp.exists())

    def test_missing_generated_output_is_regenerated_when_rebuilding(self):
        self.update_fixture()   # only the update keeps generated code and objects
        self.assertEqual(self.run_install()[0], 0)
        workspace = next(self.temp.glob('dkb-*'))
        (workspace/'gen/main/main_0000.c').unlink()
        (self.root/'runtime/nvn2_lower.cpp').write_text('// changed synthetic runtime')
        self.calls.clear()
        self.assertEqual(self.run_install()[0], 0)
        self.assertEqual([step for step, _ in self.calls],
                         ['lift', 'compile', 'dkb_shaders', 'dkb_shaders', 'dkb_shaders', 'dkb_verify', 'dkb_verify'])

    def test_corrupt_generated_output_is_regenerated_when_rebuilding(self):
        self.update_fixture()   # only the update keeps generated code and objects
        self.assertEqual(self.run_install()[0], 0)
        workspace = next(self.temp.glob('dkb-*'))
        (workspace/'gen/main/main_0000.c').write_bytes(b'corrupt')
        (self.root/'runtime/nvn2_lower.cpp').write_text('// changed synthetic runtime')
        self.calls.clear()
        self.assertEqual(self.run_install()[0], 0)
        self.assertEqual([step for step, _ in self.calls],
                         ['lift', 'compile', 'dkb_shaders', 'dkb_shaders', 'dkb_shaders', 'dkb_verify', 'dkb_verify'])

    def test_already_packed_input_is_verified_and_copied(self):
        packed = self.root / 'packed input'
        subprocess.run([sys.executable, str(ROOT/'tools/dkb_pack_romfs.py'), '--dir', str(self.romfs),
                        '--out', str(packed)], check=True, capture_output=True)
        self.options.romfs = packed
        self.assertEqual(self.run_install()[0], 0)
        self.assertEqual(b.sha256(packed/'romfs.bin'), b.sha256(self.dest/'romfs/romfs.bin'))
        self.assertNotIn('dkb_data', [step for step, _ in self.calls])

    def test_incomplete_romfs_folder_is_refused_and_extra_files_only_warn(self):
        # The synthetic folder holds 2 files; the version file says how many a complete RomFS has (#632).
        path = self.root / 'tools/data/expected-dkb100.json'
        expected = json.loads(path.read_text())
        path.write_text(json.dumps({**expected, 'romfs_file_count': 3, 'display_version': '1.0.0'}))
        code, events = self.run_install()
        error = next(e for e in events if e['type'] == 'error')
        self.assertEqual((code, error['id'], error['params']['count'], error['params']['expected']), (1, 'dkb.romfs_incomplete', 2, 3))
        path.write_text(json.dumps({**expected, 'romfs_file_count': 1}))
        code, events = self.run_install()
        self.assertEqual(code, 0)
        self.assertIn('warn.dkb_romfs_extra', [e['id'] for e in events if e['type'] == 'warning'])

    def test_update_only_romfs_count_is_accepted(self):
        # An update-only container lacks the 1.0.0-only files the update removes: its count is the lower bound (#634).
        path = self.root / 'tools/data/expected-dkb100.json'
        expected = json.loads(path.read_text())
        path.write_text(json.dumps({**expected, 'romfs_file_count': 3, 'romfs_file_count_update_only': 2}))
        code, events = self.run_install()
        self.assertEqual(code, 0, events)
        self.assertNotIn('warn.dkb_romfs_extra', [e['id'] for e in events if e['type'] == 'warning'])
        path.write_text(json.dumps({**expected, 'romfs_file_count': 4, 'romfs_file_count_update_only': 3}))
        code, events = self.run_install()
        error = next(e for e in events if e['type'] == 'error')
        self.assertEqual((code, error['id'], error['params']['expected']), (1, 'dkb.romfs_incomplete', 3))
        # A dump short by at most b.ROMFS_SHORT_OK of the files installs with a warning (a 3.2.0 .nup 132 files short).
        path.write_text(json.dumps({**expected, 'romfs_file_count': 201, 'romfs_file_count_update_only': 201}))
        with patch.object(b, "ROMFS_SHORT_OK", 0.995):
            code, events = self.run_install()
        self.assertEqual(code, 0, events)
        self.assertIn('warn.dkb_romfs_short', [e['id'] for e in events if e['type'] == 'warning'])

    def test_romfs_in_place_packs_nothing_and_switches_back(self):
        self.options.romfs_in_place = True
        self.assertEqual(self.run_install()[0], 0)
        self.assertFalse((self.dest/'romfs/romfs.bin').exists())
        self.assertNotIn('dkb_data', [step for step, _ in self.calls])
        index = json.loads((self.dest/'romfs/index.json').read_text(encoding='utf-8'))
        self.assertEqual(index['loose'], str(self.romfs.resolve()))
        self.assertEqual([e['path'] for e in index['files']], ['folder/café.bin', 'other.bin'])
        self.assertIn(f'romfs_dir = {self.romfs.resolve()}', (self.dest/'dkb.ini').read_text(encoding='utf-8'))
        # The setup's RomFS tools read the loose folder through the same index (tools/romfs_index.py open_image).
        sys.path.insert(0, str(ROOT/'tools'))
        try:
            import romfs_index
        finally:
            sys.path.pop(0)
        with romfs_index.open_image(self.dest/'romfs', index) as image:
            for e in index['files']:
                image.seek(e['offset'])
                self.assertEqual(image.read(e['size']), (self.romfs/e['path']).read_bytes())
        # A resume without folders keeps reading in place; giving the folder again without the option packs it.
        self.calls.clear()
        self.options.romfs_in_place, self.options.romfs, self.options.exefs = False, None, None
        self.assertEqual(self.run_install()[0], 0)
        self.assertEqual(self.calls, [])
        self.options.romfs, self.options.exefs = self.romfs, self.exefs
        self.assertEqual(self.run_install()[0], 0)
        self.assertTrue((self.dest/'romfs/romfs.bin').is_file())
        self.assertNotIn('romfs_dir =', (self.dest/'dkb.ini').read_text(encoding='utf-8'))

    def test_romfs_in_place_refuses_a_packed_folder(self):
        packed = self.root / 'packed input'
        subprocess.run([sys.executable, str(ROOT/'tools/dkb_pack_romfs.py'), '--dir', str(self.romfs),
                        '--out', str(packed)], check=True, capture_output=True)
        self.options.romfs, self.options.romfs_in_place = packed, True
        code, events = self.run_install()
        self.assertEqual(code, 1)
        self.assertIn('dkb.in_place_folder', [e.get('id') for e in events if e['type'] == 'error'])
        self.assertFalse(self.dest.exists() and any(self.dest.iterdir()))

    def test_packed_input_corruption_and_traversal_are_rejected(self):
        packed = self.root / 'packed input'
        subprocess.run([sys.executable, str(ROOT/'tools/dkb_pack_romfs.py'), '--dir', str(self.romfs),
                        '--out', str(packed)], check=True, capture_output=True)
        self.options.romfs = packed
        original = (packed/'index.json').read_text()
        m = json.loads(original)
        m['files'][0]['path'] = '../outside'
        (packed/'index.json').write_text(json.dumps(m))
        self.assertEqual(self.run_install()[0], 1)
        self.assertFalse(self.dest.exists())
        (packed/'index.json').write_text(original)
        (packed/'romfs.bin').write_bytes(b'corrupt')
        self.assertEqual(self.run_install()[0], 1)
        self.assertFalse(self.temp.exists())

    def test_negative_first_packed_offset_is_rejected_before_writes(self):
        packed = self.root / 'packed input'
        subprocess.run([sys.executable, str(ROOT/'tools/dkb_pack_romfs.py'), '--dir', str(self.romfs),
                        '--out', str(packed)], check=True, capture_output=True)
        manifest = json.loads((packed/'index.json').read_text())
        manifest['files'][0]['offset'] = -1
        (packed/'index.json').write_text(json.dumps(manifest))
        self.options.romfs = packed
        self.assertEqual(self.run_install()[0], 1)
        self.assertFalse(self.dest.exists())
        self.assertFalse(self.temp.exists())

    TITLE = 0x040074A01BF12000

    def write_nup(self, update=None, name='game.nup'):
        """A container of the fixture's base folders and, optionally, an update package {'exefs': ..., 'romfs': ...}."""
        packages = [(0, self.TITLE, 0, {'exefs': tree(self.exefs), 'romfs': tree(self.romfs)})]
        if update is not None:
            packages.append((1, self.TITLE | 0x800, 458752, update))
        path = Path(self.work.name) / name
        path.write_bytes(build_nup(packages))
        self.options.exefs = self.options.romfs = None
        self.options.nup = path
        return path

    def loose_pack(self, folder):
        out = Path(self.work.name) / 'reference pack'
        shutil.rmtree(out, ignore_errors=True)
        subprocess.run([sys.executable, str(ROOT/'tools/dkb_pack_romfs.py'), '--dir', str(folder), '--out', str(out)],
                       check=True, capture_output=True)
        return out

    def test_nx_base_installs_with_a_separate_nup_addon(self):
        from nx_extract_test import APP, build as build_nx

        for name in ('extract_nx.py', 'romfs_index.py', 'check_content.py'):
            shutil.copy(ROOT / 'tools' / name, self.root / 'tools')
        base = Path(self.work.name) / 'base.nx'
        addon = Path(self.work.name) / 'addon.nup'
        base.write_bytes(build_nx([(0, 0, 0, bytes(16), {'exefs': tree(self.exefs), 'romfs': tree(self.romfs)})],
                                  use_zstd=False))
        addon.write_bytes(build_nup([(2, APP + 0x1000, 1, {'romfs': {'bonus.bin': b'bonus'}})]))
        self.options.exefs = self.options.romfs = None
        self.options.nup = [base, addon]

        code, events = self.run_install()
        self.assertEqual(code, 0, events)
        self.assertEqual((self.dest / 'exefs/main').read_bytes(), (self.exefs / 'main').read_bytes())
        self.assertEqual((self.dest / 'aoc-0/romfs.bin').read_bytes(), b'bonus')

    def test_invalid_nx_header_is_reported_before_setup_writes(self):
        shutil.copy(ROOT / 'tools/extract_nx.py', self.root / 'tools')
        path = Path(self.work.name) / 'bad.nx'
        path.write_bytes(b'NXAR')
        self.options.exefs = self.options.romfs = None
        self.options.nup = path

        code, events = self.run_install()
        self.assertEqual(code, 1)
        self.assertEqual(next(e['id'] for e in events if e['type'] == 'error'), 'dkb.nup_invalid')
        self.assertFalse(self.dest.exists())

    def test_nup_base_installs_the_same_data_as_its_folders(self):
        path = self.write_nup()
        code, events = self.run_install()
        self.assertEqual(code, 0, events)
        state = b.statefile.load(self.dest, b.STATE)
        self.assertEqual((state['game'], state['sources']), ('dkb100', {'nup': str(path.resolve()), 'nup_package': 'latest'}))
        reference = self.loose_pack(self.romfs)
        self.assertEqual(b.sha256(self.dest/'romfs/romfs.bin'), b.sha256(reference/'romfs.bin'))
        self.assertEqual(json.loads((self.dest/'romfs/index.json').read_text())['files'],
                         json.loads((reference/'index.json').read_text())['files'])
        for name in ('main', 'sdk', 'rtld', 'main.npdm'):
            self.assertEqual((self.dest/'exefs'/name).read_bytes(), (self.exefs/name).read_bytes())
        extract = next(c for step, c in self.calls if step == 'dkb_data')
        self.assertIn('--pack', extract)
        self.assertEqual(extract[extract.index('--select') + 1], 'latest')
        # Resume with the destination alone reuses the recorded container.
        self.calls.clear()
        self.options.nup = None
        self.assertEqual(self.run_install()[0], 0)
        self.assertEqual(self.calls, [])

    def test_nup_split_into_base_and_dlc_files(self):
        base = self.write_nup()
        dlc = Path(self.work.name) / 'dlc.nup'
        dlc.write_bytes(build_nup([(2, self.TITLE + 0x1000, 1, {'romfs': {'d.bin': b'dlc'}})]))
        for name in ('romfs_index.py', 'check_content.py'):   # the fixture's copy is a stub; add-on content needs them
            shutil.copy(ROOT/'tools'/name, self.root/'tools')
        self.options.nup = [base, dlc]
        code, events = self.run_install()
        self.assertEqual(code, 0, events)
        state = b.statefile.load(self.dest, b.STATE)
        self.assertEqual(state['sources'], {'nup': str(base.resolve()), 'nup_extra': [str(dlc.resolve())],
                                            'nup_package': 'latest'})
        self.assertEqual((self.dest/'aoc-0'/'romfs.bin').read_bytes(), b'dlc')
        extract = next(c for step, c in self.calls if step == 'dkb_data')
        self.assertEqual([str(x) for x in extract[extract.index(str(base.resolve())):][:2]],
                         [str(base.resolve()), str(dlc.resolve())])
        # A resume with the destination alone reuses both recorded files.
        self.calls.clear()
        self.options.nup = None
        self.assertEqual(self.run_install()[0], 0)
        self.assertEqual(self.calls, [])

    def check_nup_dlc_change(self, split):
        base = self.write_nup()
        archive = base.with_name('dlc.nup') if split else base
        update = (1, self.TITLE | 0x800, 1, {'exefs': tree(self.exefs), 'romfs': {'patch.bin': b'unchanged'}})
        if split:
            patch = base.with_name('update.nup')
            patch.write_bytes(build_nup([update]))
            self.options.nup = [base, patch, archive]
            packages = []
        else:
            packages = [(0, self.TITLE, 0, {'exefs': tree(self.exefs), 'romfs': tree(self.romfs)}), update]
        for name in ('romfs_index.py', 'check_content.py'):
            shutil.copy(ROOT / 'tools' / name, self.root / 'tools')

        def archive_with_dlc(content, older=b'aaa'):
            title = self.TITLE + 0x1001
            return build_nup([*packages, (2, title, 1, {'romfs': {'d.bin': older}}),
                              (2, title, 2, {'romfs': {'d.bin': content}})])

        original, updated = archive_with_dlc(b'old'), archive_with_dlc(b'new')
        self.assertEqual(len(original), len(updated))
        archive.write_bytes(original)
        code, events = self.run_install()
        self.assertEqual(code, 0, events)
        installed = self.dest / 'aoc-1' / 'romfs.bin'
        self.assertEqual(installed.read_bytes(), b'old')

        archive.write_bytes(updated)
        self.options.nup = None   # resume using the recorded input paths
        code, events = self.run_install()
        self.assertEqual(code, 0, events)
        self.assertEqual(installed.read_bytes(), b'new')

        # The older version was not selected. Replacing it must leave the installed data checkpoint current.
        archive.write_bytes(archive_with_dlc(b'new', older=b'bbb'))
        self.calls.clear()
        code, events = self.run_install()
        self.assertEqual(code, 0, events)
        self.assertEqual(self.calls, [])

    def test_changed_dlc_in_split_nup_invalidates_data_checkpoint(self):
        self.check_nup_dlc_change(split=True)

    def test_changed_dlc_in_combined_nup_invalidates_data_checkpoint(self):
        self.check_nup_dlc_change(split=False)

    def test_zstd_preflight_follows_the_selected_addon_files(self):
        base = self.write_nup()
        addon = base.with_name('addon.nup')
        title = self.TITLE + 0x1001
        compressed = (2, title, 1, {'romfs': {'bonus.z': b'bonus'}})
        # A complete zstd frame containing one raw block, even when the test Python has no encoder.
        frame = bytes.fromhex('28 b5 2f fd 20 05 29 00 00') + b'bonus'
        with patch('nup_extract_check.zstd_compress', return_value=frame), \
                patch.object(b.subprocess, 'run', return_value=SimpleNamespace(returncode=1)) as probe:
            addon.write_bytes(build_nup([compressed], use_zstd=True))
            with self.assertRaises(b.InstallError) as error:
                b.nup_source(self.layout, [base, addon], 'latest')
            self.assertEqual(error.exception.id, 'dkb.nup_zstd')
            self.assertEqual(probe.call_args.args[0], [str(self.layout.python), str(self.layout.tools / 'extract_nup.py'),
                                                      '--check-zstd'])

            # A newer raw add-on supersedes the compressed one. Its dotfile is also excluded from the packed image.
            newer = (2, title, 2, {'romfs': {'bonus.bin': b'raw', '.listing.z': b'bonus'}})
            addon.write_bytes(build_nup([compressed, newer], use_zstd=True))
            probe.reset_mock()
            b.nup_source(self.layout, [base, addon], 'latest')
            probe.assert_not_called()

    def test_removed_recorded_nup_updates_from_installed_game_data(self):
        path = self.write_nup()
        self.assertEqual(self.run_install()[0], 0)
        old = b.statefile.load(self.dest, b.STATE)
        path.unlink()

        # An explicit archive or package choice still needs the archive.
        for archive, package in ((path, None), (None, 'base')):
            with self.subTest(archive=archive, package=package):
                self.options.nup, self.options.nup_package = archive, package
                code, events = self.run_install()
                self.assertEqual(code, 1, events)
                self.assertIn('dkb.need_nup', [e.get('id') for e in events])

        self.options.nup = self.options.nup_package = None
        self.layout = b.replace(self.layout, release='test-update')
        (self.root / 'runtime/nvn2_lower.cpp').write_text('// changed synthetic runtime')
        self.calls.clear()
        code, events = self.run_install()
        self.assertEqual(code, 0, events)
        self.assertIn('compile', [step for step, _ in self.calls])
        state = b.statefile.load(self.dest, b.STATE)
        self.assertEqual(state['release'], 'test-update')
        self.assertEqual(state['sources'], old['sources'])
        self.assertEqual(state['steps']['dkb_data'], old['steps']['dkb_data'])

        # Even an internally valid image must match the install's recorded RomFS hash.
        (self.romfs / 'other.bin').write_bytes(b'changed RomFS')
        other_pack = self.loose_pack(self.romfs)
        for name in ('romfs.bin', 'index.json'):
            shutil.copyfile(other_pack / name, self.dest / 'romfs' / name)
        code, events = self.run_install()
        self.assertEqual(code, 1, events)
        self.assertIn('dkb.input_changed', [e.get('id') for e in events])

    def test_changed_nup_is_read_when_present_or_explicitly_selected(self):
        self.write_nup()
        self.assertEqual(self.run_install()[0], 0)
        for name in ('game.nup', 'different.nup'):
            with self.subTest(archive=name):
                (self.romfs / 'other.bin').write_bytes(name.encode())
                path = self.write_nup(name=name)
                if name == 'game.nup':
                    self.options.nup = None  # use the original archive at its recorded path
                self.calls.clear()
                code, events = self.run_install()
                self.assertEqual(code, 0, events)
                self.assertIn('dkb_data', [step for step, _ in self.calls])
                state = b.statefile.load(self.dest, b.STATE)
                self.assertEqual(state['sources']['nup'], str(path.resolve()))
                self.assertEqual(b.sha256(self.dest / 'romfs/romfs.bin'),
                                 b.sha256(self.loose_pack(self.romfs) / 'romfs.bin'))

    def test_nup_with_update_builds_the_update_with_merged_romfs(self):
        base_romfs = tree(self.romfs)
        base_exefs = tree(self.exefs)
        self.update_fixture()   # the fixture's ExeFS folder now holds the update's files and hashes
        update = {'exefs': tree(self.exefs), 'romfs': {'other.bin': b'patched by the update', 'added.bin': b'new'}}
        for name, data in base_exefs.items():
            (self.exefs / name).write_bytes(data)
        self.write_nup(update)
        code, events = self.run_install()
        self.assertEqual(code, 0, events)
        self.assertEqual(b.statefile.load(self.dest, b.STATE)['game'], 'dkb458752')
        self.assertEqual((self.dest/'exefs/main').read_bytes(), update['exefs']['main'])
        merged = Path(self.work.name) / 'merged romfs'
        (merged / 'folder').mkdir(parents=True)
        (merged / 'folder' / 'café.bin').write_bytes(base_romfs['folder']['café.bin'])
        (merged / 'other.bin').write_bytes(b'patched by the update')
        (merged / 'added.bin').write_bytes(b'new')
        self.assertEqual(b.sha256(self.dest/'romfs/romfs.bin'), b.sha256(self.loose_pack(merged)/'romfs.bin'))

    def test_nup_unsupported_update_is_refused_and_base_can_be_chosen(self):
        update = {'exefs': {'main': b'a future update', 'main.npdm': b'npdm'}, 'romfs': {'other.bin': b'changed'}}
        self.write_nup(update)
        code, events = self.run_install()
        self.assertEqual(code, 1)
        error = next(e for e in events if e['type'] == 'error')
        self.assertEqual((error['id'], error['params']['title_version']), ('dkb.nup_version', 458752))
        self.assertFalse(self.dest.exists())
        self.assertFalse(self.temp.exists())
        self.options.nup_package = 'base'
        code, events = self.run_install()
        self.assertEqual(code, 0, events)
        self.assertEqual(b.sha256(self.dest/'romfs/romfs.bin'), b.sha256(self.loose_pack(self.romfs)/'romfs.bin'))

    def test_nup_with_mismatched_exefs_writes_nothing(self):
        (self.exefs / 'sdk').write_bytes(b'another build')
        self.write_nup()
        code, events = self.run_install()
        self.assertEqual(code, 1)
        self.assertEqual(next(e['id'] for e in events if e['type'] == 'error'), 'dkb.exefs_invalid')
        self.assertFalse(self.dest.exists())
        self.assertFalse(self.temp.exists())

    def test_nup_and_folders_together_and_bad_container_are_refused(self):
        path = self.write_nup()
        self.options.exefs = self.exefs
        code, events = self.run_install()
        self.assertEqual(next(e['id'] for e in events if e['type'] == 'error'), 'dkb.nup_and_folders')
        self.options.exefs = None
        # A package choice with folders and no .nup is refused too, not ignored.
        self.options.nup, self.options.nup_package, self.options.exefs = None, 'base', self.exefs
        code, events = self.run_install()
        self.assertEqual(next(e['id'] for e in events if e['type'] == 'error'), 'dkb.nup_and_folders')
        self.options.nup, self.options.nup_package, self.options.exefs = path, None, None
        path.write_bytes(b'PFS0' + bytes(0x200))
        code, events = self.run_install()
        self.assertEqual(next(e['id'] for e in events if e['type'] == 'error'), 'dkb.nup_invalid')
        self.options.nup = path.with_name('missing.nup')
        code, events = self.run_install()
        self.assertEqual(next(e['id'] for e in events if e['type'] == 'error'), 'dkb.need_nup')
        self.assertFalse(self.dest.exists())

    def test_nup_inside_destination_is_refused(self):
        self.dest.mkdir()
        self.write_nup()
        moved = self.dest / 'game.nup'
        shutil.move(self.options.nup, moved)
        self.options.nup = moved
        code, events = self.run_install()
        self.assertEqual(code, 1)
        self.assertIn(next(e['id'] for e in events if e['type'] == 'error'), ('dkb.path_overlap', 'dkb.dest_unrelated'))

    def test_corrupt_nup_file_stops_before_installing_data(self):
        path = self.write_nup()
        data = bytearray(path.read_bytes())
        data[-20] ^= 0xFF   # inside a RomFS extent: the table of contents still checks out
        path.write_bytes(bytes(data))
        code, events = self.run_install()
        self.assertEqual(code, 1)
        error = next(e for e in events if e['type'] == 'error')
        self.assertEqual((error['id'], error.get('step')), ('dkb.tool_failed', 'dkb_data'))
        self.assertFalse((self.dest/'romfs/romfs.bin').exists())
        self.assertFalse((self.dest/'exefs').exists())

    def test_form_takes_several_nup_files(self):
        path = self.write_nup()
        form = Form(game='bananza', dest=str(self.dest), nup=f'{path}|{path}')
        self.assertEqual(form.problems(), [])
        command = form.command('python')
        self.assertEqual([command[i + 1] for i, c in enumerate(command) if c == '--nup'], [str(path)] * 2)
        self.assertEqual(Form(game='bananza', dest=str(self.dest), nup=f'{path}|{path}.missing').problems(),
                         ['dkb.need_nup'])

    def test_form_takes_a_nup_instead_of_folders(self):
        path = self.write_nup()
        form = Form(game='bananza', dest=str(self.dest), nup=str(path))
        self.assertEqual(form.problems(), [])
        command = form.command('python')
        self.assertEqual(command[command.index('--nup') + 1], str(path))
        self.assertNotIn('--exefs', command)
        self.assertEqual(Form(game='bananza', dest=str(self.dest), nup=str(path), exefs=str(self.exefs)).problems(),
                         ['dkb.nup_and_folders'])
        self.assertEqual(Form(game='bananza', dest=str(self.dest), nup=str(path) + '.missing').problems(),
                         ['dkb.need_nup'])
        self.assertEqual(Form(game='bananza', dest=str(self.dest)).problems(), ['dkb.need_exefs', 'dkb.need_romfs'])

    def stale_tools(self):
        """The receipt of a finished install, with tool paths of a release folder that was deleted since."""
        self.assertEqual(self.run_install()[0], 0)
        state = b.statefile.load(self.dest, b.STATE)
        gone = Path(self.work.name) / 'deleted release'
        state['build_tools'] = {'toolchain': str(gone / 'llvm'), 'deps': str(gone / 'runtime/deps'),
                                'ninja': str(gone / 'bin' / ('ninja' + b.EXE)), 'dll_dir': str(gone / 'bin'),
                                'dotnet': str(gone / 'dotnet')}
        b.statefile.save(self.dest, state, b.STATE)
        self.calls.clear()
        self.options.exefs = self.options.romfs = None

    def test_tool_paths_of_a_deleted_release_are_not_reused(self):
        self.stale_tools()
        self.options.package = None
        code, events = self.run_install()
        self.assertEqual(code, 0, events)
        self.assertEqual(b.statefile.load(self.dest, b.STATE)['build_tools']['ninja'], str(self.layout.ninja.resolve()))

    def test_a_release_uses_its_own_tools_over_recorded_ones(self):
        self.stale_tools()
        other = Path(self.work.name) / 'older release'
        shutil.copytree(self.root / 'bin', other / 'bin')
        state = b.statefile.load(self.dest, b.STATE)
        state['build_tools']['ninja'] = str(other / 'bin' / ('ninja' + b.EXE))
        b.statefile.save(self.dest, state, b.STATE)
        self.options.package = None
        self.layout = b.replace(self.layout, dev=False)
        code, events = self.run_install()
        self.assertEqual(code, 0, events)
        self.assertEqual(b.statefile.load(self.dest, b.STATE)['build_tools']['ninja'], str(self.layout.ninja.resolve()))

    def test_renamed_translator_is_installed_under_runtime_name(self):
        renamed = self.root/'bin/custom-translator.exe'
        shutil.copyfile(self.options.translator, renamed)
        shutil.copyfile(self.options.translator.with_suffix('.id'), renamed.with_suffix('.id'))
        self.options.translator = renamed
        self.assertEqual(self.run_install()[0], 0)
        self.assertTrue((self.dest/('dkb_xlate'+b.EXE)).is_file())
        self.assertTrue((self.dest/'dkb_xlate.id').is_file())
        self.assertFalse((self.dest/renamed.name).exists())

    def test_wrong_translator_identity_is_rejected_before_writes(self):
        self.options.translator.with_suffix('.id').write_text('different build')
        self.assertEqual(self.run_install()[0], 1)
        self.assertFalse(self.dest.exists())
        self.assertFalse(self.temp.exists())

    def test_source_translator_build_keeps_build_servers_out_of_owned_workspace(self):
        # A real child observes the scoped settings; the caller's build environment stays untouched.
        builder = self.root/'tools/build_xlate.py'
        builder.write_text('''
import json, os, pathlib, sys
a=sys.argv; out=pathlib.Path(a[a.index('--out')+1]); out.mkdir(parents=True)
(out/('dkb_xlate.exe' if sys.platform=='win32' else 'dkb_xlate')).write_bytes(b'synthetic translator')
(out/'dkb_xlate.id').write_text('synthetic-translator-id\\n')
(out/'child-environment.json').write_text(json.dumps(dict(os.environ)))
''')
        self.temp.mkdir()
        ctx = SimpleNamespace(temp=self.temp, dest=self.dest, layout=self.layout, options=self.options,
                              reporter=Reporter(), info={'translator':None, 'identity':'synthetic-translator-id',
                                                         'dotnet':Path(sys.executable)})
        caller = dict(os.environ)
        with contextlib.redirect_stdout(io.StringIO()):
            record = b.Translator().run(ctx)
        child = json.loads((self.temp/'xlate/child-environment.json').read_text())
        self.assertEqual(child.get('MSBUILDDISABLENODEREUSE'), '1')
        self.assertEqual(child.get('DOTNET_CLI_USE_MSBUILD_SERVER'), '0')
        # Windows treats environment names case-insensitively, including imported MSBuild properties.
        properties = {key.lower():value for key,value in child.items()}
        self.assertEqual(properties.get('usesharedcompilation'), 'false')
        self.assertEqual(record['sha256'], b.sha256(self.dest/('dkb_xlate'+b.EXE)))
        self.assertEqual(dict(os.environ), caller)

    def test_linked_source_is_rejected_before_writes(self):
        actual = b.linked
        with patch.object(b, 'linked', side_effect=lambda p: p == self.exefs/'main' or actual(p)):
            self.assertEqual(self.run_install()[0], 1)
        self.assertFalse(self.dest.exists())
        self.assertFalse(self.temp.exists())

    def test_bananza_form_and_catalog(self):
        form = Form(game='bananza', exefs=str(self.exefs), romfs=str(self.romfs), dest=str(self.dest))
        self.assertEqual(form.problems(), [])
        command = form.command(sys.executable, tools={'jobs':2,'translator':self.options.translator})
        self.assertIn('--exefs', command)
        self.assertNotIn('--keys', command)
        self.assertNotIn('--update', command)
        self.assertIn('dkb.exe' if os.name=='nt' else 'dkb', Catalog('en','bananza')('ui.done_text', dest='here'))
        self.assertEqual(Catalog('en','totk')('ui.title'), 'TotK Setup')

    def test_native_gui_finish_fixtures_cover_all_real_steps(self):
        from installer.gui import samples, SAMPLE_OK, SAMPLE_RUN
        from installer.guilogic import Model, DKB_STEP_ORDER, DONE
        model = Model()
        for event in samples(SAMPLE_OK, 'bananza'):
            model.apply(event)
        model.finish(0)
        self.assertEqual(tuple(model.steps), DKB_STEP_ORDER)
        self.assertEqual(set(model.states.values()), {DONE})
        self.assertEqual(model.dest, 'Z:/selftest/Bananza')
        cancelled = Model()
        for event in samples(SAMPLE_RUN[:3], 'bananza'):
            cancelled.apply(event)
        cancelled.finish(3)
        self.assertEqual(tuple(cancelled.steps), DKB_STEP_ORDER)
        self.assertEqual(cancelled.dest, 'Z:/selftest/Bananza')

    def test_python312_cli_does_not_import_container_extractor(self):
        code = "import installer.cli,installer.bananza,sys; assert 'extract' not in sys.modules"
        result = subprocess.run([sys.executable, '-c', code], cwd=ROOT, capture_output=True)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_dest_only_resume_uses_bananza_dispatch_on_python312(self):
        self.assertEqual(self.run_install()[0], 0)
        result = subprocess.run([sys.executable, '-m', 'installer', '--dest', str(self.dest)],
                                cwd=ROOT, capture_output=True, text=True)
        # This checkout's pinned real hashes reject the synthetic fixture, after selecting the correct pipeline.
        self.assertEqual(result.returncode, 1, result.stderr)
        events = [json.loads(line) for line in result.stdout.splitlines()]
        self.assertEqual(next(e['id'] for e in events if e['type']=='error'), 'dkb.exefs_invalid')

    def test_catalogs_cover_same_messages_and_placeholders(self):
        import re
        english, russian = Catalog('en').english, Catalog('ru').texts
        self.assertEqual(set(english), set(russian))
        for key in english:
            self.assertEqual(sorted(re.findall(r'\{\w+\}', english[key])),
                             sorted(re.findall(r'\{\w+\}', russian[key])), key)


class ModZipTest(unittest.TestCase):
    def unpack(self, dest):
        warnings = []
        rep = Reporter(out=io.StringIO())
        rep.warning = lambda id, **params: warnings.append((id, params))
        b.unpack_mod_zips(dest, rep)
        return warnings

    def make(self, dest, name, files):
        import zipfile
        (dest / 'mods').mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(dest / 'mods' / name, 'w') as zf:
            for path, data in files.items():
                zf.writestr(path, data)

    def test_layouts_and_move(self):
        with tempfile.TemporaryDirectory() as d:
            dest = Path(d)
            self.make(dest, 'Foo.zip', {'Foo/romfs/a.bin': 'a'})
            self.make(dest, 'Flat.ZIP', {'romfs/b.bin': 'b', 'mod.toml': ''})
            self.make(dest, 'Atmo.zip', {'atmosphere/contents/0100/romfs/c.bin': 'c'})
            self.assertEqual(self.unpack(dest), [])
            mods = dest / 'mods'
            self.assertEqual((mods / 'Foo' / 'romfs' / 'a.bin').read_text(), 'a')
            self.assertEqual((mods / 'Flat' / 'romfs' / 'b.bin').read_text(), 'b')
            self.assertTrue((mods / 'Atmo' / 'atmosphere' / 'contents' / '0100' / 'romfs' / 'c.bin').is_file())
            for n in ('Foo.zip', 'Flat.ZIP', 'Atmo.zip'):
                self.assertTrue((mods / '.zips' / n).is_file())
                self.assertFalse((mods / n).exists())

    def test_zip_slip_refused(self):
        for bad in ('../evil.bin', '/abs.bin', 'C:/x.bin', 'a/../../evil.bin'):
            with tempfile.TemporaryDirectory() as d:
                dest = Path(d)
                self.make(dest, 'Bad.zip', {'ok.bin': 'x', bad: 'y'})
                self.assertEqual([w[0] for w in self.unpack(dest)], ['warn.dkb_mod_zip_refused'])
                self.assertEqual(sorted(p.name for p in (dest / 'mods').iterdir()), ['Bad.zip'])
                self.assertFalse((dest / 'evil.bin').exists())

    def test_existing_folder_skipped(self):
        with tempfile.TemporaryDirectory() as d:
            dest = Path(d)
            (dest / 'mods' / 'Foo').mkdir(parents=True)
            self.make(dest, 'Foo.zip', {'romfs/a.bin': 'a'})
            self.assertEqual([w[0] for w in self.unpack(dest)], ['warn.dkb_mod_zip_exists'])
            self.assertTrue((dest / 'mods' / 'Foo.zip').is_file())
            self.assertFalse((dest / 'mods' / 'Foo' / 'romfs').exists())


if __name__ == '__main__':
    unittest.main()
