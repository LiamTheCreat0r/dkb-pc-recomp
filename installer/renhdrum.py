"""RenHDrum's renhdrum.dll (detailed haptics for DualSense, Switch Pro and Xbox pads), fetched from the project's own
GitHub release on Windows: runtime/input.c loads it from the folder of dkb.exe when renhdrum = auto
(runtime/third_party/renhdrum/).

RenHDrum is MIT OR Apache-2.0, so unlike installer/fsr4.py and installer/dlss.py there is no license to accept: the
release is pinned (TAG) and so is each file's size and SHA-256, and the two license texts and the NOTICE of that tag go
next to the DLL, as the licenses ask of copies. The download and hash check are installer/fsr4.py's; a failure is a
warning and setup goes on without the DLL.
"""
from pathlib import Path

from .fsr4 import FetchError, _get, _sha256

TAG = 'v0.5.0'
RELEASE = 'https://github.com/trzz1214/RenHDrum/releases/download/' + TAG + '/'
RAW = 'https://raw.githubusercontent.com/trzz1214/RenHDrum/' + TAG + '/'
# (url, name in the install folder, size, SHA-256)
FILES = (
    (RELEASE + 'renhdrum.dll', 'renhdrum.dll', 823808,
     'c6859c17ad0f9f689ffa00028ab0066454d199c25a98e3fb68f136d1d0049669'),
    (RAW + 'LICENSE-MIT', 'RenHDrum-LICENSE-MIT', 1067,
     'c5da914f2cab69c1719b4729f9a8af6db1dda3a721589846d3f06ec0703e9baf'),
    (RAW + 'LICENSE-APACHE', 'RenHDrum-LICENSE-APACHE', 11340,
     '484dc440af8a5875f0da8a64b127a155a9eca0c9006437e7d2bf811a84ab36af'),
    (RAW + 'NOTICE', 'RenHDrum-NOTICE', 6179,
     '60aaaf441287912ef8633f63ebaa5a582ac41085ef14daea0057eba0c7bacc6e'),
)

__all__ = ['FetchError', 'TAG', 'FILES', 'total_bytes', 'installed', 'fetch']


def total_bytes():
    return sum(size for _, _, size, _ in FILES)


def installed(folder):
    """True when the DLL and the license files are in folder with their pinned size and SHA-256."""
    try:
        return all((Path(folder) / name).stat().st_size == size and _sha256(Path(folder) / name) == sha
                   for _, name, size, sha in FILES)
    except OSError:
        return False


def fetch(folder, progress=None):
    """Fetches the DLL and the license files of TAG into folder, each checked before it takes its name. A file
    already there with the pinned hash is kept. progress(done_bytes) reports the bytes fetched so far."""
    folder = Path(folder)
    try:
        folder.mkdir(parents=True, exist_ok=True)
    except OSError as e:
        raise FetchError(str(folder), str(e)) from e
    done = 0
    for url, name, size, sha in FILES:
        out = folder / name
        try:
            keep = out.stat().st_size == size and _sha256(out) == sha
        except OSError:
            keep = False
        if not keep:
            _get(url, size, sha, out, progress, done)
        done += size
        if progress:
            progress(done)
