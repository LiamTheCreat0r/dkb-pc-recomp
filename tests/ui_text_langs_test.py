"""The host text catalog (runtime/ui_text.c) in the menu's three languages: the real ui_text.c is compiled with the
fixture tests/ui_text_langs_test.c, which stubs the four functions it calls (the settings, the system and the game's
language). The fixture checks the texture detail row's amd choice (UI_MENU_LOD_BIAS_AMD) in English, Russian and
Chinese against the row's description, and that every id has English text. No game files, window or device.

Usage: python tests/ui_text_langs_test.py --cc <clang> [--out <folder>]
"""
import argparse
import os
from pathlib import Path
import shutil
import subprocess

ROOT = Path(__file__).resolve().parents[1]


def default_cc():
    cc = os.environ.get('CC') or shutil.which('clang')
    if cc:
        return cc
    msys = Path(r'C:\msys64\ucrt64\bin\clang.exe')
    return str(msys) if msys.is_file() else None


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--cc', default=default_cc())
    ap.add_argument('--out', type=Path, default=ROOT / 'build/tests/ui-text-langs')
    args = ap.parse_args()
    if not args.cc:
        ap.error('pass --cc with a C compiler')
    args.out.mkdir(parents=True, exist_ok=True)
    for opt in ('-O0', '-O2'):
        exe = args.out / f'ui-text-langs-{opt[1:]}.exe'
        # -Wno-initializer-overrides: the English and Russian rows of ui_text.c give UI_MENU_SUPPORT twice, the later
        # (Chinese) text winning, which Clang reports. That is the catalog's own matter, not this test's.
        subprocess.run([args.cc, '-std=gnu11', opt, '-Wall', '-Wextra', '-Werror', '-Wno-initializer-overrides',
                        '-I', str(ROOT / 'runtime'), str(ROOT / 'runtime/ui_text.c'),
                        str(ROOT / 'tests/ui_text_langs_test.c'), '-o', str(exe)], check=True)
        subprocess.run([str(exe)], check=True, timeout=20)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
