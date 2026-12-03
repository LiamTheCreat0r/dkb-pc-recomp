"""Mod manager scan (runtime/mods.c), without game files or a GPU.

Usage: python tests/mods_test.py --cc <clang>
"""
import argparse
from pathlib import Path
import shutil
import subprocess

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--cc', required=True)
    args = ap.parse_args()
    out = ROOT / 'build/tests/mods'
    out.mkdir(parents=True, exist_ok=True)
    for opt in ('-O0', '-O2'):
        exe = out / f'mods-{opt[1:]}.exe'
        subprocess.run([args.cc, '-std=gnu11', opt, '-Wall', '-Wextra', '-Werror', '-I', str(ROOT / 'runtime'),
                        str(ROOT / 'tests/mods_test.c'), str(ROOT / 'runtime/mods.c'), '-o', str(exe)], check=True)
        shutil.rmtree(out / 'mods_test_root', ignore_errors=True)
        subprocess.run([str(exe)], check=True, cwd=out)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
