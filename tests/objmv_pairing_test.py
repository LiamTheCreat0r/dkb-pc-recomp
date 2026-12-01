"""Build and run the synthetic skinned motion-vector cases against the complete draw store."""
import argparse
import os
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cc', required=True)
    parser.add_argument('--deps', type=Path, required=True)
    parser.add_argument('--out', type=Path, default=ROOT / 'build/tests/objmv-pairing')
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    exe = args.out / ('objmv_pairing.exe' if os.name == 'nt' else 'objmv_pairing')
    include = args.deps / 'include'
    for opt in ('-O0', '-O2'):
        subprocess.run([args.cc, '-std=gnu11', opt, '-Wall', '-Wextra', '-Werror',
                        '-I', ROOT / 'runtime', '-I', ROOT / 'runtime/third_party',
                        '-I', include, '-I', include / 'vma', ROOT / 'tests/objmv_pairing.c',
                        '-lm', '-o', exe], check=True, timeout=120)
        subprocess.run([exe.resolve()], check=True, timeout=30)


if __name__ == '__main__':
    main()
