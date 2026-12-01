"""Check guest timing through NVN presents without a GPU or game files."""
import argparse
import os
from pathlib import Path
import subprocess
import tempfile

from stick_spin_test import extract_function

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cc', required=True)
    parser.add_argument('--source-root', type=Path, default=ROOT)
    args = parser.parse_args()
    source = args.source_root.resolve()
    failures = 0
    with tempfile.TemporaryDirectory(prefix='dkb-step-') as tmp:
        nvn = (source / 'runtime/nvn_api_obj.c').read_text(encoding='utf-8')
        present = Path(tmp) / 'present.c'
        vsync = next(line for line in nvn.splitlines() if line.startswith('#define VSYNC_HZ '))
        present.write_text('\n'.join(['#include "nvn_api.h"', vsync,
                           extract_function(nvn, 'static uint64_t present_period('),
                           extract_function(nvn, 'static uint64_t pace('),
                           extract_function(nvn, 'NVN_API(nvnQueuePresentTexture)')]), encoding='utf-8')
        bananza = ['jitter', 'subms', 'slow', 'alternating', 'resets', 'live', 'startup', 'off', 'fixed', 'original']
        for title, modes in [(0, bananza), (143, ['totk'])]:
            exe = Path(tmp) / ('step.exe' if os.name == 'nt' else 'step')
            subprocess.run([args.cc, '-std=gnu11', '-O2', f'-DTEST_TITLE={title}', '-I', source / 'runtime',
                            '-I', source / 'tools/ci/stub/dkb100', ROOT / 'tests/dkb_step_ceiling.c',
                            present, source / 'runtime/frame_rate.c',
                            '-lm', '-o', exe], check=True)
            for mode in modes:
                failures += subprocess.run([exe, mode]).returncode != 0
    return failures != 0


if __name__ == '__main__':
    raise SystemExit(main())
