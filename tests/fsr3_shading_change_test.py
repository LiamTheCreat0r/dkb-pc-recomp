"""FSR 3.1's shading-change scale setting (vk_fsr3.c shading_change_scale and evaluate, cfg.c).

fsr3_shading_change (DKB_FSR3_SHADING_CHANGE, 0..100, default 100) is the SDK's shading_change_scale in percent of
AMD's 1.0. This checks, on the production source:
- the real shading_change_scale, cut out of vk_fsr3.c and compiled: 100 gives exactly 1.0f (the default leaves FSR 3.1
  as it was), 25, 50 and 0 give their fractions, and numbers outside 0..100 (including INT_MIN and INT_MAX) clamp;
- evaluate sets k.shading_change_scale from that helper with cfg_int("DKB_FSR3_SHADING_CHANGE") and no longer writes
  the literal 1.0f (a text check on the cut-out function: it records Vulkan commands, so it is not run here);
- the cfg.c metas row exists with the default 100 and the live flag.

The picture itself (the speckle on fine bright edges, the faces under objmv 0 and 2) needs the game and is covered by
the pull request's game runs, not here.
"""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

from nvn2_compute_c0_test import function

ROOT = Path(__file__).resolve().parents[1]

FIXTURE = r'''
#include <limits.h>
#include <stdio.h>
@FUNCS@
static unsigned failures;
static void check(int ok, const char *what) {
    if (!ok) failures++, fprintf(stderr, "FAIL %s\n", what);
}
int main(void) {
    check(shading_change_scale(100) == 1.0f, "100 is exactly 1.0f");
    check(shading_change_scale(25) == 0.25f, "25 is 0.25f");
    check(shading_change_scale(50) == 0.5f, "50 is 0.5f");
    check(shading_change_scale(0) == 0.0f, "0 is 0.0f");
    check(shading_change_scale(-5) == 0.0f, "-5 clamps to 0.0f");
    check(shading_change_scale(250) == 1.0f, "250 clamps to 1.0f");
    check(shading_change_scale(INT_MIN) == 0.0f, "INT_MIN clamps to 0.0f");
    check(shading_change_scale(INT_MAX) == 1.0f, "INT_MAX clamps to 1.0f");
    // every whole percent: in 0..1, never above the next one, and the same as percent / 100
    float last = -1.0f;
    for (int p = 0; p <= 100; p++) {
        float v = shading_change_scale(p);
        check(v == (float)p / 100.0f && v >= last && v >= 0.0f && v <= 1.0f, "a whole percent maps to percent / 100");
        last = v;
    }
    printf("fsr3 shading change: %u failures\n", failures);
    return failures != 0;
}
'''


def static_failures(root):
    """The text checks on vk_fsr3.c evaluate and the cfg.c metas row; returns the list of failures."""
    bad = []
    source = (root / 'runtime/vk_fsr3.c').read_text(encoding='utf-8')
    body = function(source, 'static void evaluate(')
    if 'k.shading_change_scale = shading_change_scale(cfg_int("DKB_FSR3_SHADING_CHANGE"))' not in body:
        bad.append('evaluate does not set k.shading_change_scale from shading_change_scale(cfg_int(...))')
    if 'k.shading_change_scale = 1.0f' in body:
        bad.append('evaluate still sets k.shading_change_scale = 1.0f')
    cfg = (root / 'runtime/cfg.c').read_text(encoding='utf-8')
    if '{"FSR3_SHADING_CHANGE", "100", "0..100", LIVE}' not in cfg:
        bad.append('cfg.c has no metas row {"FSR3_SHADING_CHANGE", "100", "0..100", LIVE}')
    return bad


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cc', default=os.environ.get('CC') or shutil.which('clang') or shutil.which('gcc'))
    parser.add_argument('--root', default=str(ROOT), help='the tree to test (default: this one)')
    args = parser.parse_args()
    if not args.cc:
        parser.error('pass --cc with a C compiler')
    root = Path(args.root)
    source = (root / 'runtime/vk_fsr3.c').read_text(encoding='utf-8')
    if 'static float shading_change_scale(int percent)' not in source:
        print('vk_fsr3.c has no shading_change_scale(int percent): the shading-change setting does not exist')
        return 1
    bad = static_failures(root)
    for line in bad:
        print('FAIL ' + line)
    funcs = function(source, 'static float shading_change_scale(int percent)')
    with tempfile.TemporaryDirectory() as temp:
        src = Path(temp) / 'fixture.c'
        src.write_text(FIXTURE.replace('@FUNCS@', funcs), encoding='utf-8')
        for opt in ('-O0', '-O2'):
            exe = Path(temp) / ('fixture' + opt + ('.exe' if os.name == 'nt' else ''))
            cmd = [args.cc, '-std=gnu11', opt, '-Wall', '-Wextra', '-Werror', str(src), '-o', str(exe)]
            built = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
            if built.returncode:
                print(built.stdout + built.stderr)
                return built.returncode
            run = subprocess.run([str(exe)], capture_output=True, text=True, timeout=60)
            print(opt, run.stdout + run.stderr, end='')
            if run.returncode:
                return run.returncode
    return 1 if bad else 0


if __name__ == '__main__':
    sys.exit(main())
