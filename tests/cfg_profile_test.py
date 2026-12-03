"""cfg_profile_match (runtime/cfg.c) against the handheld firmware IDs, with real cfg.c and stubbed host calls.

Usage: python tests/cfg_profile_test.py --cc <clang>
"""
import argparse
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]

STUBS = r'''
#include <stdarg.h>
#include <stdint.h>
#include <stdlib.h>
#include <stddef.h>
#include "platform/platform.h"
const int rt_game_version = 0;
void rt_fatal(const char *f, ...) { (void)f; abort(); }
void rt_log(const char *f, ...) { (void)f; }
void plat_mutex_lock(PlatMutex *m) { (void)m; }
void plat_mutex_unlock(PlatMutex *m) { (void)m; }
int plat_file_exists(const char *p) { (void)p; return 0; }
int64_t plat_file_size(const char *p) { (void)p; return -1; }
int plat_file_write_atomic(const char *p, const void *d, size_t n) { (void)p; (void)d; (void)n; return 0; }
void plat_mem_info(float *u, float *t, float *p) { *u = *t = *p = 0; }
uint32_t plat_cpu_usable(void) { return 1; }
int plat_setenv(const char *n, const char *v) { (void)n; (void)v; return 1; }
uint8_t *plat_file_read(const char *p, uint64_t *s) { (void)p; (void)s; return NULL; }
int plat_exe_path(char *o, size_t c) { (void)o; (void)c; return 0; }
void plat_firmware_ids(char a[64], char b[64], char c[64], char d[64]) { a[0] = b[0] = c[0] = d[0] = 0; }
'''


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--cc', required=True)
    args = ap.parse_args()
    out = ROOT / 'build/tests/cfg-profile'
    out.mkdir(parents=True, exist_ok=True)
    (out / 'stubs.c').write_text(STUBS)
    exe = out / 'cfg-profile.exe'
    subprocess.run([args.cc, '-std=gnu11', '-O1', '-Wall', '-fuse-ld=lld', '-I', str(ROOT / 'runtime'),
                    str(ROOT / 'tests/cfg_profile_test.c'), str(ROOT / 'runtime/cfg.c'), str(out / 'stubs.c'),
                    '-o', str(exe)], check=True)
    subprocess.run([str(exe)], check=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
