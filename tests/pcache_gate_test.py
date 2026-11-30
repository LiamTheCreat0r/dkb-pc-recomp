"""Regression tests for the Intel Windows pipeline-cache gate in runtime/vk_pipeline.c (#587).

Extracts the real pcache_* gate functions from runtime/vk_pipeline.c and links them with the
platform mutex/condvar/thread implementation to verify:
1. Concurrent pcache_gate_on() calls initialise and log exactly once.
2. pcache_try_fetch_begin() returns 0 without setting fetching=1 when a build is in flight,
   so foreground pipeline builds never stall behind an idle background prebuild during autosave.
3. pcache_try_fetch_begin() acquires the gate when idle, blocks concurrent builds until
   pcache_fetch_end(), and wakes waiters cleanly.
4. Blocking pcache_fetch_begin() (shutdown) waits for an in-flight build to finish.
5. Structural checks on lib_create(), autosave_once(), and vk_pipeline_compute().
"""
import argparse
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]


def find_cc(given):
    if given:
        return given
    if os.name == 'nt':
        ucrt = Path(r'C:\msys64\ucrt64\bin\clang.exe')
        if ucrt.is_file():
            return str(ucrt)
    return shutil.which('clang') or shutil.which('gcc') or 'clang'


def extract_function(text, name):
    m = re.search(r'^(?:static )?(?:inline )?[^\n;{}]+\b' + re.escape(name) + r'\([^\n]*\)\s*\{', text, re.M)
    if not m:
        raise ValueError(f'function not found: {name}')
    depth = 0
    for i in range(text.index('{', m.start()), len(text)):
        depth += (text[i] == '{') - (text[i] == '}')
        if not depth:
            return text[m.start():i + 1]
    raise ValueError(f'unterminated function: {name}')


def extract_pcache_block(text):
    start = text.index('static struct { PlatMutex lock; PlatCond cv; int on, builds, fetching; } pcg =')
    end = text.index('static Layout *layouts[LAYOUT_BUCKETS];', start)
    return text[start:end]


HARNESS_HEAD = r'''
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "platform.h"

typedef struct { struct { uint32_t vendorID; } props; } VkCtx;
static VkCtx fake_ctx = {.props = {.vendorID = 0x8086}};
static VkCtx *vk_ctx(void) { return &fake_ctx; }

static const char *fake_gate_env = "1";
static const char *cfg_get(const char *name) {
    if (!strcmp(name, "DKB_PCACHE_GATE")) return fake_gate_env;
    return NULL;
}

static volatile int32_t log_calls = 0;
static void rt_log(const char *fmt, ...) {
    (void)fmt;
    __atomic_fetch_add(&log_calls, 1, __ATOMIC_RELAXED);
}
'''

HARNESS_TAIL = r'''
static volatile int32_t init_ready = 0;
static volatile int32_t init_go = 0;

static void init_race_worker(void *arg) {
    (void)arg;
    __atomic_fetch_add(&init_ready, 1, __ATOMIC_RELEASE);
    while (!__atomic_load_n(&init_go, __ATOMIC_ACQUIRE)) {}
    int on = pcache_gate_on();
    if (!on) abort();
}

static volatile int32_t fg_entered = 0;
static volatile int32_t fg_done = 0;

static void fg_build_worker(void *arg) {
    (void)arg;
    __atomic_store_n(&fg_entered, 1, __ATOMIC_RELEASE);
    pcache_build_begin();
    __atomic_store_n(&fg_done, 1, __ATOMIC_RELEASE);
    pcache_build_end();
}

static volatile int32_t fetch_entered = 0;
static volatile int32_t fetch_acquired = 0;

static void blocking_fetch_worker(void *arg) {
    (void)arg;
    __atomic_store_n(&fetch_entered, 1, __ATOMIC_RELEASE);
    pcache_fetch_begin();
    __atomic_store_n(&fetch_acquired, 1, __ATOMIC_RELEASE);
    pcache_fetch_end();
}

int main(void) {
    // 1. Concurrent pcache_gate_on() logs exactly once.
    PlatThread *th[8];
    for (int i = 0; i < 8; i++) th[i] = plat_thread_new(init_race_worker, NULL, "init");
    while (__atomic_load_n(&init_ready, __ATOMIC_ACQUIRE) < 8) plat_sleep_ms(1);
    __atomic_store_n(&init_go, 1, __ATOMIC_RELEASE);
    for (int i = 0; i < 8; i++) plat_thread_join(th[i]);
    if (log_calls != 1) {
        fprintf(stderr, "FAIL: expected 1 init log, got %d\n", (int)log_calls);
        return 1;
    }

    // 2. While a background build is in flight, pcache_try_fetch_begin() returns 0
    //    and leaves fetching=0 so a foreground build proceeds immediately.
    pcache_build_begin();
    if (pcache_try_fetch_begin() != 0) {
        fprintf(stderr, "FAIL: pcache_try_fetch_begin succeeded while build active\n");
        return 1;
    }
    if (pcg.fetching != 0) {
        fprintf(stderr, "FAIL: pcg.fetching left set after failed try_fetch\n");
        return 1;
    }
    fg_entered = fg_done = 0;
    PlatThread *fg = plat_thread_new(fg_build_worker, NULL, "fg");
    uint64_t deadline = plat_now_ms() + 2000;
    while (!__atomic_load_n(&fg_done, __ATOMIC_ACQUIRE) && plat_now_ms() < deadline) plat_sleep_ms(1);
    if (!__atomic_load_n(&fg_done, __ATOMIC_ACQUIRE)) {
        fprintf(stderr, "FAIL: foreground build blocked after try_fetch_begin returned 0\n");
        return 1;
    }
    plat_thread_join(fg);
    pcache_build_end();

    // 3. When idle, pcache_try_fetch_begin() returns 1, blocks builds until pcache_fetch_end().
    if (pcache_try_fetch_begin() != 1) {
        fprintf(stderr, "FAIL: pcache_try_fetch_begin failed when idle\n");
        return 1;
    }
    fg_entered = fg_done = 0;
    fg = plat_thread_new(fg_build_worker, NULL, "fg2");
    while (!__atomic_load_n(&fg_entered, __ATOMIC_ACQUIRE)) plat_sleep_ms(1);
    plat_sleep_ms(20);
    if (__atomic_load_n(&fg_done, __ATOMIC_ACQUIRE)) {
        fprintf(stderr, "FAIL: build did not wait while fetching=1\n");
        return 1;
    }
    pcache_fetch_end();
    deadline = plat_now_ms() + 2000;
    while (!__atomic_load_n(&fg_done, __ATOMIC_ACQUIRE) && plat_now_ms() < deadline) plat_sleep_ms(1);
    if (!__atomic_load_n(&fg_done, __ATOMIC_ACQUIRE)) {
        fprintf(stderr, "FAIL: build did not wake after pcache_fetch_end\n");
        return 1;
    }
    plat_thread_join(fg);

    // 4. Blocking pcache_fetch_begin() waits for an active build to end.
    pcache_build_begin();
    fetch_entered = fetch_acquired = 0;
    PlatThread *ft = plat_thread_new(blocking_fetch_worker, NULL, "fetch");
    while (!__atomic_load_n(&fetch_entered, __ATOMIC_ACQUIRE)) plat_sleep_ms(1);
    plat_sleep_ms(20);
    if (__atomic_load_n(&fetch_acquired, __ATOMIC_ACQUIRE)) {
        fprintf(stderr, "FAIL: blocking fetch proceeded while build active\n");
        return 1;
    }
    pcache_build_end();
    deadline = plat_now_ms() + 2000;
    while (!__atomic_load_n(&fetch_acquired, __ATOMIC_ACQUIRE) && plat_now_ms() < deadline) plat_sleep_ms(1);
    if (!__atomic_load_n(&fetch_acquired, __ATOMIC_ACQUIRE)) {
        fprintf(stderr, "FAIL: blocking fetch did not wake after pcache_build_end\n");
        return 1;
    }
    plat_thread_join(ft);

    printf("pcache_gate_test: ok\n");
    return 0;
}
'''


class PcacheGateTest(unittest.TestCase):
    cc = None
    out_dir = None

    @classmethod
    def setUpClass(cls):
        cls.vk_pipeline = (ROOT / 'runtime' / 'vk_pipeline.c').read_text(encoding='utf-8')

    def test_gate_runtime_behavior(self):
        cc = find_cc(self.cc)
        plat_src = ROOT / 'runtime' / 'platform' / (
            'win32.c' if os.name == 'nt' else 'darwin.c' if sys.platform == 'darwin' else 'linux.c'
        )
        plat_common = ROOT / 'runtime' / 'platform' / 'common.c'
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(self.out_dir) if self.out_dir else Path(tmp)
            work.mkdir(parents=True, exist_ok=True)
            src = work / 'pcache_gate_harness.c'
            exe = work / ('pcache_gate_harness.exe' if os.name == 'nt' else 'pcache_gate_harness')
            src.write_text(HARNESS_HEAD + extract_pcache_block(self.vk_pipeline) + HARNESS_TAIL, encoding='utf-8')
            cmd = [
                cc, '-std=gnu11', '-O2', '-Wall', '-Wextra',
                f'-I{ROOT / "runtime" / "platform"}',
                str(src), str(plat_src), str(plat_common), '-o', str(exe),
            ]
            if os.name == 'nt':
                cmd += ['-lwinmm', '-lpsapi', '-lbcrypt']
            else:
                cmd += ['-lpthread']
            res = subprocess.run(cmd, capture_output=True, text=True)
            self.assertEqual(res.returncode, 0, f'compile failed:\n{res.stderr}')
            run = subprocess.run([str(exe)], capture_output=True, text=True, timeout=15)
            self.assertEqual(run.returncode, 0, f'harness failed:\n{run.stdout}\n{run.stderr}')

    def test_lib_create_skips_cache_for_shaderless_libraries(self):
        fn = extract_function(self.vk_pipeline, 'lib_create')
        self.assertIn('LIB_VI', fn)
        self.assertIn('LIB_FO', fn)
        self.assertIn('VK_NULL_HANDLE', fn)

    def test_autosave_defers_when_gate_busy(self):
        fn = extract_function(self.vk_pipeline, 'autosave_once')
        self.assertIn('pipeline_save(1)', fn)
        # last_n / last_ms must only be updated after pipeline_save(1) succeeds
        self.assertLess(fn.index('pipeline_save(1)'), fn.index('last_n = s.graphics + s.compute'))

    def test_vk_pipeline_compute_releases_lock_during_build(self):
        fn = extract_function(self.vk_pipeline, 'vk_pipeline_compute')
        self.assertLess(fn.index('plat_mutex_unlock(&P.lock)'), fn.index('compute_create(cs, l)'))
        self.assertLess(fn.index('compute_create(cs, l)'), fn.rindex('plat_mutex_lock(&P.lock)'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cc', default=os.environ.get('CC'))
    parser.add_argument('--out', default=None)
    args, rest = parser.parse_known_args()
    PcacheGateTest.cc = args.cc
    PcacheGateTest.out_dir = args.out
    unittest.main(argv=[sys.argv[0]] + rest)
