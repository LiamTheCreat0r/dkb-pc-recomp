"""Unit tests for GH #575: vk_be_cpu_synced core release and display_main timeout break.

Usage: python tests/fg_present_stall_test.py [--cc /path/to/clang]
"""
import argparse
import os
from pathlib import Path
import shutil
import subprocess

from nvn2_compute_c0_test import function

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
    ap.add_argument('--out', type=Path, default=ROOT / 'build/tests/fg-present-stall')
    args = ap.parse_args()
    if not args.cc:
        ap.error('pass --cc with a C compiler')

    backend_src = (ROOT / 'runtime/vk_backend.c').read_text(encoding='utf-8')
    framegen_src = (ROOT / 'runtime/vk_framegen.c').read_text(encoding='utf-8')

    cpu_synced_fn = function(backend_src, 'static void vk_be_cpu_synced(uint64_t fence)')
    display_main_fn = function(framegen_src, 'static void display_main(void *arg)')

    harness = f'''
#include <assert.h>
#include <setjmp.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "fg_pace.h"

// ---- Part 1: vk_be_cpu_synced harness
static int g_small_dirty;
static int g_blocking_depth;
static int g_blocking_entered;
static int g_blocking_active_during_wb;
static int g_present_drain_calls;
static int g_sync_start_calls;
static int g_wb_small_calls;
static uint64_t g_wb_small_fence;

static void test_blocking_exit(int *dummy) {{
    (void)dummy;
    g_blocking_depth--;
}}

#define NVN_BLOCKING() \\
    int _test_blk __attribute__((cleanup(test_blocking_exit))) = (g_blocking_entered++, g_blocking_depth++, 0); \\
    (void)_test_blk

static int vk_texture_small_dirty(void) {{ return g_small_dirty; }}
static void vk_sync_start(void) {{ g_sync_start_calls++; }}
static void __attribute__((unused)) vk_present_drain(void) {{ g_present_drain_calls++; }}
static void vk_texture_write_back_small(uint64_t fence) {{
    g_wb_small_calls++;
    g_wb_small_fence = fence;
    g_blocking_active_during_wb = (g_blocking_depth > 0);
}}

{cpu_synced_fn}

static void test_cpu_synced(void) {{
    // Fast path: no small dirty textures -> must not enter NVN_BLOCKING or drain present.
    g_small_dirty = 0;
    g_blocking_depth = g_blocking_entered = g_blocking_active_during_wb = 0;
    g_present_drain_calls = g_sync_start_calls = g_wb_small_calls = 0;
    g_wb_small_fence = 0;
    vk_be_cpu_synced(42);
    assert(g_blocking_entered == 0);
    assert(g_blocking_depth == 0);
    assert(g_present_drain_calls == 0);
    assert(g_sync_start_calls == 0);
    assert(g_wb_small_calls == 0);

    // Dirty path: must enter NVN_BLOCKING before write_back_small, exit on return, and never call vk_present_drain.
    g_small_dirty = 1;
    vk_be_cpu_synced(99);
    assert(g_blocking_entered == 1);
    assert(g_blocking_depth == 0);
    assert(g_blocking_active_during_wb == 1);
    assert(g_present_drain_calls == 0);
    assert(g_sync_start_calls == 1);
    assert(g_wb_small_calls == 1);
    assert(g_wb_small_fence == 99);
}}

// ---- Part 2: display_main timeout-break harness
#define SETS 3
#define VK_IMAGE_LAYOUT_GENERAL 1

typedef int PlatMutex;
typedef int PlatCond;
typedef uintptr_t VkImage;
typedef int VkFormat;

typedef struct {{ VkImage img; }} FgFrame;
typedef struct {{
    FgFrame frame[FG_MAX_MULT];
    uint8_t game[FG_MAX_MULT];
    int64_t due[FG_MAX_MULT];
    int n, timed, busy;
    uint32_t w, h;
    VkFormat fmt;
    uint64_t frame_no, antilag;
}} Set;

static struct {{ Set sets[SETS]; }} S;
static struct {{
    PlatMutex mu;
    PlatCond cv;
    int jobs[SETS];
    int64_t job_at[SETS];
    int at_head, count, dead;
    uint64_t gen;
}} D;

static uint64_t g_made_shown;
static uint64_t g_clock_ns;
static int g_pl_locks;
static int g_pl_lock_calls;
static int g_pl_unlock_calls;
static int g_present_calls;
static int g_present_frames[FG_MAX_MULT];
static int g_present_ret[FG_MAX_MULT];
static int g_broadcast_calls;
static jmp_buf g_done_jmp;

static void plat_mutex_lock(PlatMutex *m) {{ (void)m; }}
static void plat_mutex_unlock(PlatMutex *m) {{ (void)m; }}
static void plat_cond_broadcast(PlatCond *c) {{ (void)c; g_broadcast_calls++; }}
static void plat_cond_wait(PlatCond *c, PlatMutex *m) {{
    (void)c; (void)m;
    longjmp(g_done_jmp, 1);
}}

static uint64_t kern_now_ns(void) {{
    g_clock_ns += 1000000ull;
    return g_clock_ns;
}}
static void vk_wait_until(uint64_t at) {{ (void)at; }}
static void gfx_window_start(void) {{}}
static void vk_present_lock(void) {{ g_pl_locks++; g_pl_lock_calls++; }}
static void vk_present_unlock(void) {{
    assert(g_pl_locks > 0);
    g_pl_locks--;
    g_pl_unlock_calls++;
}}
static void vk_thumbs_frame(uint64_t f) {{ (void)f; }}
static void vk_antilag_present(uint64_t a) {{ (void)a; }}
static void rt_log(const char *fmt, ...) {{ (void)fmt; }}

static int vk_present_image_held(VkImage src, int layout, VkFormat fmt, int w, int h, const int crop[4]) {{
    (void)layout; (void)fmt; (void)w; (void)h; (void)crop;
    assert(g_pl_locks == 1);
    int idx = g_present_calls++;
    assert(idx < FG_MAX_MULT);
    g_present_frames[idx] = (int)src;
    return g_present_ret[idx];
}}

{display_main_fn}

static void setup_4x_set(void) {{
    memset(&S, 0, sizeof S);
    memset(&D, 0, sizeof D);
    g_made_shown = 0;
    g_clock_ns = 1000000000ull;
    g_pl_locks = g_pl_lock_calls = g_pl_unlock_calls = 0;
    g_present_calls = g_broadcast_calls = 0;
    Set *st = &S.sets[0];
    st->n = 4;
    st->timed = 0;
    st->busy = 1;
    st->w = 1920;
    st->h = 1080;
    st->frame_no = 10;
    for (int k = 0; k < 4; k++) {{
        st->frame[k].img = (VkImage)(k + 1);
        st->game[k] = (uint8_t)(k == 3);
    }}
    D.jobs[0] = 0;
    D.job_at[0] = 1000000000ll;
    D.at_head = 0;
    D.count = 1;
    D.dead = 0;
    D.gen = 1;
}}

static void test_display_main_timeout(void) {{
    // Timeout (-1) on k=0 under 4x: must unlock g_pl, break without retrying k=tag (k=3), and clear st->busy.
    setup_4x_set();
    g_present_ret[0] = -1;
    g_present_ret[1] = 1;
    g_present_ret[2] = 1;
    g_present_ret[3] = 1;
    if (setjmp(g_done_jmp) == 0) display_main(NULL);

    assert(g_present_calls == 1);
    assert(g_present_frames[0] == 1);   // only k=0 attempted; k=3 (tag) was NOT retried
    assert(g_pl_lock_calls == 1);
    assert(g_pl_unlock_calls == 1);
    assert(g_pl_locks == 0);
    assert(S.sets[0].busy == 0);
    assert(g_broadcast_calls == 1);
    assert(g_made_shown == 0);

    // Happy path under 4x: all 4 frames presented, g_pl balanced, st->busy cleared, 3 made frames counted.
    setup_4x_set();
    for (int k = 0; k < 4; k++) g_present_ret[k] = 1;
    if (setjmp(g_done_jmp) == 0) display_main(NULL);

    assert(g_present_calls == 4);
    assert(g_pl_lock_calls == 4);
    assert(g_pl_unlock_calls == 4);
    assert(g_pl_locks == 0);
    assert(S.sets[0].busy == 0);
    assert(g_broadcast_calls == 1);
    assert(g_made_shown == 3);
}}

int main(void) {{
    test_cpu_synced();
    test_display_main_timeout();
    printf("fg_present_stall_test: ok\\n");
    return 0;
}}
'''

    args.out.mkdir(parents=True, exist_ok=True)
    src_path = args.out / 'fg_present_stall_test.c'
    src_path.write_text(harness, encoding='utf-8')
    for opt in ('-O0', '-O2'):
        exe = args.out / f'fg-present-stall-{opt[1:]}.exe'
        subprocess.run(
            [args.cc, '-std=gnu11', opt, '-Wall', '-Wextra', '-Werror', '-I', str(ROOT / 'runtime'),
             str(src_path), '-o', str(exe)],
            check=True,
        )
        subprocess.run([str(exe)], check=True, timeout=20)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
