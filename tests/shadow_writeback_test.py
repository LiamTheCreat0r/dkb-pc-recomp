"""Run the Vulkan shadow copy-back batch on CPU-backed synthetic pools."""

import argparse
import os
from pathlib import Path
import shutil
import subprocess

from descriptor_pool_registry_test import statement, typedef
from nvn2_compute_c0_test import function

ROOT = Path(__file__).resolve().parents[1]

FIXTURE = r'''
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "host.h"
#include "nvn_api.h"
#include "nvn_pool_index.h"
#include "vk.h"
#include "platform/platform.h"

@TYPES@

#define GEN_PAGE_SHIFT 12
static int shadow_on = 1, nspend, cspend, spend_merged;
static uint64_t s_syncs_done, s_wb_bytes, s_wb_same, wb_seals, wb_skipped, stamps;
static volatile int64_t s_wb_ticks;
static SRange *spend;
static pidx pool_index;
static PlatMutex pool_lock, shadow_lock, gen_lock, wb_lock;
static volatile int32_t wb_nsealed;
static uint32_t gen_now;

_Noreturn void rt_fatal(const char *message, ...) { fputs(message, stderr); abort(); }
void plat_mutex_lock(PlatMutex *m) { (void)m; }
void plat_mutex_unlock(PlatMutex *m) { (void)m; }
static void pool_lock_shared(void) {}
void plat_mutex_unlock_shared(PlatMutex *m) { (void)m; }
void mem_thaw(uint64_t a, uint64_t n) { (void)a; (void)n; }
void plat_mem_prewrite(uint64_t a, uint64_t n) { (void)a; (void)n; }
static void stamp_page(uint64_t a, uint32_t g) { (void)a; (void)g; stamps++; }
static uint64_t qpc(void) { return 0; }
int rt_knob(const char *name, const char *def) { (void)name; (void)def; return 1; }
int rt_ab(void) { return 0; }
static void cpu_written_set_page(uint64_t a) { (void)a; }

// The fixture exercises copy-back at the fence with shadow storage on and lazy write-back off.
static int wb_lazy_on(void) { return 0; }
static void written_batch(const VkGpuWrite *w, int n) { (void)w; (void)n; abort(); }
void vk_gpu_written_into(uint64_t a, uint64_t n, VkBuffer b) { (void)a; (void)n; (void)b; abort(); }
uint64_t plat_now_ns(void) { abort(); }
void mem_freeze_exclude(uint64_t a, uint64_t n) { (void)a; (void)n; abort(); }
int plat_mem_seal(uint64_t a, uint64_t n, int on) { (void)a; (void)n; (void)on; abort(); }
static WbPage *wb_find(uint64_t a, int insert) { (void)a; (void)insert; abort(); }
static WbRange *wb_range_of(uint64_t a, uint64_t b) { (void)a; (void)b; abort(); }
static uint32_t *wb_gen_of(uint64_t a) { (void)a; abort(); }
static void wb_open_page(WbPage *p) { (void)p; abort(); }
static int wb_owe(WbPage *p, uint32_t a, uint32_t b) { (void)p; (void)a; (void)b; abort(); }

@FUNCTIONS@

enum { PAGE = 4096, WRITE = 8 };
static _Alignas(PAGE) uint8_t guest[PAGE * 4];
static uint8_t shadow_a[PAGE * 3], shadow_b[PAGE];

static void add_pool(PoolRec *r, uint64_t lo, uint64_t hi, uint8_t *shadow, VkBuffer buffer) {
    *r = (PoolRec){.lo = lo, .size = hi - lo, .import_lo = lo & ~(PAGE - 1ull),
                   .import_hi = (hi + PAGE - 1) & ~(PAGE - 1ull), .smap = shadow, .buf = buffer};
    if (!pidx_insert(&pool_index, &(pidx_ent){.lo = lo, .hi = hi, .buf = r, .key = r})) abort();
}

static int check_case(const char *label, size_t a_end, size_t b_start, size_t b_end) {
    uint64_t base = (uintptr_t)guest;
    PoolRec a, b;
    add_pool(&a, base, base + a_end, shadow_a, (VkBuffer)(uintptr_t)1);
    add_pool(&b, base + b_start, base + b_end, shadow_b, (VkBuffer)(uintptr_t)2);
    memset(guest, 0xcc, sizeof guest);
    memset(shadow_a, 0x23, sizeof shadow_a);
    memset(shadow_b, 0x78, sizeof shadow_b);
    const VkGpuWrite writes[] = {
        {base + b_start + 64, WRITE, b.buf}, {base + 32, WRITE, a.buf},
        {base + b_start + 32, WRITE, b.buf}, {base + 64, WRITE, a.buf},
    };
    vk_mem_gpu_pending(base + PAGE * 3, WRITE);   // a different submission stays pending
    for (size_t i = 0; i < sizeof writes / sizeof *writes; i++) vk_mem_gpu_pending(writes[i].addr, writes[i].size);
    s_wb_bytes = 0;
    vk_gpu_written_many(writes, sizeof writes / sizeof *writes);
    pidx_remove(&pool_index, &a, NULL);
    pidx_remove(&pool_index, &b, NULL);
    if (wb_seals || wb_skipped) abort();
    if (nspend != 1 || spend[0].lo != base + PAGE * 3 || s_wb_bytes != 4 * WRITE) abort();
    nspend = 0;
    // The same writes again: guest memory now holds the shadow's bytes, so nothing is copied or stamped.
    pidx_insert(&pool_index, &(pidx_ent){.lo = a.lo, .hi = a.lo + a.size, .buf = &a, .key = &a});
    pidx_insert(&pool_index, &(pidx_ent){.lo = b.lo, .hi = b.lo + b.size, .buf = &b, .key = &b});
    for (size_t i = 0; i < sizeof writes / sizeof *writes; i++) vk_mem_gpu_pending(writes[i].addr, writes[i].size);
    s_wb_bytes = s_wb_same = stamps = 0;
    vk_gpu_written_many(writes, sizeof writes / sizeof *writes);
    pidx_remove(&pool_index, &a, NULL);
    pidx_remove(&pool_index, &b, NULL);
    if (s_wb_bytes || s_wb_same != 4 * WRITE || stamps || nspend) {
        fprintf(stderr, "%s: unchanged write-back copied %llu bytes, stamped %llu pages\n", label,
                (unsigned long long)s_wb_bytes, (unsigned long long)stamps);
        return 1;
    }
    for (size_t i = 0; i < sizeof guest; i++) {
        uint8_t expected = 0xcc;
        for (size_t j = 0; j < sizeof writes / sizeof *writes; j++)
            if (base + i >= writes[j].addr && base + i < writes[j].addr + WRITE)
                expected = i < b_start ? 0x23 : 0x78;
        if (guest[i] != expected) {
            fprintf(stderr, "%s: guest byte %#zx is %#x, expected %#x\n", label, i, guest[i], expected);
            return 1;
        }
    }
    printf("%s: all guest bytes match\n", label);
    return 0;
}

int main(void) {
    int failed = check_case("adjacent pools sharing a shadow page", PAGE / 2, PAGE / 2, PAGE);
    failed |= check_case("overlapping page-aligned pools", PAGE * 3, PAGE, PAGE * 2);
    failed |= check_case("adjacent page-aligned pools", PAGE, PAGE, PAGE * 2);
    free(spend);
    free(pool_index.e);
    free(pool_index.maxhi);
    return failed;
}
'''


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cc', default=os.environ.get('CC') or shutil.which('clang'))
    parser.add_argument('--deps', type=Path, default=ROOT / 'runtime/deps')
    parser.add_argument('--out', type=Path, default=ROOT / 'build/tests/shadow-writeback')
    parser.add_argument('--baseline', metavar='REV', help='read the production implementation at a Git revision')
    args = parser.parse_args()
    if not args.cc:
        parser.error('pass --cc with a C compiler')
    include = args.deps / 'include' if (args.deps / 'include').is_dir() else args.deps
    src = 'runtime/vk_memory.c'
    mem = (subprocess.check_output(['git', 'show', f'{args.baseline}:{src}'], cwd=ROOT, encoding='utf-8')
           if args.baseline else (ROOT / src).read_text(encoding='utf-8'))
    types = '\n'.join([
        typedef(mem, 'VPage'), typedef(mem, 'PoolRec'), typedef(mem, 'SRange'), typedef(mem, 'WbCopy'),
        statement(mem, 'enum { WB_EMPTY'), '#define WB_SEGS 6',
        typedef(mem, 'WbPage'), typedef(mem, 'WbRange'),
    ])
    grow_def = mem[mem.index('static void grow(void **arr, int *cap, size_t elem) {'):]
    functions = '\n'.join([function(grow_def, 'static void grow(')] + [
        function(mem, start) for start in ('void vk_mem_gpu_pending(', 'static int u64_cmp(',
                                            'static int wb_cmp(', 'void vk_gpu_written_many(')
    ])
    args.out.mkdir(parents=True, exist_ok=True)
    src = args.out.resolve() / 'fixture.c'
    exe = args.out.resolve() / ('fixture.exe' if os.name == 'nt' else 'fixture')
    src.write_text(FIXTURE.replace('@TYPES@', types).replace('@FUNCTIONS@', functions), encoding='utf-8')
    subprocess.run([args.cc, '-std=gnu11', '-Wall', '-Wextra', '-Werror', '-O2', '-I', str(ROOT / 'runtime'),
                    '-I', str(include), '-I', str(include / 'vma'), str(src), '-o', str(exe)], check=True, timeout=60)
    return subprocess.run([str(exe)], timeout=30).returncode


if __name__ == '__main__':
    raise SystemExit(main())
