"""Check the pending GPU-write union against a full sort through incremental merges and submission removal."""
import argparse
from pathlib import Path
import subprocess

from nvn2_compute_c0_test import function

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cc', required=True)
    parser.add_argument('--out', type=Path, default=ROOT / 'build/tests/shadow-blocked-union')
    args = parser.parse_args()
    source = (ROOT / 'runtime/vk_memory.c').read_text(encoding='utf-8')
    comparator = function(source, 'static int shadow_range_cmp(')
    radix = function(source, 'static SRange *shadow_range_sort(')
    update = function(source, 'static void shadow_blocked_update(')
    fixture = r'''
#include <assert.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct { uint64_t lo, hi, sync; } SRange;
static SRange spend[8192], reference[8192], *sblocked;
static int nspend, nsblocked, spend_merged;
static uint64_t s_syncs_done;
static size_t allocated;

static void grow(void **p, int *cap, size_t size) {
    int old = *cap;
    *cap = old ? 2 * old : 16;
    *p = realloc(*p, (size_t)*cap * size);
    assert(*p);
    allocated += (size_t)(*cap - old) * size;
}

COMPARATOR
RADIX
UPDATE

// The previous allocation bounds: the full-sort buffer held all submitted writes on a rebuild or the compacted
// union after a merge. Its scratch buffer held the old union plus the additions, or all submitted writes on a rebuild
// (the radix sort's second buffer), and the addition list was separate.
static void reserve(int *cap, int need) {
    while (*cap < need) *cap = *cap ? 2 * *cap : 16;
}
static void check(void) {
    static int full, scratch, additions;
    int p = nspend;
    while (p && spend[p - 1].sync == s_syncs_done) p--;
    memcpy(reference, spend, (size_t)p * sizeof *spend);
    qsort(reference, (size_t)p, sizeof *reference, shadow_range_cmp);
    int n = 0;
    for (int i = 0; i < p; ++i) {
        SRange r = reference[i];
        if (n && r.lo <= reference[n - 1].hi) {
            if (r.hi > reference[n - 1].hi) reference[n - 1].hi = r.hi;
        } else reference[n++] = r;
    }
    if (p != spend_merged) {
        int k = p - spend_merged;
        if (spend_merged >= 0 && k >= 0 && k < p / 4) {
            reserve(&additions, k);
            reserve(&scratch, nsblocked + k);
            reserve(&full, n);
        } else reserve(&full, p), reserve(&scratch, p);
    }
    shadow_blocked_update();
    assert(spend_merged == p && nsblocked == n);
    assert(allocated <= (size_t)(full + scratch + additions) * sizeof(SRange));
    for (int i = 0; i < n; ++i) assert(sblocked[i].lo == reference[i].lo && sblocked[i].hi == reference[i].hi);
}

static uint32_t seed = 570;
static uint32_t next(void) { return seed = 1664525u * seed + 1013904223u; }
static void append(uint64_t lo, uint64_t hi) {
    assert(nspend < (int)(sizeof spend / sizeof *spend));
    spend[nspend++] = (SRange){lo, hi, s_syncs_done};
}
int main(void) {
    check();
    for (int mode = 0; mode < 3; ++mode) {
        nspend = nsblocked = spend_merged = 0;   // device release retains the scratch allocations
        for (int i = 0; i < 3000; ++i) {
            uint64_t a = mode == 0 ? 1 : mode == 1 ? 64u * (i % 128) : 64u * (unsigned)i;
            append(a, a + 16);
        }
        check();                 // the current part's writes are excluded
        s_syncs_done++;
        check();                 // full sort
        for (int part = 0; part < 120; ++part) {
            if (part % 11 == 9) {
                int first = (int)(next() % (unsigned)(nspend - 7));
                memmove(spend + first, spend + first + 7, (size_t)(nspend - first - 7) * sizeof *spend);
                nspend -= 7;
                spend_merged = -1;
                check();
            }
            for (int i = 0; i < 8; ++i) {
                uint64_t a = next() % 32000;
                append(a, a + (next() % 96) + 1);
            }
            check();
            s_syncs_done++;
            check();             // incremental merge into alternating storage
        }
    }
    puts("shadow_blocked_union_test: ok");
    return 0;
}
'''.replace('COMPARATOR', comparator).replace('RADIX', radix).replace('UPDATE', update)
    args.out.mkdir(parents=True, exist_ok=True)
    src = args.out / 'shadow_blocked_union.c'
    src.write_text(fixture, encoding='utf-8')
    for opt in ('-O0', '-O2'):
        exe = args.out / f'shadow-blocked-{opt[1:]}.exe'
        subprocess.run([args.cc, '-std=gnu11', opt, '-Wall', '-Wextra', '-Werror', str(src), '-o', str(exe)], check=True)
        subprocess.run([str(exe)], check=True, timeout=20)


if __name__ == '__main__':
    main()
