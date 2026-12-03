// The Metal back end's memory: NVN memory pools as Metal buffers, the virtual pools' page tables, and the resolution of
// a GPU address to a buffer and offset. The pool kinds follow vk_memory.c vk_pool_init: a pool the CPU sees is the
// guest's own memory wrapped without a copy (Apple silicon's memory is unified, so CPU and GPU writes need no copies
// either way); a physical pool gets memory of its own, which the GPU alone uses (the guest never writes its storage,
// vk_memory.c), and the virtual pools map it in 64 KiB pages (NVN_VPOOL_PAGE); a pool the GPU never sees gets
// nothing. The 64 KiB page table and its request checks are vk_memory.c vk_pool_map_virtual's, from MacNativeGames'
// totk_vpool.c.
//
// Wrapped pools are rounded out to the host's 16 KiB pages, which newBufferWithBytesNoCopy requires; the rounding
// stays inside pages the host has mapped. A wrap happens at the pool's first GPU use, as vk_memory.c's lazy imports
// do: Bananza makes about 400 pools and the GPU uses a few dozen. Buffers of released pools are kept until the
// presents after them have finished (mtl_memory_frame), since a submission may still read them.
#include "gfx.h"   // DKB_METAL4
#if DKB_METAL4    // the macOS 26 SDK's Metal 4; an older SDK builds this file empty

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <stdlib.h>
#include <string.h>

#include "host.h"
#include "mtl_int.h"
#include "nvn_api.h"
#include "platform/platform.h"

#define HOST_PAGE 0x4000ull

enum { POOL_WRAP = 1, POOL_OWN, POOL_VIRT };
typedef struct { struct Pool *phys; uint64_t off; } VPage;
typedef struct Pool {
    const pool_t *key;
    int kind;
    uint64_t lo, size;                // GPU address range
    uint64_t wrap_lo;                 // POOL_WRAP: the host address buf starts at (lo rounded down to a host page)
    id<MTLBuffer> buf;                // POOL_WRAP (nil before the first use), POOL_OWN
    int wrap_failed;
    VPage *pt;                        // POOL_VIRT
    uint64_t npages;
} Pool;

static Pool **pools;                  // sorted by lo
static int n_pools, cap_pools;
static PlatMutex lock = PLAT_MUTEX_INIT;

static int find_at(uint64_t addr) {   // index of the last pool with lo <= addr, -1 none; lock held
    int lo = 0, hi = n_pools;
    while (lo < hi) {
        int mid = (lo + hi) / 2;
        if (pools[mid]->lo <= addr) lo = mid + 1;
        else hi = mid;
    }
    return lo - 1;
}

static Pool *find_key(const pool_t *p) {   // lock held
    int i = find_at((uintptr_t)p->mem);
    for (; i >= 0 && pools[i]->lo == (uintptr_t)p->mem; i--)
        if (pools[i]->key == p) return pools[i];
    return NULL;
}

// ---- kept buffers of released pools
typedef struct { id<MTLBuffer> buf; uint64_t frame; } Kept;
static Kept *kept;
static int n_kept, cap_kept;
static uint64_t frames;

void mtl_memory_frame(uint64_t done_frames) {
    plat_mutex_lock(&lock);
    frames = done_frames;
    int j = 0;
    for (int i = 0; i < n_kept; i++) {
        if (kept[i].frame + 2 <= done_frames) {
            mtl_residency_remove(kept[i].buf);
            kept[i].buf = nil;
        } else {
            kept[j++] = kept[i];
        }
    }
    for (int i = j; i < n_kept; i++) kept[i].buf = nil;
    n_kept = j;
    plat_mutex_unlock(&lock);
}

static void keep(id<MTLBuffer> b) {   // lock held
    if (!b) return;
    if (n_kept == cap_kept) {
        int cap = cap_kept ? cap_kept * 2 : 64;
        Kept *k = calloc((size_t)cap, sizeof *k);
        for (int i = 0; i < n_kept; i++) k[i] = kept[i], kept[i].buf = nil;
        free(kept);
        kept = k, cap_kept = cap;
    }
    kept[n_kept++] = (Kept){b, frames + 1};
}

static void pool_free(Pool *r) {   // lock held
    keep(r->buf);
    r->buf = nil;
    free(r->pt);
    free(r);
}

// ---- GfxBackend pool entries (guest threads)
int mtl_pool_init(pool_t *p) {
    plat_mutex_lock(&lock);
    Pool *old = find_key(p);
    if (old) {   // initialized again: the old backing goes first
        int i = 0;
        while (pools[i] != old) i++;
        memmove(&pools[i], &pools[i + 1], (size_t)(n_pools - i - 1) * sizeof *pools);
        n_pools--;
        pool_free(old);
    }
    plat_mutex_unlock(&lock);
    if ((p->flags & NVN_MEMORY_POOL_FLAGS_GPU_NO_ACCESS) && !(p->flags & NVN_MEMORY_POOL_FLAGS_PHYSICAL)) return 1;
    Pool *r = calloc(1, sizeof *r);
    if (!r) return 0;
    r->key = p, r->lo = (uintptr_t)p->mem, r->size = p->size;
    if (p->flags & NVN_MEMORY_POOL_FLAGS_VIRTUAL) {
        r->kind = POOL_VIRT;
        r->npages = p->size / NVN_VPOOL_PAGE;
        r->pt = calloc(r->npages ? r->npages : 1, sizeof *r->pt);
        if (!r->pt) return free(r), 0;
    } else if (p->flags & NVN_MEMORY_POOL_FLAGS_PHYSICAL) {
        r->kind = POOL_OWN;
        if (!mtl_device_init()) return free(r), 0;
        r->buf = [mtl_device() newBufferWithLength:(p->size + HOST_PAGE - 1) & ~(HOST_PAGE - 1)
                                           options:MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked];
        if (!r->buf) {
            rt_log("mtl: no memory for the physical pool %p (%llu MiB)", (void *)p->mem, (unsigned long long)(p->size >> 20));
            free(r);
            return 0;
        }
        r->buf.label = @"physical pool";
        mtl_residency_add(r->buf);
    } else {
        r->kind = POOL_WRAP;
        r->wrap_lo = r->lo & ~(HOST_PAGE - 1);
    }
    plat_mutex_lock(&lock);
    if (n_pools == cap_pools) {
        cap_pools = cap_pools ? cap_pools * 2 : 256;
        pools = realloc(pools, (size_t)cap_pools * sizeof *pools);
    }
    int i = find_at(r->lo) + 1;
    memmove(&pools[i + 1], &pools[i], (size_t)(n_pools - i) * sizeof *pools);
    pools[i] = r;
    n_pools++;
    plat_mutex_unlock(&lock);
    return 1;
}

void mtl_pool_fini(pool_t *p) {
    plat_mutex_lock(&lock);
    Pool *r = find_key(p);
    if (r) {
        int i = 0;
        while (pools[i] != r) i++;
        memmove(&pools[i], &pools[i + 1], (size_t)(n_pools - i - 1) * sizeof *pools);
        n_pools--;
        for (int k = 0; k < n_pools; k++)   // virtual pages that named it no longer do
            if (pools[k]->kind == POOL_VIRT)
                for (uint64_t g = 0; g < pools[k]->npages; g++)
                    if (pools[k]->pt[g].phys == r) pools[k]->pt[g].phys = NULL;
        pool_free(r);
    }
    plat_mutex_unlock(&lock);
}

int mtl_pool_map_virtual(pool_t *v, int n, const void *requests) {
    const nvn_mapping_t *rq = requests;
    plat_mutex_lock(&lock);
    Pool *r = find_key(v);
    int ok = r && r->kind == POOL_VIRT;
    for (int i = 0; ok && i < n; i++) {
        Pool *ph = NULL;
        if (rq[i].physical_pool) {
            ph = find_key((const pool_t *)(const void *)rq[i].physical_pool);
            if (!ph || ph->kind != POOL_OWN) {
                rt_log("mtl: MapVirtual request %d names physical pool %p that has no Metal memory", i,
                       (const void *)rq[i].physical_pool);
                ok = 0;
                break;
            }
        }
        uint64_t first = (uint64_t)rq[i].virtual_offset / NVN_VPOOL_PAGE, count = rq[i].size / NVN_VPOOL_PAGE;
        if (first + count > r->npages) { ok = 0; break; }
        for (uint64_t k = 0; k < count; k++)
            r->pt[first + k] = (VPage){ph, ph ? (uint64_t)rq[i].physical_offset + k * NVN_VPOOL_PAGE : 0};
    }
    plat_mutex_unlock(&lock);
    if (!ok) rt_log("mtl: MapVirtual on pool %p failed", (void *)v->mem);
    return ok;
}

// ---- resolution (any thread)
static int wrap(Pool *r) {   // lock held
    if (r->buf || r->wrap_failed) return r->buf != nil;
    uint64_t hi = (r->lo + r->size + HOST_PAGE - 1) & ~(HOST_PAGE - 1);
    r->buf = [mtl_device() newBufferWithBytesNoCopy:(void *)(uintptr_t)r->wrap_lo length:hi - r->wrap_lo
                                           options:MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked
                                       deallocator:nil];
    if (!r->buf) {
        r->wrap_failed = 1;
        rt_log("mtl: pool %p (%llu bytes) cannot be wrapped as a Metal buffer", (void *)(uintptr_t)r->lo,
               (unsigned long long)r->size);
        return 0;
    }
    r->buf.label = @"pool";
    mtl_residency_add(r->buf);
    return 1;
}

int mtl_mem_resolve(uint64_t addr, uint64_t size, MtlRange *out) {
    *out = (MtlRange){0};
    if (!size) size = 1;
    plat_mutex_lock(&lock);
    int ok = 0;
    for (int i = find_at(addr); i >= 0; i--) {   // the pool that holds addr (pools rarely overlap)
        Pool *r = pools[i];
        if (addr < r->lo || addr >= r->lo + r->size) continue;
        if (r->kind == POOL_WRAP) {
            if (!wrap(r)) break;
            out->buf = r->buf, out->off = addr - r->wrap_lo, out->avail = r->lo + r->size - addr;
            out->host = (uint8_t *)(uintptr_t)addr;
            ok = 1;
        } else if (r->kind == POOL_OWN) {
            out->buf = r->buf, out->off = addr - r->lo, out->avail = r->lo + r->size - addr;
            out->host = (uint8_t *)r->buf.contents + out->off;
            ok = 1;
        } else {
            uint64_t page = (addr - r->lo) / NVN_VPOOL_PAGE, in = (addr - r->lo) % NVN_VPOOL_PAGE;
            if (page >= r->npages || !r->pt[page].phys) break;
            Pool *ph = r->pt[page].phys;
            // the run of pages that stay contiguous in the same physical pool
            uint64_t avail = NVN_VPOOL_PAGE - in, k = page + 1;
            while (avail < size && k < r->npages && r->pt[k].phys == ph &&
                   r->pt[k].off == r->pt[page].off + (k - page) * NVN_VPOOL_PAGE)
                avail += NVN_VPOOL_PAGE, k++;
            out->buf = ph->buf, out->off = r->pt[page].off + in, out->avail = avail;
            out->host = (uint8_t *)ph->buf.contents + out->off;
            ok = 1;
        }
        break;
    }
    plat_mutex_unlock(&lock);
    if (ok && out->avail < size) out->short_ = 1;
    return ok;
}

uint64_t mtl_mem_gpu_address(uint64_t addr, uint64_t size) {
    MtlRange r;
    if (!mtl_mem_resolve(addr, size, &r)) return 0;
    return r.buf.gpuAddress + r.off;
}

void *mtl_mem_host(uint64_t addr, uint64_t size) {
    MtlRange r;
    if (!mtl_mem_resolve(addr, size, &r) || r.short_) return NULL;
    return r.host;
}

#endif   // DKB_METAL4
