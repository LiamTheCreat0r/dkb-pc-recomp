// Vulkan textures of the graphics layer: a VkImage cache keyed by storage
// GPU address plus descriptor, uploads through staging buffers with block-linear deswizzle and ASTC decode (vk_astc.c),
// re-uploads when page write generations (vk_memory.c) show the storage written, ReadTexels / WriteTexels, the texture
// and sampler descriptor slots, and VkSamplers.
//
// Behaviour ported from MacNativeGames games/totk/third_party/d2r_gfx/gfx/nvn @ b75be8cf (MIT, Copyright (c) 2026
// jhaizhou; origin d2r-mobile): which textures mirror their pool memory (nvn_mtl.m tex_mirrored, 3347-3362), the
// "GPU-owned" rule that stops re-uploads once the GPU rendered into a mirrored texture (nvn_mtl.m tex_mtl, 3366-3372),
// the live texture at a storage address that a slot of a finalized texture follows (hle_nvn.c:373-393), and
// ReadTexels / WriteTexels (nvn_mtl.m:10105-10195). Image creation, upload regions and samplers are ported from LAS
// Recomp runtime/nvn/vulkan/textures.c:235-330, 778-844 @ da35b83a (MIT, Copyright (c) 2026 Peiikai).
//
// Every image lives in VK_IMAGE_LAYOUT_GENERAL. Uploads are recorded into the upload batch of vk_memory.c; the replay
// submits it (vk_upload_flush) before a submission that samples the textures.
#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "cfg.h"
#include "gfx.h"
#include "host.h"
#include "nvn_api.h"
#include "nvn_hmap.h"
#include "astc_opaque.h"
#include "nvn_tex.h"
#include "sampler_book.h"
#include "tex.h"
#include "vk.h"
#include "vk_exec.h"
#include "vk_spec.h"
#include "platform/platform.h"

typedef struct {
    uint64_t addr;
    nvn_texdesc d;
    uint8_t has_layout, layout[8], pad[7];
} TexKey;

typedef struct Tex {
    VkTexImage pub;               // first: vk_texture_get hands out &pub
    TexKey key;
    tex_t t;                      // the newest texture object seen with this key
    TexVkFormat f;
    VmaAllocation alloc;          // own memory; NULL when bound into pool memory
    VkImageCreateFlags cflags;    // the flags and usage the image was created with (vk_astc_bc1.c makes it again)
    VkImageUsageFlags cusage;
    uint8_t bc_settled;           // an ASTC image kept as BC3: 1 once it is to stay BC3 for good (astc_opaque.h)
    VmaAllocation bound_to;       // the pool memory it is bound into
    uint32_t wgen;                // page generation of the last upload check
    uint32_t checked;             // submit_epoch of the last check from a draw binding
    int uploaded, released;
    uint32_t n_up;                // uploads of this entry (vk_texture_debug)
    int last_ch;                  // last vk_mem_changed result of make_fresh: 1 written, 0 clean, -1 not tracked
    uint8_t hashed;               // chash holds the storage hash taken just before the last upload (untracked pages)
    uint64_t chash;
    struct Tex *next_at;          // other entries at the same storage address
    uint8_t gpu_dirty;            // mirrored, and the GPU wrote the image after the last write-back to the storage
    uint32_t gpu_gen;             // page generation when the GPU write that set gpu_dirty was recorded
    uint64_t gpu_seq;             // order of that GPU write among all of them (gpu_writes)
    uint64_t gpu_fence;           // fence of the submission that made that write (0: not recorded in one)
    uint64_t wr_fence;            // any entry: newest submission recorded to write its image (render, copy, clear,
                                  // storage binding); ReadTexels waits for it instead of draining the replay queue
    uint8_t listed;               // in owned[]
    uint8_t *snap;                // a texture that fills no page: its storage bytes when the GPU write was recorded
    uint32_t wt_n;                // WriteTexels into the storage since the last upload
    uint64_t live_seq;            // non-waiting takeback sequence (0 on creation or after hold_barrier)
    struct Tex *rel_prev, *rel_next;   // while released: the list of released entries, oldest first
} Tex;

// A slot keeps what vk_texture_by_id resolved for it, so a draw binding skips the key lookup and the address chain: the
// entry (ce), valid while the generation of its address (agen) is still cgen, the view and has_view handed out with it,
// and the submit_epoch of the last freshness check through the slot (cepoch). Hot fields first: a lookup that hits
// touches one or two cache lines.
typedef struct {
    struct Tex *ce;               // NULL: nothing cached (registered since, or never resolved)
    uint32_t cgen;                // agen of the slot's address when ce was resolved
    uint32_t cepoch;
    view_t cview;
    uint8_t chas_view, used, has_view;
    view_t v;
    tex_t t;
} TexSlot;
// s: vk_sampler_for(&p) once looked up; sp: its point-sampled form (vk_sampler_point_by_id_locked); book_gen: the
// sampler book generation they were looked up at (a retirement since drops them)
typedef struct { samp_par p; VkSampler s, sp; uint32_t book_gen; uint8_t used; } SampSlot;
enum { DESC_TEXTURE = 1, DESC_SAMPLER };
typedef struct {
    uint32_t kind, serial;
    union { TexSlot tex; SampSlot sampler; } u;
    VkDescKey key;                // its key in descriptors, for its bucket (desc_bucket_*)
    uint32_t bpos;                // its index in that bucket
} DescSlot;

static PlatRMutex tex_lock;
static PlatOnce tex_once = PLAT_ONCE_INIT;
static nvn_hmap by_key = {.klen = sizeof(TexKey)};
static nvn_hmap by_addr = {.klen = 8};
static nvn_hmap descriptors = {.klen = sizeof(VkDescKey)};
// The descriptor slots by where they live, for vk_texture_descriptors_retire: a slot keyed by address (storage 0) is
// in the bucket of its 1 MiB block, one keyed by a storage serial in that serial's bucket (bit 63 set). A released pool
// visits only the buckets its range or serial names; it used to walk the whole table, once per pool, and a level change
// releases hundreds (218 ms of a 712 ms frame on 3.2.0 at a level change, all in that walk).
enum { DESC_BUCKET_SHIFT = 20 };
typedef struct { uint32_t n, cap; DescSlot **v; } DescBucket;
static nvn_hmap desc_buckets = {.klen = sizeof(uint64_t)};
// samp_par -> its ParRef (freed at shutdown): the sampler the game's state resolved to at book generation gen.
typedef struct { VkSampler s; uint32_t gen; } ParRef;
static nvn_hmap samplers = {.klen = sizeof(samp_par)};
static SamplerBook book;   // the samplers made, one for each distinct create info (sampler_book.h); texture lock held
static int nreleased;
static Tex *rel_head, *rel_tail;   // released entries in release order (sweep_released drops from the head)
static uint64_t n_uploads, n_reuploads;
// Re-uploads since the last perf line (tex_lock): all, and those of textures a WriteTexels wrote since their last upload.
static uint64_t ru_n, ru_bytes, ru_ns, ru_wt_n, ru_wt_bytes, ru_wt_ns;
static uint64_t n_hash_kept;   // untracked checks whose storage hash matched the last upload's (untracked_same)
// DKB_TEX_ALIAS (default on; =0: a new image over live storage starts empty): a new descriptor over the storage of a
// live image that the GPU wrote gets that image's content (alias_copy). Counts since the last log line.
static int tex_alias = -1;
static uint64_t n_alias_copied, n_alias_upload, n_alias_uninit;
static uint64_t n_hold_new, n_hold_back, n_hold_desc;
static uint64_t n_takeback, n_tb_not_target, n_tb_desc, n_tb_upload;
static int takeback_mode = -1;
static int takeback_logged;
static _Thread_local int target_lookup;
static uint64_t tex_tb_seq;         // monotonic counter bumped only on non-waiting takebacks
static _Thread_local uint64_t view_upto;   // 0: walk sees all; >0: held slice hides takebacks >= view_upto
static uint32_t submit_epoch = 1;   // bumped per queue submit: draw bindings check a texture's storage once per submit
// Mirrored textures the GPU wrote into, sorted by address (vk_texture_cpu_stale, vk_texture_write_back). Changed under
// tex_lock and owned_lock; read under either.
static PlatMutex owned_lock = PLAT_MUTEX_INIT;
static Tex **owned;
static int nowned, cowned;
static uint64_t max_owned;   // largest storage size in owned[]
static uint64_t gpu_writes;  // GPU writes into mirrored textures so far: Tex.gpu_seq
// Bumped whenever the entry a slot resolves to can change: an entry created or destroyed, released or taken back into
// use (the slot lookup and the follow of a finalized slot read only by_key, by_addr and the released flags).
static uint32_t tex_gen = 1;
// Bumped with tex_gen and whenever a slot is registered: what vk_texture_by_id returns for any slot may have changed.
static uint32_t slots_gen = 1;
// Bumped whenever a sampler slot is registered or replaced: vk_sampler_by_id may answer otherwise.
static uint32_t samp_gen = 1;
static uint64_t n_checks;    // draw-binding storage checks (make_fresh_snap) since the last perf line
// tex_gen per storage address (hashed): a slot resolves through the entries at its own address only (slot_resolve), so
// a slot's resolution stays valid while its address's generation does. TotK finalizes and initializes transient
// textures every frame: about 90 tex_gen and 160 slots_gen bumps per frame in the monsters fight, one every 16 draws,
// which emptied every cache keyed on the global generations.
#define AGEN_N 4096
static uint32_t agen[AGEN_N];
static uint64_t agen_tb[AGEN_N];    // newest tex_tb_seq bumped in this agen bucket (release/acquire)
static uint32_t reg_serial;

static uint32_t agen_idx(uint64_t addr) { return (uint32_t)(addr * 0x9E3779B97F4A7C15ull >> 52); }

uint64_t vk_texture_takebacks(void) { return __atomic_load_n(&tex_tb_seq, __ATOMIC_ACQUIRE); }
void vk_texture_view(uint64_t upto) { view_upto = upto; }
int vk_texture_view_active(void) { return view_upto != 0; }

static inline int tex_is_released(const Tex *e) {
    return e->released || (view_upto && e->live_seq >= view_upto);
}

static inline int tb_bucket_stale(uint32_t aidx) {
    return view_upto && __atomic_load_n(&agen_tb[aidx], __ATOMIC_ACQUIRE) >= view_upto;
}

// A generation per descriptor slot (hashed by the DescSlot's address), bumped before the slot is registered again and
// when it is retired. While it stays, the slot's serial, kind and texture address stay, so its token
// (vk_texture_slot_token) differs only in its address generation, which is read atomically: vk_texture_slot_token_again
// answers without the texture lock. Bananza registers descriptors all through a frame (slots_gen moves about 160 times a
// frame), and every move made each replay thread read its tokens again under the lock: with eight threads recording
// slices of parallel passes, a fifth of their time went to waiting for it there.
#define RGEN_N 4096
static uint32_t rgen[RGEN_N];

static uint32_t rgen_idx(const void *d) { return (uint32_t)((uintptr_t)d * 0x9E3779B97F4A7C15ull >> 52); }

static void rgen_bump(const void *d) {   // texture lock held
    uint32_t *g = &rgen[rgen_idx(d)];
    __atomic_store_n(g, *g + 1, __ATOMIC_RELEASE);
}

// The registrations whose storage check vk_texture_by_id_locked made in this submission, as serial << 32 | submit_epoch,
// by the registration serial (hashed): vk_texture_slot_checked answers without the texture lock. With the slice
// threads' descriptor memos kept across submissions (vk_exec_draw.c tex_info_hit), each thread took the lock at its
// first binding of every slot in a submission only to find the check done by another thread.
#define CHK_N 4096
static uint64_t chk[CHK_N];

static uint32_t chk_idx(uint32_t serial) { return (uint32_t)(serial * 0x9E3779B97F4A7C15ull >> 52); }

static void tex_gen_bump(uint64_t addr) {
    if (!++tex_gen) tex_gen = 1;
    uint32_t *g = &agen[agen_idx(addr)];
    __atomic_store_n(g, *g + 1, __ATOMIC_RELEASE);
    __atomic_store_n(&slots_gen, slots_gen + 1, __ATOMIC_RELEASE);
}

static volatile int32_t tex_ready;
static void tex_init(void *p) {
    (void)p;
    __atomic_store_n(&tex_ready, 1, __ATOMIC_RELEASE);
    return;
}
// DKB_LOCK_HOLDS=1 (diagnostic, off by default) times every outermost hold of tex_lock and keeps, by the return
// address of the function that took it (the caller's call site, as an exe offset for dkb.map), the holds over 200 us:
// with DKB_TRACE=perf the slices of parallel passes waited about 3 ms a frame for this lock, up to 3 ms at a time.
#define HOLD_SITES 16
static int holds_on = -1;
static _Thread_local uint64_t hold_t0;
static _Thread_local void *hold_ra;
static PlatMutex holds_lock = PLAT_MUTEX_INIT;
typedef struct { void *ra; uint64_t n, ns, max; } HoldSite;
static HoldSite holds[HOLD_SITES];

static void hold_note(void *ra, uint64_t ns) {
    plat_mutex_lock(&holds_lock);
    int k = 0;
    while (k < HOLD_SITES && holds[k].ra && holds[k].ra != ra) k++;
    if (k == HOLD_SITES) k = HOLD_SITES - 1;   // full: the last slot takes the rest
    if (!holds[k].ra) holds[k].ra = ra;
    holds[k].n++, holds[k].ns += ns;
    if (ns > holds[k].max) holds[k].max = ns;
    plat_mutex_unlock(&holds_lock);
}

static void holds_log(uint64_t frame) {
    if (holds_on <= 0) return;
    char line[1200];
    size_t o = 0;
    line[0] = 0;
    plat_mutex_lock(&holds_lock);
    for (int k = 0; k < HOLD_SITES && holds[k].ra && o < sizeof line - 80; k++)
        o += (size_t)snprintf(line + o, sizeof line - o, " exe+%#llx %llu (%.1f ms, longest %.0f us);",
                              (unsigned long long)((uintptr_t)holds[k].ra - plat_exe_base()), (unsigned long long)holds[k].n,
                              holds[k].ns / 1e6, holds[k].max / 1e3);
    memset(holds, 0, sizeof holds);
    plat_mutex_unlock(&holds_lock);
    rt_log("perf: frame %llu: texture lock held over 200 us, by caller:%s", (unsigned long long)frame, o ? line : " none");
}

static void lock_at(void *ra) {
    if (!__atomic_load_n(&tex_ready, __ATOMIC_ACQUIRE)) plat_once(&tex_once, tex_init, NULL);
    if (!plat_rmutex_trylock(&tex_lock)) {
        uint64_t t0 = kern_now_ns();   // contended: DKB_TRACE=perf counts the long waits (perf_lock_wait)
        plat_rmutex_lock(&tex_lock);
        if (rt_trace & RT_TRACE_PERF) perf_lock_wait(PERF_LOCK_TEXTURE, kern_now_ns() - t0);
    }
    if (holds_on < 0) holds_on = cfg_get("DKB_LOCK_HOLDS") && atoi(cfg_get("DKB_LOCK_HOLDS")) > 0;
    if (holds_on && tex_lock.depth == 1) hold_t0 = kern_now_ns(), hold_ra = ra;
}
#define lock() lock_at(__builtin_return_address(0))
static void unlock(void) {
    if (holds_on > 0 && tex_lock.depth == 1) {
        uint64_t ns = kern_now_ns() - hold_t0;
        if (ns > 200000) hold_note(hold_ra, ns);
    }
    plat_rmutex_unlock(&tex_lock);
}

// A pass end held back (vk_exec.c par_defer) leaves its slices recording on the workers while the walk goes on, and
// those slices look the cache up as their pass would have seen it. So before the walk changes what a slice reads (it
// creates, takes back into use or re-describes an entry, marks one GPU-written for the first time or uploads into
// one) it waits for the held slices: hold_barrier lets tex_lock go entirely for the wait, since the slices take it on
// their misses, and takes it back as deep as it was held. The walk's frames up the stack keep the entries and slots
// they found under the lock, so nothing moves or goes while it waits (tex_frozen): the slices' entry_of keeps the
// released entries it would replace, the released sweeps wait, and the game threads' calls that free or rewrite
// entries or slots (lock_unfrozen) wait until the walk has the lock back. The slices themselves never take that path,
// so they never wait for the walk.
static int tex_frozen;   // tex_lock

static void hold_barrier(void) {   // tex_lock held
    if (!vk_exec_held_pending()) return;
    tex_frozen++;
    uint64_t t0 = holds_on > 0 ? kern_now_ns() : 0;
    uint32_t depth = plat_rmutex_release(&tex_lock);
    vk_exec_held_wait();
    plat_rmutex_retake(&tex_lock, depth);
    if (t0) hold_t0 += kern_now_ns() - t0;   // the lock was not held meanwhile: DKB_LOCK_HOLDS leaves the wait out
    tex_frozen--;
}

void vk_texture_hold_barrier(void) {
    if (!vk_exec_held_pending()) return;
    lock();
    hold_barrier();
    unlock();
}

static void lock_unfrozen(void) {   // a game thread's call that frees or rewrites entries or descriptor slots
    lock();
    while (tex_frozen && tex_lock.depth == 1) unlock(), plat_yield(), lock();
}

static uint32_t umax(uint32_t a, uint32_t b) { return a > b ? a : b; }
static uint32_t mip(uint32_t v, unsigned lv) { return umax(v >> lv, 1); }

static void make_key(const tex_t *t, TexKey *k) {
    memset(k, 0, sizeof *k);
    k->addr = (uintptr_t)t->mem;
    k->d = t->d;
    k->has_layout = t->has_layout;
    memcpy(k->layout, t->layout, 8);
}

// Keys equal apart from the descriptor's swizzle selectors: the same storage, format and geometry.
static int same_but_swizzle(const TexKey *a, const TexKey *b) {
    TexKey x = *a, y = *b;
    x.d.swizzle_r = x.d.swizzle_g = x.d.swizzle_b = x.d.swizzle_a = 0;
    y.d.swizzle_r = y.d.swizzle_g = y.d.swizzle_b = y.d.swizzle_a = 0;
    return !memcmp(&x, &y, sizeof x);
}

// MNG nvn_mtl.m tex_mirrored: textures whose content the CPU provides in pool memory. Display, compressible, zcull,
// depth, multisample and GPU-only storage stays GPU-owned.
static int tex_mirrored(const tex_t *t) {
    if (!t->mem || nvn_gpu_only((uintptr_t)t->mem)) return 0;
    if (t->has_layout) return 1;
    const pool_t *p = t->pool;
    if (!p || !(p->flags & (NVN_MEMORY_POOL_FLAGS_CPU_UNCACHED | NVN_MEMORY_POOL_FLAGS_CPU_CACHED))) return 0;
    if (t->d.flags & (NVN_TEXTURE_FLAGS_DISPLAY | NVN_TEXTURE_FLAGS_COMPRESSIBLE | NVN_TEXTURE_FLAGS_ADAPTIVE_ZCULL |
                      NVN_TEXTURE_FLAGS_DEPTH16_PREFER_FAST_CLEAR | NVN_TEXTURE_FLAGS_ZCULL_SUPPORT_STENCIL))
        return 0;
    if (t->d.samples > 1 || t->d.target == NVN_TEXTURE_TARGET_BUFFER) return 0;
    if (t->d.format >= 0x31 && t->d.format <= 0x36) return 0;   // stencil / depth formats
    return 1;
}

static void log_limited(volatile int32_t *n, const char *fmt, ...) __attribute__((format(printf, 2, 3)));
static void log_limited(volatile int32_t *n, const char *fmt, ...) {
    if (plat_inc32(n) > 16) return;
    char buf[512];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(buf, sizeof buf, fmt, ap);
    va_end(ap);
    rt_log("vk: %s", buf);
}

static void barrier(VkCommandBuffer cb, VkPipelineStageFlags2 src, VkAccessFlags2 sa, VkPipelineStageFlags2 dst,
                    VkAccessFlags2 da) {
    VkMemoryBarrier2 mb = {.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2, .srcStageMask = src, .srcAccessMask = sa,
                           .dstStageMask = dst, .dstAccessMask = da};
    VkDependencyInfo di = {.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .memoryBarrierCount = 1, .pMemoryBarriers = &mb};
    vkCmdPipelineBarrier2(cb, &di);
}
#define ALL_RW VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT

// ---------------------------------------------------------------- images
static VkFormatFeatureFlags features_of(VkFormat f) {
    VkFormatProperties p;
    vkGetPhysicalDeviceFormatProperties(vk_ctx()->phys, f, &p);
    return p.optimalTilingFeatures;
}

static VkImageAspectFlags aspect_of(const TexVkFormat *f) {
    VkImageAspectFlags a = 0;
    if (f->depth) a |= VK_IMAGE_ASPECT_DEPTH_BIT;
    if (f->stencil) a |= VK_IMAGE_ASPECT_STENCIL_BIT;
    return a ? a : VK_IMAGE_ASPECT_COLOR_BIT;
}

// Binds img into the pool memory behind its GPU address (physical pools, virtual pools through the page table) when
// the memory type, alignment and contiguous size allow; 0 otherwise.
// A depth / stencil image that needs more bytes than its NVN storage (guest_size) is not bound: AMD's RDNA2 driver
// (26.10.1) puts the depth compression metadata after the depth data, and above 1080p that tail lies over the next
// texture of the game's heap; each depth write then scrambled it (garbage band at the top, pink glow, blocks in the
// grass, a blue checkered scene in the menu). Colour images keep their place: the RX 9070 also sizes some of them
// above their storage, and nothing there showed that the GPU writes the excess.
static int format_compressed(VkFormat f) {   // vkCmdClearColorImage takes no block-compressed format
    return (f >= VK_FORMAT_BC1_RGB_UNORM_BLOCK && f <= VK_FORMAT_ASTC_12x12_SRGB_BLOCK) ||
           (f >= VK_FORMAT_ASTC_4x4_SFLOAT_BLOCK && f <= VK_FORMAT_ASTC_12x12_SFLOAT_BLOCK);
}

static int bind_pool_memory(VkCtx *c, Tex *e, VkImage img, uint64_t guest_size) {
    VkMemoryRequirements req;
    vkGetImageMemoryRequirements(c->device, img, &req);
    if ((e->f.depth || e->f.stencil) && req.size > guest_size) return 0;
    VkMemSpan sp;
    if (!req.size) return 0;   // an image the device could not lay out (image_size)
    if (!vk_mem_resolve(e->pub.addr, req.size, &sp) || !sp.alloc || sp.alloc_offset % req.alignment) return 0;
    VmaAllocationInfo info;
    vmaGetAllocationInfo(c->vma, sp.alloc, &info);
    if (!(req.memoryTypeBits >> info.memoryType & 1)) return 0;
    if (vmaBindImageMemory2(c->vma, sp.alloc, sp.alloc_offset, img, NULL) != VK_SUCCESS) return 0;
    e->bound_to = sp.alloc;
    return 1;
}

// agl's BC4 encoder draws a BC texture's blocks through an RGBA16UI view, one texel per 8-byte block (refs/nxnative
// docs/agents/04-graphics.md, Breath of the Wild and Tears of the Kingdom sections). Vulkan does it with an uncompressed
// view of a BLOCK_TEXEL_VIEW_COMPATIBLE image; EXTENDED_USAGE lets the BC image carry the COLOR_ATTACHMENT usage that
// only such views support. Whether the device takes that combination for this format and shape:
static int block_views_ok(const VkImageCreateInfo *ci) {
    VkPhysicalDeviceImageFormatInfo2 fi = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_FORMAT_INFO_2,
                                           .format = ci->format, .type = ci->imageType, .tiling = ci->tiling,
                                           .usage = ci->usage, .flags = ci->flags};
    VkImageFormatProperties2 p = {.sType = VK_STRUCTURE_TYPE_IMAGE_FORMAT_PROPERTIES_2};
    if (vkGetPhysicalDeviceImageFormatProperties2(vk_ctx()->phys, &fi, &p) != VK_SUCCESS) return 0;
    const VkImageFormatProperties *q = &p.imageFormatProperties;
    return ci->extent.width <= q->maxExtent.width && ci->extent.height <= q->maxExtent.height &&
           ci->extent.depth <= q->maxExtent.depth && ci->mipLevels <= q->maxMipLevels &&
           ci->arrayLayers <= q->maxArrayLayers;
}

// The memory the device wants for an image made from ci: 0 when it cannot lay it out. RADV on GFX9 (Vega, Renoir)
// hands back a 0-byte image for a mipmapped block-compressed 3D image at least as deep as it is wide in blocks, with
// COLOR_ATTACHMENT usage and no STORAGE: that usage asks for a thin 3D layout (Mesa radv_image.c), for which the GFX9
// address library has no swizzle mode left (gfx9addrlib.cpp), and the error is dropped; VMA then refuses the 0-byte
// allocation. The format properties call it supported, so only the size shows it.
static VkDeviceSize image_size(const VkImageCreateInfo *ci) {
    VkDeviceImageMemoryRequirements q = {.sType = VK_STRUCTURE_TYPE_DEVICE_IMAGE_MEMORY_REQUIREMENTS, .pCreateInfo = ci};
    VkMemoryRequirements2 r = {.sType = VK_STRUCTURE_TYPE_MEMORY_REQUIREMENTS_2};
    vkGetDeviceImageMemoryRequirements(vk_ctx()->device, &q, &r);
    return r.memoryRequirements.size;
}

// UNDEFINED -> GENERAL; new depth / stencil images start cleared (LAS textures.c: the game copies depth
// without stencil, and the stencil of those images must not be whatever the memory held).
static void init_image(Tex *e, VkCommandBuffer cb) {
    VkImageMemoryBarrier2 ib = {.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2, .srcStageMask = VK_PIPELINE_STAGE_2_NONE,
                                .dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                                .dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT,
                                .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED, .newLayout = VK_IMAGE_LAYOUT_GENERAL,
                                .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED, .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                                .image = e->pub.image, .subresourceRange = {e->pub.aspect, 0, VK_REMAINING_MIP_LEVELS, 0, VK_REMAINING_ARRAY_LAYERS}};
    VkDependencyInfo di = {.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .imageMemoryBarrierCount = 1, .pImageMemoryBarriers = &ib};
    vkCmdPipelineBarrier2(cb, &di);
    if (e->f.depth || e->f.stencil) {
        VkClearDepthStencilValue zero = {0.0f, 0};
        VkImageSubresourceRange rg = {e->pub.aspect, 0, VK_REMAINING_MIP_LEVELS, 0, VK_REMAINING_ARRAY_LAYERS};
        vkCmdClearDepthStencilImage(cb, e->pub.image, VK_IMAGE_LAYOUT_GENERAL, &zero, 1, &rg);
        barrier(cb, VK_PIPELINE_STAGE_2_CLEAR_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT, ALL_RW);
    } else if (vk_fix_zero() && !e->bound_to && !e->pub.mirrored && !format_compressed(e->f.vk)) {
        // GPU-only storage that got memory of its own starts at zero, as the pool it stands for (vk_memory.c
        // alloc_physical). Images aliasing pool memory are not cleared: that would erase what other textures rendered
        // there; mirrored images are uploaded from their storage on first use.
        VkClearColorValue zero = {0};
        VkImageSubresourceRange rg = {e->pub.aspect, 0, VK_REMAINING_MIP_LEVELS, 0, VK_REMAINING_ARRAY_LAYERS};
        vkCmdClearColorImage(cb, e->pub.image, VK_IMAGE_LAYOUT_GENERAL, &zero, 1, &rg);
        barrier(cb, VK_PIPELINE_STAGE_2_CLEAR_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT, ALL_RW);
    }
}

// defer_init: the caller records the image's first transition (init_image or alias_copy).
static Tex *create_tex(const tex_t *t, const TexKey *k, int defer_init) {
    static volatile int32_t n_unmapped, n_unsupported, n_failed, n_unbound, n_thick;
    VkCtx *c = vk_ctx();
    const nvn_texdesc *d = &t->d;
    if (!c || d->target == NVN_TEXTURE_TARGET_BUFFER) return NULL;
    TexVkFormat f;
    if (!tex_vk_format(d->format, &f)) {
        log_limited(&n_unmapped, "texture format %#x has no Vulkan format: %s", d->format, f.reason);
        return NULL;
    }
    if (!tex_vk_format_supported(&f)) {
        log_limited(&n_unsupported, "texture format %#x: VkFormat %d lacks features %#x", d->format, (int)f.vk, (unsigned)f.need);
        return NULL;
    }
    nvn_texlayout L;
    nvn_tex_layout(d, &L);
    uint32_t w = umax(d->width, 1), h = umax(d->height, 1), depth = 1, layers = 1;
    VkImageType type = VK_IMAGE_TYPE_2D;
    switch (d->target) {
    case NVN_TEXTURE_TARGET_1D: type = VK_IMAGE_TYPE_1D; h = 1; break;
    case NVN_TEXTURE_TARGET_1D_ARRAY: type = VK_IMAGE_TYPE_1D; h = 1; layers = L.layers; break;
    case NVN_TEXTURE_TARGET_3D: type = VK_IMAGE_TYPE_3D; depth = umax(d->depth, 1); break;
    case NVN_TEXTURE_TARGET_2D_ARRAY: case NVN_TEXTURE_TARGET_2D_MULTISAMPLE_ARRAY:
    case NVN_TEXTURE_TARGET_CUBEMAP: case NVN_TEXTURE_TARGET_CUBEMAP_ARRAY: layers = L.layers; break;
    default: break;
    }
    uint32_t levels = umax(d->levels, 1), most = 1;
    for (uint32_t s = umax(umax(w, h), depth); s > 1; s >>= 1) most++;
    if (levels > most) levels = most;
    uint32_t samples = d->samples > 1 ? (uint32_t)d->samples : 1;
    if (samples > 1) levels = 1;
    VkFormatFeatureFlags ff = features_of(f.vk);
    VkImageUsageFlags usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    int ds = f.depth || f.stencil;
    if (ds && (ff & VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT)) usage |= VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT;
    if (!ds && (ff & VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT)) usage |= VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
    // Storage usage for every single-sample colour texture whose format allows it, not only those created with
    // NVN_TEXTURE_FLAGS_IMAGE: NVN 2 binds textures made without the flag as images (Bananza's upscaler writes its
    // 2880x1620 r11g11b10f output, flags 0), and an image without the usage got a stand-in, so the frame stayed the
    // clear colour. Vulkan cannot add the usage later.
    if (!ds && (ff & VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT) && samples == 1) usage |= VK_IMAGE_USAGE_STORAGE_BIT;
    VkImageCreateFlags flags = ds ? 0 : VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT;   // format-reinterpreting views
    // Cube compatible only for cube targets: the replay makes cube views of nothing else (vk_exec_draw.c get_view checks
    // the image's own view type). The flag on every square array of 6+ layers changed how AMD's Windows driver lays such
    // an image out, and terrain material arrays sampled through it came out in rainbow blocks that moved with the mip
    // level (Savage Wind Recomp issue #59, BotW on an RX 580 and a 7800 XT).
    if (type == VK_IMAGE_TYPE_2D && layers >= 6 && w == h && samples == 1 &&
        (d->target == NVN_TEXTURE_TARGET_CUBEMAP || d->target == NVN_TEXTURE_TARGET_CUBEMAP_ARRAY))
        flags |= VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT;
    // NVN renders into a 3D texture slice by slice (a view's min layer is the depth plane, nvn_mtl.m), e.g. the
    // grading LUT of the menu background blur. Vulkan needs a 2D view of the slice for that.
    if (type == VK_IMAGE_TYPE_3D && (usage & VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT)) flags |= VK_IMAGE_CREATE_2D_ARRAY_COMPATIBLE_BIT;
    VkImageCreateInfo ci = {.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, .flags = flags, .imageType = type, .format = f.vk,
                            .extent = {w, h, depth}, .mipLevels = levels, .arrayLayers = layers,
                            .samples = (VkSampleCountFlagBits)samples, .tiling = VK_IMAGE_TILING_OPTIMAL, .usage = usage,
                            .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED};
    int bw, bh, block_views = 0;
    // DKB_BLOCK_VIEWS_3D (default 0): a 3D BC image also gets block views. On RDNA2 cards (driver 26.10.1, issue #5)
    // the 32x32x32 BC4 volume the game creates at the logo, made BLOCK_TEXEL_VIEW_COMPATIBLE and 2D_ARRAY_COMPATIBLE,
    // took a GPU write just past the end of its memory: device lost at the first submit after it when the image ended
    // its memory block. Draws into a 3D BC image go through a stand-in instead (vk_exec.c bc_target).
    static int bv3d = -1;
    if (bv3d < 0) {
        bv3d = rt_knob("BLOCK_VIEWS_3D", "0");
        rt_log("vk: 3D BC textures %s (DKB_BLOCK_VIEWS_3D=%d)", bv3d ? "get block views (renderable)" : "have no block views",
               bv3d);
    }
    if (!ds && samples == 1 && f.vk == f.ideal && nvn_fmt_bpb(d->format, &bw, &bh) && bw == 4 && bh == 4 &&
        (type != VK_IMAGE_TYPE_3D || bv3d)) {
        VkImageCreateInfo bc = ci;   // BC formats: renderable through views of their blocks (block_views_ok)
        bc.usage |= VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
        bc.flags |= VK_IMAGE_CREATE_BLOCK_TEXEL_VIEW_COMPATIBLE_BIT | VK_IMAGE_CREATE_EXTENDED_USAGE_BIT;
        if (type == VK_IMAGE_TYPE_3D) bc.flags |= VK_IMAGE_CREATE_2D_ARRAY_COMPATIBLE_BIT;
        VkImageUsageFlags hidden = 0;   // creation usage the replay never uses (views restrict theirs, vk_exec.c)
        int ok = block_views_ok(&bc);
        if (ok && type == VK_IMAGE_TYPE_3D && !image_size(&bc)) {
            // STORAGE usage keeps RADV on GFX9 from the thin layout (image_size), so agl's BC4 encoder still renders
            // into the volume; else the image is made without block views and its encoder passes are left out
            bc.usage |= VK_IMAGE_USAGE_STORAGE_BIT, hidden = VK_IMAGE_USAGE_STORAGE_BIT;
            ok = block_views_ok(&bc) && image_size(&bc);
            log_limited(&n_thick, "texture fmt %#x %ux%ux%u: the device cannot lay out a 3D image with block views; %s",
                        d->format, w, h, depth, ok ? "made with storage usage (a thick layout)" : "made without them");
        }
        if (ok) ci = bc, usage = bc.usage & ~hidden, flags = bc.flags, block_views = 1;
    }
    // Feedback loops (vk.h VkCtx.feedback): every attachable image may be sampled by a draw of a pass that renders it,
    // so it gets the usage now; adding it when a loop shows up would mean recreating the image (that lost the
    // grass tile maps once).
    int fb_usage = c->feedback == VK_FEEDBACK_LAYOUT && !block_views &&
                   (usage & (VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT));
    if (fb_usage) ci.usage = usage |= VK_IMAGE_USAGE_ATTACHMENT_FEEDBACK_LOOP_BIT_EXT;
    Tex *e = calloc(1, sizeof *e);
    if (!e) rt_fatal("vk: out of memory for a texture");
    e->key = *k;
    e->t = *t;
    e->f = f;
    e->cflags = ci.flags, e->cusage = ci.usage;
    e->pub.addr = k->addr;
    VkImage img = VK_NULL_HANDLE;
    if (nvn_gpu_only(k->addr)) {   // storage in a physical or virtual pool: alias the pool memory (section 3.2)
        if (vkCreateImage(c->device, &ci, NULL, &img) == VK_SUCCESS && !bind_pool_memory(c, e, img, L.size)) {
            vkDestroyImage(c->device, img, NULL);
            img = VK_NULL_HANDLE;
            log_limited(&n_unbound, "texture %#llx (%ux%u fmt %#x) cannot alias its pool memory; own memory instead",
                        (unsigned long long)k->addr, w, h, d->format);
        }
    }
    if (!img) {
        // DKB_TEX_UMA_HOST (from evolis-game's low-spec fork; 0 = off, the default): on an integrated GPU, whose
        // "device" memory is carved out of the same RAM, a texture that is not a depth-stencil image or a BC render
        // target may live in the host-visible, non-device-local heap. With 1, it goes there once the device-local heap
        // is at 74% of its budget (any texture), or at 50% for compressed ones and for those that are not colour
        // attachments; with 2, every compressed or non-colour-attachment texture goes there. A failed host allocation
        // falls back to the device heap below. The aliasing path above (nvn_gpu_only) is untouched.
        static int uma_host = -1;
        static uint32_t host_bits;
        if (uma_host < 0) {
            uma_host = cfg_int("DKB_TEX_UMA_HOST");
            if (uma_host > 0 && c->props.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU) {
                for (uint32_t mt = 0; mt < c->mem_props.memoryTypeCount; mt++) {
                    uint32_t hi = c->mem_props.memoryTypes[mt].heapIndex;
                    if (!(c->mem_props.memoryHeaps[hi].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) &&
                        (c->mem_props.memoryTypes[mt].propertyFlags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT))
                        host_bits |= 1u << mt;
                }
            }
            if (host_bits) rt_log("vk: integrated GPU: textures may use the host heap (DKB_TEX_UMA_HOST=%d, memory types %#x)", uma_host, host_bits);
        }
        int use_host = 0;
        if (host_bits && !ds && !block_views) {
            int cbw = 0, cbh = 0;
            int is_comp = f.vk != f.ideal || (nvn_fmt_bpb(d->format, &cbw, &cbh) && cbw >= 4 && cbh >= 4);
            int plain = is_comp || !(usage & VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT);
            if (uma_host >= 2 && plain) use_host = 1;
            else {
                uint64_t used = 0, budget = 0;
                int exact = 0;
                if (vk_mem_vram(&used, &budget, &exact) && budget) {
                    if (used >= budget / 100 * 74) use_host = 1;
                    else if (used >= budget / 100 * 50 && plain) use_host = 1;
                }
            }
        }
        VkResult r = VK_ERROR_INITIALIZATION_FAILED;
        if (use_host) {
            VmaAllocationCreateInfo hai = {.usage = VMA_MEMORY_USAGE_UNKNOWN, .memoryTypeBits = host_bits,
                                           .preferredFlags = VK_MEMORY_PROPERTY_HOST_CACHED_BIT};
            r = vmaCreateImage(c->vma, &ci, &hai, &img, &e->alloc, NULL);
            if (r != VK_SUCCESS) img = VK_NULL_HANDLE;
        }
        if (!img) {
            VmaAllocationCreateInfo ai = {.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE};
            r = vmaCreateImage(c->vma, &ci, &ai, &img, &e->alloc, NULL);
        }
        if (r != VK_SUCCESS) {
            log_limited(&n_failed, "image creation failed (%d): nvn fmt %#x %ux%ux%u target %d levels %u layers %u", (int)r,
                        d->format, w, h, depth, d->target, levels, layers);
            free(e);
            return NULL;
        }
    }
    VkTexImage *p = &e->pub;
    p->image = img;
    p->format = f.vk;
    p->type = type;
    p->usage = usage;
    p->aspect = aspect_of(&f);
    p->width = w, p->height = h, p->depth = depth, p->levels = levels, p->layers = layers, p->samples = samples;
    p->view_type = type == VK_IMAGE_TYPE_1D ? (d->target == NVN_TEXTURE_TARGET_1D_ARRAY ? VK_IMAGE_VIEW_TYPE_1D_ARRAY : VK_IMAGE_VIEW_TYPE_1D)
                 : type == VK_IMAGE_TYPE_3D ? VK_IMAGE_VIEW_TYPE_3D
                 : d->target == NVN_TEXTURE_TARGET_CUBEMAP && (flags & VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT) ? VK_IMAGE_VIEW_TYPE_CUBE
                 : d->target == NVN_TEXTURE_TARGET_CUBEMAP_ARRAY && (flags & VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT) ? VK_IMAGE_VIEW_TYPE_CUBE_ARRAY
                 : layers > 1 || d->target == NVN_TEXTURE_TARGET_2D_ARRAY || d->target == NVN_TEXTURE_TARGET_2D_MULTISAMPLE_ARRAY
                     ? VK_IMAGE_VIEW_TYPE_2D_ARRAY : VK_IMAGE_VIEW_TYPE_2D;
    p->alpha_one = f.alpha_one;
    memcpy(p->chan, f.chan, sizeof p->chan);
    p->swz[0] = (uint8_t)d->swizzle_r, p->swz[1] = (uint8_t)d->swizzle_g;
    p->swz[2] = (uint8_t)d->swizzle_b, p->swz[3] = (uint8_t)d->swizzle_a;
    if (!(p->swz[0] | p->swz[1] | p->swz[2] | p->swz[3]))   // descriptors built without nvnTextureBuilderSetDefaults
        p->swz[0] = NVN_TEXTURE_SWIZZLE_R, p->swz[1] = NVN_TEXTURE_SWIZZLE_G, p->swz[2] = NVN_TEXTURE_SWIZZLE_B,
        p->swz[3] = NVN_TEXTURE_SWIZZLE_A;
    p->mirrored = (uint8_t)tex_mirrored(t);
    p->bound = e->bound_to != NULL;
    p->block_views = (uint8_t)block_views;
    p->fb_usage = (uint8_t)fb_usage;

    if (!defer_init) {
        init_image(e, vk_upload_begin());
        vk_upload_end();
    }
    return e;
}

static int owned_lower(uint64_t a) {
    int lo = 0, hi = nowned;
    while (lo < hi) {
        int m = (lo + hi) / 2;
        if (owned[m]->pub.addr < a) lo = m + 1;
        else hi = m;
    }
    return lo;
}

static void own_add(Tex *e) {
    if (e->listed) return;
    plat_mutex_lock(&owned_lock);
    if (nowned == cowned) {
        cowned = cowned ? 2 * cowned : 256;
        if (!(owned = realloc(owned, sizeof *owned * (size_t)cowned))) rt_fatal("vk: out of memory for the owned-texture list");
    }
    int i = owned_lower(e->pub.addr);
    memmove(owned + i + 1, owned + i, sizeof *owned * (size_t)(nowned - i));
    owned[i] = e;
    __atomic_store_n(&nowned, nowned + 1, __ATOMIC_RELEASE);
    if (e->t.L.size > max_owned) max_owned = e->t.L.size;
    e->listed = 1;
    plat_mutex_unlock(&owned_lock);
}

static void own_remove(Tex *e) {
    if (!e->listed) return;
    plat_mutex_lock(&owned_lock);
    for (int i = owned_lower(e->pub.addr); i < nowned && owned[i]->pub.addr == e->pub.addr; i++)
        if (owned[i] == e) {
            memmove(owned + i, owned + i + 1, sizeof *owned * (size_t)(nowned - i - 1));
            __atomic_store_n(&nowned, nowned - 1, __ATOMIC_RELEASE);
            break;
        }
    e->listed = 0;
    plat_mutex_unlock(&owned_lock);
}

static void rel_append(Tex *e) {
    e->rel_next = NULL;
    e->rel_prev = rel_tail;
    if (rel_tail) rel_tail->rel_next = e;
    else rel_head = e;
    rel_tail = e;
}

static void rel_unlink(Tex *e) {
    if (e->rel_prev) e->rel_prev->rel_next = e->rel_next;
    else rel_head = e->rel_next;
    if (e->rel_next) e->rel_next->rel_prev = e->rel_prev;
    else rel_tail = e->rel_prev;
    e->rel_prev = e->rel_next = NULL;
}

static void wb_async_forget(const Tex *e);
static void destroy_tex(Tex *e) {
    wb_async_forget(e);
    own_remove(e);
    tex_gen_bump(e->key.addr);
    nvn_hm_del(&by_key, &e->key);
    Tex *head = nvn_hm_get(&by_addr, &e->key.addr);
    if (head == e) {
        if (e->next_at) nvn_hm_put(&by_addr, &e->key.addr, e->next_at);
        else nvn_hm_del(&by_addr, &e->key.addr);
    } else {
        for (Tex *p = head; p; p = p->next_at)
            if (p->next_at == e) { p->next_at = e->next_at; break; }
    }
    if (e->released) nreleased--, rel_unlink(e);
    vk_exec_image_gone(e->pub.image);
    vk_defer_image(e->pub.image, e->alloc);
    free(e->snap);
    free(e);
}

// Released entries with another descriptor at the same address are replaced; past RELEASED_MAX released entries the
// oldest one goes at each release (it comes back on demand, a mirrored one re-uploaded from its storage). TotK
// finalizes and initializes transient textures every frame, so a released entry is mostly taken back within frames.
// Dropping all of them at once when the count passed 4096 destroyed thousands of images in one frame: 333-422 ms
// frames every 40-50 s on a GTX 1050 Ti, then the textures still in use were created and uploaded again.
#define RELEASED_MAX 2048
static void sweep_released(void) {
    if (tex_frozen) return;
    while (nreleased > RELEASED_MAX && rel_head) destroy_tex(rel_head);
}

// DKB_TEX_VRAM_PRESSURE (percent of the device-local budget, default 90; 0 = off): above it, each submit drops up to
// PRESSURE_STEP of the oldest released entries, so a 4 GiB card does not keep RELEASED_MAX released images (each ASTC
// one decoded to RGBA8) while the heap spills into system memory. A few per submit, for the reason above. Only entries
// that come back intact are dropped: mirrored ones the GPU never wrote, re-uploaded from their storage. A render target
// lives only in its image; dropping it brought the texture back empty (black flashes in a Depths boss fight, ~170
// "left uninitialised" aliases a minute).
#define PRESSURE_STEP 32
static int vram_pressure = -1;
static uint64_t n_pressure_drops;

static void sweep_pressure(void) {   // tex_lock held
    if (vram_pressure < 0) {
        const char *s = cfg_get("DKB_TEX_VRAM_PRESSURE");
        vram_pressure = s && *s ? atoi(s) : 90;
        if (vram_pressure < 0 || vram_pressure > 100) vram_pressure = 90;
        rt_log("vk: released textures under VRAM pressure: %s%d%%", vram_pressure ? "dropped above " : "off", vram_pressure);
    }
    if (!vram_pressure || !rel_head || submit_epoch & 7 || tex_frozen) return;   // the budget query every 8 submits
    uint64_t used, budget;
    int exact;
    if (!vk_mem_vram(&used, &budget, &exact) || used <= budget / 100 * (uint64_t)vram_pressure) return;
    int dropped = 0;
    for (Tex *e = rel_head, *next; e && dropped < PRESSURE_STEP; e = next) {
        next = e->rel_next;
        if (!e->pub.mirrored || e->pub.gpu_owned || e->gpu_dirty) continue;
        destroy_tex(e);
        dropped++, n_pressure_drops++;
    }
}

// ---------------------------------------------------------------- uploads
static uint32_t texel_alpha_one(int format, uint32_t *elem) {
    switch (format) {
    case 0x19: *elem = 1; return 0xFF;
    case 0x1A: *elem = 1; return 0x7F;
    case 0x1B: case 0x1C: *elem = 1; return 1;
    case 0x1D: *elem = 2; return 0x3C00;
    case 0x1E: *elem = 2; return 0xFFFF;
    case 0x1F: *elem = 2; return 0x7FFF;
    case 0x20: case 0x21: *elem = 2; return 1;
    case 0x22: *elem = 4; return 0x3F800000;
    default: *elem = 4; return 1;   // 0x23, 0x24
    }
}

// 3-component texels to 4 (n texels).
static void expand_rgb(int format, const uint8_t *src, uint8_t *dst, size_t n) {
    uint32_t e, one = texel_alpha_one(format, &e);
    for (size_t i = 0; i < n; i++, src += 3 * e, dst += 4 * e) {
        memcpy(dst, src, 3 * e);
        memcpy(dst + 3 * e, &one, e);
    }
}

static void shrink_rgb(int format, const uint8_t *src, uint8_t *dst, size_t n) {
    uint32_t e;
    texel_alpha_one(format, &e);
    for (size_t i = 0; i < n; i++, src += 4 * e, dst += 3 * e) memcpy(dst, src, 3 * e);
}

// DKB_ASTC=check: the compute decoder's texels of n regions (gpu: the regions one after the other) against
// astc_decode_ldr of the same raw blocks (raw: the staging bytes the regions point into).
static void astc_check(const Tex *e, const uint8_t *raw, const VkAstcRegion *ar, int n, const uint8_t *gpu) {
    static volatile int32_t n_bad;
    static uint64_t n_tex, n_texels, n_diff_tex;
    uint32_t bw = e->f.astc_bw, bh = e->f.astc_bh;
    uint64_t diff = 0, first = UINT64_MAX;
    uint32_t want = 0, got = 0;
    int first_k = 0;
    for (int k = 0; k < n; k++) {
        const VkAstcRegion *r = &ar[k];
        size_t sb = (size_t)((r->w + bw - 1) / bw) * ((r->h + bh - 1) / bh) * 16, st = (size_t)r->w * r->h * 4;
        uint8_t *cpu = malloc(st);
        for (uint32_t z = 0; z < r->slices; z++, gpu += st) {
            astc_decode_ldr(raw + r->src + z * sb, r->w, r->h, bw, bh, e->f.astc_srgb, cpu);
            if (!memcmp(cpu, gpu, st)) continue;
            for (size_t i = 0; i < st / 4; i++)
                if (memcmp(cpu + 4 * i, gpu + 4 * i, 4)) {
                    if (first == UINT64_MAX) {
                        first = i, first_k = k;
                        memcpy(&want, cpu + 4 * i, 4), memcpy(&got, gpu + 4 * i, 4);
                    }
                    diff++;
                }
        }
        free(cpu);
        n_texels += (uint64_t)r->w * r->h * r->slices;
    }
    n_tex++;
    if (diff) {
        n_diff_tex++;
        log_limited(&n_bad, "ASTC check: texture %#llx fmt %#x %ux%u: %llu texels differ, first region %d texel %llu "
                    "cpu %08x gpu %08x", (unsigned long long)e->pub.addr, e->t.d.format, bw, bh,
                    (unsigned long long)diff, first_k, (unsigned long long)first, want, got);
    }
    if (n_tex == 1 || !(n_tex & 63) || diff)
        rt_log("vk: ASTC check: %llu textures, %llu texels compared, %llu textures differ", (unsigned long long)n_tex,
               (unsigned long long)n_texels, (unsigned long long)n_diff_tex);
}

// The texture cache's side of an ASTC format change, after vk_astc_bc1.c has made an entry's image again in the
// format its rule calls for and swapped the entry over to it: the new image's first transition on cb, the open
// upload batch, the generation bump that makes the texture-descriptor memos (vk_exec_draw.c tex_info_lookup) look
// the texture up again instead of handing out a view of the old image, and the announcement to the spec helper
// threads. The new image holds nothing: the caller uploads every level and layer into it.
static void astc_reformat_done(Tex *e, VkCommandBuffer cb) {
    init_image(e, cb);
    tex_gen_bump(e->key.addr);
    vk_spec_world_changed();
}

static void upload(Tex *e);

// 1 when the image is BC3 and the caller may copy into it, 0 when it is a BC1 image whose remake failed: a BC1 block
// is 8 bytes and holds no alpha, so BC3 texels do not fit it. vk_astc_bc1.c makes the image again, settles the entry
// and swaps it over; the batch, the new image's transition and the re-upload of what the entry holds are here.
int vk_texture_astc_bc3(const VkTexImage *img) {
    if (!img) return 0;
    lock();
    Tex *e = (Tex *)img;   // pub is the first member
    int ok = 1;   // an image that is not a BC1 one to make over is already what the caller wants
    if (e->f.astc_bc == 2) {   // the one case with an image to make over
        hold_barrier();   // the old image is retired and the entry swapped below, while held slices may still read it
        VkCommandBuffer cb = vk_upload_begin();
        ok = vk_astc_bc3(&e->pub, e->cflags, e->cusage, e->f.astc_srgb != 0, &e->alloc, &e->f.vk, &e->f.astc_bc,
                         &e->bc_settled);
        if (ok) astc_reformat_done(e, cb);
        vk_upload_end();
        if (ok && e->pub.mirrored && !e->pub.gpu_owned) upload(e);
    }
    unlock();
    return ok;
}

// Copies the whole storage into the image (every level and layer the image has).
static void upload(Tex *e) {
    static volatile int32_t n_bad, n_undecoded;
    hold_barrier();   // the copy goes to the queue ahead of a held part (vk_sync_split_finish), whose slices may sample e
    const tex_t *t = &e->t;
    const nvn_texdesc *d = &t->d;
    int bw, bh, bpb = nvn_fmt_bpb(d->format, &bw, &bh);
    if (!bpb || !t->mem) return;
    vk_spec_event();   // the helper thread uploads nothing
    uint64_t p0 = perf_begin(), u0 = kern_now_ns();
    int linear = nvn_tex_is_linear(d), is3d = d->target == NVN_TEXTURE_TARGET_3D, one_d = e->pub.type == VK_IMAGE_TYPE_1D;
    uint32_t levels = linear ? 1 : e->pub.levels, layers = linear ? 1 : e->pub.layers;
    int astc = e->f.astc_bw != 0, rgb = e->f.expand_rgb;
    int agpu = astc && vk_astc_gpu(), acheck = agpu && vk_astc_mode() == VK_ASTC_CHECK;   // raw blocks to the GPU
    uint32_t n = levels * layers, k = 0;
    VkBufferImageCopy *rg = calloc(n, sizeof *rg);
    VkAstcRegion *ar = agpu ? calloc(n, sizeof *ar) : NULL;
    VkDeviceSize total = 0, decoded = 0;
    // Whether an upload counts the kinds of the blocks it writes, and what they say about the format (each
    // vk_astc_bc1.c): the kinds are counted from the deswizzled blocks in memory of our own, not read back out of
    // the staging buffer (write-combined memory).
    int kinds = vk_astc_bc_kinds(agpu, e->f.astc_bc, &e->pub, e->alloc, e->bound_to, e->bc_settled);
    AstcOpaqueScan sc = {0};
    for (uint32_t lv = 0; lv < levels; lv++)
        for (uint32_t ly = 0; ly < layers; ly++) {
            uint32_t w = mip(d->width, lv), h = one_d ? 1 : mip(d->height, lv), sl = is3d ? mip(d->depth, lv) : 1;
            uint64_t texels = (uint64_t)w * h * sl, raw = (uint64_t)(w + bw - 1) / bw * bpb * ((h + bh - 1) / bh) * sl;
            uint64_t out = agpu ? raw : astc ? texels * 4 : rgb ? texels * (uint64_t)bpb / 3 * 4 : raw;
            rg[k++] = (VkBufferImageCopy){.bufferOffset = total, .imageSubresource = {e->pub.aspect, lv, ly, 1},
                                          .imageExtent = {w, h, sl}};
            total += (out + 15) & ~15ull;
            decoded += texels * 4;
        }
    VkCommandBuffer cb = vk_upload_begin();
    VkBuffer sb, rbuf = VK_NULL_HANDLE;
    VmaAllocation ralloc = NULL;
    uint8_t *stg = vk_staging(total, &sb, NULL), *rmap = acheck ? vk_staging(decoded, &rbuf, &ralloc) : NULL;
    k = 0;
    for (uint32_t lv = 0; lv < levels; lv++)
        for (uint32_t ly = 0; ly < layers; ly++, k++) {
            uint32_t w = rg[k].imageExtent.width, h = rg[k].imageExtent.height, sl = rg[k].imageExtent.depth;
            uint32_t rb = (w + bw - 1) / bw * (uint32_t)bpb, rows = (h + bh - 1) / bh;
            size_t raw = (size_t)rb * rows * sl;
            uint8_t *dst = stg + rg[k].bufferOffset, *tmp = (astc && !agpu) || rgb || kinds ? malloc(raw) : NULL;
            if (nvn_deswizzle(d, lv, ly, t->mem, tmp ? tmp : dst, rb)) {
                log_limited(&n_bad, "texture %#llx fmt %#x target %d: level %u layer %u has no CPU layout; uploaded as zeros",
                            (unsigned long long)e->pub.addr, d->format, d->target, lv, ly);
                memset(tmp ? tmp : dst, 0, raw);
            }
            if (agpu) {
                if (kinds && tmp) {
                    vk_astc_bc_scan(&sc, tmp, raw);   // stops at the first block that may carry alpha
                    memcpy(dst, tmp, raw);
                }
                ar[k] = (VkAstcRegion){.src = rg[k].bufferOffset, .w = w, .h = h, .slices = sl, .level = lv, .layer = ly};
            } else if (astc) {
                uint64_t a0 = perf_begin();
                for (uint32_t z = 0; z < sl; z++)
                    astc_decode_ldr_mt(tmp + (size_t)z * rb * rows, w, h, e->f.astc_bw, e->f.astc_bh, e->f.astc_srgb,
                                       dst + (size_t)z * w * h * 4);
                perf_end(PERF_ASTC, a0);
                rg[k].bufferRowLength = w, rg[k].bufferImageHeight = h;
            } else if (rgb) {
                expand_rgb(d->format, tmp, dst, (size_t)w * h * sl);
                rg[k].bufferRowLength = w, rg[k].bufferImageHeight = h;
            } else {
                rg[k].bufferRowLength = rb / (uint32_t)bpb * (uint32_t)bw, rg[k].bufferImageHeight = rows * (uint32_t)bh;
            }
            free(tmp);
        }
    if (kinds) {   // a remade image is uploaded whole below, every level and layer
        if (vk_astc_bc_choice(&e->pub, e->cflags, e->cusage, e->f.astc_srgb != 0, &sc, &e->alloc, &e->f.vk,
                              &e->f.astc_bc, &e->bc_settled)) astc_reformat_done(e, cb);
    }
    uint8_t *raw_copy = acheck ? malloc(total) : NULL;
    if (raw_copy) memcpy(raw_copy, stg, total);
    barrier(cb, ALL_RW, VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT);
    int checked = 0;
    if (agpu) {
        uint64_t a0 = perf_begin();
        checked = vk_astc_record(cb, sb, total, ar, (int)n, e->f.astc_bw, e->f.astc_bh, e->f.astc_srgb, e->f.astc_bc, e->pub.image,
                                 e->pub.aspect, rbuf);
        perf_end(PERF_ASTC, a0);
        if (!checked)
            log_limited(&n_undecoded, "ASTC texture %#llx (fmt %#x %ux%u) not decoded on the GPU: left as it was",
                        (unsigned long long)e->pub.addr, d->format, d->width, d->height);
    } else {
        vkCmdCopyBufferToImage(cb, sb, e->pub.image, VK_IMAGE_LAYOUT_GENERAL, n, rg);
    }
    barrier(cb, VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT, ALL_RW);
    vk_upload_end();
    if (acheck) {   // waits for the GPU
        vk_upload_flush(1);
        if (checked) {
            vmaInvalidateAllocation(vk_ctx()->vma, ralloc, 0, VK_WHOLE_SIZE);
            astc_check(e, raw_copy, ar, (int)n, rmap);
        }
        vmaDestroyBuffer(vk_ctx()->vma, rbuf, ralloc);
    }
    free(raw_copy);
    free(ar);
    free(rg);
    uint64_t dt = kern_now_ns() - u0;
    if (e->uploaded) {
        n_reuploads++, perf_count(PERF_CNT_TEX_REUP);
        ru_n++, ru_bytes += t->L.size, ru_ns += dt;
        if (e->wt_n) {
            ru_wt_n++, ru_wt_bytes += t->L.size, ru_wt_ns += dt;
            if (rt_trace & RT_TRACE_PERF)
                rt_log("perf: frame %llu: re-upload after %u WriteTexels: texture %#llx fmt %#x %ux%u, %.1f KiB, %.3f ms",
                       (unsigned long long)__atomic_load_n(&gfx_counters.frames, __ATOMIC_RELAXED), e->wt_n,
                       (unsigned long long)e->pub.addr, d->format, d->width, d->height, t->L.size / 1024.0, dt / 1e6);
        }
    } else {
        n_uploads++, perf_count(PERF_CNT_TEX_UP);
    }
    e->wt_n = 0;
    e->uploaded = 1;
    e->n_up++;
    perf_end(PERF_TEX, p0);
}

// Whether e's storage fills no 4 KiB page of its own, so the write tracking can only see writes to pages it shares.
static int fills_no_page(const Tex *e) {
    return ((e->pub.addr + e->t.L.size) & ~0xfffull) <= ((e->pub.addr + 0xfff) & ~0xfffull);
}

// A texture that fills no page keeps a copy of its storage bytes from when a GPU write to it was recorded
// (vk_texture_gpu_written), up to SNAP_MAX bytes; wb_exact (DKB_WB_EXACT, default on) enables it.
enum { SNAP_MAX = 4096 };
static int wb_exact = -1;
static volatile int32_t n_kept;

// vk_mem_changed over the pages wholly inside e's storage (all of its pages when it fills none): a neighbour that shares
// the first or last page does not count as a write to e. A texture that fills no page shares all of its pages, so
// there a page write counts only when e's own bytes differ from the copy taken at the GPU write. TotK's Purah Pad
// camera renders the ID, screen rect and depth of what is under the reticle into 4x4 targets of 512 bytes, two
// slots used in turn, and the CPU reads them a frame later. One slot's rect target shares its page with data the CPU
// writes every frame: without the copy its renders were never written back, the game read a zero rect every other
// frame and the target's name label blinked. DKB_WB_EXACT=0 restores the page-only decision.
static int storage_rewritten(const Tex *e, uint32_t since, uint32_t *now) {
    uint64_t lo = (e->pub.addr + 0xfff) & ~0xfffull, hi = (e->pub.addr + e->t.L.size) & ~0xfffull;
    if (hi <= lo) lo = e->pub.addr, hi = e->pub.addr + e->t.L.size;
    int ch = vk_mem_changed(lo, hi - lo, since, now);
    if (ch != 1 || !since || !e->snap || memcmp(e->snap, (const void *)(uintptr_t)e->pub.addr, e->t.L.size)) return ch;
    log_limited(&n_kept, "write-back of %#llx kept: fmt %#x %ux%u, %llu bytes; a neighbour wrote its page",
                (unsigned long long)e->pub.addr, e->t.d.format, e->t.d.width, e->t.d.height,
                (unsigned long long)e->t.L.size);
    return 0;
}

// ---- content hash for untracked storage (DKB_TEX_HASH, default on; =0 uploads again on every untracked check)
// Where the pages have no write watch (macOS: vk_mem_changed answers -1), a mirrored texture used to be deswizzled and
// uploaded again in every submission that bound it. On an M4 that grew to 17,000-20,000 re-uploads (about 3 GiB) per
// 60 frames a minute into play, and the frame rate fell to 8-11 fps (#116). Instead, the storage bytes are hashed just
// before each upload, and an untracked check uploads again only when the hash differs.
// Why a match is safe: a match is treated as a clean write-watch answer (ch == 0), which is what the tracked platforms
// do for a texture whose pages did not change. Most GPU writes into the image (vk_texture_gpu_written, alias_copy)
// make it GPU-owned for good, so it is never uploaded again. Two writers do not: storage-image stores
// (tex_info_full in vk_exec_draw.c only calls vk_texture_storage_bound_locked) and the MoltenVK upscaler blit
// (mvk_upscale_blit). Their results survive an unchanged-storage check exactly as they survive ch == 0 on Windows,
// where the old macOS path wiped them on every submission. The hash is taken before the copy, so a guest write racing
// the copy leaves the stored hash older than the image and costs one extra upload, never a missed one. The one miss
// is an ABA: the guest changes a block A to B while it is hashed, the copy reads B, then the guest writes A back, so
// the next check matches and the image keeps B. A write watch would catch that; the odds are small.
static int tex_hash = -1;

static inline uint64_t rotl64(uint64_t x, int r) { return x << r | x >> (64 - r); }

// Four independent multiply-rotate lanes over 32-byte blocks (the xxHash64 round), then the tail and a final mix:
// several GB/s, where the byte-wise FNV-1a manages about one. Equality detection only, not a stable format.
static uint64_t storage_hash(const Tex *e) {
    const uint8_t *p = (const uint8_t *)(uintptr_t)e->pub.addr;
    uint64_t n = e->t.L.size, i = 0;
    const uint64_t P1 = 0x9e3779b185ebca87ull, P2 = 0xc2b2ae3d27d4eb4full;
    uint64_t a = P1 + P2, b = P2, c = 0, d = 0 - P1;
    for (; i + 32 <= n; i += 32) {
        uint64_t w[4];
        memcpy(w, p + i, 32);
        a = rotl64(a + w[0] * P2, 31) * P1;
        b = rotl64(b + w[1] * P2, 31) * P1;
        c = rotl64(c + w[2] * P2, 31) * P1;
        d = rotl64(d + w[3] * P2, 31) * P1;
    }
    uint64_t h = rotl64(a, 1) + rotl64(b, 7) + rotl64(c, 12) + rotl64(d, 18) + n;
    for (; i < n; i++) h = rotl64(h ^ (p[i] * P1), 11) * P2;
    h ^= h >> 33, h *= P2, h ^= h >> 29, h *= P1, h ^= h >> 32;
    return h;
}

// Called with the page answer ch just before e would be uploaded. Untracked (-1): takes the storage hash for the upload
// that may follow and returns 1 when it equals the one taken before e's last upload (the upload is then skipped).
// Tracked: forgets the hash, since an upload made on a write-watch answer has none.
static int untracked_same(Tex *e, int ch) {
    if (tex_hash < 0) tex_hash = cfg_bool("DKB_TEX_HASH");
    if (ch != -1 || !tex_hash) { e->hashed = 0; return 0; }
    uint64_t h = storage_hash(e);
    int same = e->hashed && e->uploaded && h == e->chash;
    e->chash = h, e->hashed = 1;
    if (same) n_hash_kept++;
    return same;
}

// A mirrored texture is uploaded on first use and again when its storage pages carry a newer write generation.
static void make_fresh(Tex *e) {
    if (!e->pub.mirrored || e->pub.gpu_owned) return;
    if (vk_spec_helper()) { vk_spec_fail(VK_SPEC_TARGET); return; }   // the check and its upload are the replay thread's
    uint64_t size = e->t.L.size;
    if (!e->uploaded) {
        int ch = vk_mem_changed(e->pub.addr, size, 0, &e->wgen);   // resets the write bits before the storage is read
        untracked_same(e, ch);   // takes the hash for the next untracked check
        upload(e);
        return;
    }
    uint32_t now;
    int ch = vk_mem_changed(e->pub.addr, size, e->wgen, &now);
    e->wgen = now;
    e->last_ch = ch;
    if (ch && !untracked_same(e, ch)) upload(e);   // 1 written, -1 not tracked and the bytes changed: upload again
}

// make_fresh for draw bindings: the page check answers from this submission's write-watch snapshot (vk_memory.c
// vk_mem_changed_snap) instead of a system call per texture. A write the snapshot of the texture's region missed (made
// after it, during this replay) keeps its write-watch bit and is caught by the next submission's snapshot.
// 0: the helper thread (vk_spec.h) met a texture that needs an upload and left the entry as it was, for the replay
// thread to check again; an unchanged texture it checks as the replay thread would.
static int make_fresh_snap(Tex *e) {
    if (!e->pub.mirrored || e->pub.gpu_owned) return 1;
    int helper = vk_spec_helper();
    if (helper && !e->uploaded) return vk_spec_fail(VK_SPEC_UPLOAD), 0;
    uint32_t now;
    n_checks++;
    int ch = vk_mem_changed_snap(e->pub.addr, e->t.L.size, e->uploaded ? e->wgen : 0, submit_epoch, &now);
    if (helper && ch) return vk_spec_fail(VK_SPEC_UPLOAD), 0;
    e->wgen = now;
    if (!e->uploaded) { untracked_same(e, ch); upload(e); return 1; }
    e->last_ch = ch;
    if (ch && !untracked_same(e, ch)) upload(e);
    return 1;
}

// ---------------------------------------------------------------- aliases (DKB_TEX_ALIAS)
// Bytes per block and block size of the image's VkFormat (ASTC decodes to RGBA8, RGB expands to RGBA); 0 when the
// VkFormat substitutes another one of unknown size.
static int img_block(const Tex *e, int *bw, int *bh) {
    if (e->f.astc_bc) { *bw = *bh = 4; return e->f.astc_bc == 2 ? 8 : 16; }
    if (e->f.astc_bw) { *bw = *bh = 1; return 4; }
    int b = nvn_fmt_bpb(e->t.d.format, bw, bh);
    if (e->f.expand_rgb) { *bw = *bh = 1; return b / 3 * 4; }
    return e->f.vk == e->f.ideal ? b : 0;
}

// The new entry e can take src's content texel for texel: colour, one sample, the same shape and storage layout, and
// image formats of one block size.
static int alias_compatible(const Tex *e, const Tex *src) {
    const VkTexImage *p = &e->pub, *q = &src->pub;
    if (e->f.depth || e->f.stencil || src->f.depth || src->f.stencil || p->samples > 1 || q->samples > 1) return 0;
    if (p->type != q->type || p->width != q->width || p->height != q->height || p->depth != q->depth) return 0;
    if (e->t.L.size != src->t.L.size || nvn_tex_is_linear(&e->t.d) != nvn_tex_is_linear(&src->t.d)) return 0;
    int ew, eh, sw, sh, eb = img_block(e, &ew, &eh), sb = img_block(src, &sw, &sh);
    return eb && eb == sb && ew == sw && eh == sh;
}

// src holds content the storage bytes do not: the GPU wrote it and, for a mirrored texture, it was not written back
// and the CPU has not rewritten the storage since (the new entry's upload then reads the newer bytes).
static int alias_has_gpu_content(const Tex *src) {
    if (!src->pub.gpu_owned) return 0;
    if (!src->pub.mirrored) return 1;
    uint32_t now;
    return src->gpu_dirty && !storage_rewritten(src, src->gpu_gen, &now);
}

// Maxwell reads the same bytes through both descriptors: src's content goes into the new image e at the replay's
// current position, before any later command of the submission uses e. Through a buffer, since bound images share
// their memory and image copies may not overlap; e leaves UNDEFINED between the two halves, so its first transition
// cannot clobber src's bytes before they are read. 0 when no replay is recording (e is then not initialised yet).
static int alias_copy(Tex *e, const Tex *src) {
    int reopen;
    VkCommandBuffer cb = vk_exec_inline_begin(&reopen);
    if (!cb) return 0;
    int bw, bh, bpb = img_block(e, &bw, &bh);
    uint32_t levels = e->pub.levels < src->pub.levels ? e->pub.levels : src->pub.levels;
    uint32_t layers = e->pub.layers < src->pub.layers ? e->pub.layers : src->pub.layers, n = levels * layers, k = 0;
    VkBufferImageCopy *rg = calloc(n, sizeof *rg);
    if (!rg) rt_fatal("vk: out of memory for an alias copy");
    VkDeviceSize total = 0;
    for (uint32_t lv = 0; lv < levels; lv++)
        for (uint32_t ly = 0; ly < layers; ly++, k++) {
            uint32_t w = mip(e->pub.width, lv), h = mip(e->pub.height, lv), z = mip(e->pub.depth, lv);
            rg[k] = (VkBufferImageCopy){.bufferOffset = total, .imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, lv, ly, 1},
                                        .imageExtent = {w, h, z}};
            total += ((VkDeviceSize)(w + bw - 1) / bw * ((h + bh - 1) / bh) * z * bpb + 15) & ~15ull;
        }
    VkBuffer buf = vk_exec_inline_buffer(total);
    if (!buf) {
        free(rg);
        vk_exec_inline_end(reopen);
        return 0;
    }
    barrier(cb, ALL_RW, VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_READ_BIT);
    vkCmdCopyImageToBuffer(cb, src->pub.image, VK_IMAGE_LAYOUT_GENERAL, buf, n, rg);
    VkMemoryBarrier2 mb = {.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2, .srcStageMask = VK_PIPELINE_STAGE_2_COPY_BIT,
                           .srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT, .dstStageMask = VK_PIPELINE_STAGE_2_COPY_BIT,
                           .dstAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT};
    VkImageMemoryBarrier2 ib = {.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2, .srcStageMask = VK_PIPELINE_STAGE_2_COPY_BIT,
                                .dstStageMask = VK_PIPELINE_STAGE_2_COPY_BIT, .dstAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT,
                                .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED, .newLayout = VK_IMAGE_LAYOUT_GENERAL,
                                .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED, .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                                .image = e->pub.image,
                                .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, VK_REMAINING_MIP_LEVELS, 0, VK_REMAINING_ARRAY_LAYERS}};
    VkDependencyInfo di = {.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .memoryBarrierCount = 1, .pMemoryBarriers = &mb,
                           .imageMemoryBarrierCount = 1, .pImageMemoryBarriers = &ib};
    vkCmdPipelineBarrier2(cb, &di);
    vkCmdCopyBufferToImage(cb, buf, e->pub.image, VK_IMAGE_LAYOUT_GENERAL, n, rg);
    barrier(cb, VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT, ALL_RW);
    vk_exec_inline_end(reopen);
    free(rg);
    return 1;
}

// Compares every descriptor, layout, and storage field of tex_t that vk_texture.c uses, excluding magic, serial,
// unused bitfield padding, and struct padding.
static int tex_same_desc(const tex_t *a, const tex_t *b) {
    return a->mem == b->mem && a->pool == b->pool && a->off == b->off &&
           a->has_layout == b->has_layout && (!a->has_layout || !memcmp(a->layout, b->layout, sizeof a->layout)) &&
           a->d.target == b->d.target && a->d.format == b->d.format && a->d.flags == b->d.flags &&
           a->d.samples == b->d.samples && a->d.width == b->d.width && a->d.height == b->d.height &&
           a->d.depth == b->d.depth && a->d.levels == b->d.levels && a->d.stride == b->d.stride &&
           a->d.pkg_block_h == b->d.pkg_block_h && a->d.swizzle_r == b->d.swizzle_r &&
           a->d.swizzle_g == b->d.swizzle_g && a->d.swizzle_b == b->d.swizzle_b &&
           a->d.swizzle_a == b->d.swizzle_a &&
           a->L.size == b->L.size && a->L.layer_size == b->L.layer_size && a->L.align == b->L.align &&
           a->L.layers == b->L.layers && a->L.bpb == b->L.bpb && a->L.tileH == b->L.tileH &&
           a->L.tileD == b->L.tileD;
}

// 1 when taking back a released render target without waiting for held slices cannot disturb any held slice:
// the lookup is for a render target, the descriptor and storage are unchanged, and make_fresh will not upload over
// the image. Held slices still see the entry as released through live_seq / vk_texture_view. Caller holds tex_lock.
static int takeback_free(const Tex *e, const tex_t *t, const TexKey *k) {
    (void)k;
    if (takeback_mode < 0) takeback_mode = rt_knob("HOLD_TAKEBACK", "1");
    if (!RT_KNOB_ON(takeback_mode)) return 0;
    if (!target_lookup) { n_tb_not_target++; return 0; }
    if (!tex_same_desc(&e->t, t)) { n_tb_desc++; return 0; }
    if (e->pub.mirrored && !e->pub.gpu_owned) { n_tb_upload++; return 0; }
    return 1;
}

// Walks by_addr at k->addr when creating e: drops genuinely released entries unless tex_frozen, skips entries hidden
// from view_upto without destroying walk-live ones, and picks the best live GPU-content alias source (preferring
// same_but_swizzle). Caller holds tex_lock.
static Tex *entry_pick_alias(Tex *e, const TexKey *k, int *alias_out) {
    int alias = 0;
    Tex *src = NULL;
    for (Tex *p = nvn_hm_get(&by_addr, &k->addr), *nx; p; p = nx) {
        nx = p->next_at;
        if (tex_is_released(p)) {
            if (p->released && !tex_frozen) destroy_tex(p);   // else kept: walk-live (view_upto) or hold_barrier
            continue;
        }
        alias = 1;
        if (tex_alias && (!src || (same_but_swizzle(&p->key, k) && !same_but_swizzle(&src->key, k))) &&
            alias_compatible(e, p) && alias_has_gpu_content(p))
            src = p;
    }
    *alias_out = alias;
    return src;
}

static Tex *entry_of(const tex_t *t) {
    TexKey k;
    make_key(t, &k);
    Tex *e = nvn_hm_get(&by_key, &k);
    int skipped_hold = 0;
    if ((!e || e->released || !tex_same_desc(&e->t, t)) && vk_exec_held_pending()) {
        if (e && e->released && takeback_free(e, t, &k)) {
            if (!takeback_logged) {
                takeback_logged = 1;
                rt_log("vk: a render target was taken back without waiting for held slices (DKB_HOLD_TAKEBACK)");
            }
            n_takeback++;
            skipped_hold = 1;
        } else {
            if (!e) n_hold_new++;
            else if (e->released) n_hold_back++;
            else n_hold_desc++;
            hold_barrier();
            e = nvn_hm_get(&by_key, &k);   // a held slice may have made it meanwhile
        }
    }
    if (vk_spec_helper()) {
        // The helper thread only reads: an entry to create, to take back into use or to describe anew is the replay
        // thread's to change, at its own position in the submission.
        if (!e || tex_is_released(e) || !tex_same_desc(&e->t, t)) return vk_spec_fail(VK_SPEC_TEXTURE), NULL;
        return e;
    }
    if (!e) {
        if (tex_alias < 0) {
            tex_alias = cfg_bool("DKB_TEX_ALIAS");
            rt_log("vk: texture aliases: %s", tex_alias ? "a new image takes the live image's content" : "a new image starts empty");
        }
        uint64_t ph = perf_ph_begin();   // DKB_TRACE=perf: a part of the replay (perf.c ph_frame)
        e = create_tex(t, &k, tex_alias);
        perf_ph_end(PERF_PH_IMAGE, ph);
        if (!e) return NULL;
        perf_count(PERF_CNT_TEX_NEW);
        int alias = 0;
        Tex *src = entry_pick_alias(e, &k, &alias);
        if (alias) perf_count(PERF_CNT_TEX_ALIAS);
        if (tex_alias) {
            if (src && alias_copy(e, src)) {
                n_alias_copied++;
                if (e->pub.mirrored) {   // the content is src's GPU render, newer than the storage bytes
                    vk_mem_changed(e->pub.addr, e->t.L.size, 0, &e->wgen);
                    e->uploaded = 1;
                    e->pub.gpu_owned = 1;
                }
            } else {
                init_image(e, vk_upload_begin());
                vk_upload_end();
                if (alias) {
                    if (e->pub.mirrored) n_alias_upload++;
                    else n_alias_uninit++;
                }
            }
        }
        e->next_at = nvn_hm_get(&by_addr, &k.addr);
        nvn_hm_put(&by_addr, &k.addr, e);
        nvn_hm_put(&by_key, &k, e);
        tex_gen_bump(k.addr);
        vk_spec_world_changed();
    }
    // Reads e->released directly rather than tex_is_released: a held slice's slot_resolve only reaches entry_of when
    // by_key had no entry at all (e == NULL), and other callers run on the replay thread where view_upto is 0.
    if (e->released) {
        if (skipped_hold) {
            uint64_t seq = __atomic_add_fetch(&tex_tb_seq, 1, __ATOMIC_RELEASE);
            e->live_seq = seq;
            __atomic_store_n(&agen_tb[agen_idx(k.addr)], seq, __ATOMIC_RELEASE);
        } else {
            e->live_seq = 0;
        }
        e->released = 0, nreleased--, rel_unlink(e), tex_gen_bump(k.addr), vk_spec_world_changed();
    }
    if (!tex_same_desc(&e->t, t)) vk_spec_event(), e->t = *t;   // described anew: the helper leaves that to this thread
    return e;
}

// vk_dump: upload bookkeeping of an image vk_texture_get / vk_texture_by_id returned. pages_written: whether its
// storage pages were written since the last check (1, 0, -1 not tracked); the query leaves that check's state alone.
void vk_texture_debug(const VkTexImage *img, uint32_t *uploads, int *last_change, int *pages_written) {
    lock();
    const Tex *e = (const Tex *)img;   // pub is the first member
    uint32_t now;
    *uploads = e->n_up;
    *last_change = e->last_ch;
    *pages_written = e->pub.mirrored && e->uploaded ? vk_mem_changed(e->pub.addr, e->t.L.size, e->wgen, &now) : 0;
    unlock();
}

const VkTexImage *vk_texture_get(const tex_t *t) {
    if (!t || !t->mem) return NULL;
    lock();
    Tex *e = entry_of(t);
    if (e) make_fresh(e);
    unlock();
    return e ? &e->pub : NULL;
}

const VkTexImage *vk_texture_get_target(const tex_t *t) {
    if (!t || !t->mem) return NULL;
    lock();
    target_lookup = 1;
    Tex *e = entry_of(t);
    target_lookup = 0;
    if (e) make_fresh(e);
    unlock();
    return e ? &e->pub : NULL;
}

// Small render targets the CPU reads without NVN's invalidate (vk_texture_write_back_small); small_pending: one may be
// dirty. wb_limit is the largest target (bytes) that goes back when the CPU waits for a fence: DKB_WB_FENCE_LIMIT,
// read once. wb_trace: DKB_TRACE=gfx, read together with it.
enum { WB_SMALL_DEFAULT = 64 << 10 };
static int small_pending;
static uint64_t wb_limit = WB_SMALL_DEFAULT;
static int wb_trace;
static int wb_cfg_read;

static void wb_cfg_init(void) {
    if (wb_cfg_read) return;
    int v = cfg_int("DKB_WB_FENCE_LIMIT");
    wb_limit = v < 0 ? 0 : (uint64_t)v;
    wb_trace = (rt_trace & RT_TRACE_GFX) != 0;
    wb_cfg_read = 1;
    if (wb_limit != WB_SMALL_DEFAULT) rt_log("vk: fence write-back limit %llu bytes", (unsigned long long)wb_limit);
}

// The helper thread (vk_spec.h) ended a pass or cleared a target: 1 when marking t GPU-written changes nothing a part
// in flight could have read (the entry exists, is in use and the GPU owns it already), so the replay thread can do the
// marking later, when it takes the part (vk_texture_gpu_written_late).
int vk_texture_gpu_written_ready(const tex_t *t) {
    if (!t || !t->mem) return 1;
    TexKey k;
    make_key(t, &k);
    lock();
    const Tex *e = nvn_hm_get(&by_key, &k);
    int ok = e && !e->released && e->pub.gpu_owned;
    unlock();
    return ok;
}

static void gpu_written_entry(Tex *e);

// vk_texture_gpu_written for a write a helper part made. An entry that went meanwhile is left alone: making a new one
// here would upload its storage after the part that rendered into it. A released entry is still marked: with the
// replay on the submitting thread (DKB_REPLAY_ASYNC=0, the default), another game thread's nvnTextureFinalize or
// nvnTextureInitialize reaches vk_texture_release without waiting for the walk, so it can land between the helper's
// vk_texture_gpu_written_ready and the join. The part did render into the image, and tex_lock orders the release against this marking, so the entry
// ends as if the release had come right after the render: GPU-owned, its fence recorded and, when mirrored, on the
// write-back list.
void vk_texture_gpu_written_late(const tex_t *t) {
    if (!t || !t->mem) return;
    vk_exec_frame_written(t);
    TexKey k;
    make_key(t, &k);
    lock();
    Tex *e = nvn_hm_get(&by_key, &k);
    if (e && e->pub.gpu_owned) gpu_written_entry(e);
    unlock();
}

void vk_texture_gpu_written(const tex_t *t) {
    if (!t || !t->mem) return;
    vk_exec_frame_written(t);
    lock();
    Tex *e = entry_of(t);
    if (e) {
        make_fresh(e);   // a partial render keeps what the storage held before
        gpu_written_entry(e);
    }
    unlock();
}

static void gpu_written_entry(Tex *e) {
    {
        if (!e->pub.gpu_owned) hold_barrier(), vk_spec_world_changed();   // a helper part or a held slice may have checked or uploaded it as CPU-owned
        e->pub.gpu_owned = 1;
        uint64_t f = vk_exec_recording_fence();
        if (f > e->wr_fence) e->wr_fence = f;
        if (e->pub.mirrored) {
            e->gpu_dirty = 1;
            storage_rewritten(e, 0, &e->gpu_gen);   // CPU writes up to here are older than this render
            if (wb_exact < 0) wb_exact = cfg_bool("DKB_WB_EXACT");
            if (wb_exact && !e->snap && e->t.L.size <= SNAP_MAX && fills_no_page(e) && !(e->snap = malloc(SNAP_MAX)))
                rt_fatal("vk: out of memory for a texture's storage copy");
            if (e->snap) memcpy(e->snap, (const void *)(uintptr_t)e->pub.addr, e->t.L.size);
            e->gpu_seq = ++gpu_writes;
            e->gpu_fence = vk_exec_recording_fence();
            wb_cfg_init();
            if (e->t.L.size <= wb_limit) __atomic_store_n(&small_pending, 1, __ATOMIC_RELEASE);
            own_add(e);
        }
    }
}

void vk_texture_release(const tex_t *t) {
    if (!t || !t->mem) return;
    TexKey k;
    make_key(t, &k);
    lock_unfrozen();
    Tex *e = nvn_hm_get(&by_key, &k);
    if (e && !e->released) {
        e->released = 1;
        nreleased++;
        rel_append(e);
        tex_gen_bump(k.addr);
        sweep_released();
    }
    unlock();
}

void vk_texture_range_gone(uint64_t lo, uint64_t size, VmaAllocation alloc) {
    lock_unfrozen();
    Tex **list = malloc(sizeof *list * (size_t)(by_key.n + 1));
    int n = 0;
    for (uint32_t i = 0; i < by_key.cap; i++) {
        Tex *e = by_key.vals[i];
        if (e && ((e->key.addr >= lo && e->key.addr - lo < size) || (alloc && e->bound_to == alloc))) list[n++] = e;
    }
    for (int i = 0; i < n; i++) destroy_tex(list[i]);
    free(list);
    unlock();
}

// ---------------------------------------------------------------- descriptor slots
static int descriptor_key(const dpool_ref *pool, int id, uint32_t limit, VkDescKey *key) {
    if (!pool || !pool->addr || !pool->count || pool->count > limit || id < 0 || (uint32_t)id >= pool->count ||
        pool->addr % NVN_DESCRIPTOR_BYTES || pool->addr > UINT64_MAX - (uint64_t)pool->count * NVN_DESCRIPTOR_BYTES) return 0;
    return vk_mem_descriptor_key(pool->addr + (uint64_t)(uint32_t)id * NVN_DESCRIPTOR_BYTES, NVN_DESCRIPTOR_BYTES, key);
}

static uint64_t desc_bucket_id(const VkDescKey *k) { return k->storage ? k->storage | 1ull << 63 : k->offset >> DESC_BUCKET_SHIFT; }

// Texture lock held: d joins the bucket of its key.
static void desc_bucket_add(DescSlot *d) {
    uint64_t id = desc_bucket_id(&d->key);
    DescBucket *b = nvn_hm_get(&desc_buckets, &id);
    if (!b) {
        if (!(b = calloc(1, sizeof *b))) rt_fatal("vk: out of memory for a descriptor bucket");
        nvn_hm_put(&desc_buckets, &id, b);
    }
    if (b->n == b->cap) {
        b->cap = b->cap ? b->cap * 2 : 8;
        if (!(b->v = realloc(b->v, sizeof *b->v * b->cap))) rt_fatal("vk: out of memory for a descriptor bucket");
    }
    d->bpos = b->n;
    b->v[b->n++] = d;
}

// Texture lock held: d leaves its bucket (the last slot takes its place); an emptied bucket goes.
static void desc_bucket_del(DescSlot *d) {
    uint64_t id = desc_bucket_id(&d->key);
    DescBucket *b = nvn_hm_get(&desc_buckets, &id);
    if (!b || d->bpos >= b->n || b->v[d->bpos] != d) rt_fatal("vk: a descriptor slot is not in its bucket");
    DescSlot *last = b->v[--b->n];
    b->v[d->bpos] = last, last->bpos = d->bpos;
    if (!b->n) {
        nvn_hm_del(&desc_buckets, &id);
        free(b->v), free(b);
    }
}

// Texture lock held. Entries are addressed by their bytes, so wrappers and overlapping table views share updates.
static DescSlot *descriptor_slot(const dpool_ref *pool, int id, uint32_t limit, int create) {
    VkDescKey key;
    if (!descriptor_key(pool, id, limit, &key)) return NULL;
    DescSlot *d = nvn_hm_get(&descriptors, &key);
    if (!d && create) {
        d = calloc(1, sizeof *d);
        if (!d) rt_fatal("vk: out of memory for a descriptor");
        d->key = key;
        nvn_hm_put(&descriptors, &key, d);
        desc_bucket_add(d);
    }
    return d;
}

static void descriptor_registered(DescSlot *d, uint32_t kind) {
    // A sampler lookup answers from sampler slots only (vk_sampler_by_id_locked), so a texture registered over a slot
    // that held no sampler changes no sampler answer. Bananza registers texture descriptors all through a frame, and
    // bumping samp_gen with each one made every kept texture descriptor look its sampler up again (vk_exec_draw.c TD).
    // DKB_DESC_SAMP_GEN (0|1|ab, on by default; vk_exec_draw.c td_hash_on has its measure) bumps it for samplers
    // only; off, every registration bumps it.
    static int mode = -1;
    if (mode < 0) mode = rt_knob("DESC_SAMP_GEN", "1");
    int samplers = kind == DESC_SAMPLER || d->kind == DESC_SAMPLER;
    rgen_bump(d);   // before the slot changes: a token checked against the old generation is no longer taken
    VkDescKey key = d->key;   // the slot's identity in descriptors and desc_buckets outlives a registration
    uint32_t bpos = d->bpos;
    memset(d, 0, sizeof *d);
    d->key = key, d->bpos = bpos;
    if (!++reg_serial) ++reg_serial;
    d->serial = reg_serial, d->kind = kind;
    slots_gen++;   // a registration can replace bytes previously used by either kind
    if (samplers || !RT_KNOB_ON(mode)) samp_gen++;
}

void vk_texture_register(const dpool_ref *pool, int id, const tex_t *t, const view_t *v) {
    static volatile int32_t n_unbacked;
    if (!pool || id < 0 || id >= (1 << 20) || (uint32_t)id >= pool->count) rt_fatal("vk: texture slot %d out of pool range", id);
    lock_unfrozen();
    DescSlot *d = descriptor_slot(pool, id, 1u << 20, 1);
    if (!d) {
        log_limited(&n_unbacked, "texture descriptor slot %d has no mapped backing: not registered", id);
        unlock();
        return;
    }
    descriptor_registered(d, DESC_TEXTURE);
    TexSlot *s = &d->u.tex;
    s->t = *t;
    s->used = 1;
    s->ce = NULL;
    s->has_view = v != NULL;
    if (v) s->v = *v;
    else memset(&s->v, 0, sizeof s->v);
    unlock();
}

// The entry slot s resolves to, and the view and has_view a caller gets with it (the slot's, with the descriptor's
// swizzle when the entry is another descriptor at the same storage). NULL when the slot names no texture.
static Tex *slot_resolve(TexSlot *s, view_t *view, int *has_view) {
    *view = s->v;
    *has_view = s->has_view;
    TexKey k;
    make_key(&s->t, &k);
    Tex *e = nvn_hm_get(&by_key, &k);
    if (!e || tex_is_released(e)) {   // MNG hle_nvn.c: a finalized slot follows the live texture at its storage
        // Prefer the live entry that differs from the slot descriptor only in its swizzle: transient render targets
        // share storage, and the newest one at the address is usually another size. The map screen samples its
        // 2250x1080 map target through an (R,G,B,1) descriptor and followed a 960x60 target at the same address.
        Tex *own = e, *any = NULL;
        e = NULL;
        for (Tex *p = nvn_hm_get(&by_addr, &k.addr); p; p = p->next_at) {
            if (tex_is_released(p)) continue;
            if (!any) any = p;
            if (same_but_swizzle(&p->key, &k)) { e = p; break; }
        }
        if (!e) e = any ? any : own;
    }
    if (!e) e = s->t.mem ? entry_of(&s->t) : NULL;
    // A followed texture is another descriptor at the same storage: its image holds the content, but sampling takes the
    // slot descriptor's swizzle. The UI renders text into RGBA8 and samples it through a (A,A,A,A) descriptor; with the
    // render target's RGBA swizzle the text blur saw R = 1 everywhere and drew solid boxes behind tips and labels.
    if (e && !(s->has_view && s->v.set_swizzle)) {
        const nvn_texdesc *d = &s->t.d;
        uint8_t sw[4] = {(uint8_t)d->swizzle_r, (uint8_t)d->swizzle_g, (uint8_t)d->swizzle_b, (uint8_t)d->swizzle_a};
        if (!(sw[0] | sw[1] | sw[2] | sw[3]))   // descriptors built without nvnTextureBuilderSetDefaults
            sw[0] = NVN_TEXTURE_SWIZZLE_R, sw[1] = NVN_TEXTURE_SWIZZLE_G, sw[2] = NVN_TEXTURE_SWIZZLE_B,
            sw[3] = NVN_TEXTURE_SWIZZLE_A;
        if (memcmp(sw, e->pub.swz, 4)) {
            if (!s->has_view) memset(view, 0, sizeof *view);
            memcpy(view->swz, sw, 4);
            view->set_swizzle = 1;
            *has_view = 1;
        }
    }
    return e;
}

void vk_texture_lock(void) { lock(); }
void vk_texture_unlock(void) { unlock(); }
uint32_t vk_texture_slots_gen(void) { return __atomic_load_n(&slots_gen, __ATOMIC_ACQUIRE); }

uint64_t vk_texture_slot_token(const dpool_ref *pool, int id) { return vk_texture_slot_token_stamped(pool, id, NULL); }

uint64_t vk_texture_slot_token_stamped(const dpool_ref *pool, int id, VkSlotStamp *st) {
    // tex_lock is recursive: callers may already hold it, or may be checking a cache before acquiring it.
    lock();
    DescSlot *d = descriptor_slot(pool, id, 1u << 20, 0);
    int tex = d && d->kind == DESC_TEXTURE;
    uint32_t aidx = tex ? agen_idx((uintptr_t)d->u.tex.t.mem) : 0;
    int stale = tex && tb_bucket_stale(aidx);
    uint64_t token = tex && !stale ? (uint64_t)d->serial << 32 | __atomic_load_n(&agen[aidx], __ATOMIC_ACQUIRE) : 0;
    if (st) {
        *st = (VkSlotStamp){0};
        if (tex && !stale) st->serial = d->serial, st->ridx = rgen_idx(d), st->rgen = rgen[st->ridx], st->aidx = aidx, st->valid = 1;
    }
    unlock();
    return token;
}

uint64_t vk_texture_slot_token_again(const VkSlotStamp *st) {
    if (!st->valid || __atomic_load_n(&rgen[st->ridx], __ATOMIC_ACQUIRE) != st->rgen || tb_bucket_stale(st->aidx)) return 0;
    return (uint64_t)st->serial << 32 | __atomic_load_n(&agen[st->aidx], __ATOMIC_ACQUIRE);
}
uint32_t vk_sampler_gen(void) { return __atomic_load_n(&samp_gen, __ATOMIC_RELAXED); }

int vk_texture_slot_checked(uint32_t serial, uint32_t epoch) {
    return serial && __atomic_load_n(&chk[chk_idx(serial)], __ATOMIC_ACQUIRE) == ((uint64_t)serial << 32 | epoch);
}

const VkTexImage *vk_texture_by_id(const dpool_ref *pool, int id, view_t *view, int *has_view) {
    lock();
    const VkTexImage *r = vk_texture_by_id_locked(pool, id, view, has_view);
    unlock();
    return r;
}

const VkTexImage *vk_texture_by_id_locked(const dpool_ref *pool, int id, view_t *view, int *has_view) {
    DescSlot *d = descriptor_slot(pool, id, 1u << 20, 0);
    if (!d || d->kind != DESC_TEXTURE) return NULL;
    TexSlot *s = &d->u.tex;
    uint32_t aidx = agen_idx((uintptr_t)s->t.mem);
    if (tb_bucket_stale(aidx)) {
        view_t v;
        int hv;
        Tex *e = slot_resolve(s, &v, &hv);
        if (e && (!e->uploaded || e->checked != submit_epoch)) {
            if (!make_fresh_snap(e)) return NULL;
            e->checked = submit_epoch;
        }
        if (view) *view = has_view ? v : s->v;
        if (has_view) *has_view = view ? hv : s->has_view;
        return e ? &e->pub : NULL;
    }
    uint32_t g = agen[aidx];
    if (!s->ce || s->cgen != g) {   // resolved again: an entry at its address was created, dropped or released, or the
        view_t v;                   // slot registered (s->ce cleared); an empty result is not kept: image creation may
        int hv;                     // succeed later
        s->ce = slot_resolve(s, &v, &hv);   // entry_of may create an entry and bump g: g read before it
        s->cview = v, s->chas_view = (uint8_t)hv;
        s->cgen = g;
        s->cepoch = 0;
    }
    Tex *e = s->ce;
    // Bindings of one submit share one check, answered from the submit's write-watch snapshot (guest writes during a
    // replay race the GPU read on hardware too). After one check an entry is either uploaded or never uploads (not
    // mirrored, GPU-owned or no CPU layout), so a slot that checked its entry in this submit has nothing left to do.
    // DKB_TEX_FRAME_EPOCH=1 (from evolis-game's low-spec fork; off by default): an entry that is already uploaded is
    // checked once per presented frame, not once per submit (the epoch is the frame count, with the top bit set so it
    // never equals a submit epoch). A guest write to a texture after its first check in a frame shows a frame later.
    static int frame_ep = -1;
    if (frame_ep < 0) frame_ep = cfg_bool("DKB_TEX_FRAME_EPOCH");
    uint32_t ep = frame_ep && e && e->uploaded
                      ? (uint32_t)((__atomic_load_n(&gfx_counters.frames, __ATOMIC_RELAXED) + 1u) | 0x80000000u)
                      : submit_epoch;
    if (e && s->cepoch != ep) {
        if (!e->uploaded || e->checked != ep) {
            if (!make_fresh_snap(e)) return NULL;   // the helper gave up: the replay thread checks the entry itself
            e->checked = ep;
        }
        s->cepoch = ep;
        __atomic_store_n(&chk[chk_idx(d->serial)], (uint64_t)d->serial << 32 | submit_epoch, __ATOMIC_RELEASE);
    } else if (e && ep != submit_epoch) {   // frame-checked: the slice threads' memos still see it as checked in this submit
        __atomic_store_n(&chk[chk_idx(d->serial)], (uint64_t)d->serial << 32 | submit_epoch, __ATOMIC_RELEASE);
    }
    if (view) *view = has_view ? s->cview : s->v;
    if (has_view) *has_view = view ? s->chas_view : s->has_view;
    return e ? &e->pub : NULL;
}

// What vk_texture_by_id_locked would answer from the slot's kept resolution, without resolving, creating or checking
// anything. For vk_exec.c vk_exec_lookahead, which looks at slots ahead of the replay: an entry it created or uploaded
// there would come before the GPU writes the replay records meanwhile. Without a kept resolution that still holds (a
// slot registered since its last draw, as most are in a chain of passes made anew each frame) it returns NULL with
// *target the NVN target of the registered descriptor and the slot's own view; *target is -1 when the slot holds no
// texture.
const VkTexImage *vk_texture_peek_by_id_locked(const dpool_ref *pool, int id, view_t *view, int *has_view, int *target) {
    *target = -1;
    DescSlot *d = descriptor_slot(pool, id, 1u << 20, 0);
    if (!d || d->kind != DESC_TEXTURE) return NULL;
    TexSlot *s = &d->u.tex;
    if (!s->ce || s->cgen != agen[agen_idx((uintptr_t)s->t.mem)]) {
        *view = s->v, *has_view = s->has_view, *target = s->t.d.target;
        return NULL;
    }
    *view = s->cview, *has_view = s->chas_view;
    return &s->ce->pub;
}

// vk_dump: the swizzle selectors of the descriptor registered in slot id; 0 when the slot is empty.
int vk_texture_slot_swz(const dpool_ref *pool, int id, uint8_t swz[4]) {
    lock();
    DescSlot *s = descriptor_slot(pool, id, 1u << 20, 0);
    int ok = s && s->kind == DESC_TEXTURE;
    if (ok) {
        const nvn_texdesc *d = &s->u.tex.t.d;
        swz[0] = (uint8_t)d->swizzle_r, swz[1] = (uint8_t)d->swizzle_g, swz[2] = (uint8_t)d->swizzle_b;
        swz[3] = (uint8_t)d->swizzle_a;
    }
    unlock();
    return ok;
}

uint32_t vk_texture_epoch(void) { return __atomic_load_n(&submit_epoch, __ATOMIC_RELAXED); }

void vk_texture_new_submit(void) {
    lock();
    if (!++submit_epoch) submit_epoch = 1;
    sweep_pressure();
    static uint64_t log_at;
    uint64_t f = __atomic_load_n(&gfx_counters.frames, __ATOMIC_RELAXED) / 60;
    if ((rt_trace & RT_TRACE_PERF) && f != log_at && tex_alias > 0) {
        log_at = f;
        rt_log("perf: frame %llu: texture aliases: content copied %llu, filled from storage %llu, left uninitialised %llu",
               (unsigned long long)f * 60, (unsigned long long)n_alias_copied, (unsigned long long)n_alias_upload,
               (unsigned long long)n_alias_uninit);
        n_alias_copied = n_alias_upload = n_alias_uninit = 0;
        rt_log("perf: frame %llu: texture re-uploads %llu (%.1f MiB, %.2f ms), after WriteTexels %llu (%.1f MiB, %.2f ms); "
               "untracked and unchanged, kept %llu",
               (unsigned long long)f * 60, (unsigned long long)ru_n, ru_bytes / 1048576.0, ru_ns / 1e6,
               (unsigned long long)ru_wt_n, ru_wt_bytes / 1048576.0, ru_wt_ns / 1e6, (unsigned long long)n_hash_kept);
        ru_n = ru_bytes = ru_ns = ru_wt_n = ru_wt_bytes = ru_wt_ns = n_hash_kept = 0;
        uint64_t ck, calls, untr;
        vk_mem_snap_stats(&ck, &calls, &untr);
        holds_log(f * 60);
        rt_log("perf: frame %llu: binding storage checks %llu (texture %llu), write-watch snapshot queries %llu, untracked %llu",
               (unsigned long long)f * 60, (unsigned long long)ck, (unsigned long long)n_checks, (unsigned long long)calls,
               (unsigned long long)untr);
        n_checks = 0;
        rt_log("perf: frame %llu: released textures kept %d, dropped under VRAM pressure %llu; "
               "held waits: new %llu, back %llu, desc %llu; takeback skipped %llu "
               "(declined: target %llu, desc %llu, upload %llu)",
               (unsigned long long)f * 60, nreleased, (unsigned long long)n_pressure_drops,
               (unsigned long long)n_hold_new, (unsigned long long)n_hold_back, (unsigned long long)n_hold_desc,
               (unsigned long long)n_takeback, (unsigned long long)n_tb_not_target, (unsigned long long)n_tb_desc,
               (unsigned long long)n_tb_upload);
        n_pressure_drops = 0;
        n_hold_new = n_hold_back = n_hold_desc = 0;
        n_takeback = n_tb_not_target = n_tb_desc = n_tb_upload = 0;
    }
    unlock();
}

// ---------------------------------------------------------------- texel reads and writes
typedef struct { unsigned level, layer0; int nz, is3d, bw, bh, bpb; size_t wb, hb, row, img, x0, y0; } Region;

static int region_of(const tex_t *t, const view_t *v, const NVNcopyRegion *r, uint64_t row, uint64_t img, Region *g) {
    g->bpb = nvn_fmt_bpb(t->d.format, &g->bw, &g->bh);
    if (!g->bpb || r->width <= 0 || r->height <= 0 || r->depth < 0 || r->xoffset < 0 || r->yoffset < 0 || r->zoffset < 0 ||
        r->xoffset % g->bw || r->yoffset % g->bh)
        return 0;
    g->level = v && v->set_levels ? v->base_level : 0;
    g->layer0 = v && v->set_layers ? v->min_layer : 0;
    g->nz = r->depth ? r->depth : 1;
    g->is3d = t->d.target == NVN_TEXTURE_TARGET_3D;
    g->wb = (size_t)((r->width + g->bw - 1) / g->bw) * (size_t)g->bpb;
    g->hb = (size_t)(r->height + g->bh - 1) / (size_t)g->bh;
    g->row = row ? row : g->wb;
    g->img = img ? img : g->row * g->hb;
    g->x0 = (size_t)(r->xoffset / g->bw) * (size_t)g->bpb;
    g->y0 = (size_t)(r->yoffset / g->bh);
    return 1;
}

// Pool bytes <-> caller rows of the region alone (nvn_texels_box). MacNativeGames' nvn_mtl.m goes through a
// linear copy of the whole level; for a small region of a large texture that cost tens of milliseconds while the guest
// thread held its virtual core and the caller the texture lock (monsters2 replay, frames 765-790).
static int storage_texels(const tex_t *t, const Region *g, const NVNcopyRegion *r, uint8_t *mem, int write) {
    for (int z = 0; z < g->nz; z++) {
        unsigned layer = g->is3d ? 0 : g->layer0 + (unsigned)r->zoffset + (unsigned)z;
        uint32_t slice = g->is3d ? (uint32_t)(r->zoffset + z) : 0;
        if (nvn_texels_box(&t->d, g->level, layer, (uint32_t)g->x0, (uint32_t)g->y0, slice, (uint32_t)g->wb,
                           (uint32_t)g->hb, t->mem, mem + (size_t)z * g->img, g->row, !write))
            return 0;
    }
    return 1;
}

static int read_aspect(const Tex *e, VkImageAspectFlags *a) {
    if (!e->f.depth && !e->f.stencil) { *a = VK_IMAGE_ASPECT_COLOR_BIT; return 1; }
    switch (e->t.d.format) {   // packed depth-stencil storage has no single-aspect copy
    case 0x31: *a = VK_IMAGE_ASPECT_STENCIL_BIT; return 1;
    case 0x32: case 0x34: *a = VK_IMAGE_ASPECT_DEPTH_BIT; return 1;
    default: return 0;
    }
}

// Image <-> caller rows through a staging buffer; the GPU copy is waited for.
static int image_texels(Tex *e, const Region *g, const NVNcopyRegion *r, uint8_t *mem, int write) {
    static volatile int32_t n_astc, n_ds;
    VkCtx *c = vk_ctx();
    VkImageAspectFlags aspect;
    // texels that may carry alpha: not into a BC1 image; when it cannot be made BC3 the write is skipped instead
    if (write && e->f.astc_bc == 2 && !vk_texture_astc_bc3(&e->pub)) return 0;
    if (e->f.astc_bw && !write) {
        log_limited(&n_astc, "ReadTexels of ASTC texture %#llx: the image holds decoded RGBA8; zeros returned",
                    (unsigned long long)e->pub.addr);
        return 0;
    }
    if (!read_aspect(e, &aspect)) {
        log_limited(&n_ds, "texels of packed depth-stencil format %#x are not copied", e->t.d.format);
        return 0;
    }
    if (g->level >= e->pub.levels) return 0;
    uint32_t w = (uint32_t)r->width, h = (uint32_t)r->height;
    int rgb = e->f.expand_rgb, astc = e->f.astc_bw != 0, agpu = astc && write && vk_astc_gpu();
    size_t texels = (size_t)w * h, ib = agpu ? 0 : astc ? 4 : rgb ? (size_t)g->bpb / 3 * 4 : 0;
    size_t slice = ib ? texels * ib : g->wb * g->hb;   // agpu: the raw blocks, decoded by vk_astc_record
    VkBuffer sb;
    VmaAllocation sa;
    uint8_t *stg = vk_staging(slice * (size_t)g->nz, &sb, &sa);
    VkBufferImageCopy *rg = calloc((size_t)g->nz, sizeof *rg);
    for (int z = 0; z < g->nz; z++) {
        uint8_t *s = stg + slice * (size_t)z;
        const uint8_t *m = mem + (size_t)z * g->img;
        if (write) {
            if (agpu) {
                for (size_t y = 0; y < g->hb; y++) memcpy(s + y * g->wb, m + y * g->row, g->wb);
            } else if (astc) {
                uint8_t *tight = malloc(g->wb * g->hb);
                for (size_t y = 0; y < g->hb; y++) memcpy(tight + y * g->wb, m + y * g->row, g->wb);
                uint64_t a0 = perf_begin();
                astc_decode_ldr_mt(tight, w, h, e->f.astc_bw, e->f.astc_bh, e->f.astc_srgb, s);
                perf_end(PERF_ASTC, a0);
                free(tight);
            } else if (rgb) {
                for (size_t y = 0; y < g->hb; y++) expand_rgb(e->t.d.format, m + y * g->row, s + y * w * ib, w);
            } else {
                for (size_t y = 0; y < g->hb; y++) memcpy(s + y * g->wb, m + y * g->row, g->wb);
            }
        }
        rg[z] = (VkBufferImageCopy){.bufferOffset = slice * (size_t)z,
                                    .imageSubresource = {aspect, g->level, g->is3d ? 0 : g->layer0 + (uint32_t)r->zoffset + (uint32_t)z, 1},
                                    .imageOffset = {r->xoffset, r->yoffset, g->is3d ? r->zoffset + z : 0},
                                    .imageExtent = {w, h, 1}};
    }
    VkCommandBuffer cb = vk_upload_begin();
    if (write) {
        vmaFlushAllocation(c->vma, sa, 0, VK_WHOLE_SIZE);
        barrier(cb, ALL_RW, VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT);
        int done = 0;
        // A BC3 image takes whole 4x4 blocks, or a part that ends on the mip's edge; a region of a 5x5 or 6x6 footprint
        // may end inside a block (vk_astc_record checks the start corner).
        uint32_t mw = e->t.d.width >> g->level, mh = e->t.d.height >> g->level;
        int bc_cut = e->f.astc_bc && (((w & 3) && (uint32_t)r->xoffset + w != (mw ? mw : 1)) ||
                                      ((h & 3) && (uint32_t)r->yoffset + h != (mh ? mh : 1)));
        if (agpu && !bc_cut) {   // bc_cut: nothing recorded, logged below as not decoded
            VkAstcRegion *ar = calloc((size_t)g->nz, sizeof *ar);
            for (int z = 0; z < g->nz; z++)
                ar[z] = (VkAstcRegion){.src = slice * (size_t)z, .w = w, .h = h, .slices = 1, .level = rg[z].imageSubresource.mipLevel,
                                       .layer = rg[z].imageSubresource.baseArrayLayer, .offset = rg[z].imageOffset};
            uint64_t a0 = perf_begin();
            done = vk_astc_record(cb, sb, slice * (size_t)g->nz, ar, g->nz, e->f.astc_bw, e->f.astc_bh, e->f.astc_srgb, e->f.astc_bc,
                                  e->pub.image, aspect, VK_NULL_HANDLE);
            perf_end(PERF_ASTC, a0);
            free(ar);
        }
        if (!agpu) vkCmdCopyBufferToImage(cb, sb, e->pub.image, VK_IMAGE_LAYOUT_GENERAL, (uint32_t)g->nz, rg);
        else if (!done) log_limited(&n_astc, "WriteTexels of ASTC texture %#llx not decoded on the GPU: left as it was",
                                    (unsigned long long)e->pub.addr);
        barrier(cb, VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT, ALL_RW);
    } else {
        barrier(cb, ALL_RW, VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_READ_BIT);
        vkCmdCopyImageToBuffer(cb, e->pub.image, VK_IMAGE_LAYOUT_GENERAL, sb, (uint32_t)g->nz, rg);
        barrier(cb, VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_2_HOST_BIT,
                VK_ACCESS_2_HOST_READ_BIT);
    }
    vk_upload_end();
    vk_upload_flush(1);
    if (!write) {
        vmaInvalidateAllocation(c->vma, sa, 0, VK_WHOLE_SIZE);
        for (int z = 0; z < g->nz; z++) {
            const uint8_t *s = stg + slice * (size_t)z;
            uint8_t *m = mem + (size_t)z * g->img;
            for (size_t y = 0; y < g->hb; y++) {
                if (rgb) shrink_rgb(e->t.d.format, s + y * w * ib, m + y * g->row, w);
                else memcpy(m + y * g->row, s + y * g->wb, g->wb);
            }
        }
    }
    free(rg);
    vmaDestroyBuffer(c->vma, sb, sa);
    return 1;
}

static void zero_rows(const Region *g, uint8_t *dst) {
    for (int z = 0; z < g->nz; z++)
        for (size_t y = 0; y < g->hb; y++) memset(dst + (size_t)z * g->img + y * g->row, 0, g->wb);
}

int vk_texture_read_image(const tex_t *t, const view_t *v, const NVNcopyRegion *r, uint8_t *dst, uint64_t row, uint64_t img) {
    Region g;
    if (!t || !region_of(t, v, r, row, img, &g)) return 0;
    lock();
    Tex *e = entry_of(t);
    int ok = 0;
    if (e) {
        make_fresh(e);
        ok = image_texels(e, &g, r, dst, 0);
    }
    unlock();
    if (!ok) zero_rows(&g, dst);
    return ok;
}

// ReadTexels: the pool bytes are the content of a mirrored texture the GPU has not rendered into; every other texture
// is read back from its image.
void vk_read_texels(const tex_t *t, const view_t *v, const NVNcopyRegion *r, uint8_t *dst, uint64_t row, uint64_t img) {
    static volatile int32_t n_bad;
    Region g;
    if (!region_of(t, v, r, row, img, &g)) {
        log_limited(&n_bad, "ReadTexels: invalid region %d,%d,%d %dx%dx%d (format %#x)", r->xoffset, r->yoffset,
                    r->zoffset, r->width, r->height, r->depth, t->d.format);
        return;
    }
    lock();
    Tex *e = entry_of(t);
    int ok = 0;
    if (e && e->pub.mirrored && !e->pub.gpu_owned) ok = storage_texels(t, &g, r, dst, 0);
    else if (e) {
        make_fresh(e);
        ok = image_texels(e, &g, r, dst, 0);
    }
    unlock();
    if (!ok) zero_rows(&g, dst);
}

// WriteTexels: a mirrored texture gets the texels in its pool bytes (and in its image once the GPU owns it); every
// other texture in its image.
void vk_write_texels(const tex_t *t, const view_t *v, const NVNcopyRegion *r, const uint8_t *src, uint64_t row, uint64_t img) {
    static volatile int32_t n_bad;
    Region g;
    if (!region_of(t, v, r, row, img, &g) || (v && v->set_format && v->format != t->d.format)) {
        log_limited(&n_bad, "WriteTexels: invalid region %d,%d,%d %dx%dx%d or view format (format %#x)", r->xoffset,
                    r->yoffset, r->zoffset, r->width, r->height, r->depth, t->d.format);
        return;
    }
    lock();
    Tex *e = entry_of(t);
    if (e && e->pub.mirrored) {
        if (!storage_texels(t, &g, r, (uint8_t *)src, 1))
            log_limited(&n_bad, "WriteTexels: region outside level %u of texture %#llx", g.level, (unsigned long long)e->pub.addr);
        vk_guest_written((uintptr_t)t->mem, t->L.size);
        if (e->pub.gpu_owned) image_texels(e, &g, r, (uint8_t *)src, 1);
        else if (e->uploaded) e->wt_n++;
    } else if (e) {
        image_texels(e, &g, r, (uint8_t *)src, 1);
    }
    unlock();
}

// ---------------------------------------------------------------- CPU reads of GPU-written storage
// A mirrored texture the GPU rendered into holds its texels in its image only; its storage keeps what the CPU last put
// there. The game may still read that storage with the CPU: TotK moves its generated grass maps between pools with
// memcpy once the GPU is done, and the copy then carried zeros. Such a read writes the image back first.
static void write_back(Tex *e) {
    const nvn_texdesc *d = &e->t.d;
    int linear = nvn_tex_is_linear(d), is3d = d->target == NVN_TEXTURE_TARGET_3D;
    uint32_t levels = linear ? 1 : e->pub.levels, layers = linear || is3d ? 1 : e->pub.layers;
    for (uint32_t lv = 0; lv < levels; lv++)
        for (uint32_t ly = 0; ly < layers; ly++) {
            view_t v = {.set_levels = 1, .set_layers = 1, .base_level = (uint8_t)lv, .min_layer = (uint16_t)ly};
            NVNcopyRegion r = {.width = (int)mip(d->width, lv),
                               .height = d->target == 0 || d->target == 3 ? 1 : (int)mip(d->height, lv),
                               .depth = is3d ? (int)mip(d->depth, lv) : 1};
            Region g;
            if (!region_of(&e->t, &v, &r, 0, 0, &g)) continue;
            uint8_t *buf = malloc(g.img * (size_t)g.nz);
            if (!buf) rt_fatal("vk: out of memory for a texture write-back");
            if (image_texels(e, &g, &r, buf, 0)) storage_texels(&e->t, &g, &r, buf, 1);
            free(buf);
        }
    // The copy followed every submitted part. A render recorded into the submission still being recorded is not among
    // them, so the storage did not get it: the texture stays GPU-dirty for a later read (as wb_record's tag). The
    // write just made counts as a CPU write to the write watch, so the texture takes it as its own (generation and
    // snapshot, as vk_texture_wb_poll does for a late render); else the next read would drop the render as rewritten.
    if (e->gpu_fence <= vk_sync_issued()) e->gpu_dirty = 0;
    else {
        uint32_t g2;
        storage_rewritten(e, 0, &g2);
        e->gpu_gen = g2;
        if (e->snap) memcpy(e->snap, (const void *)(uintptr_t)e->pub.addr, e->t.L.size);
    }
}

// Mirrored textures overlapping [addr, addr+size) that the GPU wrote since their last write-back.
static int owned_dirty(uint64_t addr, uint64_t size, Tex **hit) {
    int n = 0;
    for (int i = owned_lower(addr > max_owned ? addr - max_owned : 0); i < nowned && owned[i]->pub.addr < addr + size; i++) {
        Tex *e = owned[i];
        if (__atomic_load_n(&e->gpu_dirty, __ATOMIC_RELAXED) && e->pub.addr + e->t.L.size > addr) {
            if (!hit) return 1;
            hit[n++] = e;
        }
    }
    return n;
}

// A storage image may be written by the shaders of the submission being recorded (texture lock held, vk_exec_draw.c
// tex_info). Its storage is not marked GPU-owned: only the write fence for ReadTexels.
void vk_texture_storage_bound_locked(const VkTexImage *img) {
    Tex *e = (Tex *)img;   // pub is the first member
    uint64_t f = vk_exec_recording_fence();
    if (f > e->wr_fence) e->wr_fence = f;
}

uint64_t vk_texture_last_write(const tex_t *t) {
    lock();
    Tex *e = entry_of(t);
    uint64_t f = e ? e->wr_fence : 0;
    unlock();
    return f;
}

size_t vk_texture_texel_span(const tex_t *t, const view_t *v, const NVNcopyRegion *r, uint64_t row, uint64_t img) {
    Region g;
    if (!region_of(t, v, r, row, img, &g)) return 0;
    return (size_t)(g.nz - 1) * g.img + (g.hb - 1) * g.row + g.wb;
}

int vk_texture_cpu_stale(uint64_t addr, uint64_t size) {
    if (!size || !__atomic_load_n(&nowned, __ATOMIC_ACQUIRE)) return 0;
    plat_mutex_lock_shared(&owned_lock);
    int dirty = owned_dirty(addr, size, NULL);
    plat_mutex_unlock_shared(&owned_lock);
    return dirty;
}

// The newest submission recorded to write a GPU-written mirrored texture overlapping [addr, addr+size); 0: none.
uint64_t vk_texture_dirty_fence(uint64_t addr, uint64_t size) {
    if (!size || !__atomic_load_n(&nowned, __ATOMIC_ACQUIRE)) return 0;
    lock();
    uint64_t f = 0;
    for (int i = owned_lower(addr > max_owned ? addr - max_owned : 0); i < nowned && owned[i]->pub.addr < addr + size; i++) {
        const Tex *e = owned[i];
        if (!e->gpu_dirty || e->pub.addr + e->t.L.size <= addr) continue;
        if (e->gpu_fence > f) f = e->gpu_fence;
        if (e->wr_fence > f) f = e->wr_fence;
    }
    unlock();
    return f;
}

// The image is the newest content only while nothing wrote the storage since the GPU render: TotK finalizes grass maps,
// reuses their storage for new data and memcpys that data on, and writing the old image back first handed the copy
// a stale map or stale resource bytes (wrong textures in the distance). Every hit is checked before any is written
// back, since a write-back is itself a CPU write to storage another hit may share; the hits then go back oldest render
// first, so where two descriptors share storage the newer render wins.
static uint64_t wb_copies(Tex **hit, int k);
static int wb_all_queueable(Tex **hit, int k);
static void wb_land(uint64_t seq);
static void ahead_note(uint64_t addr, uint64_t size);

void vk_texture_write_back(uint64_t addr, uint64_t size) {
    lock();
    Tex **hit = malloc(sizeof *hit * (size_t)(nowned + 1));
    if (!hit) rt_fatal("vk: out of memory for a texture write-back");
    int n = owned_dirty(addr, size, hit), k = 0;   // owned[] cannot change while tex_lock is held
    for (int i = 0; i < n; i++) {
        uint32_t now;
        if (storage_rewritten(hit[i], hit[i]->gpu_gen, &now) == 1) hit[i]->gpu_dirty = 0;
        else hit[k++] = hit[i];
    }
    for (int i = 1; i < k; i++)
        for (int j = i; j > 0 && hit[j - 1]->gpu_seq > hit[j]->gpu_seq; j--) {
            Tex *x = hit[j];
            hit[j] = hit[j - 1], hit[j - 1] = x;
        }
    if (k) ahead_note(addr, size);
    uint64_t queued = wb_copies(hit, k);
    for (int i = k; i < n; i++) perf_count(PERF_CNT_WB_SKIP);
    free(hit);
    unlock();
    if (queued) wb_land(queued);
}

// ---- asynchronous write-back (DKB_WB_ASYNC, on by default; 0: the replay waits as before)
// A deferred guest read (DKB_NX2_READ_NOWAIT, opt-in) queues a write-back on the replay thread, or with the replay on
// the submitting thread from the reading thread or the submitting thread (vk_backend.c nowait_sync); no other read
// comes here. Done there with vk_texture_write_back, the replay waited for the GPU to finish all the work queued so far
// (the upload batch is behind it), about a fifth of the replay thread in a dense Bananza area, where the replay is
// the critical path. Instead the copy image -> staging is recorded and submitted without waiting, and the staging
// bytes go to the storage at a later vk_texture_wb_poll, once that batch has completed: the GPU's write lands when
// the GPU gets there, as on the console. gpu_dirty stays set until then: a synchronous read meanwhile still writes
// the image back itself, and the late copy then sees that write and leaves the storage alone.
// The read that queued the copy is not affected: it went on without the GPU's bytes either way. Later CPU accesses
// are: the waited copy landed before the replay took the next submission, the late one lands up to a GPU batch
// later. A CPU write to the storage in that longer window (storage_rewritten at completion) keeps the CPU's bytes and
// drops the copy, so that render's texels never reach the storage, where the waited copy would have landed first.
// Measured on the Bananza route (RTX 3050 laptop, GPU-bound): no FPS gain beyond run-to-run noise, and 30-45% of the
// late copies dropped that way. That run predates the snap refresh in vk_texture_wb_poll, which stops a landing
// from making the next render's copy look rewritten; it was not measured again. In Canyon Layer (Ryzen 7 5700X3D,
// RTX 3060 Ti, replay-bound), in-launch A/B (DKB_AB=4, two launches, world 45-95 s): the frame interval 1.2 and
// 1.8 ms shorter, the replay 0.3 and 0.7 ms shorter, and none of 2,000 late copies dropped.
typedef struct {
    Tex *e;                       // NULL once the entry was destroyed (wb_async_forget)
    Region g;
    NVNcopyRegion r;
    VkBuffer sb;
    VmaAllocation sa;
    uint8_t *stg;
    size_t slice, ib;
    uint32_t gen;                 // e->gpu_gen when recorded: CPU writes after it keep the storage
    uint64_t gseq, seq;           // e->gpu_seq when recorded; upload batch holding the copy (vk_upload_seq)
    int keep;                     // vk_texture_wb_poll's decision for a completed copy: the CPU rewrote the storage
} WbPend;
static WbPend *wbp;
static int nwbp, cwbp;
static int wb_async = -1;
static uint64_t wb_async_n, wb_async_done, wb_async_kept, wb_async_dup;

static void wb_async_forget(const Tex *e) {
    for (int i = 0; i < nwbp; i++)
        if (wbp[i].e == e) wbp[i].e = NULL;
}

// Records the copy of one region of e into the open upload batch; 0 when the region cannot go this way.
static int wb_record(Tex *e, const Region *g, const NVNcopyRegion *r, WbPend *p) {
    VkImageAspectFlags aspect;
    if (e->f.astc_bw || !read_aspect(e, &aspect) || g->level >= e->pub.levels) return 0;
    uint32_t w = (uint32_t)r->width, h = (uint32_t)r->height;
    size_t ib = e->f.expand_rgb ? (size_t)g->bpb / 3 * 4 : 0;
    size_t slice = ib ? (size_t)w * h * ib : g->wb * g->hb;
    VkBuffer sb;
    VmaAllocation sa;
    uint8_t *stg = vk_staging(slice * (size_t)g->nz, &sb, &sa);
    VkBufferImageCopy *rg = calloc((size_t)g->nz, sizeof *rg);
    if (!rg) rt_fatal("vk: out of memory for a texture write-back");
    for (int z = 0; z < g->nz; z++)
        rg[z] = (VkBufferImageCopy){.bufferOffset = slice * (size_t)z,
                                    .imageSubresource = {aspect, g->level, g->is3d ? 0 : g->layer0 + (uint32_t)r->zoffset + (uint32_t)z, 1},
                                    .imageOffset = {r->xoffset, r->yoffset, g->is3d ? r->zoffset + z : 0},
                                    .imageExtent = {w, h, 1}};
    VkCommandBuffer cb = vk_upload_begin();
    barrier(cb, ALL_RW, VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_READ_BIT);
    vkCmdCopyImageToBuffer(cb, e->pub.image, VK_IMAGE_LAYOUT_GENERAL, sb, (uint32_t)g->nz, rg);
    barrier(cb, VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_2_HOST_BIT,
            VK_ACCESS_2_HOST_READ_BIT);
    uint64_t seq = vk_upload_seq();
    vk_upload_end();
    free(rg);
    // The copy goes on the queue after every submitted part. When e's newest render was recorded into the submission
    // still being recorded (the render thread may record one between a read's look at the writer fence and this
    // call), the copy runs before that render: tagged 0, its landing leaves the texture GPU-dirty for a later copy.
    *p = (WbPend){.e = e, .g = *g, .r = *r, .sb = sb, .sa = sa, .stg = stg, .slice = slice, .ib = ib,
                  .gen = e->gpu_gen, .gseq = e->gpu_fence > vk_sync_issued() ? 0 : e->gpu_seq, .seq = seq};
    return 1;
}

static int wb_pending(const Tex *e) {   // a copy of e's newest render is already on its way
    for (int i = 0; i < nwbp; i++)
        if (wbp[i].e == e && wbp[i].gseq == e->gpu_seq) return 1;
    return 0;
}

// The batch holding the copy of e's newest render already on its way (the newest of its regions'), and in *pos the
// last array index of those regions; 0: none.
static uint64_t wb_pending_seq(const Tex *e, int *pos) {
    uint64_t s = 0;
    for (int i = 0; i < nwbp; i++)
        if (wbp[i].e == e && wbp[i].gseq == e->gpu_seq) {
            if (wbp[i].seq > s) s = wbp[i].seq;
            *pos = i;
        }
    return s;
}

// ---- copies ahead of a read (DKB_WB_AHEAD=1; off by default: every waited read copies after the fact; ab)
// Bananza reads the same render targets back every frame (3.2.0, a level of the first save: two reads a frame of 112
// and 256 KiB). Their writer had completed by the read, yet each read waited about 1.3 ms: its copy went to the end of
// the queue, behind every submission recorded since, so the read waited for those too. A range a waited read hit is
// remembered here; at the end of each guest submission, the targets in it that the submission rendered get their copy
// queued right behind it (vk_texture_copy_ahead). A read that finds the copy of the newest render on its way waits
// for that batch alone (wb_copies, wb_land), done about when its writer is, and the copy lands with
// vk_texture_wb_poll's checks: a CPU write to the storage after the render keeps the CPU's bytes. The read still sees
// the render it waited for, so this changes when the copy runs, not what the CPU reads. Eglantine does the same for
// render targets a CPU read flagged (refs/eglantine src/video_core/texture_cache/texture_cache.h:
// TextureCache::GetFlushArea sets ImageViewFlagBits::PreemtiveDownload on the read's view, BindRenderTarget queues
// the download when that view is unbound, PopAsyncFlushes lands it at the fence). A range no read hit for AHEAD_IDLE
// guest submissions is dropped, and ranges and targets over AHEAD_MAX bytes are left to the read.
#define AHEAD_N 16
#define AHEAD_IDLE 600
#define AHEAD_MAX (1u << 20)
static struct { uint64_t addr, size, last; } ahead[AHEAD_N];   // texture lock
static int nahead;   // ranges in use; read without the lock as a hint
static uint64_t ahead_subs, ahead_copies, ahead_used, ahead_logged;   // texture lock
static int wb_ahead = -1;
static int wb_queueable(const Tex *e);
static int wb_queue(Tex *e);

static void ahead_note(uint64_t addr, uint64_t size) {   // texture lock held
    if (wb_ahead < 0) {
        wb_ahead = rt_knob("WB_AHEAD", "0");
        rt_log("vk: render targets read back are copied %s (DKB_WB_AHEAD=%s)",
               wb_ahead == 2 ? "behind their writer in the B blocks, at the read in the A blocks"
               : wb_ahead ? "behind the submission that rendered them" : "at the read",
               wb_ahead == 2 ? "ab" : wb_ahead ? "1" : "0");
    }
    if (!wb_ahead || size > AHEAD_MAX) return;
    int slot = -1;
    for (int i = 0; i < AHEAD_N; i++) {
        if (ahead[i].size && ahead[i].addr == addr && ahead[i].size == size) {
            ahead[i].last = ahead_subs;
            return;
        }
        if (slot < 0 || (ahead[slot].size && (!ahead[i].size || ahead[i].last < ahead[slot].last))) slot = i;
    }
    if (!ahead[slot].size) __atomic_store_n(&nahead, nahead + 1, __ATOMIC_RELEASE);
    ahead[slot].addr = addr, ahead[slot].size = size, ahead[slot].last = ahead_subs;
}

void vk_texture_copy_ahead(uint64_t fence) {
    if (!__atomic_load_n(&nahead, __ATOMIC_ACQUIRE)) return;
    lock();
    ahead_subs++;
    int first = nwbp, n = 0;
    Tex *hit[64];
    for (int i = 0; i < AHEAD_N && RT_KNOB_ON(wb_ahead); i++) {
        if (!ahead[i].size) continue;
        if (ahead_subs - ahead[i].last > AHEAD_IDLE) {
            ahead[i].size = 0;
            __atomic_store_n(&nahead, nahead - 1, __ATOMIC_RELEASE);
            continue;
        }
        if (owned_dirty(ahead[i].addr, ahead[i].size, NULL) == 0) continue;
        for (int j = owned_lower(ahead[i].addr > max_owned ? ahead[i].addr - max_owned : 0);
             j < nowned && owned[j]->pub.addr < ahead[i].addr + ahead[i].size && n < 64; j++) {
            Tex *e = owned[j];
            int seen = 0;
            for (int q = 0; q < n && !seen; q++) seen = hit[q] == e;   // ranges may overlap
            if (!seen && e->gpu_dirty && e->gpu_fence == fence && e->pub.addr + e->t.L.size > ahead[i].addr &&
                e->t.L.size <= AHEAD_MAX && wb_queueable(e) && !wb_pending(e))
                hit[n++] = e;
        }
    }
    // Oldest render first, as vk_texture_write_back sorts its hits: copies of targets that share storage land in
    // array order (vk_texture_wb_poll), and the newer render must land last.
    for (int i = 1; i < n; i++)
        for (int j = i; j > 0 && hit[j - 1]->gpu_seq > hit[j]->gpu_seq; j--) {
            Tex *x = hit[j];
            hit[j] = hit[j - 1], hit[j - 1] = x;
        }
    for (int j = 0; j < n; j++) {
        int before = nwbp;
        if (wb_queue(hit[j]) && nwbp > before) ahead_copies++;
    }
    int queued = nwbp > first;
    if (queued) {   // one batch number for them all, as vk_texture_write_back_async does
        uint64_t seq = 0;
        for (int i = first; i < nwbp; i++) seq = wbp[i].seq > seq ? wbp[i].seq : seq;
        for (int i = first; i < nwbp; i++) wbp[i].seq = seq;
    }
    if (ahead_copies >= ahead_logged + 2000) {
        ahead_logged = ahead_copies;
        rt_log("vk: copies ahead of reads: %llu targets copied behind their writer, %llu found on their way by a read; "
               "%d ranges watched", (unsigned long long)ahead_copies, (unsigned long long)ahead_used, nahead);
    }
    unlock();
    if (queued) vk_upload_flush(0);
}

// Queues the copies of e's levels and layers; 0 (nothing queued) when one of them cannot go asynchronously.
static int wb_queue(Tex *e) {
    const nvn_texdesc *d = &e->t.d;
    int linear = nvn_tex_is_linear(d), is3d = d->target == NVN_TEXTURE_TARGET_3D;
    uint32_t levels = linear ? 1 : e->pub.levels, layers = linear || is3d ? 1 : e->pub.layers;
    VkImageAspectFlags aspect;
    if (e->f.astc_bw || !read_aspect(e, &aspect)) return 0;
    for (uint32_t lv = 0; lv < levels; lv++)
        for (uint32_t ly = 0; ly < layers; ly++) {
            view_t v = {.set_levels = 1, .set_layers = 1, .base_level = (uint8_t)lv, .min_layer = (uint16_t)ly};
            NVNcopyRegion r = {.width = (int)mip(d->width, lv),
                               .height = d->target == 0 || d->target == 3 ? 1 : (int)mip(d->height, lv),
                               .depth = is3d ? (int)mip(d->depth, lv) : 1};
            Region g;
            if (!region_of(&e->t, &v, &r, 0, 0, &g)) continue;
            if (nwbp == cwbp) {
                int nc = cwbp ? cwbp * 2 : 16;
                WbPend *nw = realloc(wbp, sizeof *wbp * (size_t)nc);
                if (!nw) rt_fatal("vk: out of memory for a texture write-back");
                wbp = nw, cwbp = nc;
            }
            if (wb_record(e, &g, &r, &wbp[nwbp])) nwbp++;
        }
    return 1;
}

int vk_texture_wb_async_on(void) {
    if (wb_async < 0) {   // DKB_WB_ASYNC: 1 (default) asynchronous, 0 waited, ab switched with DKB_AB's blocks
        wb_async = rt_knob("WB_ASYNC", "1");
        rt_log("vk: deferred-read write-backs %s", wb_async == 2 ? "asynchronous in the B blocks (DKB_AB)"
                                                    : wb_async ? "asynchronous (DKB_WB_ASYNC=1)" : "waited for");
    }
    return RT_KNOB_ON(wb_async);
}

void vk_texture_write_back_async(uint64_t addr, uint64_t size) {
    if (!vk_texture_wb_async_on()) {
        vk_texture_write_back(addr, size);
        return;
    }
    lock();
    Tex **hit = malloc(sizeof *hit * (size_t)(nowned + 1));
    if (!hit) rt_fatal("vk: out of memory for a texture write-back");
    int n = owned_dirty(addr, size, hit), k = 0, first = nwbp;
    for (int i = 0; i < n; i++) {
        uint32_t now;
        if (storage_rewritten(hit[i], hit[i]->gpu_gen, &now) == 1) hit[i]->gpu_dirty = 0;
        else hit[k++] = hit[i];
    }
    for (int i = 1; i < k; i++)
        for (int j = i; j > 0 && hit[j - 1]->gpu_seq > hit[j]->gpu_seq; j--) {
            Tex *x = hit[j];
            hit[j] = hit[j - 1], hit[j - 1] = x;
        }
    int queue = wb_all_queueable(hit, k);   // else every hit goes back now, in order (wb_all_queueable)
    for (int i = 0; i < k; i++) {
        if (queue && wb_pending(hit[i])) { wb_async_dup++; continue; }
        int before = nwbp;
        if (queue && wb_queue(hit[i])) {
            if (nwbp == before) hit[i]->gpu_dirty = 0;   // no region to copy: as write_back leaves it (wb_copies)
            else wb_async_n++;
            continue;
        }
        write_back(hit[i]);
        perf_count(PERF_CNT_WB);
    }
    // The copies are submitted after the texture lock is let go: vk_upload_flush waits for cmd_lock and for the
    // recorder thread's submission (vk_rec.c rec_submit_wait), about 240 us once a frame in Canyon Layer, while the
    // slice workers wait for the texture lock. Each copy already holds its batch's number (wb_record), and another
    // thread flushing the batch first changes nothing. Batches complete in order, so the newest of these numbers
    // stands for all of them: vk_texture_wb_poll decides a texture's regions together, by entry and batch.
    int queued = nwbp > first;
    if (queued) {
        uint64_t seq = 0;
        for (int i = first; i < nwbp; i++) seq = wbp[i].seq > seq ? wbp[i].seq : seq;
        for (int i = first; i < nwbp; i++) wbp[i].seq = seq;
    }
    free(hit);
    unlock();
    if (queued) vk_upload_flush(0);
}

void vk_texture_wb_poll(void) {
    if (!__atomic_load_n(&nwbp, __ATOMIC_RELAXED)) return;
    VkCtx *c = vk_ctx();
    lock();
    // Every completed copy is decided before any is written, as vk_texture_write_back does: a write below is itself a
    // CPU write to storage another texture may share, which the check would take for a rewrite by the CPU. The
    // regions of one texture were queued together and share one decision, stored on each of them: keep -1 for a copy
    // that has not completed (it stays pending; vk_upload_done is asked only here, so pass 2 cannot see a batch that
    // completed in between), 0 to write it (also a destroyed entry, which only frees its staging), 1 when the CPU
    // rewrote the storage.
    for (int i = 0; i < nwbp;) {
        int j = i + 1;
        while (j < nwbp && wbp[j].e == wbp[i].e && wbp[j].seq == wbp[i].seq) j++;
        int keep = -1;
        if (vk_upload_done(wbp[i].seq)) {
            uint32_t now;
            keep = wbp[i].e && storage_rewritten(wbp[i].e, wbp[i].gen, &now) == 1;
        }
        for (int q = i; q < j; q++) wbp[q].keep = keep;
        i = j;
    }
    int k = 0;
    for (int i = 0; i < nwbp;) {
        if (wbp[i].keep < 0) { wbp[k++] = wbp[i++]; continue; }
        int j = i + 1;
        while (j < nwbp && wbp[j].e == wbp[i].e && wbp[j].seq == wbp[i].seq) j++;
        Tex *e = wbp[i].e;
        if (e && wbp[i].keep) {
            wb_async_kept++;   // the CPU wrote the storage after the render: its bytes stay
            if (e->gpu_seq == wbp[i].gseq) e->gpu_dirty = 0;
        } else if (e) {
            for (int q = i; q < j; q++) {
                WbPend *p = &wbp[q];
                const Region *g = &p->g;
                uint8_t *buf = malloc(g->img * (size_t)g->nz);
                if (!buf) rt_fatal("vk: out of memory for a texture write-back");
                vmaInvalidateAllocation(c->vma, p->sa, 0, VK_WHOLE_SIZE);
                uint32_t w = (uint32_t)p->r.width;
                for (int z = 0; z < g->nz; z++) {
                    const uint8_t *s = p->stg + p->slice * (size_t)z;
                    uint8_t *m = buf + (size_t)z * g->img;
                    for (size_t y = 0; y < g->hb; y++) {
                        if (p->ib) shrink_rgb(e->t.d.format, s + y * w * p->ib, m + y * g->row, w);
                        else memcpy(m + y * g->row, s + y * g->wb, g->wb);
                    }
                }
                storage_texels(&e->t, g, &p->r, buf, 1);
                free(buf);
            }
            wb_async_done++;
            perf_count(PERF_CNT_WB);
            // This write is older than any render recorded since: a newer render of e, and the copies of e still on
            // their way, must not take it for a CPU write (they would drop their texels).
            uint32_t g2;
            storage_rewritten(e, 0, &g2);
            // A texture that fills no page compares its bytes with the copy taken at its newest render
            // (gpu_written_entry). A render recorded before this landing took that copy from the bytes before it, so
            // a neighbour's later write to the shared page would find them differ and drop that render's copy as
            // rewritten by the CPU. The waited write-back landed before the next render was recorded; this refresh
            // gives the late one the same copy.
            if (e->snap) memcpy(e->snap, (const void *)(uintptr_t)e->pub.addr, e->t.L.size);
            if (e->gpu_seq == wbp[i].gseq) e->gpu_dirty = 0;
            else e->gpu_gen = g2;
            // The same goes for the copies of another texture whose storage overlaps the one just written.
            for (int q = j; q < nwbp; q++)
                if (wbp[q].e == e || (wbp[q].e && wbp[q].e->pub.addr < e->pub.addr + e->t.L.size &&
                                      e->pub.addr < wbp[q].e->pub.addr + wbp[q].e->t.L.size))
                    wbp[q].gen = g2;
        }
        for (int q = i; q < j; q++) vmaDestroyBuffer(c->vma, wbp[q].sb, wbp[q].sa);
        i = j;
    }
    nwbp = k;
    static uint64_t logged;
    if (wb_async_n >= logged + 2000) {
        logged = wb_async_n;
        rt_log("vk: asynchronous write-backs: %llu textures queued, %llu regions written, %llu kept the CPU's bytes, "
               "%llu already on their way; %d regions pending",
               (unsigned long long)wb_async_n, (unsigned long long)wb_async_done, (unsigned long long)wb_async_kept,
               (unsigned long long)wb_async_dup, nwbp);
    }
    unlock();
}

// A waited write-back (vk_texture_write_back, vk_texture_write_back_small) of the textures hit[0..k), oldest render
// first, texture lock held. Done under the lock, the GPU wait (image_texels: vk_upload_flush(1), the copy behind all
// the work queued so far) kept the lock for about 0.35 ms, some 340 times a second in Bananza's Lake Level (3.2.0), and
// the replay's texture lookups waited for it: slot tokens, bind_resources and shader_for in the replay's slices, and
// vk_texture_new_submit and vk_texture_gpu_written on the submitting thread. DKB_WB_UNLOCKED (default 1) queues the
// copies here as the asynchronous write-back does (wb_queue) and has the caller wait without the lock (wb_land); the
// copies then land through vk_texture_wb_poll's checks: an entry destroyed meanwhile only frees its staging, a CPU
// write to the storage after the render keeps the CPU's bytes, and a render recorded meanwhile leaves the texture
// GPU-dirty. A texture the copy cannot take (ASTC, packed depth-stencil) is written back here as before. 0: every
// texture as before, under the lock. 1 when copies were queued: the caller unlocks, then calls wb_land.
static int wb_unlocked = -1;
// Whether wb_queue can copy e through the GPU: not an ASTC image, and an aspect the copy can read (a packed
// depth-stencil one cannot).
static int wb_queueable(const Tex *e) {
    VkImageAspectFlags aspect;
    return !e->f.astc_bw && read_aspect(e, &aspect);
}

// Hits sorted oldest render first share storage: one written back now and a newer one queued would let the queued
// copy's poll take the first write for a CPU write, keep those bytes and drop the newer render (vk_texture_wb_poll). So
// when any hit cannot be queued, all go back in order, as before.
static int wb_all_queueable(Tex **hit, int k) {
    for (int i = 0; i < k; i++)
        if (!wb_queueable(hit[i])) return 0;
    return 1;
}

static uint64_t wb_copies(Tex **hit, int k) {
    if (wb_unlocked < 0) {
        wb_unlocked = rt_knob("WB_UNLOCKED", "1");
        rt_log("vk: waited write-backs wait for the GPU %s (DKB_WB_UNLOCKED=%s)",
               wb_unlocked == 2 ? "without the texture lock in the B blocks" : wb_unlocked ? "without the texture lock" : "under the texture lock",
               wb_unlocked == 2 ? "ab" : wb_unlocked ? "1" : "0");
    }
    int on = RT_KNOB_ON(wb_unlocked) && wb_all_queueable(hit, k), first = nwbp;
    // With DKB_WB_AHEAD on, a hit whose newest render is already being copied (vk_texture_copy_ahead) waits for that
    // copy instead of queueing another. Copies land in array order and the hits go oldest render first, so the copies
    // this call stands on must sit in the array in the hits' order: a reused copy only before this call queued a new
    // one (the new ones go after every existing copy), and only past the copy reused for the hit before it. Otherwise
    // the hit gets its own copy, or an older hit sharing its storage could land over a newer one.
    int reuse = on && wb_ahead > 0 && RT_KNOB_ON(wb_ahead), last = -1;
    uint64_t ahead_seq = 0;   // the newest batch holding a copy of a hit's newest render queued earlier (copy_ahead)
    for (int i = 0; i < k; i++) {
        int pos = -1;
        uint64_t s = reuse && nwbp == first ? wb_pending_seq(hit[i], &pos) : 0;
        if (s && pos <= last) s = 0;
        if (s) last = pos;
        if (s) {
            if (s > ahead_seq) ahead_seq = s;
            ahead_used++;
            continue;
        }
        int before = nwbp;
        if (on && wb_queue(hit[i])) {
            if (nwbp == before) hit[i]->gpu_dirty = 0;   // no region to copy: as write_back leaves it
            continue;
        }
        write_back(hit[i]);
        perf_count(PERF_CNT_WB);
    }
    if (nwbp == first) return ahead_seq;
    uint64_t seq = vk_upload_flush(0);
    for (int i = first; i < nwbp; i++) wbp[i].seq = seq;
    return seq > ahead_seq ? seq : ahead_seq;
}

static void wb_land(uint64_t seq) {   // texture lock not held
    vk_upload_wait(seq);      // the batches up to the newest copy of the hits, not the ones queued after it
    vk_texture_wb_poll();     // they land in their storage
}

// TotK's grass system renders a 128x128 RGBA8 map of cut and trampled grass into a CPU-cached pool every frame and its
// CPU code reads the pool bytes without nvnMemoryPoolInvalidateMappedRange (cut reactions: blades, insects, the cut
// itself). On the Switch the bytes are there once the frame's fence has passed. So when the
// CPU waits for a fence, mirrored targets up to wb_limit bytes rendered by work up to that fence go back to their
// storage, unless the CPU rewrote it since. Larger targets still go back on an invalidate, memcpy or ReadTexels.
int vk_texture_small_dirty(void) { return __atomic_load_n(&small_pending, __ATOMIC_ACQUIRE); }

// DKB_TRACE=gfx: a dirty target the fence write-back leaves alone because it is over the limit (what a CPU read
// after the wait would miss), or sends back although it is over the default limit (what a raised limit changed). One
// line per target address and outcome; the table is small and a full one stops logging.
static void wb_note(const Tex *e, int skipped) {
    static uint64_t seen[2][64];
    static int n_seen[2];
    for (int i = 0; i < n_seen[skipped]; i++)
        if (seen[skipped][i] == e->pub.addr) return;
    if (n_seen[skipped] == 64) return;
    seen[skipped][n_seen[skipped]++] = e->pub.addr;
    const pool_t *p = e->t.pool;
    unsigned fl = p ? p->flags : 0;
    rt_log("vk: fence write-back %s %#llx %ux%u fmt %#x size %llu pool %s (limit %llu)",
           skipped ? "skipped-for-size" : "over-default", (unsigned long long)e->pub.addr, e->t.d.width, e->t.d.height,
           e->t.d.format, (unsigned long long)e->t.L.size,
           !p ? "none" : (fl & NVN_MEMORY_POOL_FLAGS_CPU_CACHED) ? "cpu-cached" : (fl & NVN_MEMORY_POOL_FLAGS_CPU_UNCACHED) ? "cpu-uncached" : "other",
           (unsigned long long)wb_limit);
}

void vk_texture_write_back_small(uint64_t fence) {
    lock();
    wb_cfg_init();
    __atomic_store_n(&small_pending, 0, __ATOMIC_RELAXED);
    plat_mutex_lock_shared(&owned_lock);
    int n = 0, later = 0;
    for (int i = 0; i < nowned; i++) n += owned[i]->gpu_dirty && owned[i]->t.L.size <= wb_limit;
    Tex **hit = n ? malloc(sizeof *hit * (size_t)n) : NULL;
    if (n && !hit) rt_fatal("vk: out of memory for a texture write-back");
    n = 0;
    for (int i = 0; i < nowned; i++) {
        Tex *e = owned[i];
        if (!e->gpu_dirty) continue;
        if (e->t.L.size > wb_limit) {
            if (wb_trace && e->gpu_fence <= fence) {
                wb_note(e, 1);
                perf_count(PERF_CNT_WB_SKIP);
            }
            continue;
        }
        if (e->gpu_fence > fence) later = 1;
        else {
            if (wb_trace && e->t.L.size > WB_SMALL_DEFAULT) wb_note(e, 0);
            hit[n++] = e;
        }
    }
    plat_mutex_unlock_shared(&owned_lock);
    if (later) __atomic_store_n(&small_pending, 1, __ATOMIC_RELEASE);
    int k = 0;
    for (int i = 0; i < n; i++) {
        uint32_t now;
        if (storage_rewritten(hit[i], hit[i]->gpu_gen, &now) == 1) hit[i]->gpu_dirty = 0;
        else hit[k++] = hit[i];
    }
    for (int i = 1; i < k; i++)
        for (int j = i; j > 0 && hit[j - 1]->gpu_seq > hit[j]->gpu_seq; j--) {
            Tex *x = hit[j];
            hit[j] = hit[j - 1], hit[j - 1] = x;
        }
    uint64_t queued = wb_copies(hit, k);
    for (int i = k; i < n; i++) perf_count(PERF_CNT_WB_SKIP);
    free(hit);
    unlock();
    if (queued) wb_land(queued);
}

// ---------------------------------------------------------------- samplers (LAS textures.c)
static VkCompareOp compare_op(uint32_t f) {
    switch (f) {
    case NVN_COMPARE_FUNC_NEVER: return VK_COMPARE_OP_NEVER;
    case NVN_COMPARE_FUNC_LESS: return VK_COMPARE_OP_LESS;
    case NVN_COMPARE_FUNC_EQUAL: return VK_COMPARE_OP_EQUAL;
    case NVN_COMPARE_FUNC_LEQUAL: return VK_COMPARE_OP_LESS_OR_EQUAL;
    case NVN_COMPARE_FUNC_GREATER: return VK_COMPARE_OP_GREATER;
    case NVN_COMPARE_FUNC_NOTEQUAL: return VK_COMPARE_OP_NOT_EQUAL;
    case NVN_COMPARE_FUNC_GEQUAL: return VK_COMPARE_OP_GREATER_OR_EQUAL;
    default: return VK_COMPARE_OP_ALWAYS;
    }
}

static struct { int init, mirror_clamp_edge, minmax, border_no_format; } sf;

static void sampler_features(VkCtx *c) {
    if (sf.init) return;
    VkPhysicalDeviceCustomBorderColorFeaturesEXT cbf = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_CUSTOM_BORDER_COLOR_FEATURES_EXT};
    VkPhysicalDeviceVulkan12Features f12 = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
                                            .pNext = c->has_custom_border_color ? &cbf : NULL};
    VkPhysicalDeviceFeatures2 f2 = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, .pNext = &f12};
    vkGetPhysicalDeviceFeatures2(c->phys, &f2);
    sf.mirror_clamp_edge = f12.samplerMirrorClampToEdge;
    sf.minmax = f12.samplerFilterMinmax;
    sf.border_no_format = c->has_custom_border_color && cbf.customBorderColors && cbf.customBorderColorWithoutFormat;
    sf.init = 1;
}

// The book's calls into Vulkan: sampler_ctx.si is the create info of the sampler being asked for.
static struct { const VkSamplerCreateInfo *si; VkCtx *c; } sampler_ctx;

static uint64_t sampler_create(void *ctx, const SbKey *key) {
    (void)ctx, (void)key;
    static volatile int32_t n_refused;
    VkSampler s = VK_NULL_HANDLE;
    VkResult r = vkCreateSampler(sampler_ctx.c->device, sampler_ctx.si, NULL, &s);
    if (r != VK_SUCCESS) {
        log_limited(&n_refused, "vkCreateSampler refused (%d) with %u samplers made and %u retired, waiting for the "
                    "GPU", (int)r, book.n, book.ndead);
        return 0;
    }
    return (uint64_t)(uintptr_t)s;
}

static void sampler_destroy(void *ctx, uint64_t h) {
    (void)ctx;
    VkCtx *c = vk_ctx();
    if (c && h) vkDestroySampler(c->device, (VkSampler)(uintptr_t)h, NULL);
}

// The sampler for the create info behind key (sampler_ctx.si), from the book (sampler_book.h sb_admit). A retired
// sampler is destroyed once the GPU timeline reaches the value of the submission being recorded: the newest issued one
// plus one, and one more for a part a helper thread records ahead. A retirement bumps samp_gen, so every slot,
// descriptor and binding signature that kept a handle looks it up again (vk_exec_draw.c keys them on vk_sampler_gen).
static int sampler_stood_in;   // the last sampler_admit gave another sampler in place of the one asked for (lock held)

static VkSampler sampler_admit(VkCtx *c, const SbKey *key) {
    static volatile int32_t n_full;
    sampler_ctx.c = c;
    if (!book.room) {
        uint32_t limit = c->props.limits.maxSamplerAllocationCount;
        sb_init(&book, limit ? limit : 4000);
        rt_log("vk: samplers: at most %u at a time (the driver's maxSamplerAllocationCount %u), one for each distinct "
               "create info", book.room, limit);
    }
    uint32_t gen = book.gen;
    uint64_t made = book.n_made;
    uint64_t h = sb_admit(&book, key, vk_sync_fence_done(), vk_sync_issued() + 2, sampler_create, sampler_destroy, NULL,
                          &sampler_stood_in);
    if (book.n_made != made && book.n_made >= 16 && !(book.n_made & (book.n_made - 1)))   // 16, 32, 64, ...
        rt_log("vk: samplers: %llu made for %u game sampler states (%llu answers from the book, %llu retired)",
               (unsigned long long)book.n_made, samplers.n, (unsigned long long)book.n_reused,
               (unsigned long long)book.n_retired);
    // A retirement, or the first sampler of its own after stand-ins (which descriptors may have kept), bumps samp_gen.
    static int stood_in_before;
    if (book.gen != gen || (stood_in_before && !sampler_stood_in)) samp_gen++;
    stood_in_before = sampler_stood_in;
    if (sampler_stood_in)
        log_limited(&n_full, "the sampler room (%u) is full of samplers the GPU may still use: a draw takes the newest "
                    "one", book.room);
    if (!h) rt_fatal("vk: vkCreateSampler failed and no sampler exists to stand in");
    return (VkSampler)(uintptr_t)h;
}

static VkSampler make_sampler(VkCtx *c, const samp_par *d) {
    sampler_features(c);
    VkSamplerCreateInfo si = {.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
    si.magFilter = d->magf == NVN_MAG_FILTER_LINEAR ? VK_FILTER_LINEAR : VK_FILTER_NEAREST;
    uint32_t mf = d->minf;
    si.minFilter = mf == 1 || mf == 3 || mf == 5 ? VK_FILTER_LINEAR : VK_FILTER_NEAREST;
    si.mipmapMode = mf == 4 || mf == 5 ? VK_SAMPLER_MIPMAP_MODE_LINEAR : VK_SAMPLER_MIPMAP_MODE_NEAREST;
    VkSamplerAddressMode modes[3];
    const uint8_t wrap[3] = {d->ws, d->wt, d->wr};
    int border = 0;
    for (int i = 0; i < 3; i++) {
        switch (wrap[i]) {
        case NVN_WRAP_MODE_CLAMP: case NVN_WRAP_MODE_CLAMP_TO_EDGE: modes[i] = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE; break;
        case NVN_WRAP_MODE_MIRROR_CLAMP: case NVN_WRAP_MODE_MIRROR_CLAMP_TO_EDGE:
            modes[i] = sf.mirror_clamp_edge ? VK_SAMPLER_ADDRESS_MODE_MIRROR_CLAMP_TO_EDGE : VK_SAMPLER_ADDRESS_MODE_MIRRORED_REPEAT;
            break;
        case NVN_WRAP_MODE_MIRROR_CLAMP_TO_BORDER: case NVN_WRAP_MODE_CLAMP_TO_BORDER:
            modes[i] = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER;
            border = 1;
            break;
        case NVN_WRAP_MODE_MIRRORED_REPEAT: modes[i] = VK_SAMPLER_ADDRESS_MODE_MIRRORED_REPEAT; break;
        default: modes[i] = VK_SAMPLER_ADDRESS_MODE_REPEAT;
        }
    }
    si.addressModeU = modes[0], si.addressModeV = modes[1], si.addressModeW = modes[2];
    si.minLod = d->lod_min;
    si.maxLod = d->lod_max > 1000 ? VK_LOD_CLAMP_NONE : d->lod_max;
    if (mf <= NVN_MIN_FILTER_LINEAR) si.maxLod = si.minLod + 0.25f;   // not mipmapped: stay on the base level
    if (si.maxLod < si.minLod) si.maxLod = si.minLod;
    float lim = c->props.limits.maxSamplerLodBias;
    si.mipLodBias = fmaxf(-lim, fminf(lim, d->lod_bias));
    // DKB_LOD_BIAS = auto or amd (Bananza; read at the first sampler creation): while a temporal upscaler (upscaler =
    // fsr3, fsr4 or dlss) draws from a smaller 3D picture, the same samplers pick their mip level as if the picture had
    // the upscaler's output size: a bias of -log2(output / render), the rule NVIDIA's DLSS guide gives. Without it
    // textures are filtered for the small picture and stay soft after the upscale; the upscaler's jittered frames
    // resolve the extra detail. The scale is the Render resolution's ratio (scene_res; dkb_wide.c dkb_scene_ratio), 1.5
    // for "auto", where the game's dynamic resolution usually sits at two thirds (docs/dkb-testing.md). The idea of a
    // mip bias that follows the upscaler is OptiScaler's Mipmap Lod Bias override
    // (https://github.com/optiscaler/OptiScaler, Config.md); no code of it is used. Compare samplers (shadow maps) and
    // samplers that are nearest or without mip levels keep the game's value. The gate is vk_temporal_wanted: the
    // upscaler runs, not just the setting naming it (DLSS without NGX, FSR 4 without AMD's DLLs, which falls back to
    // FSR 3.1). A failure that only shows once frames are drawn (DLSS feature creation, FSR 3.1 context) comes after
    // the bias is fixed, and so does a change of the upscaler from the menu: the first value stays until a restart.
    // amd is AMD's rule (the FidelityFX SDK documentation of the FSR 3 upscaler, "Mipmap biasing": mipBias =
    // log2(renderResolution / displayResolution) - 1.0), one stop sharper than auto: -1.58 at Quality's 1.5, -1.0 with
    // no upscale (dlss_mode = dlaa). It is applied with any temporal upscaler, DLSS too, with the same gate as auto.
    static float upscale_bias = 1;   // 1: not read yet; else <= 0
    if (upscale_bias > 0) {
        upscale_bias = 0;
        const char *res = cfg_value("DKB_SCENE_RES");
        const char *mode = cfg_value("DKB_LOD_BIAS");
        const int amd = !strcmp(mode, "amd");
        if (!rt_game_version && (amd || !strcmp(mode, "auto")) && vk_temporal_wanted() && strcmp(res, "full")) {
            // (as dkb_wide.c dkb_scene_ratio: with scene_res = auto, dlss_mode names the ratio)
            float ratio = strcmp(res, "auto") ? (float)atof(res) : dkb_dlss_mode_ratio(cfg_value("DKB_DLSS_MODE"));
            if (!(ratio >= 1.0f && ratio <= 3.0f)) ratio = 1.5f;
            // (auto: 0 at a ratio of 1, dlss_mode = dlaa: no bias)
            upscale_bias = -log2f(ratio) - (amd ? 1.0f : 0.0f);
            if (upscale_bias < 0)
                rt_log("vk: mipmapped linear samplers get a mip bias of %.2f for the upscale by %.2f "
                       "(DKB_LOD_BIAS=%s)", (double)upscale_bias, (double)ratio, amd ? "amd" : "auto");
        }
    }
    if (upscale_bias < 0 && si.minFilter == VK_FILTER_LINEAR && mf > NVN_MIN_FILTER_LINEAR && !d->cmp_mode)
        si.mipLodBias = fmaxf(-lim, fminf(lim, d->lod_bias + upscale_bias));
    if (d->aniso > 1) {
        si.anisotropyEnable = VK_TRUE;
        si.maxAnisotropy = fminf(d->aniso, c->props.limits.maxSamplerAnisotropy);
    }
    if (d->cmp_mode) {
        si.compareEnable = VK_TRUE;
        si.compareOp = compare_op(d->cmp_func);
    }
    VkSamplerCustomBorderColorCreateInfoEXT cb = {.sType = VK_STRUCTURE_TYPE_SAMPLER_CUSTOM_BORDER_COLOR_CREATE_INFO_EXT};
    VkSamplerReductionModeCreateInfo rm = {.sType = VK_STRUCTURE_TYPE_SAMPLER_REDUCTION_MODE_CREATE_INFO};
    const void **tail = &si.pNext;
    if (border) {
        const float *b = d->border;
        if (b[0] == 0 && b[1] == 0 && b[2] == 0 && b[3] == 0) si.borderColor = VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK;
        else if (b[0] == 0 && b[1] == 0 && b[2] == 0 && b[3] == 1) si.borderColor = VK_BORDER_COLOR_FLOAT_OPAQUE_BLACK;
        else if (b[0] == 1 && b[1] == 1 && b[2] == 1 && b[3] == 1) si.borderColor = VK_BORDER_COLOR_FLOAT_OPAQUE_WHITE;
        else if (sf.border_no_format) {
            memcpy(cb.customBorderColor.float32, b, 16);
            si.borderColor = VK_BORDER_COLOR_FLOAT_CUSTOM_EXT;
            *tail = &cb;
            tail = &cb.pNext;
        } else si.borderColor = VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK;
    }
    if (d->reduction && sf.minmax && !si.compareEnable) {
        rm.reductionMode = d->reduction == NVN_SAMPLER_REDUCTION_MIN ? VK_SAMPLER_REDUCTION_MODE_MIN : VK_SAMPLER_REDUCTION_MODE_MAX;
        *tail = &rm;
    }
    // The key is the whole create info as the driver reads it: every field the state above did not set is zero, so game
    // states that differ only in what no sample reaches (the anisotropy of a sampler without it, the border colour of
    // one that never clamps to its border) share a sampler.
    SbKey key;
    memset(&key, 0, sizeof key);
    uint32_t kf[19] = {si.magFilter, si.minFilter, si.mipmapMode, si.addressModeU, si.addressModeV, si.addressModeW,
                       0, 0, 0, si.anisotropyEnable, 0, si.compareEnable, si.compareOp, si.borderColor, 0, 0, 0, 0,
                       rm.reductionMode};
    memcpy(&kf[6], &si.minLod, 4), memcpy(&kf[7], &si.maxLod, 4), memcpy(&kf[8], &si.mipLodBias, 4);
    memcpy(&kf[10], &si.maxAnisotropy, 4);
    if (si.borderColor == VK_BORDER_COLOR_FLOAT_CUSTOM_EXT) memcpy(&kf[14], cb.customBorderColor.float32, 16);
    _Static_assert(sizeof kf <= SB_KEY_BYTES, "the sampler key holds the create info's fields");
    memcpy(key.b, kf, sizeof kf);
    sampler_ctx.si = &si;
    return sampler_admit(c, &key);
}

void vk_sampler_register(const dpool_ref *pool, int id, const samp_par *s) {
    static volatile int32_t n_unbacked;
    if (!pool || id < 0 || id >= (1 << 12) || (uint32_t)id >= pool->count) rt_fatal("vk: sampler slot %d out of pool range", id);
    lock_unfrozen();
    DescSlot *d = descriptor_slot(pool, id, 1u << 12, 1);
    if (!d) {
        log_limited(&n_unbacked, "sampler descriptor slot %d has no mapped backing: not registered", id);
        unlock();
        return;
    }
    descriptor_registered(d, DESC_SAMPLER);
    d->u.sampler.p = *s;
    d->u.sampler.used = 1;
    unlock();
}

// Caller holds the lock.
static VkSampler sampler_for(VkCtx *c, const samp_par *s) {
    samp_par k;
    memset(&k, 0, sizeof k);
    k = *s;
    ParRef *r = nvn_hm_get(&samplers, &k);
    if (!r) {
        r = calloc(1, sizeof *r);
        if (!r) rt_fatal("vk: out of memory for a sampler");
        nvn_hm_put(&samplers, &k, r);
    }
    sampler_stood_in = 0;
    // new, or a retirement since: the book answers again (a hit costs no Vulkan call)
    if (!r->s || r->gen != book.gen) {
        VkSampler v = make_sampler(c, &k);
        if (sampler_stood_in) return v;   // another state's sampler: not kept, asked for again next time
        r->s = v, r->gen = book.gen;
    }
    return r->s;
}

VkSampler vk_sampler_for(const samp_par *s) {
    VkCtx *c = vk_ctx();
    if (!c || !s) return VK_NULL_HANDLE;
    lock();
    VkSampler v = sampler_for(c, s);
    if (!sampler_stood_in) sb_pin(&book, (uint64_t)(uintptr_t)v);   // the caller keeps the handle (the draw stand-ins)
    unlock();
    return v;
}

// A slot keeps the sampler its parameters map to until it is registered again or the book retires a sampler
// (book_gen).
VkSampler vk_sampler_by_id_locked(const dpool_ref *pool, int id) {
    VkCtx *c = vk_ctx();
    if (!c) return VK_NULL_HANDLE;
    VkSampler v = VK_NULL_HANDLE;
    DescSlot *d = descriptor_slot(pool, id, 1u << 12, 0);
    if (d && d->kind == DESC_SAMPLER) {
        SampSlot *s = &d->u.sampler;
        if (s->book_gen != book.gen) s->s = s->sp = VK_NULL_HANDLE, s->book_gen = book.gen;
        if (s->s) v = s->s;
        else if ((v = sampler_for(c, &s->p)) && !sampler_stood_in) s->s = v;   // a stand-in is not kept in the slot
    }
    return v;
}

VkSampler vk_sampler_point_by_id_locked(const dpool_ref *pool, int id) {
    VkCtx *c = vk_ctx();
    DescSlot *d = descriptor_slot(pool, id, 1u << 12, 0);
    if (!c || !d || d->kind != DESC_SAMPLER) return VK_NULL_HANDLE;
    SampSlot *s = &d->u.sampler;
    if (s->book_gen != book.gen) s->s = s->sp = VK_NULL_HANDLE, s->book_gen = book.gen;
    if (!s->sp) {
        samp_par k = s->p;
        k.magf = NVN_MAG_FILTER_NEAREST;
        k.minf = k.minf == NVN_MIN_FILTER_LINEAR ? NVN_MIN_FILTER_NEAREST :
                 k.minf > NVN_MIN_FILTER_LINEAR ? NVN_MIN_FILTER_NEAREST_MIPMAP_NEAREST : k.minf;
        k.aniso = 1;
        VkSampler v = sampler_for(c, &k);
        if (sampler_stood_in) return v;   // a stand-in is not kept in the slot
        s->sp = v;
    }
    return s->sp;
}

VkSampler vk_sampler_by_id(const dpool_ref *pool, int id) {
    lock();
    VkSampler v = vk_sampler_by_id_locked(pool, id);
    unlock();
    return v;
}

int vk_sampler_params(const dpool_ref *pool, int id, samp_par *out) {
    lock();
    DescSlot *d = descriptor_slot(pool, id, 1u << 12, 0);
    int ok = d && d->kind == DESC_SAMPLER;
    if (ok) *out = d->u.sampler.p;
    unlock();
    return ok;
}

// A backing lifetime ended. Keep imported entries while another live imported alias still maps the same bytes.
// pool_lock is not held by the caller; taking it through descriptor_key while holding tex_lock preserves lock order.
// The candidates are the slots of the buckets the range or the serial names (desc_buckets); each is checked as the
// whole table's slots were.
void vk_texture_descriptors_retire(uint64_t addr, uint64_t size, uint64_t storage) {
    lock_unfrozen();
    uint64_t first, last;   // bucket ids; a slot keyed at addr - NVN_DESCRIPTOR_BYTES + 1 still overlaps the range
    if (storage) first = last = storage | 1ull << 63;
    else {
        first = (addr >= NVN_DESCRIPTOR_BYTES ? addr - NVN_DESCRIPTOR_BYTES + 1 : 0) >> DESC_BUCKET_SHIFT;
        last = (size && addr <= UINT64_MAX - size ? addr + size - 1 : addr) >> DESC_BUCKET_SHIFT;
    }
    uint32_t cand = 0;
    for (uint64_t id = first; id <= last; id++) {
        const DescBucket *b = nvn_hm_get(&desc_buckets, &id);
        if (b) cand += b->n;
        if (id == UINT64_MAX) break;
    }
    VkDescKey *gone = malloc(sizeof *gone * (size_t)(cand + 1));
    if (!gone) rt_fatal("vk: out of memory retiring descriptors");
    uint32_t n = 0;
    for (uint64_t id = first; id <= last; id++) {
        const DescBucket *b = nvn_hm_get(&desc_buckets, &id);
        for (uint32_t j = 0; b && j < b->n; j++) {
            VkDescKey key = b->v[j]->key;
            if (key.storage != storage) continue;
            if (!storage) {
                if (key.offset >= addr ? key.offset - addr >= size : addr - key.offset >= NVN_DESCRIPTOR_BYTES) continue;
                VkDescKey live;
                if (vk_mem_descriptor_key(key.offset, NVN_DESCRIPTOR_BYTES, &live) && !memcmp(&live, &key, sizeof key)) continue;
            }
            gone[n++] = key;
        }
        if (id == UINT64_MAX) break;
    }
    for (uint32_t i = 0; i < n; i++) {
        DescSlot *d = nvn_hm_del(&descriptors, &gone[i]);
        if (d) desc_bucket_del(d), rgen_bump(d);
        free(d);
    }
    if (n) slots_gen++, samp_gen++;
    free(gone);
    unlock();
}

// ---------------------------------------------------------------- statistics and shutdown
void vk_texture_stats(uint64_t *images, uint64_t *uploads, uint64_t *reuploads) {
    lock();
    if (images) *images = by_key.n;
    if (uploads) *uploads = n_uploads;
    if (reuploads) *reuploads = n_reuploads;
    unlock();
}

void vk_texture_census(VkTexCensus *s) {
    VkCtx *c = vk_ctx();
    memset(s, 0, sizeof *s);
    lock();
    for (uint32_t i = 0; i < by_key.cap; i++) {
        const Tex *e = by_key.vals[i];
        if (!e) continue;
        uint64_t bytes = 0;
        if (e->alloc && c) {
            VmaAllocationInfo ai;
            vmaGetAllocationInfo(c->vma, e->alloc, &ai);
            bytes = ai.size;
        }
        if (e->released) s->released++, s->own_released += e->alloc != NULL, s->bytes_released += bytes;
        else s->live++, s->own_live += e->alloc != NULL, s->bytes_live += bytes;
    }
    unlock();
}

void vk_texture_shutdown(void) {
    VkCtx *c = vk_ctx();
    lock();
    for (int i = 0; i < nwbp && c; i++) vmaDestroyBuffer(c->vma, wbp[i].sb, wbp[i].sa);   // copies never polled
    free(wbp);
    wbp = NULL, nwbp = cwbp = 0;
    Tex **list = malloc(sizeof *list * (size_t)(by_key.n + 1));
    int n = 0;
    for (uint32_t i = 0; i < by_key.cap; i++)
        if (by_key.vals[i]) list[n++] = by_key.vals[i];
    for (int i = 0; i < n; i++) destroy_tex(list[i]);
    free(list);
    for (uint32_t i = 0; i < samplers.cap; i++) free(samplers.vals[i]);
    sb_free(&book, c ? sampler_destroy : NULL, NULL);
    free(by_key.keys), free(by_key.vals), free(by_addr.keys), free(by_addr.vals), free(samplers.keys), free(samplers.vals);
    by_key = (nvn_hmap){.klen = sizeof(TexKey)};
    by_addr = (nvn_hmap){.klen = 8};
    samplers = (nvn_hmap){.klen = sizeof(samp_par)};
    for (uint32_t i = 0; i < descriptors.cap; i++) free(descriptors.vals[i]);
    free(descriptors.keys), free(descriptors.vals);
    descriptors = (nvn_hmap){.klen = sizeof(VkDescKey)};
    for (uint32_t i = 0; i < desc_buckets.cap; i++)
        if (desc_buckets.vals[i]) free(((DescBucket *)desc_buckets.vals[i])->v), free(desc_buckets.vals[i]);
    free(desc_buckets.keys), free(desc_buckets.vals);
    desc_buckets = (nvn_hmap){.klen = sizeof(uint64_t)};
    nreleased = 0;
    rel_head = rel_tail = NULL;
    unlock();
}
