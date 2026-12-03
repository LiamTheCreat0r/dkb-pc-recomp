// The Metal back end's textures and samplers: an MTLTexture cache keyed as vk_texture.c keys its images (the storage's
// GPU address and the texture descriptor), the texture and sampler descriptor slots the game registers, views for what
// a shader binding reads (its texture type, the view's levels, layers and format, the swizzle), and MTLSamplerStates.
//
// Content: a texture whose storage the CPU can see is uploaded at its first use, and again after the host wrote its
// storage (GfxBackend.guest_written) or the game wrote texels into it (WriteTexels). The upload deswizzles every level
// and layer into a staging buffer (tex_deswizzle.c) and queues one copy per subresource, which the replay records into
// its command buffer before the draw that samples the texture (mtl_texture_flush). A texture in GPU-only storage (the
// game's render targets) has no upload. As in vk_texture.c (after MacNativeGames hle_nvn.c), a slot whose texture was
// finalized follows the live texture at the same storage, preferring one that differs only in its swizzle.
#include "gfx.h"   // DKB_METAL4
#if DKB_METAL4    // the macOS 26 SDK's Metal 4; an older SDK builds this file empty

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <float.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "host.h"
#include "mtl_int.h"
#include "nvn_api.h"
#include "nvn_tex.h"
#include "platform/platform.h"
#include "tex.h"

#define LOG_ONCE(...) do { static int once_; if (!once_) { once_ = 1; rt_log(__VA_ARGS__); } } while (0)

typedef struct {
    uint64_t addr;
    nvn_texdesc d;
    uint8_t has_layout, layout[8], pad[7];
} TexKey;

typedef struct View { struct View *next; uint64_t key[3]; id<MTLTexture> tex; } View;
struct MtlTex {
    TexKey key;
    tex_t t;
    id<MTLTexture> tex;
    MTLPixelFormat fmt;
    MtlFormatInfo fi;
    MTLTextureType type;
    uint32_t layers;                  // array layers (cube faces counted)
    int released, stale, uploaded, gpu_written;
    int shared;                       // tex is another entry's image (or a view of it): no upload of its own
    int hashed;                       // chash is the storage hash taken just before the last upload
    uint64_t chash;
    uint32_t checked;                 // the submission epoch of the last storage check (fresh)
    View *views;
    struct MtlTex *next, *next_at;    // hash chain; other entries at the same storage address
};

// ---- small hash tables
#define TB 8192
static MtlTex *by_key[TB], *by_addr[TB];
static PlatRMutex tlock = PLAT_RMUTEX_INIT;

static uint64_t fnv(const void *p, size_t n) {
    uint64_t h = 1469598103934665603ull;
    for (size_t i = 0; i < n; i++) h = (h ^ ((const uint8_t *)p)[i]) * 1099511628211ull;
    return h;
}

static void make_key(const tex_t *t, TexKey *k) {
    memset(k, 0, sizeof *k);
    k->addr = (uintptr_t)t->mem;
    k->d = t->d;
    k->d.swizzle_r = k->d.swizzle_g = k->d.swizzle_b = k->d.swizzle_a = 0;   // the swizzle is a view matter
    k->d.swizzle_pad = 0;
    k->has_layout = t->has_layout;
    if (t->has_layout) memcpy(k->layout, t->layout, 8);
}

static uint32_t addr_slot(uint64_t a) { return (uint32_t)((a >> 8) * 0x9E3779B97F4A7C15ull >> 51) & (TB - 1); }

// ---- creation
static MTLTextureType type_of(const nvn_texdesc *d) {
    switch (d->target) {
    case NVN_TEXTURE_TARGET_1D: return MTLTextureType1D;
    case NVN_TEXTURE_TARGET_1D_ARRAY: return MTLTextureType1DArray;
    case NVN_TEXTURE_TARGET_3D: return MTLTextureType3D;
    case NVN_TEXTURE_TARGET_2D_ARRAY: return MTLTextureType2DArray;
    case NVN_TEXTURE_TARGET_2D_MULTISAMPLE: return MTLTextureType2DMultisample;
    case NVN_TEXTURE_TARGET_2D_MULTISAMPLE_ARRAY: return MTLTextureType2DMultisampleArray;
    case NVN_TEXTURE_TARGET_CUBEMAP: return MTLTextureTypeCube;
    case NVN_TEXTURE_TARGET_CUBEMAP_ARRAY: return MTLTextureTypeCubeArray;
    case NVN_TEXTURE_TARGET_BUFFER: return MTLTextureTypeTextureBuffer;
    default: return MTLTextureType2D;   // 2D, RECTANGLE
    }
}

static int is_compressed(MTLPixelFormat f) {
    return (f >= MTLPixelFormatBC1_RGBA && f <= MTLPixelFormatBC7_RGBAUnorm_sRGB) ||
           (f >= MTLPixelFormatASTC_4x4_sRGB && f <= MTLPixelFormatASTC_12x12_HDR);
}

static int is_depth(MTLPixelFormat f) {
    return f == MTLPixelFormatDepth16Unorm || f == MTLPixelFormatDepth32Float || f == MTLPixelFormatStencil8 ||
           f == MTLPixelFormatDepth32Float_Stencil8;
}

// A live entry at t's storage whose image t can share: the same size, levels, layers and samples, and the same bytes
// per block, so the storage holds the same texels whatever the format. The game samples its render targets through
// descriptors that differ from the ones it rendered with (flags, a format of the same size); on Vulkan both images
// alias the pool memory (vk_texture.c), here the later one is a view of the earlier one. Texture lock held.
static MtlTex *shareable(const tex_t *t, MTLPixelFormat fmt) {
    int bw, bh, bpb = nvn_fmt_bpb(t->d.format, &bw, &bh);
    for (MtlTex *o = by_addr[addr_slot((uintptr_t)t->mem)]; o; o = o->next_at) {
        const nvn_texdesc *a = &o->t.d, *b = &t->d;
        if (o->released || !o->tex || o->key.addr != (uintptr_t)t->mem) continue;
        int ow, oh, obpb = nvn_fmt_bpb(a->format, &ow, &oh);
        if (a->width != b->width || a->height != b->height || a->depth != b->depth || a->levels != b->levels ||
            a->samples != b->samples || obpb != bpb || ow != bw || oh != bh || a->target != b->target)
            continue;
        // Metal casts between ordinary colour formats of one size; depth, packed float and compressed ones only to
        // themselves
        int special = is_depth(o->fmt) || is_depth(fmt) || is_compressed(o->fmt) || is_compressed(fmt) ||
                      o->fmt == MTLPixelFormatRG11B10Float || fmt == MTLPixelFormatRG11B10Float ||
                      o->fmt == MTLPixelFormatRGB9E5Float || fmt == MTLPixelFormatRGB9E5Float;
        if (special && o->fmt != fmt) continue;
        return o;
    }
    return NULL;
}

static MtlTex *create(const tex_t *t, const TexKey *k) {
    MtlTex *e = calloc(1, sizeof *e);
    e->key = *k, e->t = *t;
    e->fmt = mtl_nvn_format(t->d.format, &e->fi);
    e->type = type_of(&t->d);
    nvn_texlayout L;
    nvn_tex_layout(&t->d, &L);
    e->layers = L.layers ? L.layers : 1;
    MtlTex *o = e->fmt != MTLPixelFormatInvalid ? shareable(t, e->fmt) : NULL;
    if (o) {
        e->tex = o->fmt == e->fmt ? o->tex
               : [o->tex newTextureViewWithPixelFormat:e->fmt textureType:o->tex.textureType
                                                levels:NSMakeRange(0, o->tex.mipmapLevelCount)
                                                slices:NSMakeRange(0, o->tex.arrayLength * (o->tex.textureType == MTLTextureTypeCube ||
                                                                                            o->tex.textureType == MTLTextureTypeCubeArray ? 6 : 1))];
        if (e->tex) {
            e->gpu_written = o->gpu_written, e->uploaded = 1, e->shared = 1;
            return e;
        }
    }
    if (e->fmt == MTLPixelFormatInvalid) {
        LOG_ONCE("mtl: NVN format %#x has no Metal format (first texture %p): sampled as zero", t->d.format, t->mem);
        return e;
    }
    if (e->type == MTLTextureTypeTextureBuffer) {
        LOG_ONCE("mtl: buffer textures are not on the Metal back end yet (first %p): sampled as zero", t->mem);
        return e;
    }
    @autoreleasepool {
        MTLTextureDescriptor *d = [MTLTextureDescriptor new];
        d.textureType = e->type;
        d.pixelFormat = e->fmt;
        d.width = t->d.width ? t->d.width : 1;
        d.height = e->type == MTLTextureType1D || e->type == MTLTextureType1DArray ? 1 : (t->d.height ? t->d.height : 1);
        d.depth = e->type == MTLTextureType3D ? (t->d.depth ? t->d.depth : 1) : 1;
        d.mipmapLevelCount = t->d.levels ? t->d.levels : 1;
        int ms = e->type == MTLTextureType2DMultisample || e->type == MTLTextureType2DMultisampleArray;
        if (ms) d.mipmapLevelCount = 1, d.sampleCount = t->d.samples > 1 ? t->d.samples : 1;
        uint32_t arr = e->layers;
        if (e->type == MTLTextureTypeCube || e->type == MTLTextureTypeCubeArray) arr /= 6;
        d.arrayLength = e->type == MTLTextureType1DArray || e->type == MTLTextureType2DArray ||
                                e->type == MTLTextureType2DMultisampleArray || e->type == MTLTextureTypeCubeArray
                            ? (arr ? arr : 1) : 1;
        MTLTextureUsage u = MTLTextureUsageShaderRead | MTLTextureUsagePixelFormatView;
        if (!is_compressed(e->fmt)) u |= MTLTextureUsageRenderTarget;
        if (!is_compressed(e->fmt) && !is_depth(e->fmt) && !e->fi.expand_rgb) u |= MTLTextureUsageShaderWrite;
        d.usage = u;
        d.storageMode = MTLStorageModePrivate;
        d.hazardTrackingMode = MTLHazardTrackingModeUntracked;
        e->tex = [mtl_device() newTextureWithDescriptor:d];
        if (!e->tex) {
            rt_log("mtl: texture %p (%ux%ux%u, %u levels, NVN format %#x, target %d) cannot be created", t->mem,
                   t->d.width, t->d.height, t->d.depth, t->d.levels, t->d.format, t->d.target);
            return e;
        }
        e->tex.label = [NSString stringWithFormat:@"tex %p fmt %#x", t->mem, t->d.format];
        mtl_residency_add(e->tex);
    }
    return e;
}

// ---- the storage check (vk_texture.c's content hash for untracked storage, #120): macOS has no write watch, so the
// storage of a texture the CPU sees is hashed at its first binding in each submission and uploaded again when the hash
// differs from the one taken before its last upload. The game writes glyphs into its font atlas while it runs.
static uint32_t epoch = 1;

// Moves whenever a descriptor, a texture's life or its storage may have changed: what the replay remembers of a texture
// handle (mtl_exec.m TexMemo) holds only while this stands still.
static uint32_t generation;
uint32_t mtl_texture_generation(void) { return __atomic_load_n(&generation, __ATOMIC_RELAXED); }
static void generation_next(void) { __atomic_add_fetch(&generation, 1, __ATOMIC_RELAXED); }

void mtl_texture_new_epoch(void) {
    __atomic_add_fetch(&epoch, 1, __ATOMIC_RELAXED);
    generation_next();
}

static inline uint64_t rotl64(uint64_t x, int r) { return x << r | x >> (64 - r); }

// vk_texture.c storage_hash: four xxHash64-style lanes over 32-byte blocks, then the tail and a final mix.
static uint64_t bytes_hash(const uint8_t *p, uint64_t n) {
    const uint64_t P1 = 0x9e3779b185ebca87ull, P2 = 0xc2b2ae3d27d4eb4full;
    uint64_t a = P1 + P2, b = P2, c = 0, d = 0 - P1, i = 0;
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

static int upload(MtlTex *e);

// A texture about to be bound: its storage checked once per submission (texture lock held).
static void fresh(MtlTex *e) {
    uint32_t ep = __atomic_load_n(&epoch, __ATOMIC_RELAXED);
    if (!e || e->checked == ep || e->gpu_written || e->shared || !e->tex || !e->t.mem || nvn_gpu_only((uintptr_t)e->t.mem))
        return;
    e->checked = ep;
    nvn_texlayout L;
    nvn_tex_layout(&e->t.d, &L);
    const uint8_t *p = mtl_mem_host((uintptr_t)e->t.mem, L.size);
    if (!p) return;
    if (e->hashed && bytes_hash(p, L.size) == e->chash) return;
    upload(e);
}

// ---- uploads, queued for the replay's command buffer
typedef struct { id<MTLBuffer> src; id<MTLTexture> dst; uint64_t off; uint32_t row, image, w, h, d, level, slice; } Upload;
static Upload *ups;
static int n_ups, cap_ups;

static uint32_t mip(uint32_t v, unsigned l) { v >>= l; return v ? v : 1; }

// The alpha that 3-component formats read (TexVkFormat.expand_rgb), as bytes of one component of size cs.
static void one_of(VkFormat f, unsigned cs, uint8_t *out) {
    memset(out, 0, cs);
    switch (f) {
    case VK_FORMAT_R8G8B8A8_UNORM: out[0] = 0xff; break;
    case VK_FORMAT_R8G8B8A8_SNORM: out[0] = 0x7f; break;
    case VK_FORMAT_R16G16B16A16_SFLOAT: out[0] = 0x00, out[1] = 0x3c; break;
    case VK_FORMAT_R16G16B16A16_UNORM: out[0] = out[1] = 0xff; break;
    case VK_FORMAT_R16G16B16A16_SNORM: out[0] = 0xff, out[1] = 0x7f; break;
    case VK_FORMAT_R32G32B32A32_SFLOAT: { float one = 1.0f; memcpy(out, &one, 4); break; }
    default: out[0] = 1;   // integer formats
    }
}

static int upload(MtlTex *e) {
    const tex_t *t = &e->t;
    // depth and stencil storage has the Maxwell layout (Z24S8 packed): converting it is not done, and Metal copies no
    // buffer into a combined depth-stencil texture
    if (!e->tex || !t->mem || nvn_gpu_only((uintptr_t)t->mem) || is_depth(e->fmt)) return 0;
    nvn_texlayout L;
    nvn_tex_layout(&t->d, &L);
    uint8_t *storage = mtl_mem_host((uintptr_t)t->mem, L.size);
    if (!storage) return 0;
    // taken before the copy: a guest write racing it leaves the hash older than the image, which costs one more upload
    e->chash = bytes_hash(storage, L.size), e->hashed = 1;
    e->checked = __atomic_load_n(&epoch, __ATOMIC_RELAXED);
    int bw = 1, bh = 1, bpb = nvn_fmt_bpb(t->d.format, &bw, &bh);
    if (bpb <= 0 || t->d.samples > 1) return 0;
    unsigned levels = t->d.levels ? t->d.levels : 1, layers = e->layers;
    int one_d = e->type == MTLTextureType1D || e->type == MTLTextureType1DArray;
    // staging size: every level and layer as linear rows (expanded when 3-component)
    unsigned out_bpb = e->fi.expand_rgb ? (unsigned)bpb / 3 * 4 : (unsigned)bpb;
    uint64_t total = 0;
    for (unsigned l = 0; l < levels; l++) {
        uint32_t w = mip(t->d.width, l), h = one_d ? 1 : mip(t->d.height, l), dd = e->type == MTLTextureType3D ? mip(t->d.depth, l) : 1;
        uint64_t row = (uint64_t)((w + bw - 1) / bw) * out_bpb, rows = (h + bh - 1) / bh;
        total += ((row * rows * dd + 255) & ~255ull) * layers;
    }
    id<MTLBuffer> stage = [mtl_device() newBufferWithLength:total options:MTLResourceStorageModeShared];
    if (!stage) return 0;
    uint8_t *base = stage.contents, *tmp = NULL;
    uint64_t at = 0;
    for (unsigned l = 0; l < levels; l++) {
        uint32_t w = mip(t->d.width, l), h = one_d ? 1 : mip(t->d.height, l), dd = e->type == MTLTextureType3D ? mip(t->d.depth, l) : 1;
        uint32_t brow = (w + bw - 1) / bw, rows = (h + bh - 1) / bh;
        uint64_t in_row = (uint64_t)brow * (unsigned)bpb, out_row = (uint64_t)brow * out_bpb;
        for (unsigned s = 0; s < layers; s++) {
            uint8_t *dst = base + at;
            if (e->fi.expand_rgb) {
                tmp = realloc(tmp, in_row * rows * dd);
                if (nvn_deswizzle(&t->d, l, s, storage, tmp, in_row)) continue;
                unsigned cs = (unsigned)bpb / 3;
                uint8_t one[4];
                one_of(e->fi.vk, cs, one);
                for (uint64_t i = 0; i < (uint64_t)brow * rows * dd; i++) {
                    memcpy(dst + i * out_bpb, tmp + i * (unsigned)bpb, (size_t)bpb);
                    memcpy(dst + i * out_bpb + (unsigned)bpb, one, cs);
                }
            } else if (nvn_deswizzle(&t->d, l, s, storage, dst, out_row)) {
                continue;
            }
            if (n_ups == cap_ups) {   // the new slots start zeroed: they hold object pointers
                int cap = cap_ups ? cap_ups * 2 : 256;
                ups = realloc(ups, (size_t)cap * sizeof *ups);
                memset((void *)(ups + cap_ups), 0, (size_t)(cap - cap_ups) * sizeof *ups);
                cap_ups = cap;
            }
            Upload *u = &ups[n_ups++];
            *u = (Upload){0};
            u->src = stage, u->dst = e->tex, u->off = at, u->row = (uint32_t)out_row, u->image = (uint32_t)(out_row * rows);
            u->w = w, u->h = h, u->d = dd, u->level = l, u->slice = s;
            at += (out_row * rows * dd + 255) & ~255ull;
        }
    }
    free(tmp);
    mtl_residency_add(stage);   // dropped with the batch after the copies ran (mtl_texture_flush)
    return 1;
}

int mtl_texture_pending(void) {
    mtl_tex_lock();
    int n = n_ups;
    mtl_tex_unlock();
    return n;
}

void mtl_texture_flush(id<MTL4ComputeCommandEncoder> enc, NSMutableArray *keep) {
    mtl_tex_lock();
    for (int i = 0; i < n_ups; i++) {
        Upload *u = &ups[i];
        [enc copyFromBuffer:u->src sourceOffset:u->off sourceBytesPerRow:u->row sourceBytesPerImage:u->image
                 sourceSize:MTLSizeMake(u->w, u->h, u->d) toTexture:u->dst destinationSlice:u->slice
           destinationLevel:u->level destinationOrigin:MTLOriginMake(0, 0, 0)];
        if (keep && (i == 0 || ups[i - 1].src != u->src)) [keep addObject:u->src];
    }
    for (int i = 0; i < n_ups; i++) ups[i].src = nil, ups[i].dst = nil;
    n_ups = 0;
    mtl_tex_unlock();
}

// ---- entries
void mtl_tex_lock(void) { plat_rmutex_lock(&tlock); }
void mtl_tex_unlock(void) { plat_rmutex_unlock(&tlock); }

// The entry of t, made (and its upload queued) at the first call; texture lock held.
static MtlTex *entry_of(const tex_t *t) {
    TexKey k;
    make_key(t, &k);
    uint64_t h = fnv(&k, sizeof k);
    for (MtlTex *e = by_key[h & (TB - 1)]; e; e = e->next)
        if (!memcmp(&e->key, &k, sizeof k)) {
            if (e->released) e->released = 0, e->t = *t;
            if (e->stale) e->stale = 0, e->gpu_written ? 0 : upload(e);   // GPU-owned: the image is newer
            return e;
        }
    MtlTex *e = create(t, &k);
    e->next = by_key[h & (TB - 1)], by_key[h & (TB - 1)] = e;
    uint32_t a = addr_slot(k.addr);
    e->next_at = by_addr[a], by_addr[a] = e;
    if (!e->shared) e->uploaded = upload(e);
    return e;
}

MtlTex *mtl_texture_get(const tex_t *t) {
    if (!t || !t->mem) return NULL;
    mtl_tex_lock();
    MtlTex *e = entry_of(t);
    mtl_tex_unlock();
    return e;
}

id<MTLTexture> mtl_texture_image(const MtlTex *e) { return e ? e->tex : nil; }
MTLPixelFormat mtl_texture_format(const MtlTex *e) { return e ? e->fmt : MTLPixelFormatInvalid; }
const tex_t *mtl_texture_obj(const MtlTex *e) { return e ? &e->t : NULL; }
// The GPU wrote e's image: every entry that shares it is GPU-owned too.
void mtl_texture_written(MtlTex *e) {
    if (!e || e->gpu_written) return;
    mtl_tex_lock();
    e->gpu_written = 1;
    id<MTLTexture> base = e->tex.parentTexture ? e->tex.parentTexture : e->tex;
    for (MtlTex *o = by_addr[addr_slot(e->key.addr)]; o; o = o->next_at)
        if (o->tex && (o->tex == base || o->tex.parentTexture == base)) o->gpu_written = 1;
    mtl_tex_unlock();
}

int mtl_texture_gpu_written(const tex_t *t, MtlTex **out) {
    *out = NULL;
    if (!t || !t->mem) return 0;
    TexKey k;
    make_key(t, &k);
    uint64_t h = fnv(&k, sizeof k);
    mtl_tex_lock();
    for (MtlTex *e = by_key[h & (TB - 1)]; e; e = e->next)
        if (!memcmp(&e->key, &k, sizeof k) && e->gpu_written) *out = e;
    mtl_tex_unlock();
    return *out != NULL;
}

void mtl_texture_release(const tex_t *t) {
    generation_next();
    if (!t || !t->mem) return;
    TexKey k;
    make_key(t, &k);
    uint64_t h = fnv(&k, sizeof k);
    mtl_tex_lock();
    for (MtlTex *e = by_key[h & (TB - 1)]; e; e = e->next)
        if (!memcmp(&e->key, &k, sizeof k)) e->released = 1;
    mtl_tex_unlock();
}

// The host wrote [addr, addr + size): textures with storage there upload again at their next use, unless the GPU has
// rendered into them since their upload (MacNativeGames nvn_mtl.m tex_mtl's "GPU-owned" rule, as vk_texture.c keeps
// it): their image is newer than the storage, which no write-back has updated.
void mtl_texture_guest_written(uint64_t addr, uint64_t size) {
    generation_next();
    mtl_tex_lock();
    for (int i = 0; i < TB; i++)
        for (MtlTex *e = by_key[i]; e; e = e->next) {
            nvn_texlayout L;
            nvn_tex_layout(&e->t.d, &L);
            if (e->key.addr < addr + size && addr < e->key.addr + L.size) e->stale = 1;
        }
    mtl_tex_unlock();
}

// ---- descriptor slots (guest threads register, the replay reads)
typedef struct Slot {
    struct Slot *next;
    uint64_t at;                      // the descriptor's address: pool + 32 * id
    int kind;                         // 1 texture, 2 sampler
    tex_t t;
    view_t v;
    int has_view;
    samp_par p;
    id<MTLSamplerState> samp;
} Slot;
#define SB 65536
static Slot *slots[SB];

static Slot *slot_at(uint64_t at, int make) {   // lock held
    uint32_t i = (uint32_t)((at >> 5) * 0x9E3779B97F4A7C15ull >> 48) & (SB - 1);
    for (Slot *s = slots[i]; s; s = s->next)
        if (s->at == at) return s;
    if (!make) return NULL;
    Slot *s = calloc(1, sizeof *s);
    s->at = at, s->next = slots[i], slots[i] = s;
    return s;
}

void mtl_texture_register(const dpool_ref *pool, int slot, const tex_t *t, const view_t *v) {
    generation_next();
    if (!pool || slot < 0 || (uint32_t)slot >= pool->count) return;
    mtl_tex_lock();
    Slot *s = slot_at(pool->addr + (uint64_t)slot * NVN_DESCRIPTOR_BYTES, 1);
    s->kind = 1, s->t = *t, s->has_view = v != NULL;
    if (v) s->v = *v;
    else memset(&s->v, 0, sizeof s->v);
    mtl_tex_unlock();
}

void mtl_sampler_register(const dpool_ref *pool, int slot, const samp_par *p) {
    generation_next();
    if (!pool || slot < 0 || (uint32_t)slot >= pool->count) return;
    mtl_tex_lock();
    Slot *s = slot_at(pool->addr + (uint64_t)slot * NVN_DESCRIPTOR_BYTES, 1);
    s->kind = 2, s->p = *p, s->samp = nil;
    mtl_tex_unlock();
}

static int same_but_swizzle(const TexKey *a, const TexKey *b) { return !memcmp(a, b, sizeof *a); }

// The entry a texture slot names, with its view; NULL when the slot names none. Texture lock held.
static MtlTex *slot_tex(const dpool_ref *pool, int slot, view_t *v, int *has_view, tex_t *obj) {
    if (!pool || !pool->addr || slot < 0 || (uint32_t)slot >= pool->count) return NULL;
    Slot *s = slot_at(pool->addr + (uint64_t)slot * NVN_DESCRIPTOR_BYTES, 0);
    if (!s || s->kind != 1 || !s->t.mem) return NULL;
    *v = s->v, *has_view = s->has_view;
    if (obj) *obj = s->t;
    // An entry serves every texture object at its storage whatever their swizzles (make_key), and keeps the descriptor of
    // the first one met: the swizzle this slot's object asks for travels with the view. Taken from the first object, a
    // shadow texture of the HUD read alpha one instead of its red channel and drew solid dark boxes.
    if (!*has_view) memset(v, 0, sizeof *v);
    if (!v->set_swizzle) {
        const nvn_texdesc *d = &s->t.d;
        int own_swizzle = d->swizzle_r || d->swizzle_g || d->swizzle_b || d->swizzle_a;
        v->swz[0] = own_swizzle ? d->swizzle_r : NVN_TEXTURE_SWIZZLE_R, v->swz[1] = own_swizzle ? d->swizzle_g : NVN_TEXTURE_SWIZZLE_G;
        v->swz[2] = own_swizzle ? d->swizzle_b : NVN_TEXTURE_SWIZZLE_B, v->swz[3] = own_swizzle ? d->swizzle_a : NVN_TEXTURE_SWIZZLE_A;
        v->set_swizzle = 1, *has_view = 1;
    }
    TexKey k;
    make_key(&s->t, &k);
    uint64_t h = fnv(&k, sizeof k);
    MtlTex *own = NULL;
    for (MtlTex *e = by_key[h & (TB - 1)]; e; e = e->next)
        if (!memcmp(&e->key, &k, sizeof k)) { own = e; break; }
    if (own && !own->released) {
        if (own->stale) own->stale = 0, own->gpu_written ? 0 : upload(own);   // GPU-owned: the image is newer
        fresh(own);
        return own;
    }
    // a finalized slot follows the live texture at its storage (vk_texture.c slot_resolve)
    MtlTex *any = NULL;
    for (MtlTex *p = by_addr[addr_slot(k.addr)]; p; p = p->next_at) {
        if (p->released || p->key.addr != k.addr) continue;
        if (!any) any = p;
        if (same_but_swizzle(&p->key, &k)) return fresh(p), p;
    }
    if (any) return fresh(any), any;
    return entry_of(&s->t);
}

// ---- views
static MTLTextureSwizzle swz(uint8_t s, int comp) {
    switch (s) {
    case NVN_TEXTURE_SWIZZLE_ZERO: return MTLTextureSwizzleZero;
    case NVN_TEXTURE_SWIZZLE_ONE: return MTLTextureSwizzleOne;
    case NVN_TEXTURE_SWIZZLE_R: return MTLTextureSwizzleRed;
    case NVN_TEXTURE_SWIZZLE_G: return MTLTextureSwizzleGreen;
    case NVN_TEXTURE_SWIZZLE_B: return MTLTextureSwizzleBlue;
    case NVN_TEXTURE_SWIZZLE_A: return MTLTextureSwizzleAlpha;
    default: return (MTLTextureSwizzle)(MTLTextureSwizzleRed + comp);
    }
}

// The Metal texture type a shader binding of Ryujinx SamplerType t reads (GfxShaderRes.type).
static MTLTextureType shader_type(uint16_t t) {
    int arr = (t & 0x100) != 0, ms = (t & 0x200) != 0;
    switch (t & 0xff) {
    case 1: return arr ? MTLTextureType1DArray : MTLTextureType1D;
    case 2: return MTLTextureTypeTextureBuffer;
    case 4: return MTLTextureType3D;
    case 5: return arr ? MTLTextureTypeCubeArray : MTLTextureTypeCube;
    default: return ms ? (arr ? MTLTextureType2DMultisampleArray : MTLTextureType2DMultisample)
                       : (arr ? MTLTextureType2DArray : MTLTextureType2D);
    }
}

static int is_array(MTLTextureType t) {
    return t == MTLTextureType1DArray || t == MTLTextureType2DArray || t == MTLTextureType2DMultisampleArray ||
           t == MTLTextureTypeCubeArray;
}

static MTLTextureType nvn_view_type(int target) {
    nvn_texdesc d = {0};
    d.target = target;
    return type_of(&d);
}

// A view of e for a binding of shader type stype (0: the texture's own type) through NVN view v. nil when Metal has no
// such view (the caller binds a stand-in). Texture lock held.
static id<MTLTexture> view_of(MtlTex *e, const view_t *v, int has_view, uint16_t stype, int storage) {
    if (!e->tex) return nil;
    view_t vv;
    memset(&vv, 0, sizeof vv);
    if (has_view && v) vv = *v;
    MTLPixelFormat fmt = e->fmt;
    MtlFormatInfo fi = e->fi;
    if (vv.set_format && vv.format && vv.format != (uint16_t)e->t.d.format) {
        MTLPixelFormat f = mtl_nvn_format(vv.format, &fi);
        if (f != MTLPixelFormatInvalid) fmt = f;
        else fi = e->fi;
    }
    if (vv.set_dsmode && vv.dsmode == NVN_TEXTURE_DEPTH_STENCIL_MODE_STENCIL && fmt == MTLPixelFormatDepth32Float_Stencil8)
        fmt = MTLPixelFormatX32_Stencil8;
    uint32_t levels = e->tex.mipmapLevelCount, base_level = 0, nlevels = levels;
    if (vv.set_levels) {
        base_level = vv.base_level < levels ? vv.base_level : levels - 1;
        nlevels = vv.nlevels ? vv.nlevels : levels - base_level;
        if (base_level + nlevels > levels) nlevels = levels - base_level;
    }
    uint32_t base_layer = 0, nlayers = e->layers;
    if (vv.set_layers) {
        base_layer = vv.min_layer < e->layers ? vv.min_layer : e->layers - 1;
        nlayers = vv.nlayers ? vv.nlayers : e->layers - base_layer;
        if (base_layer + nlayers > e->layers) nlayers = e->layers - base_layer;
    }
    MTLTextureType type = vv.set_target ? nvn_view_type(vv.target) : e->type;
    if (stype) {
        MTLTextureType want = shader_type(stype);
        if (want == MTLTextureTypeTextureBuffer) return nil;
        if (want != type) {
            // the compatible changes: 2D <-> 2D array, cube <-> 2D array, cube array <-> 2D array, 1D <-> 1D array
            int ok = 0;
            MTLTextureType base = e->type;
            if ((want == MTLTextureType2D || want == MTLTextureType2DArray) &&
                (base == MTLTextureType2D || base == MTLTextureType2DArray || base == MTLTextureTypeCube ||
                 base == MTLTextureTypeCubeArray))
                ok = 1;
            if ((want == MTLTextureTypeCube || want == MTLTextureTypeCubeArray) &&
                (base == MTLTextureTypeCube || base == MTLTextureTypeCubeArray || base == MTLTextureType2DArray) &&
                nlayers >= 6)
                ok = 1;
            if ((want == MTLTextureType1D || want == MTLTextureType1DArray) &&
                (base == MTLTextureType1D || base == MTLTextureType1DArray))
                ok = 1;
            if ((want == MTLTextureType2DMultisample || want == MTLTextureType2DMultisampleArray) &&
                (base == MTLTextureType2DMultisample || base == MTLTextureType2DMultisampleArray))
                ok = 1;
            if (!ok) return nil;
            type = want;
        }
        if (type == MTLTextureType2D || type == MTLTextureType1D || type == MTLTextureType2DMultisample) nlayers = 1;
        if (type == MTLTextureTypeCube) nlayers = 6;
        if (type == MTLTextureTypeCubeArray) nlayers -= nlayers % 6;
    }
    if (!is_array(type) && type != MTLTextureTypeCube && type != MTLTextureType3D) nlayers = 1;
    if (type == MTLTextureType3D) base_layer = 0, nlayers = 1;
    // swizzle: the descriptor's and the view's, then the format's component order and its alpha-one rule
    uint8_t s[4] = {NVN_TEXTURE_SWIZZLE_R, NVN_TEXTURE_SWIZZLE_G, NVN_TEXTURE_SWIZZLE_B, NVN_TEXTURE_SWIZZLE_A};
    const nvn_texdesc *d = &e->t.d;
    if (d->swizzle_r || d->swizzle_g || d->swizzle_b || d->swizzle_a) {
        s[0] = d->swizzle_r, s[1] = d->swizzle_g, s[2] = d->swizzle_b, s[3] = d->swizzle_a;
    }
    if (vv.set_swizzle) memcpy(s, vv.swz, 4);
    if (fi.alpha_one)
        for (int i = 0; i < 4; i++)
            if (s[i] == NVN_TEXTURE_SWIZZLE_A) s[i] = NVN_TEXTURE_SWIZZLE_ONE;
    if (fi.chan[0])   // the image holds component c of NVN in image component j where chan[c] names j
        for (int i = 0; i < 4; i++)
            if (s[i] >= NVN_TEXTURE_SWIZZLE_R && s[i] <= NVN_TEXTURE_SWIZZLE_A) s[i] = fi.chan[s[i] - NVN_TEXTURE_SWIZZLE_R];
    MTLTextureSwizzleChannels sw = MTLTextureSwizzleChannelsMake(swz(s[0], 0), swz(s[1], 1), swz(s[2], 2), swz(s[3], 3));
    if (storage || is_depth(fmt))   // writable and depth views take none
        sw = MTLTextureSwizzleChannelsMake(MTLTextureSwizzleRed, MTLTextureSwizzleGreen, MTLTextureSwizzleBlue, MTLTextureSwizzleAlpha);
    uint64_t key[3] = {(uint64_t)fmt | (uint64_t)type << 32 | (uint64_t)(storage != 0) << 40,
                       (uint64_t)base_level | (uint64_t)nlevels << 16 | (uint64_t)base_layer << 32 | (uint64_t)nlayers << 48,
                       (uint64_t)s[0] | (uint64_t)s[1] << 8 | (uint64_t)s[2] << 16 | (uint64_t)s[3] << 24};
    for (View *w = e->views; w; w = w->next)
        if (!memcmp(w->key, key, sizeof key)) return w->tex;
    id<MTLTexture> t = nil;
    @autoreleasepool {
        if (fmt == e->fmt && type == e->type && base_level == 0 && nlevels == levels && base_layer == 0 &&
            nlayers == e->layers && sw.red == MTLTextureSwizzleRed && sw.green == MTLTextureSwizzleGreen &&
            sw.blue == MTLTextureSwizzleBlue && sw.alpha == MTLTextureSwizzleAlpha)
            t = e->tex;
        else
            t = [e->tex newTextureViewWithPixelFormat:fmt textureType:type levels:NSMakeRange(base_level, nlevels)
                                               slices:NSMakeRange(base_layer, nlayers) swizzle:sw];
    }
    if (!t) {
        LOG_ONCE("mtl: a view (format %d, type %d) of texture %p cannot be made", (int)fmt, (int)type, e->t.mem);
        return nil;
    }
    View *w = calloc(1, sizeof *w);
    memcpy(w->key, key, sizeof key);
    w->tex = t, w->next = e->views, e->views = w;
    return t;
}

id<MTLTexture> mtl_texture_view(MtlTex *e, const view_t *v, int has_view, uint16_t stype, int storage) {
    if (!e) return nil;
    mtl_tex_lock();
    id<MTLTexture> t = view_of(e, v, has_view, stype, storage);
    mtl_tex_unlock();
    return t;
}

// The view a pass attaches: the view's level and layers as 2D (2D array for several layers, multisampled kept), in its
// format. A cube's faces and a 3D texture's first level are attached as 2D layers.
id<MTLTexture> mtl_texture_target_view(MtlTex *e, const view_t *v, int has_view) {
    if (!e || !e->tex) return nil;
    mtl_tex_lock();
    view_t vv;
    memset(&vv, 0, sizeof vv);
    if (has_view && v) vv = *v;
    MTLPixelFormat fmt = e->fmt;
    if (vv.set_format && vv.format && vv.format != (uint16_t)e->t.d.format) {
        MTLPixelFormat f = mtl_nvn_format(vv.format, NULL);
        if (f != MTLPixelFormatInvalid) fmt = f;
    }
    uint32_t levels = (uint32_t)e->tex.mipmapLevelCount, level = vv.set_levels && vv.base_level < levels ? vv.base_level : 0;
    uint32_t base = 0, n = e->layers;
    if (vv.set_layers) {
        base = vv.min_layer < e->layers ? vv.min_layer : e->layers - 1;
        n = vv.nlayers ? vv.nlayers : e->layers - base;
        if (base + n > e->layers) n = e->layers - base;
    }
    MTLTextureType type;
    // a 3D target is its level whole: the pass picks the depth plane (the view's layer) itself
    if (e->type == MTLTextureType3D) type = MTLTextureType3D, base = 0, n = 1;
    else if (e->type == MTLTextureType2DMultisample || e->type == MTLTextureType2DMultisampleArray)
        type = n > 1 ? MTLTextureType2DMultisampleArray : MTLTextureType2DMultisample;
    else type = n > 1 ? MTLTextureType2DArray : MTLTextureType2D;
    uint64_t key[3] = {(uint64_t)fmt | (uint64_t)type << 32 | 2ull << 40, (uint64_t)level | 1ull << 16 | (uint64_t)base << 32 | (uint64_t)n << 48, ~0ull};
    id<MTLTexture> t = nil;
    for (View *w = e->views; w; w = w->next)
        if (!memcmp(w->key, key, sizeof key)) { t = w->tex; break; }
    if (!t) {
        if (fmt == e->fmt && type == e->type && level == 0 && levels == 1 && base == 0 && n == e->layers) t = e->tex;
        else t = [e->tex newTextureViewWithPixelFormat:fmt textureType:type levels:NSMakeRange(level, 1) slices:NSMakeRange(base, n)];
        if (t) {
            View *w = calloc(1, sizeof *w);
            memcpy(w->key, key, sizeof key);
            w->tex = t, w->next = e->views, e->views = w;
        } else {
            LOG_ONCE("mtl: a render target view (format %d, type %d) of texture %p cannot be made", (int)fmt, (int)type, e->t.mem);
        }
    }
    mtl_tex_unlock();
    return t;
}

MtlTex *mtl_texture_by_id(const dpool_ref *pool, int slot, view_t *v, int *has_view) {
    mtl_tex_lock();
    MtlTex *e = slot_tex(pool, slot, v, has_view, NULL);
    mtl_tex_unlock();
    return e;
}

// ---- samplers
static MTLSamplerAddressMode wrap_mode(uint8_t w, int *border) {
    switch (w) {
    case NVN_WRAP_MODE_CLAMP: case NVN_WRAP_MODE_CLAMP_TO_EDGE: return MTLSamplerAddressModeClampToEdge;
    case NVN_WRAP_MODE_MIRROR_CLAMP: case NVN_WRAP_MODE_MIRROR_CLAMP_TO_EDGE: return MTLSamplerAddressModeMirrorClampToEdge;
    case NVN_WRAP_MODE_MIRROR_CLAMP_TO_BORDER: case NVN_WRAP_MODE_CLAMP_TO_BORDER: *border = 1; return MTLSamplerAddressModeClampToBorderColor;
    case NVN_WRAP_MODE_MIRRORED_REPEAT: return MTLSamplerAddressModeMirrorRepeat;
    default: return MTLSamplerAddressModeRepeat;
    }
}

typedef struct SampEnt { struct SampEnt *next; samp_par p; id<MTLSamplerState> s; } SampEnt;
static SampEnt *samps[1024];

// The sampler state of p (vk_texture.c make_sampler's reading of NVN's parameters); texture lock held.
static id<MTLSamplerState> sampler_for(const samp_par *p) {
    uint64_t h = fnv(p, sizeof *p);
    for (SampEnt *e = samps[h & 1023]; e; e = e->next)
        if (!memcmp(&e->p, p, sizeof *p)) return e->s;
    id<MTLSamplerState> st;
    @autoreleasepool {
        MTLSamplerDescriptor *d = [MTLSamplerDescriptor new];
        uint32_t mf = p->minf;
        d.magFilter = p->magf == NVN_MAG_FILTER_LINEAR ? MTLSamplerMinMagFilterLinear : MTLSamplerMinMagFilterNearest;
        d.minFilter = mf == 1 || mf == 3 || mf == 5 ? MTLSamplerMinMagFilterLinear : MTLSamplerMinMagFilterNearest;
        d.mipFilter = mf <= NVN_MIN_FILTER_LINEAR ? MTLSamplerMipFilterNotMipmapped
                    : mf == 4 || mf == 5 ? MTLSamplerMipFilterLinear : MTLSamplerMipFilterNearest;
        int border = 0;
        d.sAddressMode = wrap_mode(p->ws, &border), d.tAddressMode = wrap_mode(p->wt, &border);
        d.rAddressMode = wrap_mode(p->wr, &border);
        if (border) {
            const float *b = p->border;
            d.borderColor = b[3] == 0 ? MTLSamplerBorderColorTransparentBlack
                          : b[0] == 1 && b[1] == 1 && b[2] == 1 ? MTLSamplerBorderColorOpaqueWhite : MTLSamplerBorderColorOpaqueBlack;
        }
        d.lodMinClamp = p->lod_min;
        d.lodMaxClamp = p->lod_max > 1000 ? FLT_MAX : p->lod_max;
        if (d.lodMaxClamp < d.lodMinClamp) d.lodMaxClamp = d.lodMinClamp;
        // the sampler's LOD bias (macOS 26's lodBias, S4.6 in [-16, 15.999]): without it the game's +0.65 sampled
        // sharper levels than Maxwell and Vulkan do, more texels per pixel in the scene passes
        d.lodBias = p->lod_bias < -16.0f ? -16.0f : p->lod_bias > 15.99f ? 15.99f : p->lod_bias;
        d.maxAnisotropy = p->aniso > 1 ? (NSUInteger)fminf(p->aniso, 16) : 1;
        if (p->cmp_mode) d.compareFunction = p->cmp_func >= 1 && p->cmp_func <= 8 ? (MTLCompareFunction)(p->cmp_func - 1)
                                                                                    : MTLCompareFunctionAlways;
        d.supportArgumentBuffers = YES;
        st = [mtl_device() newSamplerStateWithDescriptor:d];
    }
    SampEnt *e = calloc(1, sizeof *e);
    e->p = *p, e->s = st, e->next = samps[h & 1023], samps[h & 1023] = e;
    return st;
}

id<MTLSamplerState> mtl_sampler_by_id(const dpool_ref *pool, int slot) {
    if (!pool || !pool->addr || slot < 0 || (uint32_t)slot >= pool->count) return nil;
    mtl_tex_lock();
    Slot *s = slot_at(pool->addr + (uint64_t)slot * NVN_DESCRIPTOR_BYTES, 0);
    id<MTLSamplerState> st = nil;
    if (s && s->kind == 2) {
        if (!s->samp) s->samp = sampler_for(&s->p);
        st = s->samp;
    }
    mtl_tex_unlock();
    return st;
}

// A depth texture sampled without a compare reads one texel on the Switch, whatever the sampler's filter
// (vk_exec_draw.c tex_info_full, vk_texture.c vk_sampler_point_by_id_locked): the slot's sampler made point-sampled, and
// without a compare, which a plain sample through a compare sampler leaves undefined on Metal.
id<MTLSamplerState> mtl_sampler_point_by_id(const dpool_ref *pool, int slot) {
    if (!pool || !pool->addr || slot < 0 || (uint32_t)slot >= pool->count) return nil;
    mtl_tex_lock();
    Slot *s = slot_at(pool->addr + (uint64_t)slot * NVN_DESCRIPTOR_BYTES, 0);
    id<MTLSamplerState> st = nil;
    if (s && s->kind == 2) {
        samp_par k = s->p;
        k.magf = NVN_MAG_FILTER_NEAREST;
        k.minf = k.minf == NVN_MIN_FILTER_LINEAR ? NVN_MIN_FILTER_NEAREST
               : k.minf > NVN_MIN_FILTER_LINEAR ? NVN_MIN_FILTER_NEAREST_MIPMAP_NEAREST : k.minf;
        k.aniso = 1, k.cmp_mode = 0;
        st = sampler_for(&k);
    }
    mtl_tex_unlock();
    return st;
}

id<MTLSamplerState> mtl_sampler_default(void) {
    static id<MTLSamplerState> s;
    if (!s) {
        samp_par p;
        memset(&p, 0, sizeof p);
        p.magf = NVN_MAG_FILTER_LINEAR, p.minf = NVN_MIN_FILTER_LINEAR, p.ws = p.wt = p.wr = NVN_WRAP_MODE_CLAMP_TO_EDGE;
        p.lod_max = 1000, p.aniso = 1;
        mtl_tex_lock();
        s = sampler_for(&p);
        mtl_tex_unlock();
    }
    return s;
}

// A 1x1 (or 1x1x6) zero texture of shader type stype, for bindings with nothing behind them.
id<MTLTexture> mtl_texture_dummy(uint16_t stype, int storage) {
    static id<MTLTexture> d[16][2];
    static PlatMutex l = PLAT_MUTEX_INIT;
    MTLTextureType t = shader_type(stype);
    if (t == MTLTextureTypeTextureBuffer) return nil;
    int i = (int)t & 15, st = storage != 0;
    plat_mutex_lock(&l);
    if (!d[i][st]) {
        @autoreleasepool {
            MTLTextureDescriptor *x = [MTLTextureDescriptor new];
            int ms = t == MTLTextureType2DMultisample || t == MTLTextureType2DMultisampleArray;
            x.textureType = t;
            x.pixelFormat = MTLPixelFormatRGBA8Unorm;
            x.width = x.height = 1;
            if (ms) x.sampleCount = 4;
            x.usage = MTLTextureUsageShaderRead | (st ? MTLTextureUsageShaderWrite : 0);
            x.storageMode = ms ? MTLStorageModePrivate : MTLStorageModeShared;
            id<MTLTexture> tex = [mtl_device() newTextureWithDescriptor:x];
            if (tex && !ms) {   // zeros in every slice
                static const uint8_t zero[4] = {0, 0, 0, 0};
                NSUInteger slices = t == MTLTextureTypeCube ? 6 : t == MTLTextureTypeCubeArray ? 6 : 1;
                for (NSUInteger s = 0; s < slices; s++)
                    [tex replaceRegion:MTLRegionMake2D(0, 0, 1, 1) mipmapLevel:0 slice:s withBytes:zero bytesPerRow:4 bytesPerImage:4];
            }
            mtl_residency_add(tex);
            d[i][st] = tex;
        }
    }
    id<MTLTexture> r = d[i][st];
    plat_mutex_unlock(&l);
    return r;
}

// The view the present reads: 2D, the first level and layer, and an sRGB format as its plain twin, so the stored bytes
// reach the drawable as they are (the game encoded them for the display).
id<MTLTexture> mtl_texture_present_view(MtlTex *e) {
    if (!e || !e->tex) return nil;
    MTLPixelFormat f = e->fmt;
    if (f == MTLPixelFormatRGBA8Unorm_sRGB) f = MTLPixelFormatRGBA8Unorm;
    else if (f == MTLPixelFormatBGRA8Unorm_sRGB) f = MTLPixelFormatBGRA8Unorm;
    if (f == e->fmt && e->type == MTLTextureType2D && e->tex.mipmapLevelCount == 1) return e->tex;
    mtl_tex_lock();
    view_t v;
    memset(&v, 0, sizeof v);
    id<MTLTexture> t = nil;
    if (e->type == MTLTextureType2D || e->type == MTLTextureType2DArray)
        t = [e->tex newTextureViewWithPixelFormat:f textureType:MTLTextureType2D levels:NSMakeRange(0, 1) slices:NSMakeRange(0, 1)];
    mtl_tex_unlock();
    return t;
}

// ReadTexels and WriteTexels (GfxBackend.read_texels, write_texels) through the storage the CPU sees: the texels as the
// game's storage holds them. A texture the GPU rendered is read from the storage too, which holds what the GPU wrote
// only once write-backs exist (logged once).
void mtl_texels(const tex_t *t, const view_t *v, const NVNcopyRegion *r, uint8_t *rows, uint64_t row, uint64_t img,
                int to_linear) {
    int h = r->height > 0 ? r->height : 1, d = r->depth > 0 ? r->depth : 1;
    nvn_texlayout L;
    nvn_tex_layout(&t->d, &L);
    uint8_t *storage = t->mem ? mtl_mem_host((uintptr_t)t->mem, L.size) : NULL;
    int bw = 1, bh = 1, bpb = nvn_fmt_bpb(t->d.format, &bw, &bh);
    unsigned level = v && v->set_levels ? v->base_level : 0, layer = v && v->set_layers ? v->min_layer : 0;
    int ok = storage && bpb > 0;
    if (to_linear) {
        mtl_tex_lock();
        TexKey k;
        make_key(t, &k);
        uint64_t hh = fnv(&k, sizeof k);
        for (MtlTex *e = by_key[hh & (TB - 1)]; e; e = e->next)
            if (!memcmp(&e->key, &k, sizeof k) && e->gpu_written)
                LOG_ONCE("mtl: ReadTexels of a texture the GPU rendered reads its storage, which has no write-back yet");
        mtl_tex_unlock();
    }
    for (int z = 0; z < d; z++) {
        uint8_t *dst = rows + (uint64_t)z * img;
        int is3d = t->d.target == NVN_TEXTURE_TARGET_3D;
        uint32_t wb = (uint32_t)((r->width > 0 ? r->width : 1) + bw - 1) / (uint32_t)bw * (uint32_t)bpb;
        uint32_t rb = (uint32_t)(h + bh - 1) / (uint32_t)bh;
        if (!ok || nvn_texels_box(&t->d, level, is3d ? layer : layer + (unsigned)r->zoffset + (unsigned)z,
                                  (uint32_t)r->xoffset / (uint32_t)bw * (uint32_t)bpb, (uint32_t)r->yoffset / (uint32_t)bh,
                                  is3d ? (uint32_t)(r->zoffset + z) : 0, wb, rb, storage, dst, row, to_linear)) {
            if (to_linear) memset(dst, 0, row * (uint64_t)rb);
        }
    }
    if (!to_linear && t->mem) mtl_texture_guest_written((uintptr_t)t->mem, L.size);
}

#endif   // DKB_METAL4
