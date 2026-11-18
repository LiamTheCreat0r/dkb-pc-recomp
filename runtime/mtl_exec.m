// The Metal back end's replay: the NVN command records of one submission (nvn_api.h, the op stream every back end
// reads) recorded into one Metal 4 command buffer, at the submit, on the submitting thread. The op handling follows
// the Vulkan replay (vk_exec.c, vk_exec_draw.c, vk_exec_xfer.c), which follows MacNativeGames' nvn_mtl.m mtl_exec,
// so both back ends read the stream the same way: the state ops, the render targets, the program's stages and the
// translator's answers for them (shader_for), the resolution of every binding (c0 from gfx_c0.c, the compiler
// constants after the shader code, the root table, the bound uniform buffers, storage buffers by the address the
// shader reads, rounded down to 16 bytes, textures and samplers by handle), the primitive rewrites (quads, fans,
// loops, byte indices) and the transfer ops.
//
// What is Metal's own: every encoder starts with a barrier after all earlier work of the queue (Metal 4 orders work
// only where it is told to), and compute encoders put one between their commands, so the replay is in order as NVN's
// is. Each stage reads its resources from one argument buffer (mtl_shader.m), written on the CPU per draw into a
// per-submission ring of shared memory. Clears are load actions of the next pass. Events and counter reports are
// written by the CPU once the GPU reports the command buffer done (the Vulkan replay's completion callbacks), and the
// submission's fence is reached after them.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "cfg.h"
#include "gfx.h"
#include "gfx_c0.h"
#include "host.h"
#include "mtl.h"
#include "mtl_int.h"
#include "nvn_api.h"
#include "nvn_hmap.h"
#include "nvn_tex.h"
#include "platform/platform.h"
#include "vk.h"

#define NVN_STAGE_VS 0
#define NVN_STAGE_FS 1
#define NVN_STAGE_GS 2
#define NVN_STAGE_CS 5

static void warn(int *once, const char *fmt, ...) __attribute__((format(printf, 2, 3)));
static void warn(int *once, const char *fmt, ...) {
    if (*once) return;
    *once = 1;
    char buf[512];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(buf, sizeof buf, fmt, ap);
    va_end(ap);
    rt_log("mtl: %s", buf);
}
#define WARN(...) do { static int once_; warn(&once_, __VA_ARGS__); } while (0)

// ---- per-submission scratch: shared buffers, handed out in 256-byte steps, recycled when the GPU is done
#define RING_BYTES (8u << 20)
typedef struct { id<MTLBuffer> buf; uint64_t at; } Ring;
static NSMutableArray *g_free_rings;
static PlatMutex g_ring_lock = PLAT_MUTEX_INIT;

static id<MTLBuffer> ring_new(uint64_t min) {
    plat_mutex_lock(&g_ring_lock);
    id<MTLBuffer> b = nil;
    if (min <= RING_BYTES && g_free_rings.count) {
        b = g_free_rings.lastObject;
        [g_free_rings removeLastObject];
    }
    plat_mutex_unlock(&g_ring_lock);
    if (!b) {
        b = [mtl_device() newBufferWithLength:min > RING_BYTES ? min : RING_BYTES
                                      options:MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked];
        if (!b) rt_fatal("mtl: out of memory for replay scratch");
        b.label = @"replay scratch";
        mtl_residency_add(b);
    }
    return b;
}

// ---- side effects written when the command buffer completes
enum { FX_EVENT, FX_COUNTER };
typedef struct { int kind; volatile uint32_t *val; uint32_t mode, value; uint64_t addr, counter, ticks; } Effect;

// ---- the replay state (vk_exec.h VkExec, the parts this replay uses). NVN state is queue state: it carries over.
typedef struct {
    // per submission
    id<MTL4CommandBuffer> cb;
    id<MTL4CommandAllocator> alloc;
    id<MTL4RenderCommandEncoder> rend;
    id<MTL4ComputeCommandEncoder> comp;
    id<MTL4ArgumentTable> vtab, ftab, ctab;
    NSMutableArray *keep;            // objects the GPU uses until the command buffer completes
    NSMutableArray *rings;           // scratch buffers of this submission
    id<MTLBuffer> ring;
    uint64_t ring_at;
    Effect *fx;
    int nfx, cfx;
    uint64_t fence, ticks;
    int draws_in_pass;
    // render targets
    p_set_rt rt;
    int rt_resolved;
    MtlTex *color[8], *depth;
    id<MTLTexture> cview[8], dview;
    uint32_t cplane[8];               // a 3D target: the depth plane (the view's layer) of its level
    uint32_t pass_w, pass_h, ncolor;
    int depth_aspect, stencil_aspect;
    int clear_c[8], clear_d, clear_s;
    MTLClearColor clear_cv[8];
    double clear_dv;
    uint32_t clear_sv;
    // fixed function
    float vp[16][6];
    int has_vp;
    p_scissor scissor;
    int has_scissor;
    float depth_range[2];
    uint32_t st_vmask[2], st_wmask[2], st_ref[2];
    float point_size;
    p_poly_offset poly_offset;
    p_prim_restart prim_restart;
    float blend_color[4];
    int64_t copy_stride;
    dpool_ref tex_pool, samp_pool;
    VkPipeState pipe;
    // bindings
    const prog_t *prog;
    NVNbufferRange vbuf[16];
    p_bind_buf ubo[6][18], ssbo[6][16];
    uint64_t tex[6][128], samp[6][128], img[6][32];
    uint32_t push[2][NVN2_ROOT_TABLES][NVN2_ROOT_WORDS];
    uint64_t push_set[2][NVN2_ROOT_TABLES];
    int render_disabled;
    // draw context
    uint32_t c0_dim[3], c0_binst;
    const Nvn2C0Layout *c0_lay;
    id<MTLRenderPipelineState> bound_pso;
} Exec;

static Exec X;
// DKB_MTL_DUMP_FRAME=<n> (debug): every colour target a pass of frame n renders is written as a PNG at that frame's
// present, to DKB_MTL_DUMP_DIR (default "dump"), in the order the passes first used them.
static int dump_frame = -1;
static uint64_t cur_frame = 1;
static struct { MtlTex *e; view_t v; int hv; int pass; } dumps[2048];
static int n_dumps, n_passes_frame;
static void dump_write(void);
// The dump frame's per-pass snapshots: each colour attachment copied when its pass ends.
typedef struct { id<MTLTexture> t; int pass, index; const void *mem; } Snap;
static Snap snaps[300];
static int n_snaps;
static void dump_note(MtlTex *e, const view_t *v, int hv, int pass) {
    if ((int64_t)cur_frame != dump_frame) return;
    for (int k = 0; k < n_dumps; k++)
        if (dumps[k].e == e && !memcmp(&dumps[k].v, v, sizeof *v)) return;
    if (n_dumps < 2048) dumps[n_dumps++] = (typeof(dumps[0])){e, *v, hv, pass};
}
// Replay counters since the last log (mtl_exec_frame_log): GfxBackend.exec_frame's, and why draws were skipped.
static GfxExecFrame F;
static uint64_t skip_shader, skip_pipe, skip_geom, skip_off, skip_pass, uploads;
static PlatMutex g_lock = PLAT_MUTEX_INIT;   // one submission's replay at a time
static int g_init;
static id<MTLBuffer> g_zero;                 // 64 KiB of zeros: unbacked bindings and the zero vertex attribute

// fences: submitted, and completed with their side effects written
static uint64_t g_submitted;
static uint64_t g_done;
static PlatMutex g_done_lock = PLAT_MUTEX_INIT;
static PlatCond g_done_cv = PLAT_COND_INIT;

static void init_once(void) {
    if (g_init) return;
    g_init = 1;
    g_free_rings = [NSMutableArray array];
    g_zero = [mtl_device() newBufferWithLength:65536 options:MTLResourceStorageModeShared];
    memset(g_zero.contents, 0, 65536);
    mtl_residency_add(g_zero);
    vk_pipe_state_defaults(&X.pipe);
    X.depth_range[1] = 1.0f;
    for (int f = 0; f < 2; f++) X.st_vmask[f] = X.st_wmask[f] = 0xff;
}

static uint64_t zero_addr(void) { return g_zero.gpuAddress; }

// size bytes of scratch with 256-byte alignment: the CPU pointer, and the GPU address in *gpu
static void *scratch(uint64_t size, uint64_t *gpu) {
    size = (size + 255) & ~255ull;
    if (!X.ring || X.ring_at + size > X.ring.length) {
        X.ring = ring_new(size);
        X.ring_at = 0;
        [X.rings addObject:X.ring];
    }
    void *p = (uint8_t *)X.ring.contents + X.ring_at;
    *gpu = X.ring.gpuAddress + X.ring_at;
    X.ring_at += size;
    return p;
}

static void fx_add(Effect e) {
    if (X.nfx == X.cfx) X.cfx = X.cfx ? X.cfx * 2 : 64, X.fx = realloc(X.fx, (size_t)X.cfx * sizeof *X.fx);
    X.fx[X.nfx++] = e;
}

// ---- encoders
static void full_barrier(id<MTL4CommandEncoder> e) {
    [e barrierAfterQueueStages:MTLStageAll beforeStages:MTLStageAll visibilityOptions:MTL4VisibilityOptionDevice];
}

static id<MTLTexture> base_of(id<MTLTexture> t);
static void snapshot_pass(void);
static void pass_end(void) {
    if (X.rend) {
        [X.rend endEncoding], X.rend = nil;
        snapshot_pass();
    }
    X.bound_pso = nil;
}

static void encoders_end(void) {
    pass_end();
    if (X.comp) [X.comp endEncoding], X.comp = nil;
}

static id<MTL4ComputeCommandEncoder> compute(void);
static void snapshot_pass(void) {
    if ((int64_t)cur_frame != dump_frame) return;
    for (uint32_t i = 0; i < X.ncolor && n_snaps < 300; i++) {
        id<MTLTexture> v = X.cview[i];
        if (!v || v.textureType == MTLTextureType3D || v.sampleCount > 1 || v.width < 480) continue;
        MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:v.pixelFormat width:v.width
                                                                                     height:v.height mipmapped:NO];
        d.usage = MTLTextureUsageShaderRead, d.storageMode = MTLStorageModePrivate;
        id<MTLTexture> t = [mtl_device() newTextureWithDescriptor:d];
        if (!t) continue;
        mtl_residency_add(t);
        [compute() copyFromTexture:v sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0)
                        sourceSize:MTLSizeMake(v.width, v.height, 1) toTexture:t destinationSlice:0 destinationLevel:0
                 destinationOrigin:MTLOriginMake(0, 0, 0)];
        snaps[n_snaps++] = (Snap){t, n_passes_frame, (int)i, X.color[i] ? mtl_texture_obj(X.color[i])->mem : NULL};
    }
    id<MTLTexture> dv = X.dview;
    if (dv && dv.pixelFormat == MTLPixelFormatDepth32Float && dv.textureType == MTLTextureType2D && dv.sampleCount == 1 &&
        dv.width >= 480 && n_snaps < 300) {
        MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:dv.pixelFormat width:dv.width
                                                                                     height:dv.height mipmapped:NO];
        d.usage = MTLTextureUsageShaderRead, d.storageMode = MTLStorageModePrivate;
        id<MTLTexture> t = [mtl_device() newTextureWithDescriptor:d];
        if (t) {
            mtl_residency_add(t);
            [compute() copyFromTexture:dv sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0)
                            sourceSize:MTLSizeMake(dv.width, dv.height, 1) toTexture:t destinationSlice:0 destinationLevel:0
                     destinationOrigin:MTLOriginMake(0, 0, 0)];
            snaps[n_snaps++] = (Snap){t, n_passes_frame, 9, X.depth ? mtl_texture_obj(X.depth)->mem : NULL};
        }
    }
}

static id<MTL4ComputeCommandEncoder> compute(void) {
    pass_end();
    if (!X.comp) {
        X.comp = [X.cb computeCommandEncoder];
        full_barrier(X.comp);
        [X.comp setArgumentTable:X.ctab];
    } else {
        [X.comp barrierAfterEncoderStages:MTLStageDispatch | MTLStageBlit beforeEncoderStages:MTLStageDispatch | MTLStageBlit
                        visibilityOptions:MTL4VisibilityOptionDevice];
    }
    return X.comp;
}

// Queued texture uploads go before the work that samples them: outside a pass.
static void uploads_flush(void) {
    if (!mtl_texture_pending()) return;
    uploads++;
    int reopen = X.rend != nil;
    id<MTL4ComputeCommandEncoder> c = compute();
    mtl_texture_flush(c, X.keep);
    (void)reopen;
}

// ---- render targets (vk_exec.c resolve_rt)
static int nvn_format_of(const tex_t *t, const view_t *v, int hv) {
    return hv && v->set_format && v->format ? v->format : t->d.format;
}

// Whether two attachment views name the same level and layers of one texture: Metal refuses overlapping attachments,
// where NVN takes one target bound to several slots (the draws write it once either way).
static int same_target(id<MTLTexture> a, id<MTLTexture> b) {
    id<MTLTexture> pa = a.parentTexture ? a.parentTexture : a, pb = b.parentTexture ? b.parentTexture : b;
    if (pa != pb) return 0;
    NSUInteger la = a.parentTexture ? a.parentRelativeLevel : 0, lb = b.parentTexture ? b.parentRelativeLevel : 0;
    NSUInteger sa = a.parentTexture ? a.parentRelativeSlice : 0, sb = b.parentTexture ? b.parentRelativeSlice : 0;
    return la == lb && sa < sb + b.arrayLength && sb < sa + a.arrayLength;
}

static void rt_resolve(void) {
    if (X.rt_resolved) return;
    X.rt_resolved = 1;
    X.ncolor = 0, X.pass_w = X.pass_h = 0;
    X.depth = NULL, X.dview = nil, X.depth_aspect = X.stencil_aspect = 0;
    for (int i = 0; i < 8; i++) X.color[i] = NULL, X.cview[i] = nil, X.pipe.color_fmt[i] = 0;
    X.pipe.depth_fmt = 0, X.pipe.samples = 1;
    uint32_t w = 0xffffffffu, h = 0xffffffffu;
    for (int i = 0; i < X.rt.n && i < 8; i++) {
        const tex_t *t = X.rt.color[i];
        if (!t) continue;
        MtlTex *e = mtl_texture_get(t);
        id<MTLTexture> v = e ? mtl_texture_target_view(e, &X.rt.cview[i], X.rt.has_cview[i]) : nil;
        if (!v) continue;
        if (!(v.usage & MTLTextureUsageRenderTarget)) {   // a block-compressed texture written as blocks (vk block_views)
            WARN("a render target of NVN format %#x (Metal %d, usage %#lx, texture format %d) cannot be rendered into: "
                 "its draws write nothing", nvn_format_of(t, &X.rt.cview[i], X.rt.has_cview[i]), (int)v.pixelFormat,
                 (unsigned long)v.usage, (int)mtl_texture_format(e));
            continue;
        }
        uint32_t plane = v.textureType == MTLTextureType3D && X.rt.has_cview[i] && X.rt.cview[i].set_layers
                             ? X.rt.cview[i].min_layer : 0;
        if (v.textureType == MTLTextureType3D) {   // debug: 3D targets
            static int told;
            if (told++ < 40)
                rt_log("mtl: dbg3d target %u mem %p %lux%lux%lu fmt %d view %d set_layers %d min %d num %d plane %u", i,
                       t->mem, (unsigned long)v.width, (unsigned long)v.height, (unsigned long)v.depth, (int)v.pixelFormat,
                       X.rt.has_cview[i], X.rt.has_cview[i] ? X.rt.cview[i].set_layers : -1,
                       X.rt.has_cview[i] ? (int)X.rt.cview[i].min_layer : -1,
                       X.rt.has_cview[i] ? (int)X.rt.cview[i].nlayers : -1, plane);
        }
        int dup = 0;
        for (int j = 0; j < i; j++) dup |= X.cview[j] && same_target(X.cview[j], v) && X.cplane[j] == plane;
        if (dup) continue;
        X.color[i] = e, X.cview[i] = v, X.cplane[i] = plane, X.ncolor = (uint32_t)i + 1;
        X.pipe.color_fmt[i] = nvn_format_of(t, &X.rt.cview[i], X.rt.has_cview[i]);
        X.pipe.samples = t->d.samples > 1 ? (uint8_t)t->d.samples : 1;
        if (v.width < w) w = (uint32_t)v.width;
        if (v.height < h) h = (uint32_t)v.height;
    }
    if (X.rt.depth) {
        MtlTex *e = mtl_texture_get(X.rt.depth);
        id<MTLTexture> v = e ? mtl_texture_target_view(e, &X.rt.dview, X.rt.has_dview) : nil;
        if (v) {
            X.depth = e, X.dview = v;
            MTLPixelFormat f = v.pixelFormat;
            X.depth_aspect = f != MTLPixelFormatStencil8;
            X.stencil_aspect = f == MTLPixelFormatStencil8 || f == MTLPixelFormatDepth32Float_Stencil8;
            if (X.rt.depth->d.samples > 1) X.pipe.samples = (uint8_t)X.rt.depth->d.samples;
            if (v.width < w) w = (uint32_t)v.width;
            if (v.height < h) h = (uint32_t)v.height;
        }
    }
    if (w == 0xffffffffu) {   // no attachment: the draws' viewport sizes the pass (vk_exec_noatt_dims)
        w = X.has_vp && X.vp[0][2] > 0 ? (uint32_t)(X.vp[0][0] + X.vp[0][2]) : 1;
        h = X.has_vp && X.vp[0][3] > 0 ? (uint32_t)(X.vp[0][1] + X.vp[0][3]) : 1;
    }
    X.pass_w = w, X.pass_h = h;
}

static int is_int_format(MTLPixelFormat f) {
    switch (f) {
    case MTLPixelFormatR8Uint: case MTLPixelFormatR16Uint: case MTLPixelFormatR32Uint: case MTLPixelFormatRG8Uint:
    case MTLPixelFormatRG16Uint: case MTLPixelFormatRG32Uint: case MTLPixelFormatRGBA8Uint: case MTLPixelFormatRGBA16Uint:
    case MTLPixelFormatRGBA32Uint: case MTLPixelFormatRGB10A2Uint: return 1;
    case MTLPixelFormatR8Sint: case MTLPixelFormatR16Sint: case MTLPixelFormatR32Sint: case MTLPixelFormatRG8Sint:
    case MTLPixelFormatRG16Sint: case MTLPixelFormatRG32Sint: case MTLPixelFormatRGBA8Sint: case MTLPixelFormatRGBA16Sint:
    case MTLPixelFormatRGBA32Sint: return 2;
    default: return 0;
    }
}

static void pass_begin(void) {
    if (X.rend) return;
    rt_resolve();     // first: a target made here queues its upload, which goes before the pass renders into it
    uploads_flush();
    if (X.comp) [X.comp endEncoding], X.comp = nil;
    MTL4RenderPassDescriptor *rp = [MTL4RenderPassDescriptor new];
    for (uint32_t i = 0; i < X.ncolor; i++) {
        if (!X.cview[i]) continue;
        MTLRenderPassColorAttachmentDescriptor *a = rp.colorAttachments[i];
        a.texture = X.cview[i];
        a.depthPlane = X.cplane[i];
        a.loadAction = X.clear_c[i] ? MTLLoadActionClear : MTLLoadActionLoad;
        a.storeAction = MTLStoreActionStore;
        if (X.clear_c[i]) a.clearColor = X.clear_cv[i];
        X.clear_c[i] = 0;
        mtl_texture_written(X.color[i]);
    }
    if (X.dview) {
        if (X.depth_aspect) {
            rp.depthAttachment.texture = X.dview;
            rp.depthAttachment.loadAction = X.clear_d ? MTLLoadActionClear : MTLLoadActionLoad;
            rp.depthAttachment.storeAction = MTLStoreActionStore;
            rp.depthAttachment.clearDepth = X.clear_dv;
        }
        if (X.stencil_aspect) {
            rp.stencilAttachment.texture = X.dview;
            rp.stencilAttachment.loadAction = X.clear_s ? MTLLoadActionClear : MTLLoadActionLoad;
            rp.stencilAttachment.storeAction = MTLStoreActionStore;
            rp.stencilAttachment.clearStencil = X.clear_sv;
        }
        X.clear_d = X.clear_s = 0;
        mtl_texture_written(X.depth);
    }
    if (!X.ncolor && !X.dview) {
        rp.renderTargetWidth = X.pass_w, rp.renderTargetHeight = X.pass_h;
        rp.defaultRasterSampleCount = X.pipe.samples > 1 ? X.pipe.samples : 1;
    }
    X.rend = [X.cb renderCommandEncoderWithDescriptor:rp];
    F.passes++;
    n_passes_frame++;
    if ((int64_t)cur_frame == dump_frame)
        for (uint32_t i = 0; i < X.ncolor; i++) {
            if (!X.cview[i]) continue;
            int seen = 0;
            for (int k = 0; k < n_dumps; k++) seen |= dumps[k].e == X.color[i] && !memcmp(&dumps[k].v, &X.rt.cview[i], sizeof(view_t));
            if (!seen) dump_note(X.color[i], &X.rt.cview[i], X.rt.has_cview[i], n_passes_frame);
            const tex_t *o = mtl_texture_obj(X.color[i]);
            rt_log("mtl: dumpdbg pass %d target %u %ux%u pf %d mem %p load %d", n_passes_frame, i,
                   (unsigned)X.cview[i].width, (unsigned)X.cview[i].height, (int)X.cview[i].pixelFormat, o ? o->mem : NULL,
                   (int)rp.colorAttachments[i].loadAction);
        }
    if (!X.rend) {
        WARN("a render pass could not begin (targets %u, depth %d, %ux%u)", X.ncolor, X.dview != nil, X.pass_w, X.pass_h);
        return;
    }
    full_barrier(X.rend);
    [X.rend setArgumentTable:X.vtab atStages:MTLRenderStageVertex];
    [X.rend setArgumentTable:X.ftab atStages:MTLRenderStageFragment];
    X.draws_in_pass = 0;
    X.bound_pso = nil;
}

// Clears waiting for the next pass go out in a pass of their own (before a target change, a transfer or the end).
static void clears_flush(void) {
    int any = X.clear_d || X.clear_s;
    for (int i = 0; i < 8; i++) any |= X.clear_c[i];
    if (!any) return;
    pass_end();
    pass_begin();
    pass_end();
}

static void set_rt(const p_set_rt *p) {
    if (X.rt_resolved && !memcmp(&X.rt, p, sizeof *p)) return;
    clears_flush();
    pass_end();
    X.rt = *p;
    X.rt_resolved = 0;
}

static int scissor_whole(void) {
    if (!X.has_scissor) return 1;
    return X.scissor.x <= 0 && X.scissor.y <= 0 && X.scissor.x + X.scissor.w >= (int)X.pass_w &&
           X.scissor.y + X.scissor.h >= (int)X.pass_h;
}

// ---- clears as draws: inside the scissor, through a channel or stencil mask, or in an open pass (Metal clears only
// whole attachments, at a pass's start). A triangle over the pass writes the value through the masks; the pipeline
// takes the pass's formats, which Metal checks against its attachments. The one other piece of hand-written MSL
// besides the present's: a clear has no shader of the game's.
typedef struct { uint32_t fmt[8]; uint8_t n, samples, index, type; uint32_t mask; } ClearKey;   // index 8: none
typedef struct ClearEnt { struct ClearEnt *next; ClearKey k; id<MTLRenderPipelineState> pso; } ClearEnt;
static ClearEnt *g_clear_pso;
static id<MTLLibrary> g_clear_lib;
static id<MTLDepthStencilState> g_clear_dss[2][2][256];

static id<MTLLibrary> clear_lib(void) {
    if (g_clear_lib) return g_clear_lib;
    NSMutableString *src = [NSMutableString stringWithString:
        @"#include <metal_stdlib>\nusing namespace metal;\n"
         "struct VO { float4 pos [[position]]; };\n"
         "vertex VO clear_vs(uint vid [[vertex_id]], constant float &z [[buffer(0)]]) {\n"
         "    float2 p = float2((vid << 1) & 2, vid & 2); VO o; o.pos = float4(p * 2 - 1, z, 1); return o;\n}\n"];
    static const char *ty[3] = {"float4", "uint4", "int4"};
    for (int i = 0; i < 8; i++)
        for (int t = 0; t < 3; t++)
            [src appendFormat:@"struct O%d_%d { %s c [[color(%d)]]; };\n"
                               "fragment O%d_%d clear_fs%d_%d(VO in [[stage_in]], constant %s &v [[buffer(0)]]) { O%d_%d o; o.c = v; return o; }\n",
                               i, t, ty[t], i, i, t, i, t, ty[t], i, t];
    NSError *err = nil;
    g_clear_lib = [mtl_device() newLibraryWithSource:src options:nil error:&err];
    if (!g_clear_lib) rt_log("mtl: the clear shaders do not compile (%s)", err.localizedDescription.UTF8String);
    return g_clear_lib;
}

static id<MTLRenderPipelineState> clear_pso(int index, int type, uint32_t mask) {
    ClearKey k;
    memset(&k, 0, sizeof k);
    for (uint32_t i = 0; i < X.ncolor; i++) k.fmt[i] = X.cview[i] ? (uint32_t)X.cview[i].pixelFormat : 0;
    k.n = (uint8_t)X.ncolor, k.samples = X.pipe.samples > 1 ? X.pipe.samples : 1, k.index = (uint8_t)index, k.type = (uint8_t)type;
    k.mask = mask;
    for (ClearEnt *e = g_clear_pso; e; e = e->next)
        if (!memcmp(&e->k, &k, sizeof k)) return e->pso;
    id<MTLLibrary> lib = clear_lib();
    if (!lib) return nil;
    id<MTLRenderPipelineState> pso = nil;
    @autoreleasepool {
        NSError *err = nil;
        static id<MTL4Compiler> c;
        if (!c) c = [mtl_device() newCompilerWithDescriptor:[MTL4CompilerDescriptor new] error:&err];
        MTL4RenderPipelineDescriptor *d = [MTL4RenderPipelineDescriptor new];
        MTL4LibraryFunctionDescriptor *vf = [MTL4LibraryFunctionDescriptor new];
        vf.library = lib, vf.name = @"clear_vs";
        d.vertexFunctionDescriptor = vf;
        if (index < 8) {
            MTL4LibraryFunctionDescriptor *ff = [MTL4LibraryFunctionDescriptor new];
            ff.library = lib, ff.name = [NSString stringWithFormat:@"clear_fs%d_%d", index, type];
            d.fragmentFunctionDescriptor = ff;
        }
        d.rasterSampleCount = k.samples;
        for (int i = 0; i < k.n; i++) {
            d.colorAttachments[i].pixelFormat = (MTLPixelFormat)k.fmt[i];
            d.colorAttachments[i].writeMask = i == index ? (mask & 1 ? MTLColorWriteMaskRed : 0) | (mask & 2 ? MTLColorWriteMaskGreen : 0) |
                                                               (mask & 4 ? MTLColorWriteMaskBlue : 0) | (mask & 8 ? MTLColorWriteMaskAlpha : 0)
                                                         : MTLColorWriteMaskNone;
        }
        pso = c ? [c newRenderPipelineStateWithDescriptor:d compilerTaskOptions:nil error:&err] : nil;
        if (!pso) rt_log("mtl: a clear pipeline failed (%s)", err.localizedDescription.UTF8String);
    }
    ClearEnt *e = calloc(1, sizeof *e);
    e->k = k, e->pso = pso, e->next = g_clear_pso, g_clear_pso = e;
    return pso;
}

// index 0-7: colour target index with value v (16 bytes, of the target's type) through mask; index 8: depth (d) and
// stencil (s, through smask) as chosen.
static void clear_draw(int index, const void *v, uint32_t mask, int depth, float dv, int stencil, uint32_t sv, uint32_t smask) {
    pass_begin();
    if (!X.rend) return;
    int type = index < 8 ? is_int_format(X.cview[index].pixelFormat) : 0;
    id<MTLRenderPipelineState> pso = clear_pso(index, type, mask);
    if (!pso) return;
    __strong id<MTLDepthStencilState> *dss = &g_clear_dss[depth != 0][stencil != 0][smask & 0xff];
    if (!*dss) {
        MTLDepthStencilDescriptor *d = [MTLDepthStencilDescriptor new];
        d.depthCompareFunction = MTLCompareFunctionAlways;
        d.depthWriteEnabled = depth != 0;
        if (stencil) {
            MTLStencilDescriptor *s = [MTLStencilDescriptor new];
            s.stencilCompareFunction = MTLCompareFunctionAlways;
            s.depthStencilPassOperation = MTLStencilOperationReplace;
            s.writeMask = smask & 0xff;
            d.frontFaceStencil = d.backFaceStencil = s;
        }
        *dss = [mtl_device() newDepthStencilStateWithDescriptor:d];
    }
    [X.rend setRenderPipelineState:pso];
    X.bound_pso = nil;   // the next draw sets its own
    [X.rend setDepthStencilState:*dss];
    [X.rend setStencilReferenceValue:sv & 0xff];
    [X.rend setCullMode:MTLCullModeNone];
    [X.rend setTriangleFillMode:MTLTriangleFillModeFill];
    [X.rend setDepthBias:0 slopeScale:0 clamp:0];
    [X.rend setDepthClipMode:MTLDepthClipModeClamp];
    [X.rend setViewport:(MTLViewport){0, 0, X.pass_w, X.pass_h, 0, 1}];
    int64_t sx0 = 0, sy0 = 0, sx1 = X.pass_w, sy1 = X.pass_h;
    if (X.has_scissor) {
        sx0 = X.scissor.x > 0 ? X.scissor.x : 0, sy0 = X.scissor.y > 0 ? X.scissor.y : 0;
        int64_t ex = (int64_t)X.scissor.x + X.scissor.w, ey = (int64_t)X.scissor.y + X.scissor.h;
        if (ex < sx1) sx1 = ex;
        if (ey < sy1) sy1 = ey;
    }
    if (sx1 <= sx0 || sy1 <= sy0) return;
    [X.rend setScissorRect:(MTLScissorRect){(NSUInteger)sx0, (NSUInteger)sy0, (NSUInteger)(sx1 - sx0), (NSUInteger)(sy1 - sy0)}];
    uint64_t zg, vg;
    *(float *)scratch(16, &zg) = dv;
    memcpy(scratch(16, &vg), v ? v : (const uint8_t[16]){0}, 16);
    [X.vtab setAddress:zg atIndex:0];
    [X.ftab setAddress:vg atIndex:0];
    [X.rend drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
    X.draws_in_pass++;
}

static void clear_color(const p_clear_color *c) {
    if (X.render_disabled) return;
    rt_resolve();
    int i = c->index;
    if (i < 0 || i >= (int)X.ncolor || !X.cview[i]) return;
    uint32_t mask = (uint32_t)c->mask & 0xf;
    if (!mask) return;
    int it = is_int_format(X.cview[i].pixelFormat);
    if (mask != 0xf || !scissor_whole() || X.draws_in_pass) {
        if (it) clear_draw(i, c->rgba, mask, 0, 0, 0, 0, 0);   // the payload holds integer targets' bits
        else clear_draw(i, c->rgba, mask, 0, 0, 0, 0, 0);
        F.clears++;
        return;
    }
    pass_end();   // the clear is the next pass's load action
    MTLClearColor cv;
    if (it) {   // integer targets: the payload holds the bits as the front end stored them
        uint32_t u[4];
        memcpy(u, c->rgba, 16);
        cv = it == 1 ? MTLClearColorMake(u[0], u[1], u[2], u[3])
                     : MTLClearColorMake((int32_t)u[0], (int32_t)u[1], (int32_t)u[2], (int32_t)u[3]);
    } else {
        cv = MTLClearColorMake(c->rgba[0], c->rgba[1], c->rgba[2], c->rgba[3]);
    }
    X.clear_c[i] = 1, X.clear_cv[i] = cv;
    F.clears++;
}

static void clear_ds(const p_clear_ds *c) {
    if (X.render_disabled) return;
    rt_resolve();
    if (!X.dview) return;
    int d = c->depth_mask && X.depth_aspect, s = (c->stencil_mask & 0xff) && X.stencil_aspect;
    if (!d && !s) return;
    if (!scissor_whole() || (s && (c->stencil_mask & 0xff) != 0xff) || X.draws_in_pass) {
        clear_draw(8, NULL, 0, d, c->depth, s, (uint32_t)c->stencil, (uint32_t)c->stencil_mask);
        return;
    }
    pass_end();
    if (d) X.clear_d = 1, X.clear_dv = c->depth;
    if (s) X.clear_s = 1, X.clear_sv = (uint32_t)c->stencil;
}

// ---- shaders of the bound program (vk_exec_draw.c find_stage_scan, answers_for, shader_for)
static int find_stage(const prog_t *p, int nvn_stage, const uint8_t **ctl, const uint8_t **code, uint32_t *len) {
    for (uint32_t i = 0; p && i < p->nstage && i < 6; i++) {
        const uint8_t *c = p->sd[i].control;
        if (!c || !p->sd[i].data) continue;
        uint32_t st;
        memcpy(&st, c + 0x714, 4);
        if ((int)st != nvn_stage) continue;
        memcpy(len, c + 0x704, 4);
        *ctl = c, *code = (const uint8_t *)(uintptr_t)p->sd[i].data;
        return 1;
    }
    return 0;
}

static uint8_t type_of_handle(uint64_t h) {
    if (!h) return 0;
    view_t v;
    int hv = 0;
    MtlTex *e = mtl_texture_by_id(&X.tex_pool, (int)(h & 0xfffff), &v, &hv);
    const tex_t *t = mtl_texture_obj(e);
    if (!t) return 0;
    return (uint8_t)vk_pipeline_tex_type(hv && v.set_target ? v.target : t->d.target);
}

typedef struct { uint64_t serial; int st; uint32_t mask; } SlotMask;
static SlotMask g_slotm[4096];

// The shaders the replay already resolved, per (program serial, stage, answers), as vk_exec_draw.c shader_for keeps them:
// gfx_shader_get hashes the stage's whole code with SHA-256 to build its key, which at thousands of draws a frame took
// most of the replay thread (gameplay ran at 3 fps). A set keeps its most recently used way in front. The replay holds
// g_lock, so one table serves every submission.
#define SHADER_SETS 2048
#define SHADER_WAYS 4
typedef struct { uint64_t serial; int st, used; GfxShaderAnswers a; const GfxShader *s; } ShaderEnt;
static ShaderEnt g_shaders[SHADER_SETS][SHADER_WAYS];

static const GfxShader *shader_for(int st, int *present) {
    const uint8_t *ctl, *code;
    uint32_t len;
    *present = 0;
    if (!X.prog || !find_stage(X.prog, st, &ctl, &code, &len)) return NULL;
    *present = 1;
    GfxShaderAnswers a;
    memset(&a, 0, sizeof a);
    if (st == NVN_STAGE_VS) vk_pipeline_answers(&X.pipe, &a, NULL);
    else if (st == NVN_STAGE_FS) vk_pipeline_answers(&X.pipe, NULL, &a);
    else if (st == NVN_STAGE_CS)
        for (int k = 0; k < 3; k++) {
            uint32_t l;
            memcpy(&l, ctl + 0x748 + 4 * k, 4);
            a.local[k] = (uint16_t)(l ? l : 1);
        }
    uint64_t serial = X.prog->serial;
    SlotMask *m = &g_slotm[(uint32_t)((serial * 8 + (uint64_t)st) * 0x9E3779B97F4A7C15ull >> 52)];
    uint32_t mask = serial && m->serial == serial && m->st == st ? m->mask : ~0u;
    for (uint32_t k = mask; k; k &= k - 1) {
        int slot = __builtin_ctz(k);
        a.tex_type[slot] = type_of_handle(X.tex[st][slot]);
        a.img_type[slot] = type_of_handle(X.img[st][slot]);
    }
    ShaderEnt *set = NULL;
    if (serial) {
        uint64_t h = (serial * 0x9E3779B97F4A7C15ull ^ (uint64_t)st) ^ nvn_hm_hash(&a, sizeof a);   // a is zero-padded
        set = g_shaders[(h ^ h >> 29) & (SHADER_SETS - 1)];
        for (int w = 0; w < SHADER_WAYS && set[w].used; w++) {
            ShaderEnt *e = &set[w];
            if (e->serial != serial || e->st != st || memcmp(&e->a, &a, sizeof a)) continue;
            if (w) {
                ShaderEnt hit = *e;
                memmove(&set[1], &set[0], (size_t)w * sizeof *set);
                set[0] = hit;
            }
            return set[0].s;
        }
    }
    int gs = st == NVN_STAGE_VS ? GFX_STAGE_VS : st == NVN_STAGE_FS ? GFX_STAGE_FS : st == NVN_STAGE_CS ? GFX_STAGE_CS : -1;
    if (gs < 0) return NULL;
    const GfxShader *s = gfx_shader_get(gs, ctl, code, len, NULL, &a);
    if (s && serial && mask == ~0u) *m = (SlotMask){serial, st, gfx_shader_slot_mask(s)};
    if (!s) WARN("a stage %d shader of program %llu failed to translate: draws with it are skipped", st,
                 (unsigned long long)serial);
    else if (set) {   // in front, the least recently used way drops out
        memmove(&set[1], &set[0], (SHADER_WAYS - 1) * sizeof *set);
        set[0] = (ShaderEnt){.serial = serial, .st = st, .used = 1, .a = a, .s = s};
    }
    return s;
}

// ---- bindings (vk_exec_draw.c ubo_info, ssbo_info, c0_info, tex_info_full)
static uint64_t c0_addr(int st) {
    uint64_t gpu;
    uint8_t *bank = scratch(GFX_C0_BYTES, &gpu);
    if (!gfx_c0_fill(bank, st, X.ssbo[st], X.ubo[st], X.c0_dim, X.c0_binst, st == NVN_STAGE_CS ? X.c0_lay : NULL, X.push[1]))
        rt_fatal("mtl: invalid NVN 2 compute parameter-block layout");
    return gpu;
}

static uint64_t range_addr(uint64_t addr, uint64_t size) {
    if (!addr) return 0;
    MtlRange r;
    if (!mtl_mem_resolve(addr, size ? size : 1, &r)) return 0;
    return r.buf.gpuAddress + r.off;
}

// ---- uniform blocks as of the submit call (vk_usnap.c, which follows MacNativeGames' TOTK_UBO_SNAPSHOT): NVN starts
// the GPU when the submit returns, and the game then rewrites its uniform blocks on other threads with no fence. The
// pools the CPU writes are wrapped here without a copy, so a draw reading one live sees what the game wrote after
// handing the frame over: gameplay's final composite read another frame's (or a cleared) block and drew the scene
// black. The replay runs inside the submit call, so each uniform range a draw binds from such a pool is copied to
// scratch when bound (at most 64 KiB, as vk_usnap.c MAX_RANGE) and the draw reads the copy; a range is copied once per
// submission. A GPU write within the submission (UpdateUniformBuffer, a buffer copy or fill, an image-to-buffer copy,
// a storage buffer a shader writes) drops the copies it overlaps and keeps the range live from then on, so later draws
// read the result. DKB_UBO_SNAPSHOT=0 binds live memory.
#define USNAP_MAX (64u << 10)
typedef struct { uint64_t addr, size, gpu; } USnap;
typedef struct { uint64_t lo, hi; } URange;
static struct {
    USnap *tab;               // open addressing, keyed by (addr, size); addr 0: free
    uint32_t cap, n;
    URange *drop;             // GPU-written ranges of this submission, merged
    int ndrop, cdrop;
    int mode;                 // 0 not read yet, 1 off, 2 on
} U;

static void usnap_reset(void) {
    if (U.tab) memset(U.tab, 0, (size_t)U.cap * sizeof *U.tab);
    U.n = 0, U.ndrop = 0;
}

static int usnap_dropped(uint64_t lo, uint64_t hi) {
    for (int i = 0; i < U.ndrop; i++)
        if (lo < U.drop[i].hi && U.drop[i].lo < hi) return 1;
    return 0;
}

static void usnap_drop(uint64_t addr, uint64_t size) {
    if (!size || !U.cap) return;
    uint64_t lo = addr, hi = addr + size;
    for (int i = 0; i < U.ndrop; i++)   // grow an overlapping or touching range
        if (lo <= U.drop[i].hi && U.drop[i].lo <= hi) {
            if (lo < U.drop[i].lo) U.drop[i].lo = lo;
            if (hi > U.drop[i].hi) U.drop[i].hi = hi;
            lo = hi = 0;
            break;
        }
    if (hi) {
        if (U.ndrop == U.cdrop) U.cdrop = U.cdrop ? U.cdrop * 2 : 64, U.drop = realloc(U.drop, (size_t)U.cdrop * sizeof *U.drop);
        U.drop[U.ndrop++] = (URange){lo, hi};
    } else {
        lo = addr, hi = addr + size;
    }
    if (!U.n) return;
    // copies over the range are gone; the table is rebuilt without them (drops are rare next to bindings)
    USnap *old = U.tab;
    uint32_t cap = U.cap;
    U.tab = calloc(cap, sizeof *U.tab), U.n = 0;
    for (uint32_t i = 0; i < cap; i++) {
        if (!old[i].addr || (old[i].addr < hi && lo < old[i].addr + old[i].size)) continue;
        uint32_t k = (uint32_t)((old[i].addr ^ old[i].size * 0x9e3779b97f4a7c15ull) >> 4) & (cap - 1);
        while (U.tab[k].addr) k = (k + 1) & (cap - 1);
        U.tab[k] = old[i], U.n++;
    }
    free(old);
}

// The GPU address a uniform binding of [addr, addr+size) reads: a copy as of now, or live memory (0: not backed).
static uint64_t usnap_addr(uint64_t addr, uint64_t size) {
    if (!addr) return 0;
    if (!U.mode) U.mode = (rt_knob("UBO_SNAPSHOT", "1") != 0) + 1;
    MtlRange m;
    if (!mtl_mem_resolve(addr, size ? size : 1, &m)) return 0;
    uint64_t live = m.buf.gpuAddress + m.off;
    uint64_t n = size && size < m.avail ? size : m.avail;
    if (n > USNAP_MAX) n = USNAP_MAX;
    // only the guest's own memory (wrapped pools) changes behind the GPU's back
    if (U.mode == 1 || !n || m.host != (uint8_t *)(uintptr_t)addr || usnap_dropped(addr, addr + n)) return live;
    if (!U.cap) U.cap = 4096, U.tab = calloc(U.cap, sizeof *U.tab);
    if (2 * (U.n + 1) > U.cap) {   // grow
        USnap *old = U.tab;
        uint32_t cap = U.cap;
        U.cap *= 2, U.tab = calloc(U.cap, sizeof *U.tab), U.n = 0;
        for (uint32_t i = 0; i < cap; i++) {
            if (!old[i].addr) continue;
            uint32_t k = (uint32_t)((old[i].addr ^ old[i].size * 0x9e3779b97f4a7c15ull) >> 4) & (U.cap - 1);
            while (U.tab[k].addr) k = (k + 1) & (U.cap - 1);
            U.tab[k] = old[i], U.n++;
        }
        free(old);
    }
    uint32_t k = (uint32_t)((addr ^ n * 0x9e3779b97f4a7c15ull) >> 4) & (U.cap - 1);
    while (U.tab[k].addr) {
        if (U.tab[k].addr == addr && U.tab[k].size == n) return U.tab[k].gpu;
        k = (k + 1) & (U.cap - 1);
    }
    uint64_t gpu;
    memcpy(scratch(n, &gpu), m.host, n);
    U.tab[k] = (USnap){addr, n, gpu};
    U.n++;
    return gpu;
}

static uint64_t ubo_addr(int st, int slot) {
    if (slot == 0) return c0_addr(st);
    if (slot == 1 && X.prog) {   // compiler constants stored after the shader code
        const uint8_t *ctl, *code;
        uint32_t len, c1;
        if (find_stage(X.prog, st, &ctl, &code, &len)) {
            memcpy(&c1, ctl + 0x700, 4);
            if (c1 < len) {
                uint64_t a = range_addr((uint64_t)(uintptr_t)code + c1, len - c1);
                if (a) return a;
                uint64_t gpu;   // NVN 2 stages: the lowered code is host memory
                memcpy(scratch(len - c1, &gpu), code + c1, len - c1);
                return gpu;
            }
        }
    } else if (slot == 17) {   // the root table (push constants), with the render target block the shader expects
        float w = X.pass_w ? (float)X.pass_w : 1.0f, h = X.pass_h ? (float)X.pass_h : 1.0f;
        union { float f[64]; uint32_t u[64]; } blk = {{1 / w, 1 / h, w, h, 1 / w, 1 / h, 1, 1, 0, 0, 0, 0, 0, 0, 1, 1}};
        blk.u[22] = (uint32_t)(w - 1), blk.u[23] = (uint32_t)(h - 1);
        int k = st == NVN_STAGE_CS;
        if (k) memset(&blk, 0, sizeof blk);
        for (int i = 0; i < 64; i++)
            if (X.push_set[k][0] >> i & 1) blk.u[i] = X.push[k][0][i];
        uint64_t gpu;
        memcpy(scratch(sizeof blk, &gpu), &blk, sizeof blk);
        return gpu;
    } else if (slot >= 3 && slot - 3 < 18) {
        const p_bind_buf *b = &X.ubo[st][slot - 3];
        uint64_t a = usnap_addr(b->addr, b->size);
        if (a) return a;
    }
    return zero_addr();
}

static int ssbo_slot(const GfxShaderRes *r, int st, int *ubo) {
    *ubo = 0;
    if (r->cbuf_slot != 0) return -1;
    int off = r->handle * 4, base = st == NVN_STAGE_VS ? 0x110 : st == NVN_STAGE_FS ? 0x510 :
                                  st == NVN_STAGE_GS ? 0x410 : st == NVN_STAGE_CS ? 0x310 : -1;
    if (st == NVN_STAGE_CS && off >= 0x210 && off < 0x310 && (off - 0x210) % 16 == 0) {
        *ubo = 1;
        return (off - 0x210) / 16;
    }
    return base >= 0 && off >= base && off < base + 0x100 && (off - base) % 16 == 0 ? (off - base) / 16 : -1;
}

static uint64_t ubo_ptr(int st, const GfxShaderRes *r) {
    const p_bind_buf *u = &X.ubo[st][r->cbuf_slot - 3];
    uint64_t off = (uint64_t)r->handle * 4, a = 0;
    if (!u->addr || u->size < off + 8) return 0;
    void *p = mtl_mem_host(u->addr + off, 8);
    if (p) memcpy(&a, p, 8);
    return a;
}

static p_bind_buf guarded_binding(int st, const GfxShaderRes *r) {
    uint64_t off = (uint64_t)r->handle * 4;
    p_bind_buf b = {0};
    if (st != NVN_STAGE_CS || !X.c0_lay) return b;
    if (r->cbuf_slot == 0) {
        if (off > GFX_C0_BYTES - 8) return b;
        uint8_t bank[GFX_C0_BYTES];
        gfx_c0_fill(bank, st, X.ssbo[st], X.ubo[st], X.c0_dim, X.c0_binst, X.c0_lay, X.push[1]);
        memcpy(&b.addr, bank + off, 8);
        size_t ub = nvn2_c0_part(X.c0_lay, 1), end = nvn2_c0_part(X.c0_lay, 3);
        if (off >= ub && off < end && (off - ub) % 16 == 0) {
            uint32_t bytes;
            memcpy(&bytes, bank + off + 8, 4);
            b.size = bytes;
        }
    } else if (r->cbuf_slot == 1 && X.prog) {
        const uint8_t *ctl, *code;
        uint32_t len, c1;
        if (!find_stage(X.prog, st, &ctl, &code, &len)) return b;
        memcpy(&c1, ctl + 0x700, 4);
        if (c1 > len || off > len - c1 || len - c1 - off < 8) return b;
        memcpy(&b.addr, code + c1 + off, 8);
    } else if (r->cbuf_slot == 17) {
        if (off > sizeof X.push[1][0] - 8) return b;
        uint32_t words[2] = {0};
        for (unsigned i = 0; i < 2; i++) {
            unsigned word = r->handle + i;
            if (X.push_set[1][0] >> word & 1) words[i] = X.push[1][0][word];
        }
        memcpy(&b.addr, words, 8);
    } else if (r->cbuf_slot >= 3 && r->cbuf_slot - 3 < 18) {
        b.addr = ubo_ptr(st, r);
    }
    return b;
}

// The storage buffer of r: its GPU address and the bytes behind it (for OpArrayLength)
static uint64_t ssbo_addr(int st, const GfxShaderRes *r, uint32_t *bytes) {
    int ubo = 0, slot = -1, guarded = !!(r->flags & GFX_RES_SSBO_GUARDED);
    p_bind_buf up = {0};
    const p_bind_buf *b = NULL;
    *bytes = 0;
    if (!guarded) slot = ssbo_slot(r, st, &ubo);
    if (guarded) up = guarded_binding(st, r), b = &up;
    else if (slot >= 0 && slot < 16) b = ubo ? &X.ubo[st][slot] : &X.ssbo[st][slot];
    else if (r->cbuf_slot >= 3 && r->cbuf_slot - 3 < 18) up.addr = ubo_ptr(st, r), b = &up;
    if (b && b->addr) {
        uint64_t lead = b->addr & 15;   // the translator was told storage buffers round down to 16 bytes
        MtlRange m;
        if (mtl_mem_resolve(b->addr - lead, b->size ? b->size + lead : 1, &m)) {
            uint64_t n = b->size ? b->size + lead : m.avail;
            if (n > m.avail) n = m.avail;
            *bytes = n > 0xffffffffu ? 0xffffffffu : (uint32_t)n;
            if (r->flags & 1) usnap_drop(b->addr - lead, n);   // the shader stores into it
            return m.buf.gpuAddress + m.off;
        }
        if (!guarded) WARN("storage buffer %#llx is not backed: a zero buffer is bound", (unsigned long long)b->addr);
    }
    *bytes = guarded ? 0 : 65536;
    return zero_addr();
}

// ---- feedback loops (vk_exec_draw.c feedback_prepare, docs/maxwell.md 1.9): a draw that samples an image attached to
// its own pass. Maxwell reads what the attachment held; Metal leaves it undefined (the title's prompt panels sample the
// scene buffer they draw into and came out dark). The attachment is copied to a twin outside the pass, which goes on
// with its contents loaded, and the draw samples the twin: the copy holds what the pass drew so far, as Maxwell's read
// would. One twin per attachment image, made at its first loop.
typedef struct Twin { struct Twin *next; __unsafe_unretained id<MTLTexture> base; id<MTLTexture> keep, twin; } Twin;
static Twin *g_twins;
static uint64_t twin_copies;

static id<MTLTexture> base_of(id<MTLTexture> t) { return t.parentTexture ? t.parentTexture : t; }

// Whether sampling t reads what the open pass renders: t's image is attached, at the level t starts at. A mip chain
// built level by level (the bloom: each pass renders level n and samples level n-1 through a view of every level,
// its sampler's LOD clamp picking the level) samples another level than it renders, which Metal reads correctly, so it
// takes no copy: through the copy, gameplay's bloom chain came out black from level 1 down and so did the final image.
static int same_level(id<MTLTexture> a, id<MTLTexture> t) {
    return a.parentRelativeLevel == t.parentRelativeLevel ||
           (a.textureType == MTLTextureType3D && t.textureType == MTLTextureType3D);
}

static int attached(id<MTLTexture> t) {
    id<MTLTexture> base = base_of(t);
    for (uint32_t i = 0; i < X.ncolor; i++)
        if (X.cview[i] && base_of(X.cview[i]) == base && same_level(X.cview[i], t)) return 1;
    return X.dview && base_of(X.dview) == base && same_level(X.dview, t);
}

// The view t of an attached image as the same view of its twin, after copying the image (open pass ended).
static id<MTLTexture> feedback_view(id<MTLTexture> t) {
    id<MTLTexture> base = base_of(t);
    Twin *w = g_twins;
    while (w && w->base != base) w = w->next;
    if (!w) {
        MTLTextureDescriptor *d = [MTLTextureDescriptor new];
        d.textureType = base.textureType, d.pixelFormat = base.pixelFormat, d.width = base.width, d.height = base.height;
        d.depth = base.depth, d.mipmapLevelCount = base.mipmapLevelCount, d.arrayLength = base.arrayLength;
        d.sampleCount = base.sampleCount, d.usage = MTLTextureUsageShaderRead | MTLTextureUsagePixelFormatView;
        d.storageMode = MTLStorageModePrivate;
        id<MTLTexture> tw = [mtl_device() newTextureWithDescriptor:d];
        if (!tw) return nil;
        mtl_residency_add(tw);
        w = calloc(1, sizeof *w);
        w->base = base, w->keep = base, w->twin = tw, w->next = g_twins, g_twins = w;
    }
    [compute() copyFromTexture:base toTexture:w->twin];
    twin_copies++;
    if ((int64_t)cur_frame == dump_frame && n_snaps < 300 && base.width >= 480 && base.textureType == MTLTextureType2D &&
        base.pixelFormat != MTLPixelFormatDepth32Float_Stencil8) {   // debug: the twin's level 0 as copied
        MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:base.pixelFormat width:base.width
                                                                                     height:base.height mipmapped:NO];
        d.usage = MTLTextureUsageShaderRead, d.storageMode = MTLStorageModePrivate;
        id<MTLTexture> sn = [mtl_device() newTextureWithDescriptor:d];
        if (sn) {
            mtl_residency_add(sn);
            [compute() copyFromTexture:w->twin sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0)
                            sourceSize:MTLSizeMake(base.width, base.height, 1) toTexture:sn destinationSlice:0
                      destinationLevel:0 destinationOrigin:MTLOriginMake(0, 0, 0)];
            snaps[n_snaps++] = (Snap){sn, n_passes_frame + 1, 7, NULL};
        }
    }
    if ((int64_t)cur_frame == dump_frame)
        rt_log("mtl: dumpdbg twin pass %d: base %p (parent %p) type %d %lux%lux%lu levels %lu slices %lu fmt %d | t type %d "
               "levels %lu+%lu slices %lu+%lu fmt %d | twin %lux%lu levels %lu fmt %d", n_passes_frame, (__bridge void *)base,
               (__bridge void *)base.parentTexture, (int)base.textureType, (unsigned long)base.width, (unsigned long)base.height,
               (unsigned long)base.depth, (unsigned long)base.mipmapLevelCount, (unsigned long)base.arrayLength,
               (int)base.pixelFormat, (int)t.textureType, (unsigned long)t.parentRelativeLevel,
               (unsigned long)t.mipmapLevelCount, (unsigned long)t.parentRelativeSlice, (unsigned long)t.arrayLength,
               (int)t.pixelFormat, (unsigned long)w->twin.width, (unsigned long)w->twin.height,
               (unsigned long)w->twin.mipmapLevelCount, (int)w->twin.pixelFormat);
    if (t == base) return w->twin;
    NSUInteger slices = t.arrayLength * (t.textureType == MTLTextureTypeCube || t.textureType == MTLTextureTypeCubeArray ? 6 : 1);
    id<MTLTexture> v = [w->twin newTextureViewWithPixelFormat:t.pixelFormat textureType:t.textureType
                                                       levels:NSMakeRange(t.parentRelativeLevel, t.mipmapLevelCount)
                                                       slices:NSMakeRange(t.parentRelativeSlice, slices)
                                                      swizzle:t.swizzle];
    // The draw reaches the view only by its resource ID (argument buffer or table), which holds no reference: the
    // submission keeps it alive until the GPU is done. Freed after binding, the draw read zeros through a dead ID (the
    // black gameplay picture and the dark title prompts).
    if (v) [X.keep addObject:v];
    return v;
}

// Where a stage's resources go: its argument buffer (ab, 8 bytes per descriptor at byte offsets), or, for a stage with
// direct bindings (MtlShader.direct), its argument table's buffer, texture and sampler slots.
typedef struct { uint8_t *ab; __unsafe_unretained id<MTL4ArgumentTable> tab; } Sink;
static void put_buf(Sink *k, uint32_t at, uint32_t i, uint64_t addr) {
    if (k->tab) [k->tab setAddress:addr ? addr : zero_addr() atIndex:at + i];
    else memcpy(k->ab + at + 8 * i, &addr, 8);
}
static void put_tex(Sink *k, uint32_t at, uint32_t i, id<MTLTexture> t) {
    if (k->tab) [k->tab setTexture:t.gpuResourceID atIndex:at + i];
    else {
        MTLResourceID rid = t.gpuResourceID;
        memcpy(k->ab + at + 8 * i, &rid, 8);
    }
}
static void put_samp(Sink *k, uint32_t at, uint32_t i, id<MTLSamplerState> s) {
    if (k->tab) [k->tab setSamplerState:s.gpuResourceID atIndex:at + i];
    else {
        MTLResourceID rid = s.gpuResourceID;
        memcpy(k->ab + at + 8 * i, &rid, 8);
    }
}

// The resources of one stage: written into a new argument buffer in scratch, whose GPU address is returned (0: the
// stage reads nothing), or, with direct bindings, set in tab (0 returned). *sizes_gpu: the buffer-size list, 0 none.
// What a sampled texture handle resolved to, so that the thousands of draws of a submission that bind the same handles
// look each one up once. Good while mtl_texture_generation stands still; the entries' views outlive that.
typedef struct {
    uint64_t h, pool, samp_pool;
    uint32_t gen;
    uint16_t type;
    uint8_t separate, used;
    __unsafe_unretained id<MTLTexture> t;
    __unsafe_unretained id<MTLSamplerState> s;
} TexMemo;
static TexMemo g_texmemo[8192];

static uint64_t bind_stage(const MtlShader *m, int st, uint64_t *sizes_gpu, id<MTL4ArgumentTable> tab) {
    *sizes_gpu = 0;
    uint32_t tex_gen = mtl_texture_generation();
    if (!m->direct && !m->arg_bytes) return 0;
    uint64_t gpu = 0, sgpu = 0;
    Sink sink = {NULL, m->direct ? tab : nil};
    if (!m->direct) {
        sink.ab = scratch(m->arg_bytes, &gpu);
        memset(sink.ab, 0, m->arg_bytes);
    }
    uint8_t *ab = sink.ab;
    uint32_t *sizes = NULL;
    if (m->n_sizes) {
        sizes = scratch((uint64_t)m->n_sizes * 4, &sgpu);
        memset(sizes, 0, (size_t)m->n_sizes * 4);
        if (!m->direct) memcpy(ab + m->sizes_at, &sgpu, 8);
        *sizes_gpu = sgpu;
    }
    for (uint32_t i = 0; i < m->n_args; i++) {
        const MtlArg *a = &m->args[i];
        const GfxShaderRes *r = a->res;
        if (a->kind == MTL_ARG_SUPPORT) {
            float w = X.has_vp ? X.vp[0][2] : (float)X.pass_w, h = X.has_vp ? X.vp[0][3] : (float)X.pass_h;
            uint64_t sg;
            gfx_support_fill(scratch(GFX_SUPPORT_BYTES, &sg), w, h, X.point_size > 0 ? X.point_size : 1.0f);
            put_buf(&sink, a->at, 0, sg);
        } else if (a->kind == GFX_RES_UBO) {
            for (uint32_t k = 0; k < a->count; k++) {
                uint64_t ua = ubo_addr(st, r->slot + (int)k);
                put_buf(&sink, a->at, k, ua);
                if ((int64_t)cur_frame == dump_frame && r->slot + (int)k >= 3 && gfx_shader_spirv_fnv(m->src) == 0x44bbd316ebeb8e27ull) {
                    const float *f = NULL;   // debug: the composite's uniform block as the GPU will read it
                    for (NSUInteger i = 0; i < X.rings.count && !f; i++) {
                        id<MTLBuffer> rb = X.rings[i];
                        if (ua >= rb.gpuAddress && ua < rb.gpuAddress + rb.length) f = (const float *)((uint8_t *)rb.contents + (ua - rb.gpuAddress));
                    }
                    const p_bind_buf *bb = &X.ubo[st][r->slot + (int)k - 3];
                    const float *g = bb->addr ? mtl_mem_host(bb->addr, 64) : NULL;
                    rt_log("mtl: dumpdbg c%d addr %#llx size %#x snap %d: %g %g %g %g | %g %g %g %g | %g %g %g %g | live %g %g %g %g",
                           r->slot + (int)k, (unsigned long long)bb->addr, (unsigned)bb->size, f != NULL,
                           f ? f[0] : -1, f ? f[1] : -1, f ? f[2] : -1, f ? f[3] : -1, f ? f[4] : -1, f ? f[5] : -1,
                           f ? f[6] : -1, f ? f[7] : -1, f ? f[8] : -1, f ? f[9] : -1, f ? f[10] : -1, f ? f[11] : -1,
                           g ? g[0] : -1, g ? g[1] : -1, g ? g[2] : -1, g ? g[3] : -1);
                }
            }
        } else if (a->kind == GFX_RES_SSBO) {
            for (uint32_t k = 0; k < a->count; k++) {
                uint32_t bytes;
                put_buf(&sink, a->at, k, ssbo_addr(st, r, &bytes));
                if (sizes && a->size_slot != ~0u && a->size_slot + k < m->n_sizes) sizes[a->size_slot + k] = bytes;
            }
        } else {
            int img = a->kind == GFX_RES_IMG;
            for (uint32_t k = 0; k < a->count; k++) {
                int slot = r->slot + (int)k;
                uint64_t h = img ? (slot >= 0 && slot < 32 ? X.img[st][slot] : 0) : (slot >= 0 && slot < 128 ? X.tex[st][slot] : 0);
                id<MTLTexture> t = nil;
                id<MTLSamplerState> s = nil;
                TexMemo *tm = NULL;
                int known = 0;
                if (h && !img) {
                    uint64_t mh = (h ^ (uint64_t)r->type << 48) * 0x9E3779B97F4A7C15ull;
                    tm = &g_texmemo[mh >> 51];
                    known = tm->used && tm->h == h && tm->gen == tex_gen && tm->type == r->type &&
                            tm->separate == (r->separate != 0) && tm->pool == X.tex_pool.addr && tm->samp_pool == X.samp_pool.addr;
                    if (known) t = tm->t, s = tm->s;
                }
                if (h && !known) {
                    view_t v;
                    int hv = 0;
                    MtlTex *e = mtl_texture_by_id(&X.tex_pool, (int)(h & 0xfffff), &v, &hv);
                    if (e) t = mtl_texture_view(e, &v, hv, r->type, img);
                    if (e && img) {   // a storage image: the GPU writes it
                        mtl_texture_written(e);
                        dump_note(e, &v, hv, st == NVN_STAGE_CS ? -(int)F.dispatches - 1 : n_passes_frame);
                    }
                    if (!img && !r->separate) {
                        MTLPixelFormat pf = t ? t.pixelFormat : MTLPixelFormatInvalid;
                        int depth = pf == MTLPixelFormatDepth32Float || pf == MTLPixelFormatDepth16Unorm ||
                                    pf == MTLPixelFormatDepth32Float_Stencil8;
                        s = depth && !(r->type & 0x400) ? mtl_sampler_point_by_id(&X.samp_pool, (int)(h >> 20 & 0xfff))
                                                        : mtl_sampler_by_id(&X.samp_pool, (int)(h >> 20 & 0xfff));
                    }
                    if (tm && t)
                        *tm = (TexMemo){.h = h, .pool = X.tex_pool.addr, .samp_pool = X.samp_pool.addr, .gen = tex_gen, .type = r->type,
                                        .separate = r->separate != 0, .used = 1, .t = t, .s = s};
                }
                if (t && !img && st != NVN_STAGE_CS && attached(t)) {   // a feedback loop
                    id<MTLTexture> tw = feedback_view(t);
                    if (tw) t = tw;
                }
                if ((int64_t)cur_frame == dump_frame) {   // debug: what each stage of the dump frame reads
                    view_t v;
                    int hv = 0;
                    MtlTex *e = h ? mtl_texture_by_id(&X.tex_pool, (int)(h & 0xfffff), &v, &hv) : NULL;
                    const tex_t *o = e ? mtl_texture_obj(e) : NULL;
                    if (e && !img && getenv("DKB_MTL_DUMP_SAMPLED")) dump_note(e, &v, hv, 500 + n_passes_frame);
                    rt_log("mtl: dumpdbg pass %d disp %llu st %d sh %016llx %s slot %d type %#x -> %s type %d d %u (obj %ux%ux%u "
                           "target %d) %ux%u pf %d mem %p lvl %u+%u",
                           n_passes_frame, (unsigned long long)F.dispatches, st, (unsigned long long)gfx_shader_spirv_fnv(m->src),
                           img ? "img" : "tex", slot, r->type, t ? "tex" : "NONE", t ? (int)t.textureType : -1,
                           t ? (unsigned)t.depth : 0, o ? o->d.width : 0, o ? o->d.height : 0, o ? o->d.depth : 0,
                           o ? (int)o->d.target : -1, t ? (unsigned)t.width : 0, t ? (unsigned)t.height : 0,
                           t ? (int)t.pixelFormat : 0, o ? o->mem : NULL, t ? (unsigned)t.parentRelativeLevel : 0,
                           t ? (unsigned)t.mipmapLevelCount : 0);
                }
                if (!t) t = mtl_texture_dummy(r->type, img);
                if (!s) s = mtl_sampler_default();
                put_tex(&sink, a->at, k, t);
                if (a->samp_at != ~0u) put_samp(&sink, a->samp_at, k, s);
            }
        }
    }
    return gpu;
}

// ---- draws
static MTLPrimitiveType prim_type(int prim) {
    switch (prim) {
    case NVN_DRAW_PRIMITIVE_POINTS: return MTLPrimitiveTypePoint;
    case NVN_DRAW_PRIMITIVE_LINES: return MTLPrimitiveTypeLine;
    case NVN_DRAW_PRIMITIVE_LINE_STRIP: case NVN_DRAW_PRIMITIVE_LINE_LOOP: return MTLPrimitiveTypeLineStrip;
    case NVN_DRAW_PRIMITIVE_TRIANGLE_STRIP: case NVN_DRAW_PRIMITIVE_QUAD_STRIP: return MTLPrimitiveTypeTriangleStrip;
    default: return MTLPrimitiveTypeTriangle;   // lists, and fans, quads and polygons rewritten to lists
    }
}

static void set_fixed(void) {
    float x = 0, y = 0, w = (float)X.pass_w, h = (float)X.pass_h;
    if (X.has_vp) x = X.vp[0][0], y = X.vp[0][1], w = X.vp[0][2], h = X.vp[0][3];
    if (w < 1) w = 1;
    if (h < 1) h = 1;
    // y_flip: Vulkan's viewport of negative height (vk_exec_draw.c record_fixed) is Metal's of positive height
    [X.rend setViewport:(MTLViewport){x, y, w, h, X.depth_range[0], X.depth_range[1]}];
    int64_t sx0 = 0, sy0 = 0, sx1 = X.pass_w, sy1 = X.pass_h;
    if (X.has_scissor) {
        sx0 = X.scissor.x > 0 ? X.scissor.x : 0, sy0 = X.scissor.y > 0 ? X.scissor.y : 0;
        int64_t ex = (int64_t)X.scissor.x + X.scissor.w, ey = (int64_t)X.scissor.y + X.scissor.h;
        if (ex < sx1) sx1 = ex;
        if (ey < sy1) sy1 = ey;
    }
    if (sx1 < sx0) sx1 = sx0;
    if (sy1 < sy0) sy1 = sy0;
    [X.rend setScissorRect:(MTLScissorRect){(NSUInteger)sx0, (NSUInteger)sy0, (NSUInteger)(sx1 - sx0), (NSUInteger)(sy1 - sy0)}];
    const poly_st *pl = &X.pipe.poly;
    unsigned cull = pl->cull & 3;
    [X.rend setCullMode:cull == NVN_FACE_FRONT ? MTLCullModeFront : cull == NVN_FACE_BACK ? MTLCullModeBack : MTLCullModeNone];
    [X.rend setFrontFacingWinding:pl->front == NVN_FRONT_FACE_CW ? MTLWindingClockwise : MTLWindingCounterClockwise];
    [X.rend setTriangleFillMode:pl->mode == NVN_POLYGON_MODE_LINE ? MTLTriangleFillModeLines : MTLTriangleFillModeFill];
    [X.rend setDepthClipMode:X.pipe.depth_clamp ? MTLDepthClipModeClamp : MTLDepthClipModeClip];
    unsigned mode = pl->mode <= NVN_POLYGON_MODE_FILL ? pl->mode : NVN_POLYGON_MODE_FILL;
    if (pl->offset_en >> mode & 1)
        [X.rend setDepthBias:X.poly_offset.units slopeScale:X.poly_offset.factor clamp:X.poly_offset.clamp];
    else
        [X.rend setDepthBias:0 slopeScale:0 clamp:0];
    [X.rend setBlendColorRed:X.blend_color[0] green:X.blend_color[1] blue:X.blend_color[2] alpha:X.blend_color[3]];
    [X.rend setDepthStencilState:mtl_depth_stencil(&X.pipe.ds, X.st_vmask, X.st_wmask, X.depth_aspect, X.stencil_aspect)];
    [X.rend setStencilFrontReferenceValue:X.st_ref[0] & 0xff backReferenceValue:X.st_ref[1] & 0xff];
}

// Everything a draw needs bound; returns the pipeline, NULL to skip the draw.
// The pipeline of a state met before, without filling and hashing the pipeline key: draws repeat few states. The replay
// holds g_lock, so one table serves every submission.
typedef struct { VkPipeState s; const MtlPipe *p; } PipeMemo;
static PipeMemo g_pipememo[4096];

static const MtlPipe *pipe_memo(const VkPipeState *s) {
    uint64_t h = ((uintptr_t)s->vs ^ (uintptr_t)s->fs << 7 ^ (uint64_t)s->prim << 3 ^ (uint64_t)s->color_fmt[0] << 40 ^
                  (uint64_t)s->color.blend_en << 32) * 0x9E3779B97F4A7C15ull;
    PipeMemo *m = &g_pipememo[h >> 52];
    if (m->p && !memcmp(&m->s, s, sizeof *s)) return m->p;
    const MtlPipe *p = mtl_pipeline_graphics(s);
    if (p) m->s = *s, m->p = p;
    return p;
}

// 1: the bound program has a lowered NVN 2 passthrough geometry stage this draw needs (the subset vk_exec_draw.c
// geometry_draw admits). Metal has no geometry stage, and the vertex and fragment stages alone draw black, which painted
// the terrain over: such a draw is dropped, as it is on MoltenVK. Issue #151 step 7 replaces the stage for both back ends.
static int needs_geometry(int prim) {
    static int on = -1;
    if (on < 0) on = cfg_bool("DKB_NATIVE_GS");
    const uint8_t *ctl, *code, *fctl, *fcode;
    uint32_t len, flen, sph[5];
    if (!on || !find_stage(X.prog, NVN_STAGE_GS, &ctl, &code, &len) || !nvn2_origin(code)) return 0;
    if (len < 0x30 + 0x60 || !find_stage(X.prog, NVN_STAGE_FS, &fctl, &fcode, &flen) ||
        vk_geometry_input((uint32_t)prim) != GFX_GEOMETRY_TRIANGLES) return 0;
    memcpy(sph, code + 0x30, sizeof sph);
    return (sph[0] & (1u << 24)) && sph[2] >> 24 == 1 && (sph[3] >> 24 & 15) == 7 && (sph[4] & 0xfff) == 1;
}

static const MtlPipe *draw_prepare(int prim) {
    F.draws_seen++;
    if (X.render_disabled) return skip_off++, NULL;
    if (!X.prog) {
        WARN("a draw without a bound program is skipped");
        return NULL;
    }
    if (needs_geometry(prim)) {
        WARN("draws that need a geometry stage are skipped: Metal has none");
        return skip_geom++, NULL;
    }
    int has_vs, has_fs;
    const GfxShader *vs = shader_for(NVN_STAGE_VS, &has_vs), *fs = shader_for(NVN_STAGE_FS, &has_fs);
    if (!vs || (has_fs && !fs)) return skip_shader++, NULL;
    rt_resolve();
    VkPipeState s = X.pipe;
    s.vs = vs, s.fs = fs, s.gs = NULL;
    s.prim = (uint8_t)prim;
    s.depth_minus_w = (uint8_t)(nvn_depth_minus_w() != 0);
    s.y_flip = 1;
    const MtlPipe *p = pipe_memo(&s);
    if (!p) {
        WARN("a render pipeline could not be built: draws with it are skipped");
        return skip_pipe++, NULL;
    }
    // resources first: a texture they upload goes before the pass
    uint64_t vsz = 0, fsz = 0;
    uint64_t va = bind_stage(p->vs, NVN_STAGE_VS, &vsz, X.vtab), fa = p->fs ? bind_stage(p->fs, NVN_STAGE_FS, &fsz, X.ftab) : 0;
    if (mtl_texture_pending()) pass_end();
    pass_begin();
    if (!X.rend) return skip_pass++, NULL;
    if (X.bound_pso != p->pso) [X.rend setRenderPipelineState:p->pso], X.bound_pso = p->pso;
    [X.vtab setAddress:va ? va : zero_addr() atIndex:MTL_ARG_BUFFER];
    if (vsz) [X.vtab setAddress:vsz atIndex:MTL_SIZES_BUFFER];
    if (p->fs) {
        [X.ftab setAddress:fa ? fa : zero_addr() atIndex:MTL_ARG_BUFFER];
        if (fsz) [X.ftab setAddress:fsz atIndex:MTL_SIZES_BUFFER];
    }
    for (int b = 0; b < 16; b++) {
        if (!(p->streams >> b & 1)) continue;
        uint64_t a = range_addr(X.vbuf[b].address, 1);
        [X.vtab setAddress:a ? a : zero_addr() atIndex:MTL_VBUF0 + b];
    }
    if (p->zero) [X.vtab setAddress:zero_addr() atIndex:MTL_VBUF_ZERO];
    set_fixed();
    X.draws_in_pass++;
    F.draws++;
    return p;
}

// Indices for the primitives Metal lacks (quads, fans, loops, polygons): read n source indices through get, write a
// list into scratch; returns the count.
static uint32_t rewrite_indices(int prim, uint32_t n, uint32_t (*get)(const void *, uint32_t), const void *src,
                                uint32_t first, uint64_t *gpu) {
    uint32_t out_n = 0;
    if (prim == NVN_DRAW_PRIMITIVE_QUADS) out_n = n / 4 * 6;
    else if (prim == NVN_DRAW_PRIMITIVE_TRIANGLE_FAN || prim == NVN_DRAW_PRIMITIVE_POLYGON) out_n = n >= 3 ? (n - 2) * 3 : 0;
    else if (prim == NVN_DRAW_PRIMITIVE_LINE_LOOP) out_n = n >= 2 ? n + 1 : 0;
    else if (prim == NVN_DRAW_PRIMITIVE_QUAD_STRIP) return 0;
    if (!out_n) return 0;
    uint32_t *ix = scratch((uint64_t)out_n * 4, gpu), k = 0;
#define IX(i) (src ? get(src, (i)) : first + (i))
    if (prim == NVN_DRAW_PRIMITIVE_QUADS)
        for (uint32_t q = 0; q < n / 4; q++) {
            static const uint32_t o[6] = {0, 1, 2, 0, 2, 3};
            for (int j = 0; j < 6; j++) ix[k++] = IX(4 * q + o[j]);
        }
    else if (prim == NVN_DRAW_PRIMITIVE_LINE_LOOP) {
        for (uint32_t i = 0; i < n; i++) ix[k++] = IX(i);
        ix[k++] = IX(0);
    } else
        for (uint32_t i = 1; i + 1 < n; i++) ix[k++] = IX(0), ix[k++] = IX(i), ix[k++] = IX(i + 1);
#undef IX
    return k;
}

static uint32_t get8(const void *s, uint32_t i) { return ((const uint8_t *)s)[i]; }
static uint32_t get16(const void *s, uint32_t i) { return ((const uint16_t *)s)[i]; }
static uint32_t get32(const void *s, uint32_t i) { return ((const uint32_t *)s)[i]; }

static int needs_rewrite(int prim) {
    return prim == NVN_DRAW_PRIMITIVE_QUADS || prim == NVN_DRAW_PRIMITIVE_TRIANGLE_FAN || prim == NVN_DRAW_PRIMITIVE_POLYGON ||
           prim == NVN_DRAW_PRIMITIVE_LINE_LOOP;
}

static int adjacency(int prim) {
    return prim >= NVN_DRAW_PRIMITIVE_LINES_ADJACENCY && prim <= NVN_DRAW_PRIMITIVE_PATCHES;
}

static void op_draw(const p_draw *d) {
    X.c0_binst = (uint32_t)d->base_instance;
    if (d->count <= 0 || adjacency(d->prim)) {
        if (adjacency(d->prim)) WARN("draws of primitive %d (adjacency, patches) are skipped", d->prim);
        return;
    }
    if (!draw_prepare(d->prim)) return;
    uint32_t inst = d->instances > 0 ? (uint32_t)d->instances : 1;
    if (needs_rewrite(d->prim)) {
        uint64_t ib;
        uint32_t n = rewrite_indices(d->prim, (uint32_t)d->count, NULL, NULL, (uint32_t)d->first, &ib);
        if (n)
            [X.rend drawIndexedPrimitives:prim_type(d->prim) indexCount:n indexType:MTLIndexTypeUInt32 indexBuffer:ib
                        indexBufferLength:(NSUInteger)n * 4 instanceCount:inst baseVertex:0 baseInstance:(NSUInteger)d->base_instance];
        return;
    }
    [X.rend drawPrimitives:prim_type(d->prim) vertexStart:(NSUInteger)d->first vertexCount:(NSUInteger)d->count
             instanceCount:inst baseInstance:(NSUInteger)d->base_instance];
}

static void op_draw_idx(const p_draw_idx *d) {
    X.c0_binst = (uint32_t)d->base_instance;
    static const uint32_t isize[3] = {1, 2, 4};
    if (d->itype < 0 || d->itype > 2 || d->count <= 0 || adjacency(d->prim)) return;
    uint64_t bytes = (uint64_t)d->count * isize[d->itype];
    MtlRange m;
    if (!mtl_mem_resolve(d->ibuf, bytes, &m) || m.short_) {
        WARN("index buffer %#llx is not backed: draws with it are skipped", (unsigned long long)d->ibuf);
        return;
    }
    if (!draw_prepare(d->prim)) return;
    uint32_t inst = d->instances > 0 ? (uint32_t)d->instances : 1;
    uint32_t (*get)(const void *, uint32_t) = d->itype == 0 ? get8 : d->itype == 1 ? get16 : get32;
    if (needs_rewrite(d->prim)) {
        uint64_t ib;
        uint32_t n = rewrite_indices(d->prim, (uint32_t)d->count, get, m.host, 0, &ib);
        if (n)
            [X.rend drawIndexedPrimitives:prim_type(d->prim) indexCount:n indexType:MTLIndexTypeUInt32 indexBuffer:ib
                        indexBufferLength:(NSUInteger)n * 4 instanceCount:inst baseVertex:d->base_vertex
                             baseInstance:(NSUInteger)d->base_instance];
        return;
    }
    uint64_t ib = m.buf.gpuAddress + m.off;
    MTLIndexType it = d->itype == 2 ? MTLIndexTypeUInt32 : MTLIndexTypeUInt16;
    uint64_t len = bytes;
    if (d->itype == 0 || (ib & (isize[d->itype] - 1))) {   // byte indices widened; unaligned ones copied
        uint16_t *w16 = NULL;
        uint32_t *w32 = NULL;
        if (d->itype == 2) w32 = scratch(bytes, &ib);
        else w16 = scratch((uint64_t)d->count * 2, &ib);
        for (int i = 0; i < d->count; i++) {
            uint32_t v = get(m.host, (uint32_t)i);
            if (w32) w32[i] = v;
            else w16[i] = d->itype == 0 && v == 0xff ? 0xffff : (uint16_t)v;
        }
        len = w32 ? bytes : (uint64_t)d->count * 2;
    }
    [X.rend drawIndexedPrimitives:prim_type(d->prim) indexCount:(NSUInteger)d->count indexType:it indexBuffer:ib
                indexBufferLength:(len + 3) & ~3ull instanceCount:inst baseVertex:d->base_vertex
                     baseInstance:(NSUInteger)d->base_instance];
}

static void op_draw_idx_ind(const p_draw_idx_ind *d) {
    X.c0_binst = 0;
    if (d->itype != NVN_INDEX_TYPE_UNSIGNED_SHORT && d->itype != NVN_INDEX_TYPE_UNSIGNED_INT) {
        WARN("indirect draw with index type %d: skipped", d->itype);
        return;
    }
    if (needs_rewrite(d->prim) || adjacency(d->prim)) {
        WARN("indirect draw of primitive %d: skipped", d->prim);
        return;
    }
    MtlRange ib, ip;
    if (!mtl_mem_resolve(d->ind, 20, &ip) || !mtl_mem_resolve(d->ibuf, 4, &ib)) {
        WARN("indirect draw arguments or indices are not backed: skipped");
        return;
    }
    if (!draw_prepare(d->prim)) return;
    [X.rend drawIndexedPrimitives:prim_type(d->prim)
                        indexType:d->itype == NVN_INDEX_TYPE_UNSIGNED_INT ? MTLIndexTypeUInt32 : MTLIndexTypeUInt16
                      indexBuffer:ib.buf.gpuAddress + ib.off indexBufferLength:ib.avail & ~3ull
                   indirectBuffer:ip.buf.gpuAddress + ip.off];
}

// ---- dispatches
static void dispatch_common(const MtlCompute **out, uint64_t *ab, uint64_t *sz) {
    *out = NULL;
    int present;
    const GfxShader *cs = shader_for(NVN_STAGE_CS, &present);
    if (!cs) return;
    const MtlCompute *c = mtl_pipeline_compute(cs);
    if (!c) {
        static uint64_t told[16];
        static int ntold;
        uint64_t h = gfx_shader_spirv_fnv(cs);
        int k = 0;
        while (k < ntold && told[k] != h) k++;
        if (k == ntold && ntold < 16) {   // once per shader: what it reads and writes, to tell it apart
            told[ntold++] = h;
            view_t v0, v1;
            int h0 = 0, h1 = 0;
            uint64_t a = X.tex[NVN_STAGE_CS][0], b = X.img[NVN_STAGE_CS][1];
            const tex_t *t0 = a ? mtl_texture_obj(mtl_texture_by_id(&X.tex_pool, NVN_HANDLE_TEX(a), &v0, &h0)) : NULL;
            const tex_t *t1 = b ? mtl_texture_obj(mtl_texture_by_id(&X.tex_pool, NVN_HANDLE_TEX(b), &v1, &h1)) : NULL;
            rt_log("mtl: compute shader %016llx has no pipeline: its dispatches are skipped (texture 0 %ux%u NVN %#x, "
                   "image 1 %ux%u NVN %#x)", (unsigned long long)h, t0 ? t0->d.width : 0, t0 ? t0->d.height : 0,
                   t0 ? t0->d.format : 0, t1 ? t1->d.width : 0, t1 ? t1->d.height : 0, t1 ? t1->d.format : 0);
        }
        return;
    }
    X.c0_lay = gfx_shader_c0_layout(cs);
    *ab = bind_stage(c->cs, NVN_STAGE_CS, sz, X.ctab);
    *out = c;
}

// ---- the game's upscaler as a linear scale (vk_exec_draw.c mvk_upscale_blit): Bananza's compute upscaler (the dispatch
// that scales the graded frame to the output size) gives a wrong picture through SPIRV-Cross on Apple's GPUs (dark red and
// blue blocks, the MoltenVK finding), and its shaders are among the few that take Apple's compiler most of a minute. Its
// dispatches are matched by the same SPIR-V hashes and replaced by a linear scale of its input (texture slot 0) to its
// output (image slot 1), whole images: the picture is right, without the game's reconstruction and sharpening.
// DKB_MVK_UPSCALE_BLIT=0 runs the shaders, as on MoltenVK.
static int upscale_cs(uint64_t h) {
    return h == 0x3f3390cfdfa1f9e8ull || h == 0x4f9090b273fa7e4full || h == 0xb14741d70eb26339ull ||
           h == 0xbd63ebb7ee8d50eaull;
}

typedef struct ScaleEnt { struct ScaleEnt *next; MTLPixelFormat f; id<MTLRenderPipelineState> pso; } ScaleEnt;
static ScaleEnt *g_scale;

static id<MTLRenderPipelineState> scale_pso(MTLPixelFormat f) {
    for (ScaleEnt *e = g_scale; e; e = e->next)
        if (e->f == f) return e->pso;
    static id<MTLLibrary> lib;
    NSError *err = nil;
    if (!lib)
        lib = [mtl_device() newLibraryWithSource:
                   @"#include <metal_stdlib>\nusing namespace metal;\n"
                    "struct VO { float4 pos [[position]]; float2 uv; };\n"
                    "vertex VO scale_vs(uint vid [[vertex_id]]) {\n"
                    "    float2 p = float2((vid << 1) & 2, vid & 2); VO o; o.pos = float4(p.x * 2 - 1, 1 - p.y * 2, 0, 1);\n"
                    "    o.uv = p; return o;\n}\n"
                    "fragment float4 scale_fs(VO in [[stage_in]], texture2d<float> t [[texture(0)]], sampler s [[sampler(0)]]) {\n"
                    "    return t.sample(s, in.uv);\n}\n"
                                         options:nil error:&err];
    if (!lib) return nil;
    static id<MTL4Compiler> c;
    if (!c) c = [mtl_device() newCompilerWithDescriptor:[MTL4CompilerDescriptor new] error:&err];
    MTL4RenderPipelineDescriptor *d = [MTL4RenderPipelineDescriptor new];
    MTL4LibraryFunctionDescriptor *vf = [MTL4LibraryFunctionDescriptor new], *ff = [MTL4LibraryFunctionDescriptor new];
    vf.library = lib, vf.name = @"scale_vs", ff.library = lib, ff.name = @"scale_fs";
    d.vertexFunctionDescriptor = vf, d.fragmentFunctionDescriptor = ff;
    d.colorAttachments[0].pixelFormat = f;
    id<MTLRenderPipelineState> pso = c ? [c newRenderPipelineStateWithDescriptor:d compilerTaskOptions:nil error:&err] : nil;
    if (!pso) rt_log("mtl: the upscale pipeline failed (%s)", err.localizedDescription.UTF8String);
    ScaleEnt *e = calloc(1, sizeof *e);
    e->f = f, e->pso = pso, e->next = g_scale, g_scale = e;
    return pso;
}

static int upscale_blit(const GfxShader *cs) {
    static int on = -1;
    if (on < 0) on = cfg_bool("DKB_MVK_UPSCALE_BLIT");
    if (!on || !upscale_cs(gfx_shader_spirv_fnv(cs))) return 0;
    uint64_t hs = X.tex[NVN_STAGE_CS][0], hd = X.img[NVN_STAGE_CS][1];
    view_t vs, vd;
    int hvs = 0, hvd = 0;
    MtlTex *s = hs ? mtl_texture_by_id(&X.tex_pool, NVN_HANDLE_TEX(hs), &vs, &hvs) : NULL;
    MtlTex *t = hd ? mtl_texture_by_id(&X.tex_pool, NVN_HANDLE_TEX(hd), &vd, &hvd) : NULL;
    id<MTLTexture> src = s ? mtl_texture_view(s, &vs, hvs, 3, 0) : nil;   // 3: Ryujinx's 2D
    id<MTLTexture> dst = t ? mtl_texture_target_view(t, &vd, hvd) : nil;
    if (!src || !dst || dst.textureType != MTLTextureType2D || !(dst.usage & MTLTextureUsageRenderTarget)) {
        WARN("the upscaler runs as a shader: its images do not resolve to 2D colour images");
        return 0;
    }
    id<MTLRenderPipelineState> pso = scale_pso(dst.pixelFormat);
    if (!pso) return 0;
    WARN("the game's upscaler dispatches are linear scales (first %lux%lu -> %lux%lu; DKB_MVK_UPSCALE_BLIT=0 runs the "
         "shaders)", (unsigned long)src.width, (unsigned long)src.height, (unsigned long)dst.width, (unsigned long)dst.height);
    clears_flush();
    encoders_end();
    MTL4RenderPassDescriptor *rp = [MTL4RenderPassDescriptor new];
    rp.colorAttachments[0].texture = dst;
    rp.colorAttachments[0].loadAction = MTLLoadActionDontCare;
    rp.colorAttachments[0].storeAction = MTLStoreActionStore;
    id<MTL4RenderCommandEncoder> r = [X.cb renderCommandEncoderWithDescriptor:rp];
    full_barrier(r);
    static id<MTL4ArgumentTable> tab;
    static id<MTLSamplerState> lin;
    if (!tab) {
        MTL4ArgumentTableDescriptor *td = [MTL4ArgumentTableDescriptor new];
        td.maxTextureBindCount = 1, td.maxSamplerStateBindCount = 1;
        NSError *err = nil;
        tab = [mtl_device() newArgumentTableWithDescriptor:td error:&err];
        MTLSamplerDescriptor *sd = [MTLSamplerDescriptor new];
        sd.minFilter = sd.magFilter = MTLSamplerMinMagFilterLinear;
        sd.sAddressMode = sd.tAddressMode = MTLSamplerAddressModeClampToEdge;
        sd.supportArgumentBuffers = YES;
        lin = [mtl_device() newSamplerStateWithDescriptor:sd];
    }
    [tab setTexture:src.gpuResourceID atIndex:0];
    [tab setSamplerState:lin.gpuResourceID atIndex:0];
    [r setRenderPipelineState:pso];
    [r setArgumentTable:tab atStages:MTLRenderStageFragment];
    [r setViewport:(MTLViewport){0, 0, dst.width, dst.height, 0, 1}];
    [r drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
    [r endEncoding];
    mtl_texture_written(t);
    return 1;
}

static void op_dispatch(const p_dispatch *d) {
    if (d->x <= 0 || d->y <= 0 || d->z <= 0 || !X.prog) return;
    X.c0_dim[0] = (uint32_t)d->x, X.c0_dim[1] = (uint32_t)d->y, X.c0_dim[2] = (uint32_t)d->z;
    {
        int present;
        const GfxShader *cs = shader_for(NVN_STAGE_CS, &present);
        if (cs && upscale_blit(cs)) return;
    }
    const MtlCompute *c;
    uint64_t ab = 0, sz = 0;
    dispatch_common(&c, &ab, &sz);
    if (!c) return;
    uploads_flush();
    id<MTL4ComputeCommandEncoder> e = compute();
    [e setComputePipelineState:c->pso];
    if (!c->cs->direct) [X.ctab setAddress:ab ? ab : zero_addr() atIndex:MTL_ARG_BUFFER];
    if (sz) [X.ctab setAddress:sz atIndex:MTL_SIZES_BUFFER];
    F.dispatches++;
    [e dispatchThreadgroups:MTLSizeMake((NSUInteger)d->x, (NSUInteger)d->y, (NSUInteger)d->z)
      threadsPerThreadgroup:MTLSizeMake(c->local[0], c->local[1], c->local[2])];
}

static void op_dispatch_ind(const p_dispatch_ind *d) {
    if (!X.prog) return;
    MtlRange ip;
    if (!mtl_mem_resolve(d->ind, 12, &ip)) {
        WARN("indirect dispatch arguments at %#llx are not backed: skipped", (unsigned long long)d->ind);
        return;
    }
    X.c0_dim[0] = X.c0_dim[1] = X.c0_dim[2] = 0;
    const MtlCompute *c;
    uint64_t ab = 0, sz = 0;
    dispatch_common(&c, &ab, &sz);
    if (!c) return;
    uploads_flush();
    id<MTL4ComputeCommandEncoder> e = compute();
    [e setComputePipelineState:c->pso];
    if (!c->cs->direct) [X.ctab setAddress:ab ? ab : zero_addr() atIndex:MTL_ARG_BUFFER];
    if (sz) [X.ctab setAddress:sz atIndex:MTL_SIZES_BUFFER];
    [e dispatchThreadgroupsWithIndirectBuffer:ip.buf.gpuAddress + ip.off
                        threadsPerThreadgroup:MTLSizeMake(c->local[0], c->local[1], c->local[2])];
}

// ---- transfers (vk_exec_xfer.c)
static void op_update_ub(const p_update_ub *u) {
    if (!u->size) return;
    MtlRange m;
    if (!mtl_mem_resolve(u->dst, u->size, &m) || m.short_) {
        WARN("UpdateUniformBuffer to %#llx is not backed: dropped", (unsigned long long)u->dst);
        return;
    }
    usnap_drop(u->dst, u->size);
    uint64_t gpu;
    memcpy(scratch(u->size, &gpu), u->data, u->size);
    id<MTL4ComputeCommandEncoder> e = compute();   // ends the pass: earlier draws read the old contents
    [e copyFromBuffer:X.ring sourceOffset:gpu - X.ring.gpuAddress toBuffer:m.buf destinationOffset:m.off size:u->size];
}

static void op_copy_b2b(const p_copy_b2b *p) {
    if (!p->size) return;
    MtlRange s, d;
    if (!mtl_mem_resolve(p->src, p->size, &s) || !mtl_mem_resolve(p->dst, p->size, &d) || s.short_ || d.short_) {
        WARN("buffer copy %#llx -> %#llx (%llu bytes) is not backed: skipped", (unsigned long long)p->src,
             (unsigned long long)p->dst, (unsigned long long)p->size);
        return;
    }
    usnap_drop(p->dst, p->size);
    [compute() copyFromBuffer:s.buf sourceOffset:s.off toBuffer:d.buf destinationOffset:d.off size:p->size];
}

static void op_clear_buf(const p_clear_buf *p) {
    if (!p->size) return;
    MtlRange d;
    if (!mtl_mem_resolve(p->addr, p->size, &d) || d.short_) return;
    usnap_drop(p->addr, p->size);
    uint8_t b[4];
    memcpy(b, &p->value, 4);
    id<MTL4ComputeCommandEncoder> e = compute();
    if (b[0] == b[1] && b[1] == b[2] && b[2] == b[3]) {
        [e fillBuffer:d.buf range:NSMakeRange(d.off, p->size) value:b[0]];
        return;
    }
    for (uint64_t done = 0; done < p->size;) {   // the pattern from scratch, up to 1 MiB at a time
        uint64_t n = p->size - done < (1u << 20) ? p->size - done : (1u << 20), gpu;
        uint32_t *w = scratch(n, &gpu);
        for (uint64_t i = 0; i < (n + 3) / 4; i++) w[i] = p->value;
        [e copyFromBuffer:X.ring sourceOffset:gpu - X.ring.gpuAddress toBuffer:d.buf destinationOffset:d.off + done size:n];
        done += n;
    }
}

typedef struct { MtlTex *e; id<MTLTexture> tex; uint32_t level, slice, x, y, z, w, h, nz; int bw, bh, bpb, is3d; } Sub;

static int sub_resolve(const tex_t *t, const view_t *v, int hv, const NVNcopyRegion *r, Sub *s) {
    *s = (Sub){0};
    if (!t) return 0;
    s->bpb = nvn_fmt_bpb(t->d.format, &s->bw, &s->bh);
    s->e = mtl_texture_get(t);
    s->tex = mtl_texture_image(s->e);
    if (!s->tex || !s->bpb) return 0;
    s->level = hv && v->set_levels ? v->base_level : 0;
    s->slice = hv && v->set_layers ? v->min_layer : 0;
    s->is3d = s->tex.textureType == MTLTextureType3D;
    uint32_t lw = (uint32_t)(s->tex.width >> s->level), lh = (uint32_t)(s->tex.height >> s->level);
    if (!lw) lw = 1;
    if (!lh) lh = 1;
    s->x = (uint32_t)r->xoffset, s->y = (uint32_t)r->yoffset, s->z = (uint32_t)r->zoffset;
    s->nz = r->depth > 0 ? (uint32_t)r->depth : 1;
    s->w = r->width > 0 ? (uint32_t)r->width : lw - s->x;
    s->h = r->height > 0 ? (uint32_t)r->height : lh - s->y;
    if (s->level >= s->tex.mipmapLevelCount || r->xoffset < 0 || r->yoffset < 0 || !s->w || !s->h || s->x + s->w > lw ||
        s->y + s->h > lh)
        return 0;
    // A texture first met here has just queued the upload of its storage. It goes before the copy: recorded after it,
    // the upload put the storage's bytes (zeros, for a texture the game fills by copies) over the layers the copy wrote,
    // and Apple's GPU shows zeroed ASTC blocks as magenta.
    uploads_flush();
    return 1;
}

static void op_copy_buffer_image(const p_copy_b2t *p, int to_image) {
    Sub s;
    if (!sub_resolve(p->tex, &p->view, p->has_view, &p->r, &s)) {
        WARN("a buffer/texture copy with an unsupported texture or region: skipped");
        return;
    }
    MTLPixelFormat pf = s.tex.pixelFormat;
    if (pf == MTLPixelFormatDepth32Float_Stencil8 || pf == MTLPixelFormatStencil8 || pf == MTLPixelFormatX32_Stencil8) {
        WARN("a buffer copy of a depth-stencil texture (format %d) is not replayed: skipped", (int)pf);
        return;
    }
    uint32_t wb = (s.w + (uint32_t)s.bw - 1) / (uint32_t)s.bw, hb = (s.h + (uint32_t)s.bh - 1) / (uint32_t)s.bh;
    uint64_t row = X.copy_stride > 0 ? (uint64_t)X.copy_stride : (uint64_t)wb * (uint64_t)s.bpb, img = row * hb;
    uint64_t size = img * (s.nz - 1) + row * (hb - 1) + (uint64_t)wb * (uint64_t)s.bpb;
    MtlRange m;
    if (!mtl_mem_resolve(p->src, size, &m) || m.short_) {
        WARN("texture copy buffer %#llx (%llu bytes) is not backed: skipped", (unsigned long long)p->src, (unsigned long long)size);
        return;
    }
    if (!to_image) usnap_drop(p->src, size);   // p->src: the destination buffer of an image-to-buffer copy
    id<MTL4ComputeCommandEncoder> e = compute();
    for (uint32_t z = 0; z < (s.is3d ? 1 : s.nz); z++) {
        MTLOrigin o = MTLOriginMake(s.x, s.y, s.is3d ? s.z : 0);
        MTLSize sz = MTLSizeMake(s.w, s.h, s.is3d ? s.nz : 1);
        uint32_t slice = s.is3d ? 0 : s.slice + s.z + z;
        if (to_image)
            [e copyFromBuffer:m.buf sourceOffset:m.off + img * z sourceBytesPerRow:row sourceBytesPerImage:img sourceSize:sz
                    toTexture:s.tex destinationSlice:slice destinationLevel:s.level destinationOrigin:o];
        else
            [e copyFromTexture:s.tex sourceSlice:slice sourceLevel:s.level sourceOrigin:o sourceSize:sz toBuffer:m.buf
               destinationOffset:m.off + img * z destinationBytesPerRow:row destinationBytesPerImage:img];
    }
    if (to_image) mtl_texture_written(s.e);
}

// ---- scaled texture copies (vk_exec_xfer.c, vkCmdBlitImage there): Metal's copies do not scale, so a copy between
// regions of different sizes is drawn: a triangle over the destination region samples the source region, linearly when
// the game asks for NVN_COPY_FLAGS_LINEAR_FILTER_BIT (colour only, as Vulkan's blit), else at the nearest texel. Depth
// images are drawn by a fragment shader that writes depth. The game scales its 1080p scene down to 360x202 this way
// for the exposure measure; copied unscaled, that measure saw the scene's top-left corner only.
typedef struct BlitEnt { struct BlitEnt *next; MTLPixelFormat f; int depth; id<MTLRenderPipelineState> pso; } BlitEnt;
static BlitEnt *g_blit;

static id<MTLRenderPipelineState> blit_pso(MTLPixelFormat f, int depth) {
    for (BlitEnt *e = g_blit; e; e = e->next)
        if (e->f == f && e->depth == depth) return e->pso;
    static id<MTLLibrary> lib;
    static id<MTL4Compiler> c;
    NSError *err = nil;
    if (!lib)
        lib = [mtl_device() newLibraryWithSource:
                   @"#include <metal_stdlib>\nusing namespace metal;\n"
                    "struct VO { float4 pos [[position]]; float2 uv; };\n"
                    "struct Rect { float4 uv; };\n"   // source u0 v0 u1 v1, normalized
                    "vertex VO blit_vs(uint vid [[vertex_id]], constant Rect &r [[buffer(0)]]) {\n"
                    "    float2 p = float2((vid << 1) & 2, vid & 2); VO o; o.pos = float4(p.x * 2 - 1, 1 - p.y * 2, 0, 1);\n"
                    "    o.uv = mix(r.uv.xy, r.uv.zw, p); return o;\n}\n"
                    "fragment float4 blit_fs(VO in [[stage_in]], texture2d<float> t [[texture(0)]], sampler s [[sampler(0)]]) {\n"
                    "    return t.sample(s, in.uv);\n}\n"
                    "struct DO { float d [[depth(any)]]; };\n"
                    "fragment DO blit_depth_fs(VO in [[stage_in]], depth2d<float> t [[texture(0)]], sampler s [[sampler(0)]]) {\n"
                    "    DO o; o.d = t.sample(s, in.uv); return o;\n}\n"
                                         options:nil error:&err];
    if (!lib) return nil;
    if (!c) c = [mtl_device() newCompilerWithDescriptor:[MTL4CompilerDescriptor new] error:&err];
    MTL4RenderPipelineDescriptor *d = [MTL4RenderPipelineDescriptor new];
    MTL4LibraryFunctionDescriptor *vf = [MTL4LibraryFunctionDescriptor new], *ff = [MTL4LibraryFunctionDescriptor new];
    vf.library = lib, vf.name = @"blit_vs", ff.library = lib, ff.name = depth ? @"blit_depth_fs" : @"blit_fs";
    d.vertexFunctionDescriptor = vf, d.fragmentFunctionDescriptor = ff;
    if (!depth) d.colorAttachments[0].pixelFormat = f;
    id<MTLRenderPipelineState> pso = c ? [c newRenderPipelineStateWithDescriptor:d compilerTaskOptions:nil error:&err] : nil;
    if (!pso) rt_log("mtl: the scaled-copy pipeline (format %d) failed (%s)", (int)f, err.localizedDescription.UTF8String);
    BlitEnt *e = calloc(1, sizeof *e);
    e->f = f, e->depth = depth, e->pso = pso, e->next = g_blit, g_blit = e;
    return pso;
}

static int is_depth_format(MTLPixelFormat f) {
    return f == MTLPixelFormatDepth32Float || f == MTLPixelFormatDepth16Unorm || f == MTLPixelFormatDepth32Float_Stencil8;
}

// A 2D view of one level and slice of a copy region's image, as format f.
static id<MTLTexture> sub_view(const Sub *s, uint32_t z, MTLPixelFormat f) {
    return [s->tex newTextureViewWithPixelFormat:f textureType:MTLTextureType2D levels:NSMakeRange(s->level, 1)
                                          slices:NSMakeRange(s->slice + s->z + z, 1)];
}

// 1: drawn; 0: not drawable (integer, compressed, 3D or multisampled images), so the caller copies unscaled.
static int scaled_copy(const Sub *a, const Sub *b, uint32_t nz, int linear) {
    MTLPixelFormat sf = a->tex.pixelFormat, df = b->tex.pixelFormat;
    int depth = is_depth_format(df);
    if (a->is3d || b->is3d || a->bw != 1 || b->bw != 1 || a->tex.sampleCount > 1 || b->tex.sampleCount > 1 ||
        is_int_format(sf) || is_int_format(df) || depth != is_depth_format(sf) || !(b->tex.usage & MTLTextureUsageRenderTarget))
        return 0;
    MTLPixelFormat sv = sf == MTLPixelFormatDepth32Float_Stencil8 ? MTLPixelFormatDepth32Float : sf;
    id<MTLRenderPipelineState> pso = blit_pso(df, depth);
    if (!pso) return 0;
    static id<MTL4ArgumentTable> tab;
    static id<MTLSamplerState> samp[2];
    static id<MTLDepthStencilState> always;
    if (!tab) {
        MTL4ArgumentTableDescriptor *td = [MTL4ArgumentTableDescriptor new];
        td.maxBufferBindCount = 1, td.maxTextureBindCount = 1, td.maxSamplerStateBindCount = 1;
        NSError *err = nil;
        tab = [mtl_device() newArgumentTableWithDescriptor:td error:&err];
        for (int i = 0; i < 2; i++) {
            MTLSamplerDescriptor *sd = [MTLSamplerDescriptor new];
            sd.minFilter = sd.magFilter = i ? MTLSamplerMinMagFilterLinear : MTLSamplerMinMagFilterNearest;
            sd.sAddressMode = sd.tAddressMode = MTLSamplerAddressModeClampToEdge;
            sd.supportArgumentBuffers = YES;
            samp[i] = [mtl_device() newSamplerStateWithDescriptor:sd];
        }
        MTLDepthStencilDescriptor *dd = [MTLDepthStencilDescriptor new];
        dd.depthCompareFunction = MTLCompareFunctionAlways, dd.depthWriteEnabled = YES;
        always = [mtl_device() newDepthStencilStateWithDescriptor:dd];
    }
    if (!tab) return 0;
    clears_flush();
    encoders_end();
    float lw = (float)(a->tex.width >> a->level), lh = (float)(a->tex.height >> a->level);
    if (lw < 1) lw = 1;
    if (lh < 1) lh = 1;
    for (uint32_t z = 0; z < nz; z++) {
        id<MTLTexture> src = sub_view(a, z, sv), dst = sub_view(b, z, df);
        if (!src || !dst) return z > 0;
        [X.keep addObject:src], [X.keep addObject:dst];   // reached by resource ID only: kept until the GPU is done
        MTL4RenderPassDescriptor *rp = [MTL4RenderPassDescriptor new];
        if (depth) {
            rp.depthAttachment.texture = dst, rp.depthAttachment.loadAction = MTLLoadActionLoad;
            rp.depthAttachment.storeAction = MTLStoreActionStore;
            if (df == MTLPixelFormatDepth32Float_Stencil8) {
                rp.stencilAttachment.texture = dst, rp.stencilAttachment.loadAction = MTLLoadActionLoad;
                rp.stencilAttachment.storeAction = MTLStoreActionStore;
            }
        } else {
            rp.colorAttachments[0].texture = dst, rp.colorAttachments[0].loadAction = MTLLoadActionLoad;
            rp.colorAttachments[0].storeAction = MTLStoreActionStore;
        }
        id<MTL4RenderCommandEncoder> r = [X.cb renderCommandEncoderWithDescriptor:rp];
        if (!r) return z > 0;
        full_barrier(r);
        uint64_t ugpu;
        float *uv = scratch(16, &ugpu);
        uv[0] = (float)a->x / lw, uv[1] = (float)a->y / lh;
        uv[2] = (float)(a->x + a->w) / lw, uv[3] = (float)(a->y + a->h) / lh;
        [tab setAddress:ugpu atIndex:0];
        [tab setTexture:src.gpuResourceID atIndex:0];
        [tab setSamplerState:samp[linear && !depth].gpuResourceID atIndex:0];
        [r setRenderPipelineState:pso];
        if (depth) [r setDepthStencilState:always];
        [r setArgumentTable:tab atStages:MTLRenderStageVertex | MTLRenderStageFragment];
        [r setViewport:(MTLViewport){b->x, b->y, b->w, b->h, 0, 1}];
        [r setScissorRect:(MTLScissorRect){b->x, b->y, b->w, b->h}];
        [r drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
        [r endEncoding];
    }
    mtl_texture_written(b->e);
    return 1;
}

static void op_copy_t2t(const p_copy_t2t *p) {
    Sub a, b;
    if (!sub_resolve(p->src, &p->sv, p->has_sv, &p->sr, &a) || !sub_resolve(p->dst, &p->dv, p->has_dv, &p->dr, &b)) {
        WARN("a texture copy with an unsupported texture or region: skipped");
        return;
    }
    if (a.w != b.w || a.h != b.h) {
        if (scaled_copy(&a, &b, a.nz < b.nz ? a.nz : b.nz, (p->flags & NVN_COPY_FLAGS_LINEAR_FILTER_BIT) != 0)) return;
        WARN("a scaled texture copy (%ux%u to %ux%u, Metal formats %d to %d) is copied unscaled", a.w, a.h, b.w, b.h,
             (int)a.tex.pixelFormat, (int)b.tex.pixelFormat);
    }
    if (a.bpb != b.bpb || a.tex.sampleCount != b.tex.sampleCount) {
        WARN("a texture copy between formats of different sizes or sample counts: skipped");
        return;
    }
    uint32_t w = a.w < b.w ? a.w : b.w, h = a.h < b.h ? a.h : b.h, nz = a.nz < b.nz ? a.nz : b.nz;
    id<MTL4ComputeCommandEncoder> e = compute();
    for (uint32_t z = 0; z < ((a.is3d || b.is3d) ? 1 : nz); z++)
        [e copyFromTexture:a.tex sourceSlice:a.is3d ? 0 : a.slice + a.z + z sourceLevel:a.level
              sourceOrigin:MTLOriginMake(a.x, a.y, a.is3d ? a.z : 0) sourceSize:MTLSizeMake(w, h, a.is3d ? nz : 1)
                 toTexture:b.tex destinationSlice:b.is3d ? 0 : b.slice + b.z + z destinationLevel:b.level
         destinationOrigin:MTLOriginMake(b.x, b.y, b.is3d ? b.z : 0)];
    mtl_texture_written(b.e);
}

static void op_clear_tex(const p_clear_tex *p) {
    MtlTex *e = mtl_texture_get(p->tex);
    id<MTLTexture> v = e ? mtl_texture_target_view(e, &p->view, p->has_view) : nil;
    if (!v || !(v.usage & MTLTextureUsageRenderTarget)) return;
    if ((p->mask & 0xf) != 0xf || p->r.xoffset || p->r.yoffset || (p->r.width && p->r.width < (int)v.width) ||
        (p->r.height && p->r.height < (int)v.height)) {
        WARN("a partial ClearTexture is not replayed yet: skipped");
        return;
    }
    clears_flush();
    uploads_flush();   // as in sub_resolve: an upload recorded after the clear would undo it
    pass_end();
    if (X.comp) [X.comp endEncoding], X.comp = nil;
    MTL4RenderPassDescriptor *rp = [MTL4RenderPassDescriptor new];
    if (v.pixelFormat == MTLPixelFormatDepth32Float || v.pixelFormat == MTLPixelFormatDepth16Unorm ||
        v.pixelFormat == MTLPixelFormatDepth32Float_Stencil8) {
        rp.depthAttachment.texture = v, rp.depthAttachment.loadAction = MTLLoadActionClear;
        rp.depthAttachment.storeAction = MTLStoreActionStore, rp.depthAttachment.clearDepth = p->c.f[0];
    } else {
        int it = is_int_format(v.pixelFormat);
        rp.colorAttachments[0].texture = v, rp.colorAttachments[0].loadAction = MTLLoadActionClear;
        rp.colorAttachments[0].storeAction = MTLStoreActionStore;
        rp.colorAttachments[0].clearColor = it ? MTLClearColorMake(p->c.u[0], p->c.u[1], p->c.u[2], p->c.u[3])
                                               : MTLClearColorMake(p->c.f[0], p->c.f[1], p->c.f[2], p->c.f[3]);
    }
    id<MTL4RenderCommandEncoder> r = [X.cb renderCommandEncoderWithDescriptor:rp];
    full_barrier(r);
    [r endEncoding];
    mtl_texture_written(e);
}

static void op_signal_event(const p_signal_event *p) {
    fx_add((Effect){.kind = FX_EVENT, .val = p->val, .mode = p->mode, .value = p->value});
}

static void op_report_counter(const p_report_counter *p) {
    if (nvn_gpu_only(p->addr)) return;
    // timestamps: the submission's entry tick (vk_exec_xfer.c counter_cb, Bananza); samples passed: 1 (visible),
    // until the occlusion queries are replayed
    fx_add((Effect){.kind = FX_COUNTER, .addr = p->addr,
                    .counter = p->type == NVN_COUNTER_TYPE_SAMPLES_PASSED ? 1 : 0, .ticks = X.ticks});
}

// ---- the op loop (vk_exec.c vk_exec_record)
static int state_op(uint32_t op, const void *a) {
    switch (op) {
    case OP_VIEWPORTS: {
        const p_viewports *v = a;
        for (int i = 0; i < v->n && v->first + i < 16; i++)
            if (v->first + i >= 0) memcpy(X.vp[v->first + i], v->v[i], sizeof X.vp[0]);
        X.has_vp = 1;
        break;
    }
    case OP_SCISSOR: X.scissor = *(const p_scissor *)a, X.has_scissor = 1; break;
    case OP_DEPTH_RANGE: X.depth_range[0] = ((const p_depth_range *)a)->n, X.depth_range[1] = ((const p_depth_range *)a)->f; break;
    case OP_STENCIL: {
        const p_stencil *s = a;
        for (int f = 0; f < 2; f++) {
            if (!(s->face & (1 << f))) continue;
            if (s->which == 0) X.st_vmask[f] = (uint32_t)s->value_mask;
            else if (s->which == 1) X.st_wmask[f] = (uint32_t)s->mask;
            else X.st_ref[f] = (uint32_t)s->ref;
        }
        break;
    }
    case OP_POLY_OFFSET: X.poly_offset = *(const p_poly_offset *)a; break;
    case OP_BLEND_COLOR: memcpy(X.blend_color, ((const p_blend_color *)a)->rgba, sizeof X.blend_color); break;
    case OP_DEPTH_CLAMP: X.pipe.depth_clamp = ((const p_flag *)a)->value != 0; break;
    case OP_RASTER_DISCARD: X.pipe.raster_discard = ((const p_flag *)a)->value != 0; break;
    case OP_PRIM_RESTART: X.prim_restart = *(const p_prim_restart *)a; break;
    case OP_COPY_STRIDE: X.copy_stride = ((const p_copy_stride *)a)->stride; break;
    case OP_SET_TEX_POOL: X.tex_pool = ((const p_set_pool *)a)->pool; break;
    case OP_SET_SAMP_POOL: X.samp_pool = ((const p_set_pool *)a)->pool; break;
    default: return 0;
    }
    return 1;
}

static void bind_handles(uint64_t *dst, int cap, const p_bind_handles *b) {
    if (b->stage < 0 || b->stage >= 6 || b->first < 0 || b->n < 0 || b->n > 32 || b->first + b->n > cap) return;
    memcpy(&dst[b->first], b->h, sizeof(uint64_t) * (size_t)b->n);
}

static void bind_op(uint32_t op, const void *a) {
    switch (op) {
    case OP_BIND_PROGRAM: X.prog = ((const p_bind_program *)a)->prog; break;
    case OP_BIND_STATE: {
        const p_bind_state *b = a;
        blend_st bs;
        switch (b->kind) {
        case 0: memcpy(&bs, b->bytes, sizeof bs); if (bs.target < 8) X.pipe.blend[bs.target] = bs; break;
        case 1: memcpy(&X.pipe.color, b->bytes, sizeof X.pipe.color); break;
        case 2: memcpy(&X.pipe.chmask, b->bytes, sizeof X.pipe.chmask); break;
        case 3: memcpy(&X.pipe.ms, b->bytes, sizeof X.pipe.ms); break;
        case 4: memcpy(&X.pipe.poly, b->bytes, sizeof X.pipe.poly); break;
        case 5: memcpy(&X.pipe.ds, b->bytes, sizeof X.pipe.ds); break;
        case 6: memcpy(&X.point_size, b->bytes, sizeof X.point_size); break;
        case 7: memcpy(&X.pipe.alpha_ref, b->bytes, sizeof X.pipe.alpha_ref); break;
        }
        break;
    }
    case OP_BIND_VATTR: {
        const p_bind_vattr *b = a;
        if (b->first < 0 || b->n < 0 || b->first + b->n > 16) break;
        memset(X.pipe.vattr, 0, sizeof X.pipe.vattr);
        memcpy(&X.pipe.vattr[b->first], b->st, sizeof(uint32_t) * (size_t)b->n);
        break;
    }
    case OP_BIND_VSTREAM: {
        const p_bind_vstream *b = a;
        if (b->first < 0 || b->n < 0 || b->first + b->n > 16) break;
        memset(X.pipe.vstream, 0, sizeof X.pipe.vstream);
        memcpy(&X.pipe.vstream[b->first], b->st, sizeof(vs_st) * (size_t)b->n);
        break;
    }
    case OP_BIND_VBUF: {
        const p_bind_vbuf *b = a;
        if (b->first < 0 || b->n < 0 || b->first + b->n > 16) break;
        memcpy(&X.vbuf[b->first], b->r, sizeof(NVNbufferRange) * (size_t)b->n);
        break;
    }
    case OP_BIND_UBO: {
        const p_bind_buf *b = a;
        if (b->stage >= 0 && b->stage < 6 && b->index >= 0 && b->index < 18) X.ubo[b->stage][b->index] = *b;
        break;
    }
    case OP_BIND_SSBO: {
        const p_bind_buf *b = a;
        if (b->stage >= 0 && b->stage < 6 && b->index >= 0 && b->index < 16) X.ssbo[b->stage][b->index] = *b;
        break;
    }
    case OP_PUSH_CONST: {
        const p_push_const *p = a;
        if (p->table < 0 || p->table >= NVN2_ROOT_TABLES || (!p->compute && p->table != 0)) break;
        int k = p->compute != 0, w0 = p->offset / 4, n = p->bytes / 4;
        if (w0 < 0 || n < 0 || w0 + n > NVN2_ROOT_WORDS) break;
        memcpy(&X.push[k][p->table][w0], p->w, 4 * (size_t)n);
        X.push_set[k][p->table] |= (n >= 64 ? ~0ull : ((1ull << n) - 1)) << w0;
        break;
    }
    case OP_BIND_TEX: bind_handles(((const p_bind_handles *)a)->stage >= 0 && ((const p_bind_handles *)a)->stage < 6 ? X.tex[((const p_bind_handles *)a)->stage] : NULL, 128, a); break;
    case OP_BIND_SAMP: bind_handles(((const p_bind_handles *)a)->stage >= 0 && ((const p_bind_handles *)a)->stage < 6 ? X.samp[((const p_bind_handles *)a)->stage] : NULL, 128, a); break;
    case OP_BIND_IMG: bind_handles(((const p_bind_handles *)a)->stage >= 0 && ((const p_bind_handles *)a)->stage < 6 ? X.img[((const p_bind_handles *)a)->stage] : NULL, 32, a); break;
    }
}

static void replay(uint64_t handle) {
    for (const op_hdr *h = nvn_op_first(handle); h;) {
        const void *a = nvn_op_payload(h);
        if (state_op(h->op, a)) {
            h = nvn_op_next(h);
            continue;
        }
        switch (h->op) {
        case OP_END: return;
        case OP_BEGIN: case OP_WAIT_SYNC: break;
        case OP_JUMP: h = (const op_hdr *)(uintptr_t)((const p_jump *)a)->target; continue;
        case OP_CALL: break;
        case OP_SET_RT: set_rt(a); break;
        case OP_CLEAR_COLOR: clear_color(a); break;
        case OP_CLEAR_DS: clear_ds(a); break;
        case OP_BARRIER: pass_end(); break;   // the next encoder starts with a full barrier
        case OP_BIND_PROGRAM: case OP_BIND_STATE: case OP_BIND_VATTR: case OP_BIND_VSTREAM: case OP_BIND_VBUF:
        case OP_BIND_UBO: case OP_BIND_SSBO: case OP_BIND_TEX: case OP_BIND_SAMP: case OP_BIND_IMG: case OP_PUSH_CONST:
            bind_op(h->op, a);
            break;
        case OP_DRAW: op_draw(a); break;
        case OP_DRAW_IDX: op_draw_idx(a); break;
        case OP_DRAW_IDX_IND: op_draw_idx_ind(a); break;
        case OP_DISPATCH: clears_flush(); op_dispatch(a); break;
        case OP_DISPATCH_IND: clears_flush(); op_dispatch_ind(a); break;
        case OP_UPDATE_UB: clears_flush(); op_update_ub(a); break;
        case OP_COPY_B2B: clears_flush(); op_copy_b2b(a); break;
        case OP_CLEAR_BUF: clears_flush(); op_clear_buf(a); break;
        case OP_COPY_B2T: clears_flush(); op_copy_buffer_image(a, 1); break;
        case OP_COPY_T2B: clears_flush(); op_copy_buffer_image(a, 0); break;
        case OP_COPY_T2T: clears_flush(); op_copy_t2t(a); break;
        case OP_CLEAR_TEX: op_clear_tex(a); break;
        case OP_SIGNAL_EVENT: op_signal_event(a); break;
        case OP_REPORT_COUNTER: op_report_counter(a); break;
        case OP_RESET_COUNTER: break;
        case OP_RENDER_ENABLE: X.render_disabled = !((const p_flag *)a)->value; break;
        case OP_RENDER_COND: WARN("conditional rendering is not replayed: such draws always run"); break;
        default: WARN("op %s is not replayed yet", nvn_op_name(h->op)); break;
        }
        h = nvn_op_next(h);
    }
}

// ---- submissions
typedef struct {
    uint64_t fence;
    Effect *fx;
    int nfx;
    NSMutableArray *rings, *keep;
    id<MTL4CommandAllocator> alloc;
} Done;

static NSMutableArray *g_free_allocs;

static void completed(Done *d, NSError *err) {
    if (err) {
        static int n;
        if (n++ < 8) rt_log("mtl: submission %llu failed on the GPU: %s", (unsigned long long)d->fence, err.localizedDescription.UTF8String);
    }
    for (int i = 0; i < d->nfx; i++) {
        Effect *e = &d->fx[i];
        if (e->kind == FX_EVENT) {
            if (e->mode == NVN_EVENT_SIGNAL_MODE_ADD) __atomic_fetch_add(e->val, e->value, __ATOMIC_RELEASE);
            else __atomic_store_n(e->val, e->value, __ATOMIC_RELEASE);
        } else {
            uint64_t rec[2] = {e->counter, e->ticks};
            void *p = mtl_mem_host(e->addr, 16);
            if (p) memcpy(p, rec, 16);
        }
    }
    free(d->fx);
    plat_mutex_lock(&g_ring_lock);
    [g_free_rings addObjectsFromArray:d->rings];
    if (d->alloc) [g_free_allocs addObject:d->alloc];
    plat_mutex_unlock(&g_ring_lock);
    d->rings = nil, d->keep = nil, d->alloc = nil;
    plat_mutex_lock(&g_done_lock);
    if (d->fence > g_done) g_done = d->fence;
    plat_cond_broadcast(&g_done_cv);
    plat_mutex_unlock(&g_done_lock);
    free(d);
}

static id<MTL4ArgumentTable> new_table(int direct) {
    MTL4ArgumentTableDescriptor *d = [MTL4ArgumentTableDescriptor new];
    d.maxBufferBindCount = 31;
    if (direct) d.maxTextureBindCount = 128, d.maxSamplerStateBindCount = 16;   // compute stages' direct bindings
    d.initializeBindings = YES;
    NSError *err = nil;
    id<MTL4ArgumentTable> t = [mtl_device() newArgumentTableWithDescriptor:d error:&err];
    if (!t) rt_fatal("mtl: argument table failed (%s)", err.localizedDescription.UTF8String);
    return t;
}

uint64_t mtl_exec_submit(const uint64_t *handles, int n, uint64_t submitted_ticks) {
    if (!mtl_device_init()) rt_fatal("gfx: DKB_GPU=metal needs a Metal 4 GPU (macOS 26 or later on Apple silicon)");
    plat_mutex_lock(&g_lock);
    uint64_t fence;
    @autoreleasepool {
        init_once();
        if (!g_free_allocs) g_free_allocs = [NSMutableArray array];
        plat_mutex_lock(&g_ring_lock);
        id<MTL4CommandAllocator> alloc = g_free_allocs.lastObject;
        if (alloc) [g_free_allocs removeLastObject];
        plat_mutex_unlock(&g_ring_lock);
        if (!alloc) alloc = [mtl_device() newCommandAllocator];
        [alloc reset];
        X.alloc = alloc;
        X.cb = [mtl_device() newCommandBuffer];
        [X.cb beginCommandBufferWithAllocator:alloc];
        if (!X.vtab) X.vtab = new_table(0), X.ftab = new_table(0), X.ctab = new_table(1);
        X.keep = [NSMutableArray array];
        X.rings = [NSMutableArray array];
        X.ring = nil, X.ring_at = 0;
        X.nfx = 0, X.cfx = 0, X.fx = NULL;
        usnap_reset();
        X.ticks = submitted_ticks;
        X.rt_resolved = 0;   // the targets' textures may have been made again since
        fence = ++g_submitted;
        F.submits++;
        mtl_texture_new_epoch();
        for (int i = 0; i < n; i++)
            if (handles[i]) replay(handles[i]);
        clears_flush();
        uploads_flush();
        encoders_end();
        [X.cb endCommandBuffer];
        mtl_residency_commit();
        Done *d = calloc(1, sizeof *d);
        d->fence = fence, d->fx = X.fx, d->nfx = X.nfx, d->rings = X.rings, d->keep = X.keep, d->alloc = alloc;
        MTL4CommitOptions *o = [MTL4CommitOptions new];
        [o addFeedbackHandler:^(id<MTL4CommitFeedback> f) { completed(d, f.error); }];
        id<MTL4CommandBuffer> list[] = {X.cb};
        [mtl_queue() commit:list count:1 options:o];
        X.cb = nil, X.alloc = nil, X.keep = nil, X.rings = nil, X.ring = nil, X.fx = NULL;
    }
    plat_mutex_unlock(&g_lock);
    return fence;
}

int mtl_exec_fence_wait(uint64_t value, uint64_t timeout_ns) {
    uint64_t end = timeout_ns == UINT64_MAX ? UINT64_MAX : plat_now_ns() + timeout_ns;
    plat_mutex_lock(&g_done_lock);
    while (g_done < value) {
        uint64_t now = plat_now_ns();
        if (now >= end) break;
        uint64_t wait = end - now > 100000000ull ? 100000000ull : end - now;
        plat_cond_wait_ns(&g_done_cv, &g_done_lock, wait);
    }
    int ok = g_done >= value;
    plat_mutex_unlock(&g_done_lock);
    return ok;
}

uint64_t mtl_exec_fence_done(void) {
    plat_mutex_lock(&g_done_lock);
    uint64_t v = g_done;
    plat_mutex_unlock(&g_done_lock);
    return v;
}

uint64_t mtl_exec_fence_issued(void) {
    plat_mutex_lock(&g_lock);
    uint64_t v = g_submitted;
    plat_mutex_unlock(&g_lock);
    return v;
}

void mtl_exec_finish(void) { mtl_exec_fence_wait(mtl_exec_fence_issued(), UINT64_MAX); }

// ReadTexels of a texture the GPU rendered: a copy into shared memory after every earlier submission, waited for.
// 1 when the texels are in dst (rows of row bytes, slices img apart).
int mtl_exec_read_texture(MtlTex *e, const view_t *v, int hv, const NVNcopyRegion *r, uint8_t *dst, uint64_t row,
                          uint64_t img) {
    if (!mtl_device_init()) return 0;
    const tex_t *t = mtl_texture_obj(e);
    Sub s;
    if (!t || !sub_resolve(t, v, hv, r, &s)) return 0;
    MTLPixelFormat pf = s.tex.pixelFormat;
    if (pf == MTLPixelFormatDepth32Float_Stencil8 || pf == MTLPixelFormatStencil8 || s.tex.sampleCount > 1) return 0;
    uint32_t hb = (s.h + (uint32_t)s.bh - 1) / (uint32_t)s.bh;
    uint64_t bytes = img * (s.nz - 1) + row * hb;
    __block int done = 0;
    PlatMutex m = PLAT_MUTEX_INIT;
    PlatCond c = PLAT_COND_INIT;
    @autoreleasepool {
        id<MTLBuffer> buf = [mtl_device() newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        if (!buf) return 0;
        mtl_residency_add(buf);
        id<MTL4CommandAllocator> alloc = [mtl_device() newCommandAllocator];
        id<MTL4CommandBuffer> cb = [mtl_device() newCommandBuffer];
        [cb beginCommandBufferWithAllocator:alloc];
        id<MTL4ComputeCommandEncoder> enc = [cb computeCommandEncoder];
        full_barrier(enc);
        for (uint32_t z = 0; z < (s.is3d ? 1 : s.nz); z++)
            [enc copyFromTexture:s.tex sourceSlice:s.is3d ? 0 : s.slice + s.z + z sourceLevel:s.level
                    sourceOrigin:MTLOriginMake(s.x, s.y, s.is3d ? s.z : 0) sourceSize:MTLSizeMake(s.w, s.h, s.is3d ? s.nz : 1)
                        toBuffer:buf destinationOffset:img * z destinationBytesPerRow:row destinationBytesPerImage:img];
        [enc endEncoding];
        [cb endCommandBuffer];
        mtl_residency_commit();
        MTL4CommitOptions *o = [MTL4CommitOptions new];
        PlatMutex *mp = &m;
        PlatCond *cp = &c;
        [o addFeedbackHandler:^(id<MTL4CommitFeedback> f) {
            (void)f;
            plat_mutex_lock(mp);
            done = 1;
            plat_cond_broadcast(cp);
            plat_mutex_unlock(mp);
        }];
        id<MTL4CommandBuffer> list[] = {cb};
        plat_mutex_lock(&g_lock);   // after the submissions committed so far
        [mtl_queue() commit:list count:1 options:o];
        plat_mutex_unlock(&g_lock);
        plat_mutex_lock(&m);
        while (!done) plat_cond_wait(&c, &m);
        plat_mutex_unlock(&m);
        memcpy(dst, buf.contents, bytes);
        mtl_residency_remove(buf);
    }
    return 1;
}

const GfxExecFrame *mtl_exec_frame(void) { return &F; }

// The replay's counters of the last frames, every 600 presents (and the first ones), then reset.
void mtl_exec_frame_log(uint64_t frame, const tex_t *presented) {
    if (dump_frame == -1) {
        const char *e = getenv("DKB_MTL_DUMP_FRAME");
        dump_frame = e ? atoi(e) : -2;
    }
    if ((int64_t)frame == dump_frame) {
        view_t v;
        memset(&v, 0, sizeof v);
        if (presented) dump_note(mtl_texture_get(presented), &v, 0, 999);
        dump_write();
    }
    cur_frame = frame + 1;
    n_passes_frame = 0;
    if (frame > 3 && frame % 600) return;
    plat_mutex_lock(&g_lock);
    rt_log("mtl: frame %llu: %llu submits, %llu passes, %llu of %llu draws (skipped: %llu shader, %llu pipeline, %llu "
           "geometry, %llu render off, %llu pass), %llu dispatches, %llu clears, %llu upload batches, %llu feedback copies",
           (unsigned long long)frame, (unsigned long long)F.submits, (unsigned long long)F.passes,
           (unsigned long long)F.draws, (unsigned long long)F.draws_seen, (unsigned long long)skip_shader,
           (unsigned long long)skip_pipe, (unsigned long long)skip_geom, (unsigned long long)skip_off, (unsigned long long)skip_pass,
           (unsigned long long)F.dispatches, (unsigned long long)F.clears, (unsigned long long)uploads,
           (unsigned long long)twin_copies);
    memset(&F, 0, sizeof F);
    skip_shader = skip_pipe = skip_geom = skip_off = skip_pass = uploads = twin_copies = 0;
    plat_mutex_unlock(&g_lock);
}

static float half(uint16_t h) {
    uint32_t s = (uint32_t)(h >> 15) << 31, e = h >> 10 & 31, m = h & 1023, f;
    if (!e) f = m ? 0 : s;   // denormals as zero
    else if (e == 31) f = s | 0x7f800000u | m << 13;
    else f = s | (e + 112) << 23 | m << 13;
    float r;
    memcpy(&r, &f, 4);
    if (!e && m) r = (s ? -1.f : 1.f) * m / 16777216.f;
    return r;
}
static uint8_t u8(float v) { v = v != v ? 0 : v < 0 ? 0 : v > 1 ? 1 : v; return (uint8_t)(v * 255 + 0.5f); }

static void dump_write(void) {
    const char *dir = getenv("DKB_MTL_DUMP_DIR");
    if (!dir || !*dir) dir = "dump";
    for (int k = 0; k < n_dumps; k++) {
        id<MTLTexture> t = mtl_texture_image(dumps[k].e);
        const tex_t *obj = mtl_texture_obj(dumps[k].e);
        if (!t || !obj) continue;
        int bw = 1, bh = 1, bpb = nvn_fmt_bpb(obj->d.format, &bw, &bh);
        MTLPixelFormat f = t.pixelFormat;
        uint32_t w = (uint32_t)t.width, h = (uint32_t)t.height;
        if (bpb <= 0 || bw != 1 || t.sampleCount > 1) continue;
        uint8_t *raw = malloc((size_t)w * h * (size_t)bpb), *px = malloc((size_t)w * h * 4);
        NVNcopyRegion r = {.width = (int)w, .height = (int)h, .depth = 1};
        view_t v;
        memset(&v, 0, sizeof v);
        int ok = mtl_exec_read_texture(dumps[k].e, &v, 0, &r, raw, (uint64_t)w * bpb, (uint64_t)w * h * bpb);
        for (uint64_t i = 0; ok && i < (uint64_t)w * h; i++) {
            uint8_t *o = px + 4 * i, *s = raw + i * (uint64_t)bpb;
            switch (f) {
            case MTLPixelFormatRGBA8Unorm: case MTLPixelFormatRGBA8Unorm_sRGB: memcpy(o, s, 4); break;
            case MTLPixelFormatBGRA8Unorm: case MTLPixelFormatBGRA8Unorm_sRGB: o[0] = s[2], o[1] = s[1], o[2] = s[0], o[3] = s[3]; break;
            case MTLPixelFormatRGBA16Float: {
                uint16_t q[4];
                memcpy(q, s, 8);
                for (int c = 0; c < 4; c++) o[c] = u8(half(q[c]));
                break;
            }
            case MTLPixelFormatRG16Float: { uint16_t q[2]; memcpy(q, s, 4); o[0] = u8(half(q[0])), o[1] = u8(half(q[1])), o[2] = 0, o[3] = 255; break; }
            case MTLPixelFormatR16Float: { uint16_t q; memcpy(&q, s, 2); o[0] = o[1] = o[2] = u8(half(q)), o[3] = 255; break; }
            case MTLPixelFormatR32Float: { float q; memcpy(&q, s, 4); o[0] = o[1] = o[2] = u8(q), o[3] = 255; break; }
            case MTLPixelFormatR8Unorm: o[0] = o[1] = o[2] = s[0], o[3] = 255; break;
            case MTLPixelFormatRG8Unorm: o[0] = s[0], o[1] = s[1], o[2] = 0, o[3] = 255; break;
            case MTLPixelFormatRGB10A2Unorm: {
                uint32_t q;
                memcpy(&q, s, 4);
                o[0] = (uint8_t)((q & 1023) >> 2), o[1] = (uint8_t)((q >> 10 & 1023) >> 2), o[2] = (uint8_t)((q >> 20 & 1023) >> 2), o[3] = 255;
                break;
            }
            case MTLPixelFormatRG11B10Float: {
                uint32_t q;
                memcpy(&q, s, 4);
                // 11/11/10-bit floats: 5-bit exponent like half, mantissa 6/6/5 bits
                uint16_t r16 = (uint16_t)((q & 0x7ff) << 4), g16 = (uint16_t)((q >> 11 & 0x7ff) << 4), b16 = (uint16_t)((q >> 22 & 0x3ff) << 5);
                o[0] = u8(half(r16)), o[1] = u8(half(g16)), o[2] = u8(half(b16)), o[3] = 255;
                break;
            }
            default: ok = 0;
            }
        }
        if (ok) {
            char path[1024];
            snprintf(path, sizeof path, "%s/f%llu-%02d-%s%03d-%ux%u-fmt%d-%p.png", dir, (unsigned long long)cur_frame, k,
                     dumps[k].pass < 0 ? "disp" : "pass", dumps[k].pass < 0 ? -dumps[k].pass : dumps[k].pass, w, h, (int)f, obj->mem);
            rt_write_png(path, px, w, h);
        } else {
            rt_log("mtl: dump: target %d (Metal format %d, %ux%u) not written", k, (int)f, w, h);
        }
        free(raw), free(px);
    }
    for (int k = 0; k < n_snaps; k++) {
        id<MTLTexture> t = snaps[k].t;
        MTLPixelFormat f = t.pixelFormat;
        int bpb = f == MTLPixelFormatRGBA16Float ? 8 : f == MTLPixelFormatR8Unorm ? 1 : f == MTLPixelFormatR16Float ? 2 :
                  f == MTLPixelFormatRG8Unorm ? 2 : 4;
        uint32_t w = (uint32_t)t.width, h = (uint32_t)t.height;
        id<MTLBuffer> buf = [mtl_device() newBufferWithLength:(NSUInteger)w * h * bpb options:MTLResourceStorageModeShared];
        mtl_residency_add(buf);
        __block int done = 0;
        id<MTL4CommandAllocator> al = [mtl_device() newCommandAllocator];
        id<MTL4CommandBuffer> cb = [mtl_device() newCommandBuffer];
        [cb beginCommandBufferWithAllocator:al];
        id<MTL4ComputeCommandEncoder> enc = [cb computeCommandEncoder];
        full_barrier(enc);
        [enc copyFromTexture:t sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0) sourceSize:MTLSizeMake(w, h, 1)
                    toBuffer:buf destinationOffset:0 destinationBytesPerRow:(NSUInteger)w * bpb destinationBytesPerImage:(NSUInteger)w * h * bpb];
        [enc endEncoding];
        [cb endCommandBuffer];
        mtl_residency_commit();
        MTL4CommitOptions *o = [MTL4CommitOptions new];
        [o addFeedbackHandler:^(id<MTL4CommitFeedback> fb) { (void)fb; __atomic_store_n(&done, 1, __ATOMIC_RELEASE); }];
        id<MTL4CommandBuffer> list[] = {cb};
        [mtl_queue() commit:list count:1 options:o];
        while (!__atomic_load_n(&done, __ATOMIC_ACQUIRE)) plat_sleep_ms(1);
        uint8_t *px = malloc((size_t)w * h * 4);
        const uint8_t *src = buf.contents;
        int ok = 1;
        for (uint64_t i = 0; ok && i < (uint64_t)w * h; i++) {
            uint8_t *q = px + 4 * i;
            const uint8_t *s = src + i * bpb;
            switch (f) {
            case MTLPixelFormatRG11B10Float: {
                uint32_t v;
                memcpy(&v, s, 4);
                q[0] = u8(half((uint16_t)((v & 0x7ff) << 4))), q[1] = u8(half((uint16_t)((v >> 11 & 0x7ff) << 4)));
                q[2] = u8(half((uint16_t)((v >> 22 & 0x3ff) << 5))), q[3] = 255;
                break;
            }
            case MTLPixelFormatRGBA16Float: { uint16_t c[4]; memcpy(c, s, 8); for (int j = 0; j < 4; j++) q[j] = u8(half(c[j])); break; }
            case MTLPixelFormatR16Float: { uint16_t c; memcpy(&c, s, 2); q[0] = q[1] = q[2] = u8(half(c)), q[3] = 255; break; }
            case MTLPixelFormatR32Float: case MTLPixelFormatDepth32Float: { float c; memcpy(&c, s, 4); q[0] = q[1] = q[2] = u8(c), q[3] = 255; break; }
            case MTLPixelFormatR8Unorm: q[0] = q[1] = q[2] = s[0], q[3] = 255; break;
            case MTLPixelFormatRG8Unorm: q[0] = s[0], q[1] = s[1], q[2] = 0, q[3] = 255; break;
            case MTLPixelFormatBGRA8Unorm: case MTLPixelFormatBGRA8Unorm_sRGB: q[0] = s[2], q[1] = s[1], q[2] = s[0], q[3] = s[3]; break;
            case MTLPixelFormatRGBA8Unorm: case MTLPixelFormatRGBA8Unorm_sRGB: memcpy(q, s, 4); break;
            default: ok = 0;
            }
        }
        if (ok) {
            char path[1024];
            snprintf(path, sizeof path, "%s/snap-pass%03d-t%d-%ux%u-fmt%d-%p.png", dir, snaps[k].pass, snaps[k].index, w, h,
                     (int)f, snaps[k].mem);
            rt_write_png(path, px, w, h);
        }
        free(px);
        mtl_residency_remove(buf);
        snaps[k].t = nil;
    }
    n_snaps = 0;
    rt_log("mtl: dump: frame %llu, %d targets, %d passes", (unsigned long long)cur_frame, n_dumps, n_passes_frame);
}

// The present's copy of the game's picture, taken in queue order right after the work the game submitted before the
// present (GfxBackend.present runs on the guest thread, in that order): the present thread draws it a frame or two
// later, when a drawable is free, by which time the game may already render into the same window texture again. Three
// copies in turn, each made again when the picture's size or format changes.
id<MTLTexture> mtl_exec_present_copy(id<MTLTexture> src) {
    static id<MTLTexture> ring[3];
    static int next;
    if (!src || !mtl_device()) return nil;
    plat_mutex_lock(&g_lock);
    id<MTLTexture> dst = nil;
    @autoreleasepool {
        int i = next++ % 3;
        id<MTLTexture> base = src.parentTexture ? src.parentTexture : src;
        if (!ring[i] || ring[i].width != src.width || ring[i].height != src.height || ring[i].pixelFormat != base.pixelFormat) {
            MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:base.pixelFormat width:src.width
                                                                                         height:src.height mipmapped:NO];
            d.usage = MTLTextureUsageShaderRead | MTLTextureUsagePixelFormatView, d.storageMode = MTLStorageModePrivate;
            if (ring[i]) mtl_residency_remove(ring[i]);
            ring[i] = [mtl_device() newTextureWithDescriptor:d];
            mtl_residency_add(ring[i]);
        }
        dst = ring[i];
        if (dst) {
            id<MTL4CommandAllocator> alloc = [mtl_device() newCommandAllocator];
            id<MTL4CommandBuffer> cb = [mtl_device() newCommandBuffer];
            [cb beginCommandBufferWithAllocator:alloc];
            id<MTL4ComputeCommandEncoder> e = [cb computeCommandEncoder];
            full_barrier(e);
            [e copyFromTexture:base sourceSlice:src.parentTexture ? src.parentRelativeSlice : 0
                   sourceLevel:src.parentTexture ? src.parentRelativeLevel : 0 sourceOrigin:MTLOriginMake(0, 0, 0)
                    sourceSize:MTLSizeMake(src.width, src.height, 1) toTexture:dst destinationSlice:0 destinationLevel:0
             destinationOrigin:MTLOriginMake(0, 0, 0)];
            [e endEncoding];
            [cb endCommandBuffer];
            mtl_residency_commit();
            MTL4CommitOptions *o = [MTL4CommitOptions new];
            id<MTL4CommandAllocator> keep = alloc;   // alive until the copy ran
            [o addFeedbackHandler:^(id<MTL4CommitFeedback> f) { (void)f; (void)keep; }];
            id<MTL4CommandBuffer> list[] = {cb};
            [mtl_queue() commit:list count:1 options:o];
            if (src.pixelFormat != base.pixelFormat)   // read as the view reads (sRGB as plain)
                dst = [dst newTextureViewWithPixelFormat:src.pixelFormat];
        }
    }
    plat_mutex_unlock(&g_lock);
    return dst;
}
