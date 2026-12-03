// The Metal back end's pipelines: render pipeline states from the pipeline state the replay keeps (VkPipeState, the
// NVN state of a draw; vk.h), compute pipeline states from a compute shader, and depth-stencil states. They are built
// through the Metal 4 compiler at the first draw that needs them and kept for the run.
//
// What goes into a render pipeline follows vk_pipeline.c gkey_fill and create_graphics, so both back ends read NVN's
// state the same way: colour target i's write mask is NVN's channel mask, 0 when the fragment shader does not write
// output i (target_wmask), only blendable targets blend, an alpha test is a fragment-stage rewrite, SRC1 factors use
// the fragment stage's output 1 as the second source, vertex attributes without a usable NVN attribute read a
// constant zero, and varyings the fragment stage reads that the vertex stage does not write are added to it. Metal
// pipelines hold the vertex layout with its strides and instance step rates, and no depth or stencil format; culling,
// winding, fill mode, depth clamp and bias, viewports, scissors, stencil references and the blend colour are
// encoder state (mtl_exec.m).
#include "gfx.h"   // DKB_METAL4
#if DKB_METAL4    // the macOS 26 SDK's Metal 4; an older SDK builds this file empty

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "gfx.h"
#include "host.h"
#include "mtl_int.h"
#include "platform/platform.h"
#include "vk.h"

#define LOG_ONCE(...) do { static int once_; if (!once_) { once_ = 1; rt_log(__VA_ARGS__); } } while (0)

static id<MTL4Compiler> compiler(void) {
    static id<MTL4Compiler> c;
    static PlatMutex l = PLAT_MUTEX_INIT;
    plat_mutex_lock(&l);
    if (!c && mtl_device()) {
        NSError *err = nil;
        MTL4CompilerDescriptor *d = [MTL4CompilerDescriptor new];
        d.label = @"dkb compiler";
        c = [mtl_device() newCompilerWithDescriptor:d error:&err];
        if (!c) rt_log("mtl: no Metal 4 compiler (%s)", err.localizedDescription.UTF8String);
    }
    plat_mutex_unlock(&l);
    return c;
}

// ---- NVN -> Metal (the NVN values as vk_pipeline.c blend_factor, blend_op, compare_op and stencil_op read them)
static MTLBlendFactor blend_factor(unsigned f) {
    switch (f) {
    case 1: return MTLBlendFactorZero;
    case 2: return MTLBlendFactorOne;
    case 3: return MTLBlendFactorSourceColor;
    case 4: return MTLBlendFactorOneMinusSourceColor;
    case 5: return MTLBlendFactorSourceAlpha;
    case 6: return MTLBlendFactorOneMinusSourceAlpha;
    case 7: return MTLBlendFactorDestinationAlpha;
    case 8: return MTLBlendFactorOneMinusDestinationAlpha;
    case 9: return MTLBlendFactorDestinationColor;
    case 10: return MTLBlendFactorOneMinusDestinationColor;
    case 11: return MTLBlendFactorSourceAlphaSaturated;
    case 0x10: return MTLBlendFactorSource1Color;
    case 0x11: return MTLBlendFactorOneMinusSource1Color;
    case 0x12: return MTLBlendFactorSource1Alpha;
    case 0x13: return MTLBlendFactorOneMinusSource1Alpha;
    case 0x61: return MTLBlendFactorBlendColor;
    case 0x62: return MTLBlendFactorOneMinusBlendColor;
    case 0x63: return MTLBlendFactorBlendAlpha;
    case 0x64: return MTLBlendFactorOneMinusBlendAlpha;
    default: LOG_ONCE("mtl: unknown NVN blend factor %#x, using ONE", f); return MTLBlendFactorOne;
    }
}

static MTLBlendOperation blend_op(unsigned e) {
    switch (e) {
    case 2: return MTLBlendOperationSubtract;
    case 3: return MTLBlendOperationReverseSubtract;
    case 4: return MTLBlendOperationMin;
    case 5: return MTLBlendOperationMax;
    default: return MTLBlendOperationAdd;
    }
}

// NVN_DEPTH_FUNC_* / NVN_STENCIL_FUNC_* are NEVER = 1 .. ALWAYS = 8, Metal's NEVER = 0 .. ALWAYS = 7 in the same order;
// NVN_STENCIL_OP_* are KEEP = 1 .. DECR_WRAP = 8 in Metal's order from 0.
static MTLCompareFunction compare_fn(unsigned f) { return f >= 1 && f <= 8 ? (MTLCompareFunction)(f - 1) : MTLCompareFunctionAlways; }
static MTLStencilOperation stencil_op(unsigned o) { return o >= 1 && o <= 8 ? (MTLStencilOperation)(o - 1) : MTLStencilOperationKeep; }

static int is_src1(unsigned f) { return f >= NVN_BLEND_FUNC_SRC1_COLOR && f <= NVN_BLEND_FUNC_ONE_MINUS_SRC1_ALPHA; }

static int is_integer(MTLPixelFormat f) {
    switch (f) {
    case MTLPixelFormatR8Uint: case MTLPixelFormatR8Sint: case MTLPixelFormatR16Uint: case MTLPixelFormatR16Sint:
    case MTLPixelFormatR32Uint: case MTLPixelFormatR32Sint: case MTLPixelFormatRG8Uint: case MTLPixelFormatRG8Sint:
    case MTLPixelFormatRG16Uint: case MTLPixelFormatRG16Sint: case MTLPixelFormatRG32Uint: case MTLPixelFormatRG32Sint:
    case MTLPixelFormatRGBA8Uint: case MTLPixelFormatRGBA8Sint: case MTLPixelFormatRGBA16Uint:
    case MTLPixelFormatRGBA16Sint: case MTLPixelFormatRGBA32Uint: case MTLPixelFormatRGBA32Sint:
    case MTLPixelFormatRGB10A2Uint:
        return 1;
    default: return 0;
    }
}

// 32-bit floats are not blendable on Apple GPUs (MTLPixelFormat capabilities: RGBA32Float "Filter, Write, Color,
// MSAA" without Blend), nor are integer formats.
static int blendable(MTLPixelFormat f) {
    return f != MTLPixelFormatInvalid && !is_integer(f) && f != MTLPixelFormatR32Float && f != MTLPixelFormatRG32Float &&
           f != MTLPixelFormatRGBA32Float;
}

static int target_count(const VkPipeState *s) {
    int n = 0;
    for (int i = 0; i < 8; i++)
        if (s->color_fmt[i]) n = i + 1;
    return n;
}

// ---- render pipelines
typedef struct {                        // zero where unused, so equal states compare equal
    const GfxShader *vs, *fs;
    uint32_t color[8];                  // MTLPixelFormat
    uint8_t n_color, samples, topo_class, flip_y;
    uint8_t a2c, blend_en, dsb, alpha, raster_off, minus_w, pad[2];
    float alpha_ref;
    uint32_t wmask;
    uint8_t blend[8][6];                // src, dst, op, src alpha, dst alpha, alpha op (Metal enums)
    uint8_t attr_fmt[32];               // MTLVertexFormat per Location, 0 not read
    uint8_t attr_stream[32];            // stream, or 16 for the zero buffer
    uint32_t attr_off[32];
    uint32_t stride[16], step[16];      // per stream: stride; step 0 per vertex, n instance step rate n
    uint32_t streams;                   // streams the attributes read
    uint8_t zero_type;                  // 1 + GFX_TYPE_* of the zero buffer's attribute, 0 none
    uint8_t pad2[3];
    uint32_t add_mask;                  // varyings added to the vertex stage
    GfxShaderIo add_io[32];
} RKey;

static int topology_class(int prim) {
    switch (prim) {
    case NVN_DRAW_PRIMITIVE_POINTS: return 1;
    case NVN_DRAW_PRIMITIVE_LINES: case NVN_DRAW_PRIMITIVE_LINE_LOOP: case NVN_DRAW_PRIMITIVE_LINE_STRIP:
    case NVN_DRAW_PRIMITIVE_LINES_ADJACENCY: case NVN_DRAW_PRIMITIVE_LINE_STRIP_ADJACENCY: return 2;
    default: return 3;
    }
}

static float alpha_ref_step(float ref) {   // vk_pipeline.c alpha_ref_step: one pipeline per 8-bit step of a fade
    if (!(ref > 0.0f && ref < 1.0f)) return ref;
    return (float)(int)(ref * 255.0f + 0.5f) / 255.0f;
}

static void rkey_fill(const VkPipeState *s, const MtlShader *vsm, RKey *k) {
    memset(k, 0, sizeof *k);
    k->vs = s->vs, k->fs = s->fs;
    k->flip_y = !s->y_flip;
    k->minus_w = s->depth_minus_w != 0;
    k->n_color = (uint8_t)target_count(s);
    k->samples = s->samples > 1 ? s->samples : 1;
    k->topo_class = (uint8_t)topology_class(s->prim);
    k->raster_off = s->raster_discard != 0;
    k->a2c = s->ms.a2c != 0;
    uint32_t fs_out = s->fs ? gfx_shader_outputs(s->fs, NULL) : 0;
    int dsb = 0;
    for (int i = 0; i < k->n_color; i++) {
        MTLPixelFormat f = mtl_nvn_format(s->color_fmt[i], NULL);
        k->color[i] = (uint32_t)f;
        int on = (s->color.blend_en >> i & 1) && blendable(f);
        const blend_st *b = &s->blend[i];
        if (on && (is_src1(b->src_rgb) || is_src1(b->dst_rgb) || is_src1(b->src_a) || is_src1(b->dst_a))) dsb = 1;
        if (on) {
            k->blend_en |= (uint8_t)(1u << i);
            uint8_t *o = k->blend[i];
            o[0] = (uint8_t)blend_factor(b->src_rgb), o[1] = (uint8_t)blend_factor(b->dst_rgb), o[2] = (uint8_t)blend_op(b->eq_rgb);
            o[3] = (uint8_t)blend_factor(b->src_a), o[4] = (uint8_t)blend_factor(b->dst_a), o[5] = (uint8_t)blend_op(b->eq_a);
        }
    }
    k->dsb = s->fs && dsb;
    for (int i = 0; i < k->n_color; i++) {
        uint32_t m = s->chmask.mask >> (4 * i) & 0xf;
        if (s->fs && !(fs_out >> i & 1)) m = 0;
        if (i == 1 && k->dsb) m = 0;   // output 1 is the second blend source
        if (k->color[i] == MTLPixelFormatInvalid) m = 0;
        k->wmask |= m << (4 * i);
    }
    if (s->fs && s->color.alpha_func >= NVN_ALPHA_FUNC_NEVER && s->color.alpha_func < NVN_ALPHA_FUNC_ALWAYS)
        k->alpha = (uint8_t)s->color.alpha_func, k->alpha_ref = alpha_ref_step(s->alpha_ref);
    // vertex input (vk_pipeline.c vertex_input)
    GfxShaderIo io[32];
    uint32_t used = gfx_shader_inputs(s->vs, io);
    for (int l = 0; l < 32; l++) {
        if (!(used >> l & 1)) continue;
        va_st va = {0};
        if (l < 16) memcpy(&va, &s->vattr[l], sizeof va);
        VkFormat vf = va.fmt ? vk_vertex_format((int)va.fmt, NULL) : VK_FORMAT_UNDEFINED;
        MTLVertexFormat mf = vf != VK_FORMAT_UNDEFINED ? mtl_vertex_format(vf) : MTLVertexFormatInvalid;
        if (mf != MTLVertexFormatInvalid && va.stream < 16) {
            k->attr_fmt[l] = (uint8_t)mf, k->attr_off[l] = va.offset, k->attr_stream[l] = (uint8_t)va.stream;
            k->streams |= 1u << va.stream;
        } else {
            if (vf != VK_FORMAT_UNDEFINED && mf == MTLVertexFormatInvalid)
                LOG_ONCE("mtl: vertex format %d (NVN %#x) has no Metal format; read as zero", (int)vf, (unsigned)va.fmt);
            int t = io[l].type;
            k->attr_fmt[l] = (uint8_t)(t == GFX_TYPE_UINT ? MTLVertexFormatUInt : t == GFX_TYPE_SINT ? MTLVertexFormatInt
                                                                                                        : MTLVertexFormatFloat);
            k->attr_stream[l] = 16;
            k->zero_type = 1;
        }
    }
    for (int b = 0; b < 16; b++)
        if (k->streams >> b & 1) k->stride[b] = s->vstream[b].stride, k->step[b] = s->vstream[b].divisor;
    // varyings the fragment stage reads that the vertex stage does not write (vk_pipeline.c create_graphics)
    if (s->fs) {
        GfxShaderIo fin[32], vout[32];
        uint32_t need = gfx_shader_inputs(s->fs, fin), have = gfx_shader_outputs(s->vs, vout);
        for (int i = 0; i < 32; i++)
            if (need >> i & 1 && !fin[i].packed && !(have >> i & 1)) k->add_mask |= 1u << i, k->add_io[i] = fin[i];
    }
    (void)vsm;
}

typedef struct REnt { struct REnt *next; RKey key; MtlPipe pipe; } REnt;
#define BUCKETS 4096
static REnt *rtab[BUCKETS];
static PlatMutex rlock = PLAT_MUTEX_INIT;
static uint64_t n_rbuilt, n_rfailed;

static uint64_t key_hash(const void *k, size_t n) {
    uint64_t h = 1469598103934665603ull;
    const uint8_t *p = k;
    for (size_t i = 0; i < n; i++) h = (h ^ p[i]) * 1099511628211ull;
    return h;
}

static void rbuild(const RKey *k, MtlPipe *out) {
    *out = (MtlPipe){0};
    MtlVariant vv, fv;
    memset(&vv, 0, sizeof vv), memset(&fv, 0, sizeof fv);
    vv.flip_y = k->flip_y, vv.add_mask = k->add_mask, vv.points = k->topo_class == 1, vv.minus_w = k->minus_w;
    memcpy(vv.add_io, k->add_io, sizeof vv.add_io);
    fv.alpha_func = k->alpha, fv.alpha_ref = k->alpha_ref, fv.dual_src = k->dsb;
    const MtlShader *vs = mtl_shader(k->vs, &vv), *fs = k->fs ? mtl_shader(k->fs, &fv) : NULL;
    if (!vs || (k->fs && !fs)) return;
    out->vs = vs, out->fs = fs, out->streams = k->streams, out->zero = k->zero_type != 0, out->wmask = k->wmask;
    id<MTL4Compiler> c = compiler();
    if (!c) return;
    @autoreleasepool {
        MTL4RenderPipelineDescriptor *d = [MTL4RenderPipelineDescriptor new];
        MTL4LibraryFunctionDescriptor *vf = [MTL4LibraryFunctionDescriptor new];
        vf.library = vs->lib, vf.name = vs->entry;
        d.vertexFunctionDescriptor = vf;
        if (fs) {
            MTL4LibraryFunctionDescriptor *ff = [MTL4LibraryFunctionDescriptor new];
            ff.library = fs->lib, ff.name = fs->entry;
            d.fragmentFunctionDescriptor = ff;
        }
        MTLVertexDescriptor *vd = [MTLVertexDescriptor vertexDescriptor];
        for (int l = 0; l < 32; l++) {
            if (!k->attr_fmt[l]) continue;
            vd.attributes[l].format = (MTLVertexFormat)k->attr_fmt[l];
            vd.attributes[l].offset = k->attr_stream[l] == 16 ? 0 : k->attr_off[l];
            vd.attributes[l].bufferIndex = MTL_VBUF0 + k->attr_stream[l];
        }
        for (int b = 0; b < 16; b++) {
            if (!(k->streams >> b & 1)) continue;
            MTLVertexBufferLayoutDescriptor *L = vd.layouts[MTL_VBUF0 + b];
            if (!k->stride[b]) {   // every vertex reads the same element
                L.stride = 4, L.stepFunction = MTLVertexStepFunctionConstant, L.stepRate = 0;
            } else {
                L.stride = k->stride[b];
                if (k->step[b]) L.stepFunction = MTLVertexStepFunctionPerInstance, L.stepRate = k->step[b];
                else L.stepFunction = MTLVertexStepFunctionPerVertex, L.stepRate = 1;
            }
        }
        if (k->zero_type) {
            MTLVertexBufferLayoutDescriptor *L = vd.layouts[MTL_VBUF_ZERO];
            L.stride = 4, L.stepFunction = MTLVertexStepFunctionConstant, L.stepRate = 0;
        }
        d.vertexDescriptor = vd;
        d.rasterSampleCount = k->samples;
        d.alphaToCoverageState = k->a2c ? MTL4AlphaToCoverageStateEnabled : MTL4AlphaToCoverageStateDisabled;
        d.rasterizationEnabled = !k->raster_off;
        d.inputPrimitiveTopology = k->topo_class == 1 ? MTLPrimitiveTopologyClassPoint
                                 : k->topo_class == 2 ? MTLPrimitiveTopologyClassLine : MTLPrimitiveTopologyClassTriangle;
        for (int i = 0; i < k->n_color; i++) {
            MTL4RenderPipelineColorAttachmentDescriptor *a = d.colorAttachments[i];
            a.pixelFormat = (MTLPixelFormat)k->color[i];
            a.writeMask = (k->wmask >> (4 * i) & 1 ? MTLColorWriteMaskRed : 0) | (k->wmask >> (4 * i) & 2 ? MTLColorWriteMaskGreen : 0) |
                          (k->wmask >> (4 * i) & 4 ? MTLColorWriteMaskBlue : 0) | (k->wmask >> (4 * i) & 8 ? MTLColorWriteMaskAlpha : 0);
            if (k->blend_en >> i & 1) {
                const uint8_t *b = k->blend[i];
                a.blendingState = MTL4BlendStateEnabled;
                a.sourceRGBBlendFactor = b[0], a.destinationRGBBlendFactor = b[1], a.rgbBlendOperation = b[2];
                a.sourceAlphaBlendFactor = b[3], a.destinationAlphaBlendFactor = b[4], a.alphaBlendOperation = b[5];
            } else {
                a.blendingState = MTL4BlendStateDisabled;
            }
        }
        NSError *err = nil;
        out->pso = [c newRenderPipelineStateWithDescriptor:d compilerTaskOptions:nil error:&err];
        if (!out->pso) {
            const char *e = err.localizedDescription.UTF8String;
            rt_log("mtl: render pipeline (vertex %016llx, fragment %016llx) failed: %.400s",
                   (unsigned long long)gfx_shader_spirv_fnv(k->vs), k->fs ? (unsigned long long)gfx_shader_spirv_fnv(k->fs) : 0ull,
                   e ? e : "?");
        }
    }
}

const MtlPipe *mtl_pipeline_graphics(const VkPipeState *s) {
    if (!s || !s->vs || s->gs) return NULL;   // Metal has no geometry stage
    RKey k;
    rkey_fill(s, NULL, &k);
    uint64_t h = key_hash(&k, sizeof k);
    plat_mutex_lock(&rlock);
    for (REnt *e = rtab[h % BUCKETS]; e; e = e->next)
        if (!memcmp(&e->key, &k, sizeof k)) {
            plat_mutex_unlock(&rlock);
            return e->pipe.pso ? &e->pipe : NULL;
        }
    plat_mutex_unlock(&rlock);
    REnt *e = calloc(1, sizeof *e);
    e->key = k;
    rbuild(&k, &e->pipe);   // outside the lock; a race builds twice and keeps the first
    plat_mutex_lock(&rlock);
    for (REnt *o = rtab[h % BUCKETS]; o; o = o->next)
        if (!memcmp(&o->key, &k, sizeof k)) {
            plat_mutex_unlock(&rlock);
            free(e);
            return o->pipe.pso ? &o->pipe : NULL;
        }
    e->next = rtab[h % BUCKETS];
    rtab[h % BUCKETS] = e;
    if (e->pipe.pso) n_rbuilt++;
    else n_rfailed++;
    plat_mutex_unlock(&rlock);
    if (e->pipe.pso) mtl_keys_note(s);
    return e->pipe.pso ? &e->pipe : NULL;
}

// ---- compute pipelines
typedef struct CEnt { struct CEnt *next; const GfxShader *cs; MtlCompute c; } CEnt;
static CEnt *ctab[BUCKETS];
static uint64_t n_cbuilt, n_cfailed;

const MtlCompute *mtl_pipeline_compute(const GfxShader *cs) {
    if (!cs) return NULL;
    uint64_t h = ((uintptr_t)cs * 0x9E3779B97F4A7C15ull) >> 20;
    plat_mutex_lock(&rlock);
    for (CEnt *e = ctab[h % BUCKETS]; e; e = e->next)
        if (e->cs == cs) {
            plat_mutex_unlock(&rlock);
            return e->c.pso ? &e->c : NULL;
        }
    plat_mutex_unlock(&rlock);
    CEnt *e = calloc(1, sizeof *e);
    e->cs = cs;
    const MtlShader *m = mtl_shader(cs, NULL);
    id<MTL4Compiler> c = compiler();
    if (m && c) {
        e->c.cs = m;
        gfx_shader_local_size(cs, e->c.local);
        @autoreleasepool {
            MTL4ComputePipelineDescriptor *d = [MTL4ComputePipelineDescriptor new];
            MTL4LibraryFunctionDescriptor *f = [MTL4LibraryFunctionDescriptor new];
            f.library = m->lib, f.name = m->entry;
            d.computeFunctionDescriptor = f;
            d.maxTotalThreadsPerThreadgroup = e->c.local[0] * e->c.local[1] * e->c.local[2];
            NSError *err = nil;
            e->c.pso = [c newComputePipelineStateWithDescriptor:d compilerTaskOptions:nil error:&err];
            if (!e->c.pso) {
                const char *er = err.localizedDescription.UTF8String;
                rt_log("mtl: compute pipeline %016llx failed: %.400s", (unsigned long long)gfx_shader_spirv_fnv(cs), er ? er : "?");
            }
        }
    }
    plat_mutex_lock(&rlock);
    for (CEnt *o = ctab[h % BUCKETS]; o; o = o->next)
        if (o->cs == cs) {
            plat_mutex_unlock(&rlock);
            free(e);
            return o->c.pso ? &o->c : NULL;
        }
    e->next = ctab[h % BUCKETS];
    ctab[h % BUCKETS] = e;
    if (e->c.pso) n_cbuilt++;
    else n_cfailed++;
    plat_mutex_unlock(&rlock);
    return e->c.pso ? &e->c : NULL;
}

// ---- depth-stencil states
typedef struct { ds_st ds; uint32_t vmask[2], wmask[2]; uint8_t depth, stencil, pad[2]; } DKey;
typedef struct DEnt { struct DEnt *next; DKey key; id<MTLDepthStencilState> st; } DEnt;
static DEnt *dtab[256];

id<MTLDepthStencilState> mtl_depth_stencil(const ds_st *ds, const uint32_t vmask[2], const uint32_t wmask[2], int depth,
                                           int stencil) {
    DKey k;
    memset(&k, 0, sizeof k);
    if (depth) {
        k.ds.dt = ds->dt, k.ds.dw = ds->dw, k.ds.df = ds->df;
        if (!k.ds.dt) k.ds.dw = 0, k.ds.df = 0;   // no test: no write either (GL, NVN)
    }
    if (stencil && ds->st) {
        k.ds.st = 1, k.ds.sf_f = ds->sf_f, k.ds.sf_b = ds->sf_b;
        k.ds.fail_f = ds->fail_f, k.ds.zfail_f = ds->zfail_f, k.ds.zpass_f = ds->zpass_f;
        k.ds.fail_b = ds->fail_b, k.ds.zfail_b = ds->zfail_b, k.ds.zpass_b = ds->zpass_b;
        k.vmask[0] = vmask[0] & 0xff, k.vmask[1] = vmask[1] & 0xff, k.wmask[0] = wmask[0] & 0xff, k.wmask[1] = wmask[1] & 0xff;
    }
    k.depth = (uint8_t)depth, k.stencil = (uint8_t)stencil;
    uint64_t h = key_hash(&k, sizeof k);
    plat_mutex_lock(&rlock);
    for (DEnt *e = dtab[h % 256]; e; e = e->next)
        if (!memcmp(&e->key, &k, sizeof k)) {
            plat_mutex_unlock(&rlock);
            return e->st;
        }
    plat_mutex_unlock(&rlock);
    DEnt *e = calloc(1, sizeof *e);
    e->key = k;
    @autoreleasepool {
        MTLDepthStencilDescriptor *d = [MTLDepthStencilDescriptor new];
        d.depthCompareFunction = k.ds.dt ? compare_fn(k.ds.df) : MTLCompareFunctionAlways;
        d.depthWriteEnabled = k.ds.dt && k.ds.dw;
        if (k.ds.st) {
            MTLStencilDescriptor *f = [MTLStencilDescriptor new], *b = [MTLStencilDescriptor new];
            f.stencilCompareFunction = compare_fn(k.ds.sf_f), b.stencilCompareFunction = compare_fn(k.ds.sf_b);
            f.stencilFailureOperation = stencil_op(k.ds.fail_f), b.stencilFailureOperation = stencil_op(k.ds.fail_b);
            f.depthFailureOperation = stencil_op(k.ds.zfail_f), b.depthFailureOperation = stencil_op(k.ds.zfail_b);
            f.depthStencilPassOperation = stencil_op(k.ds.zpass_f), b.depthStencilPassOperation = stencil_op(k.ds.zpass_b);
            f.readMask = k.vmask[0], b.readMask = k.vmask[1], f.writeMask = k.wmask[0], b.writeMask = k.wmask[1];
            d.frontFaceStencil = f, d.backFaceStencil = b;
        }
        e->st = [mtl_device() newDepthStencilStateWithDescriptor:d];
    }
    plat_mutex_lock(&rlock);
    e->next = dtab[h % 256];
    dtab[h % 256] = e;
    plat_mutex_unlock(&rlock);
    return e->st;
}

void mtl_pipeline_counts(uint64_t *rbuilt, uint64_t *rfailed, uint64_t *cbuilt, uint64_t *cfailed) {
    plat_mutex_lock(&rlock);
    *rbuilt = n_rbuilt, *rfailed = n_rfailed, *cbuilt = n_cbuilt, *cfailed = n_cfailed;
    plat_mutex_unlock(&rlock);
}

#endif   // DKB_METAL4
