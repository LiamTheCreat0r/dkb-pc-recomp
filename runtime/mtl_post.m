// The present's picture passes on the Metal back end (DKB_GPU=metal), the counterparts of the Vulkan present's
// (vk_present.c present_image): colour adjustment (vk_color.c, DKB_COLOR_*), the window scaling filter (vk_fsr.c:
// AMD FSR 1 or the scaling pass, window_filter and DKB_SHARPNESS through window_filter.h wf_plan), SMAA
// (vk_smaa.c, DKB_SMAA) and the CRT filters (vk_crt.c, DKB_CRT_FILTER and DKB_CRT_LINES), in that order, on the crop
// of the game's picture. They run the same shaders: the SPIR-V the
// build compiles from runtime/shaders/*.comp goes through SPIRV-Cross to Metal shading language here, with descriptor
// binding n at texture, sampler and buffer index n and the push constants at buffer PUSH. Each pass reads one texture
// and writes another (RGBA16F, RGBA8 for SMAA's edges and weights); mtl_present.m then draws the last one into the
// drawable as it drew the game's picture. With every setting at its default and a window no larger than the picture
// nothing runs, and the present draws the game's picture as before.
//
// The intermediate textures are shared by the present's slots, as on Vulkan: every compute encoder of the present
// begins with a queue barrier, so a frame's writes come after the previous frame's reads. A texture replaced at a new
// size is kept until its slot comes round again (present_frame waited for that slot's previous present).
#include "gfx.h"   // DKB_METAL4
#if DKB_METAL4    // the macOS 26 SDK's Metal 4; an older SDK builds this file empty

#import <Metal/Metal.h>

#include <spirv_cross/spirv_cross_c.h>
#include <stdio.h>
#include <string.h>

#include "cfg.h"
#include "color_grade_spv.h"
#include "crt_downsample_spv.h"
#include "crt_hyllian_spv.h"
#include "crt_lottes_spv.h"
#include "crt_zfast_spv.h"
#include "fsr_easu_spv.h"
#include "fsr_rcas_spv.h"
#include "host.h"
#include "mtl_int.h"
#include "shaders/smaa/AreaTex.h"
#include "shaders/smaa/SearchTex.h"
#include "smaa_blend_spv.h"
#include "smaa_edges_high_spv.h"
#include "smaa_edges_low_spv.h"
#include "smaa_edges_medium_spv.h"
#include "smaa_weights_high_spv.h"
#include "smaa_weights_low_spv.h"
#include "smaa_weights_medium_spv.h"
#include "win_scale_spv.h"
#include "window_filter.h"

#define PUSH 8                 // the buffer index of the push constants
#define SLOTS MTL_MENU_SLOTS   // the present's allocator slots
#define PUSH_BYTES 64          // per pass: the largest block is 32 bytes

typedef struct {
    id<MTLComputePipelineState> pso;
    MTLSize group;             // the shader's local size
    int failed;
} Kern;

enum { K_GRADE, K_EASU, K_RCAS, K_WIN, K_EDGES_LOW, K_EDGES_MEDIUM, K_EDGES_HIGH, K_WEIGHTS_LOW, K_WEIGHTS_MEDIUM,
       K_WEIGHTS_HIGH, K_BLEND, K_CRT_DOWN, K_CRT_LOTTES, K_CRT_HYLLIAN, K_CRT_ZFAST, K_N };
static const struct { const uint32_t *spv; size_t bytes; const char *name; } kSrc[K_N] = {
    {color_grade_spv, sizeof color_grade_spv, "colour adjustment"},
    {fsr_easu_spv, sizeof fsr_easu_spv, "FSR 1 EASU"},
    {fsr_rcas_spv, sizeof fsr_rcas_spv, "FSR 1 RCAS"},
    {win_scale_spv, sizeof win_scale_spv, "window scaling"},
    {smaa_edges_low_spv, sizeof smaa_edges_low_spv, "SMAA edges (low)"},
    {smaa_edges_medium_spv, sizeof smaa_edges_medium_spv, "SMAA edges (medium)"},
    {smaa_edges_high_spv, sizeof smaa_edges_high_spv, "SMAA edges (high)"},
    {smaa_weights_low_spv, sizeof smaa_weights_low_spv, "SMAA weights (low)"},
    {smaa_weights_medium_spv, sizeof smaa_weights_medium_spv, "SMAA weights (medium)"},
    {smaa_weights_high_spv, sizeof smaa_weights_high_spv, "SMAA weights (high)"},
    {smaa_blend_spv, sizeof smaa_blend_spv, "SMAA blend"},
    {crt_downsample_spv, sizeof crt_downsample_spv, "CRT raster"},
    {crt_lottes_spv, sizeof crt_lottes_spv, "CRT Lottes"},
    {crt_hyllian_spv, sizeof crt_hyllian_spv, "CRT Hyllian"},
    {crt_zfast_spv, sizeof crt_zfast_spv, "CRT zfast"},
};

enum { T_GRADE, T_SCALE0, T_SCALE1, T_EDGES, T_WEIGHTS, T_RESULT, T_RASTER, T_CRT, T_N };

static struct {
    Kern k[K_N];
    id<MTL4ArgumentTable> tab;
    id<MTLSamplerState> linear, point;
    id<MTLBuffer> push;                 // SLOTS x K_N x PUSH_BYTES
    id<MTLTexture> t[T_N], area, search;
    NSMutableArray *old[SLOTS];         // textures replaced while a slot's present may still read them
    int ok, tried, logged_scale, logged_smaa, logged_crt;
} P;

static void sc_error(void *ud, const char *msg) { snprintf((char *)ud, 256, "%s", msg); }

// The kernel of a built-in compute shader: SPIR-V to MSL (SPIRV-Cross), then a compute pipeline.
static int kern(int i) {
    Kern *k = &P.k[i];
    if (k->pso || k->failed) return k->pso != nil;
    k->failed = 1;
    char err[256] = "";
    spvc_context ctx = NULL;
    spvc_parsed_ir ir = NULL;
    spvc_compiler comp = NULL;
    spvc_compiler_options o = NULL;
    const char *msl = NULL;
    if (spvc_context_create(&ctx) != SPVC_SUCCESS) return 0;
    spvc_context_set_error_callback(ctx, sc_error, err);
    int ok = spvc_context_parse_spirv(ctx, kSrc[i].spv, kSrc[i].bytes / 4, &ir) == SPVC_SUCCESS &&
             spvc_context_create_compiler(ctx, SPVC_BACKEND_MSL, ir, SPVC_CAPTURE_MODE_TAKE_OWNERSHIP, &comp) == SPVC_SUCCESS &&
             spvc_compiler_create_compiler_options(comp, &o) == SPVC_SUCCESS;
    if (ok) {
        spvc_compiler_options_set_uint(o, SPVC_COMPILER_OPTION_MSL_VERSION, 30100);
        spvc_compiler_options_set_uint(o, SPVC_COMPILER_OPTION_MSL_PLATFORM, SPVC_MSL_PLATFORM_MACOS);
        ok = spvc_compiler_install_compiler_options(comp, o) == SPVC_SUCCESS;
    }
    for (unsigned b = 0; ok && b < 4; b++) {   // binding n: texture, sampler and buffer n
        spvc_msl_resource_binding_2 r;
        spvc_msl_resource_binding_init_2(&r);
        r.stage = SpvExecutionModelGLCompute, r.desc_set = 0, r.binding = b;
        r.msl_buffer = r.msl_texture = r.msl_sampler = b;
        ok = spvc_compiler_msl_add_resource_binding_2(comp, &r) == SPVC_SUCCESS;
    }
    if (ok) {
        spvc_msl_resource_binding_2 r;
        spvc_msl_resource_binding_init_2(&r);
        r.stage = SpvExecutionModelGLCompute, r.desc_set = SPVC_MSL_PUSH_CONSTANT_DESC_SET;
        r.binding = SPVC_MSL_PUSH_CONSTANT_BINDING, r.msl_buffer = PUSH;
        ok = spvc_compiler_msl_add_resource_binding_2(comp, &r) == SPVC_SUCCESS &&
             spvc_compiler_compile(comp, &msl) == SPVC_SUCCESS && msl;
    }
    NSString *src = ok ? @(msl) : nil;
    NSString *entry = ok ? @(spvc_compiler_get_cleansed_entry_point_name(comp, "main", SpvExecutionModelGLCompute)) : nil;
    if (ok)
        k->group = MTLSizeMake(spvc_compiler_get_execution_mode_argument_by_index(comp, SpvExecutionModeLocalSize, 0),
                               spvc_compiler_get_execution_mode_argument_by_index(comp, SpvExecutionModeLocalSize, 1),
                               spvc_compiler_get_execution_mode_argument_by_index(comp, SpvExecutionModeLocalSize, 2));
    spvc_context_destroy(ctx);
    if (!ok) {
        rt_log("mtl: the %s pass has no MSL (%s); it is off", kSrc[i].name, err[0] ? err : "SPIRV-Cross failed");
        return 0;
    }
    NSError *e = nil;
    id<MTLLibrary> lib = [mtl_device() newLibraryWithSource:src options:nil error:&e];
    id<MTLFunction> f = lib ? [lib newFunctionWithName:entry] : nil;
    k->pso = f ? [mtl_device() newComputePipelineStateWithFunction:f error:&e] : nil;
    if (!k->pso) {
        rt_log("mtl: the %s pass does not compile (%s); it is off", kSrc[i].name,
               e ? e.localizedDescription.UTF8String : "no entry point");
        return 0;
    }
    k->failed = 0;
    return 1;
}

static id<MTLTexture> lookup(MTLPixelFormat f, int w, int h, int pitch, const unsigned char *bytes) {
    MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:f width:(NSUInteger)w
                                                                                height:(NSUInteger)h mipmapped:NO];
    d.usage = MTLTextureUsageShaderRead, d.storageMode = MTLStorageModeShared;
    id<MTLTexture> t = [mtl_device() newTextureWithDescriptor:d];
    if (!t) return nil;
    [t replaceRegion:MTLRegionMake2D(0, 0, (NSUInteger)w, (NSUInteger)h) mipmapLevel:0 withBytes:bytes
         bytesPerRow:(NSUInteger)pitch];
    mtl_residency_add(t);
    return t;
}

static int init(void) {
    if (P.tried) return P.ok;
    P.tried = 1;
    id<MTLDevice> dev = mtl_device();
    MTL4ArgumentTableDescriptor *td = [MTL4ArgumentTableDescriptor new];
    td.maxBufferBindCount = PUSH + 1, td.maxTextureBindCount = 4, td.maxSamplerStateBindCount = 4;
    NSError *err = nil;
    P.tab = [dev newArgumentTableWithDescriptor:td error:&err];
    MTLSamplerDescriptor *sd = [MTLSamplerDescriptor new];
    sd.minFilter = sd.magFilter = MTLSamplerMinMagFilterLinear;
    sd.sAddressMode = sd.tAddressMode = MTLSamplerAddressModeClampToEdge;
    sd.supportArgumentBuffers = YES;
    P.linear = [dev newSamplerStateWithDescriptor:sd];
    sd.minFilter = sd.magFilter = MTLSamplerMinMagFilterNearest;
    P.point = [dev newSamplerStateWithDescriptor:sd];
    P.push = [dev newBufferWithLength:SLOTS * K_N * PUSH_BYTES options:MTLResourceStorageModeShared];
    if (!P.tab || !P.linear || !P.point || !P.push) {
        rt_log("mtl: the present's picture passes are off: their objects could not be made");
        return 0;
    }
    mtl_residency_add(P.push);
    for (int s = 0; s < SLOTS; s++) P.old[s] = [NSMutableArray array];
    return P.ok = 1;
}

// Texture i at w x h (made or made again; the old one kept for the slot's present in flight)
static id<MTLTexture> target(int slot, int i, int w, int h, MTLPixelFormat f) {
    id<MTLTexture> t = P.t[i];
    if (t && (int)t.width == w && (int)t.height == h && t.pixelFormat == f) return t;
    if (t) [P.old[slot] addObject:t];
    MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:f width:(NSUInteger)w
                                                                                height:(NSUInteger)h mipmapped:NO];
    d.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite, d.storageMode = MTLStorageModePrivate;
    t = [mtl_device() newTextureWithDescriptor:d];
    if (t) mtl_residency_add(t);
    return P.t[i] = t;
}

static void drop_targets(int slot) {   // a pass turned off: its textures go once no present reads them
    for (int i = 0; i < T_N; i++)
        if (P.t[i]) [P.old[slot] addObject:P.t[i]], P.t[i] = nil;
}

// One dispatch of kernel i over w x h pixels (the threadgroups cover them in steps of `per` pixels per group side;
// FSR's shaders write a 16x16 tile per group of 64), inputs at texture and sampler 0..n-1, the output at out_at.
static void run(id<MTL4ComputeCommandEncoder> c, int slot, int i, id<MTLTexture> const *in, id<MTLSamplerState> const *samp,
                int n, int out_at, id<MTLTexture> out, const void *push, size_t push_bytes, int w, int h, int per) {
    uint64_t at = ((uint64_t)slot * K_N + (uint64_t)i) * PUSH_BYTES;
    memcpy((uint8_t *)P.push.contents + at, push, push_bytes);
    for (int k = 0; k < n; k++) {
        [P.tab setTexture:in[k].gpuResourceID atIndex:(NSUInteger)k];
        [P.tab setSamplerState:samp[k].gpuResourceID atIndex:(NSUInteger)k];
    }
    [P.tab setTexture:out.gpuResourceID atIndex:(NSUInteger)out_at];
    [P.tab setAddress:P.push.gpuAddress + at atIndex:PUSH];
    [c setComputePipelineState:P.k[i].pso];
    [c setArgumentTable:P.tab];
    [c dispatchThreadgroups:MTLSizeMake((NSUInteger)(w + per - 1) / per, (NSUInteger)(h + per - 1) / per, 1)
      threadsPerThreadgroup:P.k[i].group];
    [c barrierAfterEncoderStages:MTLStageDispatch beforeEncoderStages:MTLStageDispatch
               visibilityOptions:MTL4VisibilityOptionDevice];
}

// DKB_CRT_FILTER: 0 off, 1 Lottes aperture grille, 2 Lottes TV, 3 Hyllian, 4 zfast (vk_crt.c parse_mode)
static int crt_mode(void) {
    const char *s = cfg_value("DKB_CRT_FILTER");
    return !strcmp(s, "lottes_grille") ? 1 : !strcmp(s, "lottes_tv") ? 2 : !strcmp(s, "hyllian") ? 3 : !strcmp(s, "zfast") ? 4 : 0;
}

static int smaa_quality(void) {
    const char *q = cfg_value("DKB_SMAA");
    return !strcmp(q, "low") ? 0 : !strcmp(q, "medium") ? 1 : !strcmp(q, "high") ? 2 : -1;
}

id<MTLTexture> mtl_post_record(id<MTL4CommandBuffer> cb, int slot, id<MTLTexture> src, const int crop[4],
                               const int to[4], int rect[4], int *scaler) {
    memcpy(rect, crop, 4 * sizeof *rect);
    int cw = crop[2], ch = crop[3], dw = to[2], dh = to[3];
    *scaler = cw != dw || ch != dh;
    [P.old[slot] removeAllObjects];
    float adj[4] = {(float)cfg_double("DKB_COLOR_BRIGHTNESS") / 100.0f, (float)cfg_double("DKB_COLOR_CONTRAST") / 100.0f,
                    (float)cfg_double("DKB_COLOR_SATURATION") / 100.0f, (float)cfg_double("DKB_COLOR_GAMMA")};
    int grade = adj[0] != 0.0f || adj[1] != 1.0f || adj[2] != 1.0f || adj[3] != 1.0f;
    int filter = wf_resolve(cfg_value("DKB_WINDOW_FILTER"), cfg_is_set("DKB_WINDOW_FILTER"), cfg_value("DKB_UPSCALER"));
    WfPlan plan = wf_plan(filter, cfg_int("DKB_SHARPNESS"), 0, cw, ch, dw, dh);
    int smaa = smaa_quality(), crt = crt_mode();
    if (!src || cw <= 0 || ch <= 0 || dw <= 0 || dh <= 0 || (!grade && !plan.fsr1 && !plan.pass && smaa < 0 && !crt)) {
        if (P.tried) drop_targets(slot);
        return src;
    }
    if (!init()) return src;
    if (grade && !kern(K_GRADE)) grade = 0;
    if (plan.fsr1 && (!kern(K_EASU) || !kern(K_RCAS))) plan.fsr1 = 0;
    if (plan.pass && !kern(K_WIN)) plan.pass = 0;
    if (smaa >= 0 && (!kern(K_EDGES_LOW + smaa) || !kern(K_WEIGHTS_LOW + smaa) || !kern(K_BLEND))) smaa = -1;
    if (crt && (!kern(K_CRT_DOWN) || !kern(crt <= 2 ? K_CRT_LOTTES : crt == 3 ? K_CRT_HYLLIAN : K_CRT_ZFAST))) crt = 0;
    if ((smaa >= 0 || crt) && !kern(K_WIN)) smaa = -1, crt = 0;   // both work on the picture at the window's size
    if (smaa >= 0 && !P.area) {
        P.area = lookup(MTLPixelFormatRG8Unorm, AREATEX_WIDTH, AREATEX_HEIGHT, AREATEX_PITCH, areaTexBytes);
        P.search = lookup(MTLPixelFormatR8Unorm, SEARCHTEX_WIDTH, SEARCHTEX_HEIGHT, SEARCHTEX_PITCH, searchTexBytes);
    }
    if (smaa >= 0 && (!P.area || !P.search)) smaa = -1;
    if (!grade && !plan.fsr1 && !plan.pass && smaa < 0 && !crt) return src;

    id<MTL4ComputeCommandEncoder> c = [cb computeCommandEncoder];
    // after every earlier submission of the queue: the game's picture, and the previous present's reads
    [c barrierAfterQueueStages:MTLStageAll beforeStages:MTLStageDispatch visibilityOptions:MTL4VisibilityOptionDevice];
    const MTLPixelFormat RGBA16F = MTLPixelFormatRGBA16Float, RGBA8 = MTLPixelFormatRGBA8Unorm;
    id<MTLTexture> cur = src;
    int r[4] = {crop[0], crop[1], cw, ch};
    if (grade) {   // color_grade.comp: offset, size, adjustments
        id<MTLTexture> g = target(slot, T_GRADE, cw, ch, RGBA16F);
        if (g) {
            struct { int32_t off[2], size[2]; float adj[4]; } pc = {{r[0], r[1]}, {cw, ch}, {adj[0], adj[1], adj[2], adj[3]}};
            run(c, slot, K_GRADE, &cur, &P.linear, 1, 1, g, &pc, sizeof pc, cw, ch, 8);
            cur = g, r[0] = r[1] = 0;
        }
    }
    int result = 0;
    if (plan.fsr1) {   // fsr_easu.comp, then fsr_rcas.comp when the sharpness is above 0 (vk_fsr.c vk_fsr_record)
        id<MTLTexture> a = target(slot, T_SCALE0, dw, dh, RGBA16F);
        id<MTLTexture> b = plan.sharp > 0 ? target(slot, T_SCALE1, dw, dh, RGBA16F) : nil;
        if (a && (b || plan.sharp <= 0)) {
            float easu[8] = {(float)cw, (float)ch, (float)cur.width, (float)cur.height, (float)dw, (float)dh, (float)r[0],
                             (float)r[1]};
            run(c, slot, K_EASU, &cur, &P.linear, 1, 1, a, easu, sizeof easu, dw, dh, 16);
            cur = a;
            if (b) {
                float rcas[4] = {(float)dw, (float)dh, (float)(100 - plan.sharp) / 50.0f, 0};
                run(c, slot, K_RCAS, &cur, &P.linear, 1, 1, b, rcas, sizeof rcas, dw, dh, 16);
                cur = b;
            }
            r[0] = r[1] = 0, r[2] = dw, r[3] = dh, result = 2;
        }
    } else if (plan.pass || smaa >= 0 || crt) {   // win_scale.comp (SMAA or CRT alone: its linear filter, the blit's)
        id<MTLTexture> a = target(slot, T_SCALE0, dw, dh, RGBA16F);
        if (a) {
            struct { int32_t crop[4]; int32_t mode; float sharp; int32_t pad[2]; } pc = {
                {r[0], r[1], r[2], r[3]}, plan.pass ? plan.mode : WF_LINEAR, plan.pass ? (float)plan.sharp / 100.0f : 0, {0, 0}};
            run(c, slot, K_WIN, &cur, &P.linear, 1, 1, a, &pc, sizeof pc, dw, dh, 8);
            cur = a, r[0] = r[1] = 0, r[2] = dw, r[3] = dh;
            if (plan.pass) result = 3 + plan.mode;
        }
    }
    if (smaa >= 0 && r[2] == dw && r[3] == dh) {   // vk_smaa.c: edges, weights from the lookups, neighbourhood blending
        id<MTLTexture> e = target(slot, T_EDGES, dw, dh, RGBA8), w = target(slot, T_WEIGHTS, dw, dh, RGBA8),
                       out = target(slot, T_RESULT, dw, dh, RGBA16F);
        if (e && w && out) {
            float metrics[4] = {1.0f / (float)dw, 1.0f / (float)dh, (float)dw, (float)dh};
            run(c, slot, K_EDGES_LOW + smaa, &cur, &P.linear, 1, 3, e, metrics, sizeof metrics, dw, dh, 8);
            id<MTLTexture> win[3] = {e, P.area, P.search};
            id<MTLSamplerState> ws[3] = {P.linear, P.linear, P.point};
            run(c, slot, K_WEIGHTS_LOW + smaa, win, ws, 3, 3, w, metrics, sizeof metrics, dw, dh, 8);
            id<MTLTexture> bin[2] = {cur, w};
            id<MTLSamplerState> bs[2] = {P.linear, P.linear};
            run(c, slot, K_BLEND, bin, bs, 2, 3, out, metrics, sizeof metrics, dw, dh, 8);
            cur = out;
            if (!P.logged_smaa) {
                P.logged_smaa = 1;
                rt_log("mtl: SMAA active on the %dx%d picture (%s)", dw, dh, cfg_value("DKB_SMAA"));
            }
        }
    }
    if (crt && r[2] == dw && r[3] == dh) {   // vk_crt.c: the picture reduced to the tube's raster, then the filter
        int lines = cfg_int("DKB_CRT_LINES");
        lines = lines == 480 || lines == 720 ? lines : 240;
        int cap = dh / 2 > 1 ? dh / 2 : 1, rh = lines < cap ? lines : cap;   // vk_crt.c raster_size
        int rw = (int)(((int64_t)dw * rh + dh / 2) / dh);
        if (rw < 1) rw = 1;
        id<MTLTexture> ras = target(slot, T_RASTER, rw, rh, RGBA8), out = target(slot, T_CRT, dw, dh, RGBA8);
        if (ras && out) {
            run(c, slot, K_CRT_DOWN, &cur, &P.point, 1, 1, ras, (const uint8_t[4]){0}, 4, rw, rh, 8);
            struct { float source[4], output[4]; uint32_t style; } pc = {
                {(float)rw, (float)rh, 1.0f / (float)rw, 1.0f / (float)rh},
                {(float)dw, (float)dh, 1.0f / (float)dw, 1.0f / (float)dh}, (uint32_t)crt};
            run(c, slot, crt <= 2 ? K_CRT_LOTTES : crt == 3 ? K_CRT_HYLLIAN : K_CRT_ZFAST, &ras,
                crt == 4 ? &P.linear : &P.point, 1, 1, out, &pc, sizeof pc, dw, dh, 8);
            cur = out;
            if (P.logged_crt != crt * 10000 + rh) {
                P.logged_crt = crt * 10000 + rh;
                static const char *const names[] = {"", "crt-lottes-aperture", "crt-lottes-tv", "crt-hyllian", "crt-zfast"};
                rt_log("mtl: CRT %s: %dx%d virtual raster, %dx%d output", names[crt], rw, rh, dw, dh);
            }
        }
    }
    [c endEncoding];
    if (result && P.logged_scale != result) {
        P.logged_scale = result;
        static const char *const names[] = {"", "", "FSR 1", "linear", "Catmull-Rom", "Lanczos 2"};
        rt_log("mtl: window scaling %s from %dx%d to %dx%d (sharpness %d)", names[result], cw, ch, dw, dh, plan.sharp);
    }
    if (result) *scaler = result;
    memcpy(rect, r, sizeof r);
    return cur;
}

#endif   // DKB_METAL4
