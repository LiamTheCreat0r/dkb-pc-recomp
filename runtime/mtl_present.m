// The Metal back end's device and window side (DKB_GPU=metal, macOS 26 and later on Apple silicon): the Metal 4
// device, command queue, command allocators, residency set and shared event; the window's CAMetalLayer, which SDL's
// Metal view puts behind the window's content (gfx_window_sdl.c wsys_metal_layer); and the present, which draws the
// game's picture into a drawable.
//
// The device, queue, allocator and residency set set-up and the Metal 4 order of a present (waitForDrawable before the
// commit, then signalDrawable and present; the layer's own residency set on the queue) are ported from MacNativeGames'
// d2r_gfx copy, games/totk/third_party/d2r_gfx/gfx/nvn/nvn_mtl.m, functions mtl_init and present_now
// (https://github.com/ly05010419/MacNativeGames @ b75be8cfa704df3701e86130c8ced268e79d6b11, MIT, Copyright (c) 2026
// jhaizhou; licence in games/totk/third_party/d2r_gfx/LICENSE).
//
// Threads: GfxBackend.present (a guest thread) only counts the frame and wakes the present thread ("mtl present"),
// which starts the window at its first present, takes a drawable, records and commits. g_ml guards the present state
// (the layer, the frame counter, the command buffers); window_start and exit_release also run under gfx_window.c's
// start lock. Every Cocoa call on the layer goes to the window thread (wsys_on_window), as SDL's other video calls do.
#include "gfx.h"   // DKB_METAL4
#if DKB_METAL4    // the macOS 26 SDK's Metal 4; an older SDK builds this file empty

#import <Metal/Metal.h>
#import <QuartzCore/CAMetalLayer.h>
#import <Foundation/Foundation.h>

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "gfx.h"
#include "gfx_wsys.h"
#include "host.h"
#include "mtl.h"
#include "mtl_int.h"
#include "nvn_api.h"   // gfx_counters
#include "platform/platform.h"

#define FRAMES 3   // command allocators and buffers in flight; frame k reuses the slot of frame k - FRAMES

static id<MTLDevice> g_dev;
static id<MTL4CommandQueue> g_q;
static id<MTLResidencySet> g_res;                  // the back end's own resources (none yet besides the drawables)
static id<MTL4CommandAllocator> g_alloc[FRAMES];
static id<MTL4CommandBuffer> g_cb[FRAMES];
static id<MTLSharedEvent> g_ev;                    // reaches frame k when the GPU has finished present k
static CAMetalLayer *g_layer;                      // NULL before the start and after exit_release
static int g_started, g_released;
static uint64_t g_frame;                           // presents committed; g_ml
static PlatRMutex g_ml;

// The Metal 4 device, queue and per-frame objects; 0 (with a log line) when this Mac has none.
static int device_init(void) {
    if (g_dev) return 1;
    static int tried;
    if (tried) return 0;   // one attempt, one log
    tried = 1;
    if (@available(macOS 26.0, *)) {
    } else {
        rt_log("mtl: Metal 4 needs macOS 26 or later");
        return 0;
    }
    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    if (!dev) {
        rt_log("mtl: no Metal device");
        return 0;
    }
    // The pools are to be wrapped without a copy (newBufferWithBytesNoCopy), which needs memory the CPU and GPU share.
    if (!dev.hasUnifiedMemory || ![dev supportsFamily:MTLGPUFamilyMetal4]) {
        rt_log("mtl: %s has no %s", dev.name.UTF8String, dev.hasUnifiedMemory ? "Metal 4 support" : "unified memory");
        return 0;
    }
    NSError *err = nil;
    MTLResidencySetDescriptor *rd = [MTLResidencySetDescriptor new];
    rd.label = @"dkb residency";
    rd.initialCapacity = 64;
    g_res = [dev newResidencySetWithDescriptor:rd error:&err];
    if (!g_res) {
        rt_log("mtl: residency set failed (%s)", err.localizedDescription.UTF8String);
        return 0;
    }
    MTL4CommandQueueDescriptor *qd = [MTL4CommandQueueDescriptor new];
    qd.label = @"dkb queue";
    g_q = [dev newMTL4CommandQueueWithDescriptor:qd error:&err];
    if (!g_q) {
        rt_log("mtl: MTL4CommandQueue failed (%s)", err.localizedDescription.UTF8String);
        return 0;
    }
    [g_q addResidencySet:g_res];
    for (int i = 0; i < FRAMES; i++) {
        MTL4CommandAllocatorDescriptor *ad = [MTL4CommandAllocatorDescriptor new];
        ad.label = [NSString stringWithFormat:@"dkb present allocator %d", i];
        g_alloc[i] = [dev newCommandAllocatorWithDescriptor:ad error:&err];
        g_cb[i] = [dev newCommandBuffer];
        if (!g_alloc[i] || !g_cb[i]) {
            rt_log("mtl: command allocator %d failed (%s)", i, err ? err.localizedDescription.UTF8String : "no buffer");
            return 0;
        }
    }
    g_ev = [dev newSharedEvent];
    g_ev.label = @"dkb present";
    g_dev = dev;
    // The translator's host answers, before any shader request. The values MoltenVK gives on the same GPU (vk_caps.c):
    // no float64, storage buffers rounded to 16 bytes, 32 lanes in every stage, gather coordinates with 8 sub-texel
    // bits. They also make the translated shaders the ones a MoltenVK run cached.
    static const uint32_t sg[3] = {32, 32, 32};
    gfx_shader_set_host(0, 16, sg, 8);
    gfx_shader_set_geometry_host(32);
    rt_log("mtl: device %s, Metal 4, %.1f GB recommended working set", g_dev.name.UTF8String,
           g_dev.recommendedMaxWorkingSetSize / 1073741824.0);
    return 1;
}

static PlatMutex g_init_lock = PLAT_MUTEX_INIT;

int mtl_device_init(void) {
    plat_mutex_lock(&g_init_lock);
    int ok = device_init();
    plat_mutex_unlock(&g_init_lock);
    return ok;
}

id<MTLDevice> mtl_device(void) { return g_dev; }
id<MTL4CommandQueue> mtl_queue(void) { return g_q; }

// ---- residency: g_res holds every pool buffer and texture; additions and removals take effect at the next commit
static PlatMutex g_res_lock = PLAT_MUTEX_INIT;
static int g_res_dirty;

void mtl_residency_add(id<MTLAllocation> a) {
    if (!a || !g_res) return;
    plat_mutex_lock(&g_res_lock);
    [g_res addAllocation:a];
    g_res_dirty = 1;
    plat_mutex_unlock(&g_res_lock);
}

void mtl_residency_remove(id<MTLAllocation> a) {
    if (!a || !g_res) return;
    plat_mutex_lock(&g_res_lock);
    [g_res removeAllocation:a];
    g_res_dirty = 1;
    plat_mutex_unlock(&g_res_lock);
}

void mtl_residency_commit(void) {
    plat_mutex_lock(&g_res_lock);
    if (g_res_dirty) [g_res commit], g_res_dirty = 0;
    plat_mutex_unlock(&g_res_lock);
}

// ---- the layer, on the window thread
typedef struct { CAMetalLayer *layer; int w, h; } LayerSize;

static void layer_setup(void *arg) {
    LayerSize *s = arg;
    s->layer.device = g_dev;
    s->layer.pixelFormat = MTLPixelFormatBGRA8Unorm;
    s->layer.framebufferOnly = NO;       // the present renders into it; the drawable check (present_probe) reads it
    s->layer.displaySyncEnabled = YES;   // each present waits for the display's refresh: no tearing ("fifo")
    s->layer.drawableSize = CGSizeMake(s->w, s->h);
}

static void layer_size(void *arg) {
    LayerSize *s = arg;
    s->layer.drawableSize = CGSizeMake(s->w, s->h);
}

// The drawable follows the window's pixel size (g_ml held). The mark goes before the size is read: a resize meanwhile
// keeps it, as vk_present.c create_swapchain does. 0 when the window has no area.
static int layer_resize(void) {
    gfx_window_take_dirty();
    LayerSize s = {g_layer, 0, 0};
    wsys_client_size(&s.w, &s.h);
    if (s.w <= 0 || s.h <= 0) {
        gfx_window_mark_dirty();
        return 0;
    }
    CGSize now = g_layer.drawableSize;
    if ((int)now.width != s.w || (int)now.height != s.h) wsys_on_window(layer_size, &s);
    return 1;
}

void mtl_window_start(void) {
    if (gfx_window_exiting() || g_started) return;   // the layer is gone for good, or already there
    if (!mtl_device_init()) rt_fatal("gfx: DKB_GPU=metal needs a Metal 4 GPU (macOS 26 or later on Apple silicon); "
                                 "see the mtl: lines above, or run without DKB_GPU=metal (MoltenVK)");
    static int opened;
    if (!opened && !(opened = wsys_open())) rt_fatal("gfx: window creation failed");
    CAMetalLayer *layer = (__bridge CAMetalLayer *)wsys_metal_layer();
    if (!layer) rt_fatal("gfx: no Metal layer for the window");
    plat_rmutex_lock(&g_ml);
    gfx_window_take_dirty();   // the size below is the window's current one
    LayerSize s = {layer, 0, 0};
    wsys_client_size(&s.w, &s.h);
    if (s.w <= 0 || s.h <= 0) s.w = s.h = 1;   // minimised at the start: the first present after the restore resizes
    wsys_on_window(layer_setup, &s);
    // The drawables live in the layer's own residency set: without it on the queue they are not resident (nvn_mtl.m
    // present_now).
    [g_q addResidencySet:layer.residencySet];
    g_layer = layer;
    g_started = 1;
    plat_rmutex_unlock(&g_ml);
    int cw = 0, ch = 0;
    wsys_client_size(&cw, &ch);
    rt_log("gfx: window %dx%d, Metal layer %dx%d BGRA8", cw, ch, s.w, s.h);
}

void mtl_window_resize(void) {
    plat_rmutex_lock(&g_ml);
    if (g_layer && !gfx_window_exiting()) layer_resize();
    plat_rmutex_unlock(&g_ml);
}

const char *mtl_present_mode(void) {
    if (g_released) return "none";
    return g_started ? "fifo" : "";
}

// ---- present
// The game's picture goes into the drawable through a small render pipeline: a triangle that covers the fit rectangle
// (gfx_window.c gfx_fit_rect, DKB_ASPECT) samples the cropped picture with a linear filter; the rest is cleared to
// black. The one piece of hand-written MSL in the back end: a copy cannot scale.
static const char *present_msl =
    "#include <metal_stdlib>\n"
    "using namespace metal;\n"
    "struct VOut { float4 pos [[position]]; float2 uv; };\n"
    "vertex VOut present_vs(uint vid [[vertex_id]], constant float4 &r [[buffer(0)]]) {\n"
    "    float2 p = float2((vid << 1) & 2, vid & 2);\n"
    "    VOut o; o.pos = float4(p.x * 2 - 1, 1 - p.y * 2, 0, 1); o.uv = r.xy + p * r.zw; return o;\n"
    "}\n"
    "fragment float4 present_fs(VOut in [[stage_in]], texture2d<float> t [[texture(0)]], sampler s [[sampler(0)]]) {\n"
    "    return t.sample(s, in.uv);\n"
    "}\n";
static id<MTLRenderPipelineState> g_blit;
static id<MTL4ArgumentTable> g_ptab;
static id<MTLSamplerState> g_psamp;
static id<MTLBuffer> g_prect;                    // FRAMES float4 rectangles, one per allocator slot
static int g_blit_failed;

static int blit_init(void) {
    if (g_blit || g_blit_failed) return g_blit != nil;
    g_blit_failed = 1;
    NSError *err = nil;
    id<MTLLibrary> lib = [g_dev newLibraryWithSource:@(present_msl) options:nil error:&err];
    if (!lib) {
        rt_log("mtl: the present shader does not compile (%s)", err.localizedDescription.UTF8String);
        return 0;
    }
    id<MTL4Compiler> c = [g_dev newCompilerWithDescriptor:[MTL4CompilerDescriptor new] error:&err];
    MTL4RenderPipelineDescriptor *d = [MTL4RenderPipelineDescriptor new];
    MTL4LibraryFunctionDescriptor *vf = [MTL4LibraryFunctionDescriptor new], *ff = [MTL4LibraryFunctionDescriptor new];
    vf.library = lib, vf.name = @"present_vs", ff.library = lib, ff.name = @"present_fs";
    d.vertexFunctionDescriptor = vf, d.fragmentFunctionDescriptor = ff;
    d.colorAttachments[0].pixelFormat = MTLPixelFormatBGRA8Unorm;
    g_blit = c ? [c newRenderPipelineStateWithDescriptor:d compilerTaskOptions:nil error:&err] : nil;
    if (!g_blit) {
        rt_log("mtl: the present pipeline failed (%s)", err.localizedDescription.UTF8String);
        return 0;
    }
    MTL4ArgumentTableDescriptor *td = [MTL4ArgumentTableDescriptor new];
    td.maxBufferBindCount = 1, td.maxTextureBindCount = 1, td.maxSamplerStateBindCount = 1;
    g_ptab = [g_dev newArgumentTableWithDescriptor:td error:&err];
    MTLSamplerDescriptor *sd = [MTLSamplerDescriptor new];
    sd.minFilter = sd.magFilter = MTLSamplerMinMagFilterLinear;
    sd.sAddressMode = sd.tAddressMode = MTLSamplerAddressModeClampToEdge;
    sd.supportArgumentBuffers = YES;
    g_psamp = [g_dev newSamplerStateWithDescriptor:sd];
    g_prect = [g_dev newBufferWithLength:16 * FRAMES options:MTLResourceStorageModeShared];
    mtl_residency_add(g_prect);
    g_blit_failed = !g_ptab || !g_psamp || !g_prect;
    return !g_blit_failed;
}

typedef struct { id<MTLTexture> tex; int crop[4], has_crop; } Job;
static Job g_job;                                // the newest picture; g_pm

// Draws the picture into a drawable and presents it (g_ml held).
static void present_frame(id<MTLTexture> src, const int *crop) {
    uint64_t next = g_frame + 1;
    int slot = (int)(next % FRAMES);
    // The slot's allocator and command buffer were last used by present next - FRAMES
    if (next > FRAMES && ![g_ev waitUntilSignaledValue:next - FRAMES timeoutMS:5000]) {
        rt_log("mtl: present %llu waited 5 s for the GPU; skipped", (unsigned long long)next);
        return;
    }
    id<CAMetalDrawable> dr = [g_layer nextDrawable];   // nil after the layer's one-second timeout
    if (!dr) return;
    id<MTL4CommandBuffer> cb = g_cb[slot];
    [g_alloc[slot] reset];
    [g_q waitForDrawable:dr];
    [cb beginCommandBufferWithAllocator:g_alloc[slot]];
    // The picture: the crop of the game's image, fitted to the drawable at `to`; the colour adjustment, window scaling
    // and SMAA passes (mtl_post.m) may replace it with their result, the rectangle `pr` of `pic`
    int iw = 0, ih = 0, scaled = 0, to[4] = {0}, pr[4] = {0};   // the picture's size and how it is scaled, for the menu
    id<MTLTexture> pic = nil;
    if (src && blit_init()) {
        int cw = (int)src.width, ch = (int)src.height, cx = 0, cy = 0;
        if (crop && crop[2] > 0 && crop[3] > 0) {
            cx = crop[0] > 0 ? crop[0] : 0, cy = crop[1] > 0 ? crop[1] : 0;
            cw = crop[2], ch = crop[3];
            if (cx + cw > (int)src.width) cw = (int)src.width - cx;
            if (cy + ch > (int)src.height) ch = (int)src.height - cy;
        }
        gfx_fit_rect(cw, ch, (int)dr.texture.width, (int)dr.texture.height, to);
        iw = cw, ih = ch;
        const int c4[4] = {cx, cy, cw, ch};
        pic = mtl_post_record(cb, slot, src, c4, to, pr, &scaled);
    }
    MTL4RenderPassDescriptor *rp = [MTL4RenderPassDescriptor new];
    rp.colorAttachments[0].texture = dr.texture;
    rp.colorAttachments[0].loadAction = MTLLoadActionClear;
    rp.colorAttachments[0].storeAction = MTLStoreActionStore;
    rp.colorAttachments[0].clearColor = MTLClearColorMake(0, 0, 0, 1);
    id<MTL4RenderCommandEncoder> enc = [cb renderCommandEncoderWithDescriptor:rp];
    // after every earlier submission of the queue, the game's frame among them
    [enc barrierAfterQueueStages:MTLStageAll beforeStages:MTLStageAll visibilityOptions:MTL4VisibilityOptionDevice];
    if (pic) {
        float *r = (float *)g_prect.contents + 4 * slot;
        r[0] = (float)pr[0] / (float)pic.width, r[1] = (float)pr[1] / (float)pic.height;
        r[2] = (float)pr[2] / (float)pic.width, r[3] = (float)pr[3] / (float)pic.height;
        [enc setRenderPipelineState:g_blit];
        [enc setViewport:(MTLViewport){to[0], to[1], to[2], to[3], 0, 1}];
        [g_ptab setAddress:g_prect.gpuAddress + 16 * (uint64_t)slot atIndex:0];
        [g_ptab setTexture:pic.gpuResourceID atIndex:0];
        [g_ptab setSamplerState:g_psamp.gpuResourceID atIndex:0];
        [enc setArgumentTable:g_ptab atStages:MTLRenderStageVertex | MTLRenderStageFragment];
        [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
    }
    // the menu and the performance overlay (mtl_menu.m), over the picture
    const char *shot = NULL;
    int w = (int)dr.texture.width, h = (int)dr.texture.height;
    if (mtl_menu_frame(__atomic_load_n(&gfx_counters.frames, __ATOMIC_RELAXED), w, h, iw, ih, scaled, &shot))
        mtl_menu_draw(enc, slot);
    [enc endEncoding];
    // the menu test hook's picture of this frame (DKB_MENU_TEST): the drawable read back, written once the GPU is done
    id<MTLBuffer> shot_buf = nil;
    if (shot) {
        shot_buf = [g_dev newBufferWithLength:(NSUInteger)w * h * 4 options:MTLResourceStorageModeShared];
        if (shot_buf) {
            mtl_residency_add(shot_buf);
            id<MTL4ComputeCommandEncoder> c = [cb computeCommandEncoder];
            [c barrierAfterQueueStages:MTLStageAll beforeStages:MTLStageAll visibilityOptions:MTL4VisibilityOptionDevice];
            [c copyFromTexture:dr.texture sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0)
                    sourceSize:MTLSizeMake((NSUInteger)w, (NSUInteger)h, 1) toBuffer:shot_buf destinationOffset:0
               destinationBytesPerRow:(NSUInteger)w * 4 destinationBytesPerImage:(NSUInteger)w * h * 4];
            [c endEncoding];
        }
    }
    [cb endCommandBuffer];
    mtl_residency_commit();
    id<MTL4CommandBuffer> list[] = {cb};
    MTL4CommitOptions *opts = [MTL4CommitOptions new];
    uint64_t n = next;
    char *shot_path = shot_buf ? strdup(shot) : NULL;
    [opts addFeedbackHandler:^(id<MTL4CommitFeedback> f) {
        if (shot_path) {   // BGRA to RGBA
            uint8_t *px = shot_buf.contents;
            for (size_t i = 0; i < (size_t)w * h; i++) {
                uint8_t t = px[4 * i];
                px[4 * i] = px[4 * i + 2], px[4 * i + 2] = t, px[4 * i + 3] = 255;
            }
            rt_write_png(shot_path, px, (uint32_t)w, (uint32_t)h);
            mtl_residency_remove(shot_buf);
            free(shot_path);
        }
        if (f.error) {
            static int errs;
            if (errs++ < 8) rt_log("mtl: present %llu failed on the GPU: %s", (unsigned long long)n, f.error.localizedDescription.UTF8String);
        }
    }];
    [g_q commit:list count:1 options:opts];
    [g_q signalDrawable:dr];
    [g_q signalEvent:g_ev value:next];
    [dr present];
    g_frame = next;
    mtl_memory_frame(next > 2 ? next - 2 : 0);
    if (next % 600 == 0) mtl_keys_flush();   // the pipelines met so far, for the next boot's warm-up (mtl_tools.m)
}

// One present (the present thread). Skipped while the window has no area; the resize mark stays for the restore.
static void present_one(id<MTLTexture> src, const int *crop) {
    gfx_window_start();   // device, window and layer at the first present
    plat_rmutex_lock(&g_ml);
    if (!gfx_window_exiting() && g_layer) {
        gfx_window_settings_live(NULL);
        if (!wsys_minimized() && (!gfx_window_dirty() || layer_resize())) {
            @autoreleasepool {
                present_frame(src, crop);
            }
        }
    }
    plat_rmutex_unlock(&g_ml);
}

static PlatMutex g_pm = PLAT_MUTEX_INIT;
static PlatCond g_pcv = PLAT_COND_INIT;   // a present was queued or handled
static uint64_t g_queued, g_handled;       // g_pm
static int g_thread;

static void present_main(void *arg) {
    (void)arg;
    plat_mutex_lock(&g_pm);
    for (;;) {
        while (g_handled == g_queued) plat_cond_wait(&g_pcv, &g_pm);
        uint64_t upto = g_queued;   // presents queued meanwhile go out as this one
        Job j = g_job;
        g_job.tex = nil;
        plat_mutex_unlock(&g_pm);
        present_one(j.tex, j.has_crop ? j.crop : NULL);
        j.tex = nil;
        plat_mutex_lock(&g_pm);
        g_handled = upto;
        plat_cond_broadcast(&g_pcv);
    }
}

void mtl_present_queue(const void *t, const int crop[4]) {
    id<MTLTexture> src = nil;
    if (t) src = mtl_exec_present_copy(mtl_texture_present_view(mtl_texture_get(t)));
    plat_mutex_lock(&g_pm);
    if (!g_thread) {
        if (!plat_thread_spawn(present_main, NULL, "mtl present", 0)) rt_fatal("mtl: cannot start the present thread");
        g_thread = 1;
    }
    g_job.tex = src, g_job.has_crop = crop != NULL;
    if (crop) memcpy(g_job.crop, crop, sizeof g_job.crop);
    g_queued++;
    plat_cond_broadcast(&g_pcv);
    plat_mutex_unlock(&g_pm);
}

// ---- exit
void mtl_exit_wait(void) {
    plat_mutex_lock(&g_pm);
    while (g_handled != g_queued) plat_cond_wait(&g_pcv, &g_pm);
    plat_mutex_unlock(&g_pm);
    plat_rmutex_lock(&g_ml);
    uint64_t last = g_frame;
    plat_rmutex_unlock(&g_ml);
    if (g_ev && last && ![g_ev waitUntilSignaledValue:last timeoutMS:2000])
        rt_log("mtl: the GPU did not finish present %llu within 2 s of the exit", (unsigned long long)last);
}

void mtl_exit_release(void) {
    plat_rmutex_lock(&g_ml);
    if (g_layer) {
        [g_q removeResidencySet:g_layer.residencySet];
        g_layer = nil;
        wsys_metal_release();
        g_released = 1;
    }
    plat_rmutex_unlock(&g_ml);
}

int mtl_device_text(char *buf, size_t n) {
    if (!g_dev || !n) return 0;
    NSString *os = [NSProcessInfo processInfo].operatingSystemVersionString;
    int k = snprintf(buf, n, "GPU: %s, unified memory, %.1f GB recommended working set\nDriver: Metal 4, macOS %s\n",
                     g_dev.name.UTF8String, g_dev.recommendedMaxWorkingSetSize / 1073741824.0, os.UTF8String);
    return k > 0 && (size_t)k < n;
}

#endif   // DKB_METAL4
