// The Metal back end's GfxBackend table (DKB_GPU=metal, macOS 26 and later on Apple silicon). For now the guest side
// is the null back end's: its entries replay only the CPU-visible side effects of each submission (event signals,
// counter reports, buffer copies and fills; gfx_null.c), so the game runs, and each present clears the window's
// drawable to black (mtl_present.m). Pipelines, pools, textures and the replay of draws come later in this back end.
// MoltenVK (DKB_GPU=vulkan) stays the default on macOS.
#import <Foundation/Foundation.h>

#include "gfx.h"
#include "host.h"
#include "mtl.h"
#include "nvn_api.h"   // gfx_counters

// ---- guest side: the null back end's
static int mtl_pool_init(pool_t *p) { return gfx_null_backend.pool_init(p); }
static void mtl_pool_fini(pool_t *p) { gfx_null_backend.pool_fini(p); }
static int mtl_pool_map_virtual(pool_t *v, int n, const void *requests) {
    return gfx_null_backend.pool_map_virtual(v, n, requests);
}
static void mtl_texture_register(const dpool_ref *pool, int slot, const tex_t *t, const view_t *v) {
    gfx_null_backend.texture_register(pool, slot, t, v);
}
static void mtl_sampler_register(const dpool_ref *pool, int slot, const samp_par *s) {
    gfx_null_backend.sampler_register(pool, slot, s);
}
static void mtl_texture_release(const tex_t *t) { gfx_null_backend.texture_release(t); }
static void mtl_program_release(const prog_t *p) { gfx_null_backend.program_release(p); }
static uint64_t mtl_submit(const uint64_t *handles, int n, uint64_t submitted_ticks) {
    return gfx_null_backend.submit(handles, n, submitted_ticks);
}
static int mtl_fence_wait(uint64_t value, uint64_t timeout_ns) { return gfx_null_backend.fence_wait(value, timeout_ns); }
static uint64_t mtl_fence_done(void) { return gfx_null_backend.fence_done(); }
static void mtl_finish(void) { gfx_null_backend.finish(); }
static void mtl_read_texels(const tex_t *t, const view_t *v, const NVNcopyRegion *r, uint8_t *dst, uint64_t row,
                            uint64_t img) {
    gfx_null_backend.read_texels(t, v, r, dst, row, img);
}
static void mtl_write_texels(const tex_t *t, const view_t *v, const NVNcopyRegion *r, const uint8_t *src, uint64_t row,
                             uint64_t img) {
    gfx_null_backend.write_texels(t, v, r, src, row, img);
}
static void mtl_guest_written(uint64_t addr, uint64_t size) { gfx_null_backend.guest_written(addr, size); }
static void mtl_guest_read(uint64_t addr, uint64_t size) { gfx_null_backend.guest_read(addr, size); }
static void mtl_cpu_synced(uint64_t fence) { gfx_null_backend.cpu_synced(fence); }

// The game's present: counted and timed as the Vulkan back end's synchronous path does (vk_backend.c vk_be_present),
// then handed to the present thread. at_ns is not held: Bananza's present goes out at once (vk_backend.c
// present_hold), and the drawable waits for the display's refresh anyway.
static void mtl_present(const tex_t *t, const int crop[4], uint64_t at_ns) {
    (void)t, (void)crop, (void)at_ns;
    uint64_t frame = __atomic_add_fetch(&gfx_counters.frames, 1, __ATOMIC_RELAXED);
    perf_present(frame);
    mtl_present_queue();
}

// ---- host side
static int mtl_hdr10(void) { return 0; }   // the layer is BGRA8 sRGB for now
// The start-up screen (vk_splash.c) is the Vulkan present's: on Metal the window stays empty until the game's first
// picture, as with the null back end.
static void mtl_splash(int when) { (void)when; }

static void mtl_nothing(void) {}

static void mtl_boot_async(void) { rt_log("mtl: Metal back end: the replay is the null back end's, the window is black"); }

static int mtl_shader_tool(int tool) {
    (void)tool;
    rt_logf("the shader tools are not on the Metal back end yet: run them without DKB_GPU=metal\n");
    return 1;
}

static void mtl_thumbs_enable(int n) { (void)n; }
static int mtl_thumbs_read(uint64_t frame, uint8_t *rgba) { (void)frame, (void)rgba; return 0; }
static const GfxExecFrame *mtl_exec_frame(void) { return gfx_null_backend.exec_frame(); }

static void mtl_dump_request(void) { rt_log("mtl: no frame dump on the Metal back end yet"); }

const GfxBackend gfx_metal_backend = {
    .name = "metal",
    .window_api = GFX_WINDOW_METAL,
    .pool_init = mtl_pool_init,
    .pool_fini = mtl_pool_fini,
    .pool_map_virtual = mtl_pool_map_virtual,
    .texture_register = mtl_texture_register,
    .sampler_register = mtl_sampler_register,
    .texture_release = mtl_texture_release,
    .program_release = mtl_program_release,
    .submit = mtl_submit,
    .fence_wait = mtl_fence_wait,
    .fence_done = mtl_fence_done,
    .present = mtl_present,
    .finish = mtl_finish,
    .read_texels = mtl_read_texels,
    .write_texels = mtl_write_texels,
    .guest_written = mtl_guest_written,
    .guest_read = mtl_guest_read,
    .cpu_synced = mtl_cpu_synced,
    .window_start = mtl_window_start,
    .window_resize = mtl_window_resize,
    .present_mode = mtl_present_mode,
    .window_hdr10 = mtl_hdr10,
    .splash = mtl_splash,
    .boot_async = mtl_boot_async,
    .boot_prewarm = mtl_nothing,
    .save = mtl_nothing,
    .exit_wait = mtl_exit_wait,
    .exit_release = mtl_exit_release,
    .shader_tool = mtl_shader_tool,
    .thumbs_enable = mtl_thumbs_enable,
    .thumbs_read = mtl_thumbs_read,
    .exec_frame = mtl_exec_frame,
    .device_text = mtl_device_text,
    .dump_request = mtl_dump_request,
};
