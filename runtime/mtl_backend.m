// The Metal back end's GfxBackend table (DKB_GPU=metal, macOS 26 and later on Apple silicon): pools (mtl_memory.m),
// textures and samplers (mtl_texture.m), the replay of submissions (mtl_exec.m) and the window and present
// (mtl_present.m). MoltenVK (DKB_GPU=vulkan) stays the default on macOS.
#import <Foundation/Foundation.h>

#include "gfx.h"
#include "host.h"
#include "mtl.h"
#include "mtl_int.h"
#include "nvn_api.h"   // gfx_counters

// ---- guest side: pools (mtl_memory.m), textures and samplers (mtl_texture.m), the replay (mtl_exec.m)
static void mtl_program_release(const prog_t *p) { (void)p; }   // pipelines name shaders, not programs
static void mtl_read_texels(const tex_t *t, const view_t *v, const NVNcopyRegion *r, uint8_t *dst, uint64_t row,
                            uint64_t img) {
    MtlTex *e;
    if (mtl_texture_gpu_written(t, &e) && mtl_exec_read_texture(e, v, v != NULL, r, dst, row, img)) return;
    mtl_exec_finish();   // what was submitted before is in the storage
    mtl_texels(t, v, r, dst, row, img, 1);
}
static void mtl_write_texels(const tex_t *t, const view_t *v, const NVNcopyRegion *r, const uint8_t *src, uint64_t row,
                             uint64_t img) {
    mtl_texels(t, v, r, (uint8_t *)src, row, img, 0);
}
static void mtl_guest_read(uint64_t addr, uint64_t size) { (void)addr, (void)size; }   // unified memory: buffers are current
static void mtl_cpu_synced(uint64_t fence) { (void)fence; }
static int mtl_fence_wait(uint64_t value, uint64_t timeout_ns) { return mtl_exec_fence_wait(value, timeout_ns); }

// The game's present: counted and timed as the Vulkan back end's synchronous path does (vk_backend.c vk_be_present),
// then handed to the present thread. at_ns is not held: Bananza's present goes out at once (vk_backend.c
// present_hold), and the drawable waits for the display's refresh anyway.
static void mtl_present(const tex_t *t, const int crop[4], uint64_t at_ns) {
    (void)at_ns;
    uint64_t frame = __atomic_add_fetch(&gfx_counters.frames, 1, __ATOMIC_RELAXED);
    perf_present(frame);
    mtl_exec_frame_log(frame, t);
    mtl_present_queue(t, crop);
}

// ---- host side
static int mtl_hdr10(void) { return 0; }   // the layer is BGRA8 sRGB for now
// The start-up screen (vk_splash.c) is the Vulkan present's: on Metal the window stays empty until the game's first
// picture, as with the null back end.
static void mtl_splash(int when) { (void)when; }

static void mtl_nothing(void) {}

static void mtl_boot_async(void) {}


static void mtl_thumbs_enable(int n) { (void)n; }
static int mtl_thumbs_read(uint64_t frame, uint8_t *rgba) { (void)frame, (void)rgba; return 0; }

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
    .submit = mtl_exec_submit,
    .fence_wait = mtl_fence_wait,
    .fence_done = mtl_exec_fence_done,
    .present = mtl_present,
    .finish = mtl_exec_finish,
    .read_texels = mtl_read_texels,
    .write_texels = mtl_write_texels,
    .guest_written = mtl_texture_guest_written,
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
    .shader_tool = mtl_shader_tool,   // mtl_tools.m
    .thumbs_enable = mtl_thumbs_enable,
    .thumbs_read = mtl_thumbs_read,
    .exec_frame = mtl_exec_frame,
    .device_text = mtl_device_text,
    .dump_request = mtl_dump_request,
};
