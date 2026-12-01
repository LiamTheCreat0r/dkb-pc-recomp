// Vulkan-internal header of the graphics layer. Host code only; the guest never sees it.
#pragma once
#include <vulkan/vulkan.h>
#include <stdint.h>
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wnullability-completeness"
#include "vk_mem_alloc.h"
#pragma clang diagnostic pop
#include "astc_opaque.h"   // AstcOpaqueScan (the ASTC BC rules whose interface is below)
#include "nvn_obj.h"   // pool_t, tex_t, view_t, samp_par, NVNcopyRegion (memory and textures block)
#include "gfx.h"       // GfxShader, GfxShaderRes, GfxShaderAnswers (pipelines block)

// Required (device choice fails without them): Vulkan 1.3; VK_KHR_swapchain, VK_KHR_push_descriptor,
// VK_EXT_depth_clip_control, VK_EXT_external_memory_host; features timelineSemaphore, dynamicRendering,
// synchronization2, shaderStorageImageWriteWithoutFormat, depthClipControl, shaderInt64, samplerAnisotropy,
// independentBlend, textureCompressionBC, and geometryShader where the driver is not a portability implementation
// (Metal has no geometry stage: vk_device.c accepts the device and the pipelines that need one are skipped).
// Optional (flag set in VkCtx when enabled): the has_* members.
typedef struct VkCtx {
    VkInstance instance;
    VkPhysicalDevice phys;
    VkDevice device;
    VkPhysicalDeviceProperties props;
    VkPhysicalDeviceMemoryProperties mem_props;
    uint32_t gfx_family;                    // graphics + compute + presentation on win32
    uint32_t xfer_family;                   // a transfer-only family when the GPU has one, else gfx_family
    VkQueue gfx_queue;                      // graphics + present
    VkQueue xfer_queue;                     // equals gfx_queue when xfer_shared
    int xfer_shared;                        // 1: no separate queue; serialise with gfx_queue
    VmaAllocator vma;
    VkSemaphore timeline;                   // one timeline semaphore; values are issued by vk_sync.c
    VkDebugUtilsMessengerEXT messenger;
    volatile int32_t validation_errors;        // errors seen by the messenger (DKB_VK_VALIDATION=1)
    int validation;                         // layer active
    int has_custom_border_color, has_eds, has_eds2, has_eds3, has_vertex_input_dynamic_state,
        has_conditional_rendering, has_transform_feedback, has_provoking_vertex, has_device_fault, has_memory_budget,
        has_robustness2, has_buffer_device_address, has_fragment_shader_interlock, has_buffer_marker,
        has_list_restart,                   // primitiveTopologyListRestart: restart applies to list draws too (vk_exec_draw.c)
        has_nv_checkpoints,                 // VK_NV_device_diagnostic_checkpoints enabled (DKB_GPU_CHECKPOINTS=1)
        has_address_binding_report,         // VK_EXT_device_address_binding_report enabled (with the checkpoints, vk_crumbs.c)
        has_pipeline_exec_info,             // VK_KHR_pipeline_executable_properties enabled (with the checkpoints, vk_crumbs.c)
        debug_utils,                       // VK_EXT_debug_utils enabled on the instance (validation or the checkpoints)
        has_astc_ldr,                       // textureCompressionASTC_LDR (enabled when reported)
        has_hdr_metadata,                   // VK_EXT_hdr_metadata (vk_hdr.c vk_hdr_metadata)
        has_swapchain_colorspace,           // VK_EXT_swapchain_colorspace enabled on the instance (HDR10 formats)
        has_anti_lag;                       // VK_AMD_anti_lag enabled and its antiLag feature there (vk_antilag.c)
    // Feedback loops (maxwell.md 1.9, vk_exec_draw.c feedback_prepare): a draw samples a target of its open pass that
    // an earlier draw of the pass wrote. DKB_FEEDBACK=0: VK_FEEDBACK_OFF (sampled in GENERAL without a barrier, the
    // old behaviour); VK_FEEDBACK_LAYOUT with VK_EXT_attachment_feedback_loop_layout and dynamicRenderingLocalRead
    // (attachable images get feedback usage, a by-region barrier inside the pass); else (or DKB_FEEDBACK=restart)
    // VK_FEEDBACK_RESTART (the pass ends and restarts behind the full barrier).
    int feedback;                           // VK_FEEDBACK_*
    uint32_t min_imported_host_alignment;   // VK_EXT_external_memory_host
    int device_index;                       // index in vkEnumeratePhysicalDevices
} VkCtx;
enum { VK_FEEDBACK_OFF, VK_FEEDBACK_RESTART, VK_FEEDBACK_LAYOUT };

// vk_caps.c: fallbacks for GPUs other than the RX 9070, decided at device creation.
typedef struct {
    int float64;                       // shaderFloat64 enabled; 0: shaders are translated with softfloat64
    uint32_t sbuf_align;               // nonzero: storage buffers bind at their address rounded down to this
    uint32_t sg_size;                  // requiredSubgroupSize on sg_pin_stages (32)
    VkShaderStageFlags sg_pin_stages;  // 0: no pin, stages run at the device's subgroupSize
    int gpl;                           // VK_EXT_graphics_pipeline_library enabled with fast linking (DKB_GPL=0: off)
    int amd;                           // an AMD GPU (vendor 0x1002), any driver
    int intel;                         // an Intel GPU (vendor 0x8086), any driver
    int amd_sc;                        // AMD's Windows driver branch for RDNA 1 and 2 ("AMD proprietary shader compiler")
    int moltenvk;                      // the driver is MoltenVK (VK_DRIVER_ID_MOLTENVK)
    int radv;                          // Mesa's RADV (VK_DRIVER_ID_MESA_RADV)
    int nvidia_prop;                   // NVIDIA's proprietary driver (VK_DRIVER_ID_NVIDIA_PROPRIETARY)
    int amd_slices;                    // a discrete AMD GPU on the proprietary driver or RADV, where sliced passes were measured (vk_exec.c par_threads)
} VkCaps;
extern VkCaps vk_caps;
void vk_caps_driver(VkPhysicalDevice p);             // first, before vkCreateDevice: vk_caps.amd, amd_sc
void vk_caps_features(VkPhysicalDeviceFeatures *f);   // before vkCreateDevice (DKB_VK_NO_FLOAT64 clears shaderFloat64)
// Before vkCreateDevice, with the driver's graphics pipeline library feature and properties: sets vk_caps.gpl,
// 1 = enable the extensions (VK_KHR_pipeline_library, VK_EXT_graphics_pipeline_library) and the feature.
int vk_caps_gpl(const VkPhysicalDeviceGraphicsPipelineLibraryFeaturesEXT *f,
                const VkPhysicalDeviceGraphicsPipelineLibraryPropertiesEXT *p);
void vk_caps_init(VkCtx *c);                          // after it: pretend limits, fallbacks, the boot report

VkCtx *vk_ctx(void);                        // NULL until vk_init() succeeded
int vk_init(void);                          // idempotent; 1 on success, 0 on failure (reason logged with rt_log)
void vk_shutdown(void);
int vk_selftest(void);                      // 0 on success
// Call with the result of a failed queue submit, present or wait before stopping on it: VK_ERROR_DEVICE_LOST logs
// what VK_EXT_device_fault reports (description, faulting addresses with their precision, vendor codes) once per
// process, after the GPU breadcrumbs (vk_crumbs_report). Any other result returns at once.
void vk_device_fault_report(VkResult r);

// ---- GPU breadcrumbs (vk_crumbs.c): with VK_AMD_buffer_marker, each crumb has the GPU write its code into host memory
// twice, when the command processor reaches it and when all work before it has finished. After a lost device the two
// codes bracket the work that hung. Without the extension every call returns at once.
enum { VK_CRUMB_SUBMIT = 1, VK_CRUMB_SUBMIT_END, VK_CRUMB_UPLOAD, VK_CRUMB_UPLOAD_END, VK_CRUMB_ASTC, VK_CRUMB_PRESENT,
       VK_CRUMB_PRESENT_END, VK_CRUMB_BIND };
// DKB_CRUMB_BIND=1 (default off, needs the buffer marker): every pipeline bind gets a VK_CRUMB_BIND crumb into words 2
// and 3 of the marker buffer. vk_crumb_bind_on says whether it is active; vk_crumb_bind_note returns the next bind
// number (the crumb's n) and remembers the pipeline and its NVN 2 stage names for the report.
int vk_crumb_bind_on(void);
uint32_t vk_crumb_bind_note(VkPipeline p, uint64_t vs, uint64_t gs, uint64_t fs);
void vk_crumbs_init(VkCtx *c);       // after the allocator exists
void vk_crumbs_release(void);
// Records crumb kind with number n (a timeline value, a batch number; the low 28 bits are kept) into cb. Only the
// thread that records cb may call it: never into a replay part while the recorder thread owns it (vk_rec.h).
void vk_crumb(VkCommandBuffer cb, int kind, uint64_t n);
void vk_crumbs_report(void);         // logs the two codes and what they name, and the NVIDIA checkpoints
// NVIDIA: with DKB_GPU_CHECKPOINTS=1 and VK_NV_device_diagnostic_checkpoints, vk_checkpoint puts marker into cb (same
// thread rule as vk_crumb; rec_checkpoint in vk_rec.h for replay parts) and vk_checkpoint_note tells the report which
// NVN 2 stage names (vertex or compute, geometry, fragment; 0 unknown) the VkPipeline marker holds. All no-ops when off.
int vk_checkpoints_on(void);
void vk_checkpoint(VkCommandBuffer cb, const void *marker);
void vk_checkpoint_note(VkPipeline p, uint64_t vs, uint64_t gs, uint64_t fs);
// Flags for every graphics pipeline create (and library) so vk_checkpoint_note can log the driver's executables
// (statistics, ISA) the first time it sees a pipeline; 0 unless the checkpoints and VK_KHR_pipeline_executable_properties are on.
VkPipelineCreateFlags vk_pipeline_capture_flags(void);
// Marker for a non-pipeline checkpoint (rec_checkpoint): kind names the command ("dispatch", "copy buffer", ...; a
// string literal) and, for a dispatch, the compute pipeline last bound by vk_checkpoint_compute on this thread.
const void *vk_checkpoint_tag(const char *kind);
void vk_checkpoint_compute(VkPipeline p);
// With the checkpoints on and VK_EXT_device_address_binding_report: the report also maps each faulting address to the
// device-address bindings seen so far (vk_crumbs.c). Called by vk_device_fault_report for every address it prints.
void vk_crumbs_report_address(uint64_t address);

// ---- window and present (gfx_window.c, vk_present.c). Host threads only.
// vk_present_image: blits the crop rectangle {x, y, w, h} of src (NULL, or w/h <= 0: the whole w x h image), scaled
// to the swapchain extent, into the acquired swapchain image and presents it. src is in layout, which is
// VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL (its writes made visible to the transfer stage by the caller's barrier) or
// VK_IMAGE_LAYOUT_GENERAL (vk_texture.c images: the present makes earlier writes visible and orders later writes after
// the blit). All its writes must be submitted to gfx_queue before the call (queue order does the rest). Starts the
// window on first use. A minimised window or a lost swapchain skips the frame. Calls serialise on an internal lock.
// Returns 1 after submitting the blit, 0 for a skipped frame and -1 for a slot setup, wait or submit failure.
int vk_present_image(VkImage src, VkImageLayout layout, VkFormat fmt, int w, int h, const int crop[4]);
// vk_present_image split in two: vk_present_blit submits the blit and leaves the present waiting, vk_present_flip
// queues it. The next blit or a swapchain rebuild queues a waiting present first. thumbnail names the flight frame
// to capture, and antilag names the game's Anti-Lag present stage. Zero disables either for this blit.
int vk_present_blit(VkImage src, VkImageLayout layout, VkFormat fmt, int w, int h, const int crop[4],
                    uint64_t thumbnail, uint64_t antilag);
// The window scaling on the present (vk_fsr.c, window_filter.h): src's crop rectangle {x, y, w, h} scaled into the
// rectangle out {x, y, w, h} of dst, a swapchain image in TRANSFER_DST; src is in GENERAL and fmt its format; pq: src
// is the game's own HDR picture (PQ code values in A2B10G10R10), which has its own pass and no AMD FSR 1. Returns what
// ran: 2 FSR 1 (EASU + RCAS), 3 the scaling pass with the linear filter, 4 with Catmull-Rom, 5 with Lanczos 2 (each
// sharpens by the Sharpness setting); 0 = nothing recorded (the picture needs no pass: the window is its size and the
// sharpness is 0, or linear scaling with no sharpen; or the pass is not available): the caller blits.
int vk_fsr_record(VkCommandBuffer cb, unsigned slot, VkImage src, VkFormat fmt, int pq, int sw, int sh,
                  const int crop[4], VkImage dst, const int out[4]);
// RCAS on another upscaler's picture (vk_fsr.c): in (sampled) to out (storage, RGBA16F), w x h, sharp 1..100 as the
// Sharpness setting; records one dispatch, the caller orders it; 0 when the passes are not available.
int vk_fsr_rcas(VkCommandBuffer cb, VkImageView in, VkImageView out, uint32_t w, uint32_t h, int sharp);
void vk_fsr_idle(void);      // the picture skips the pass: its images go back
// before the device goes away: the pass's images and views (the passes stay, see vk_fsr_destroy)
void vk_fsr_release(void);
// the device teardown, after the replay is drained and the device idle: the passes too
void vk_fsr_destroy(void);
// SMAA on the present (vk_smaa.c): with DKB_SMAA = low|medium|high, records SMAA of the rectangle to {x, y, w, h} of the
// swapchain image dst, which is in TRANSFER_DST and holds the scaled picture, and leaves it there; 0 = nothing recorded.
int vk_smaa_record(VkCommandBuffer cb, VkImage dst, const int to[4]);
void vk_smaa_release(void);   // before the device goes away
// The scene inputs of one frame for AMD FSR 3.1's frame interpolation (vk_fsr3fi.c), as a temporal upscaler was given
// them (VkTemporalIn, below): depth, a sampled view of the game's depth image, and motion, a sampled view of the motion
// vector image in render pixels (previous position minus this one, no jitter), both in GENERAL at the render size, and
// the camera factors of the scene's projection (the upscaler's, vk_fsr3_camera_factors).
typedef struct {
    int valid;
    VkImageView depth, motion;
    uint32_t render_width, render_height;
    float device_to_view_depth[4], tan_half_fov_x;
    float jitter[2];   // pixels, the viewport offset the scene was drawn with
    float frame_ms;    // since the frame before
    int reset;         // the upscaler's own history started again this frame
    uint64_t sequence; // set by vk_fsr3fi_note: its count of the frames noted
    // set by vk_fsr3fi_note_picture: the upscaled picture as the upscaler wrote it, before the game drew its HUD into
    // it (the game's format, a sampled view in GENERAL), for the frame without its HUD; NULL: none
    VkImageView picture;
    uint32_t picture_w, picture_h;
    // for DLSS Frame Generation (vk_dlssg.cpp, frame_gen_by = dlss), as VkTemporalIn has them: the motion image
    // itself (it is copied), the scene's projection and view, and this frame's clip space to the last one's
    // (has_to_prev 0: no frame before)
    VkImage motion_image;
    float proj[16], view[12];
    double to_prev[16];
    int has_to_prev;
} VkFiInputs;
// CRT filters on the present (vk_crt.c): with DKB_CRT_FILTER = lottes_grille|lottes_tv|hyllian|zfast, records the
// filter over the rectangle {x, y, w, h} of the swapchain image dst, which is in TRANSFER_DST and holds the scaled SDR
// picture, and leaves it there; 0 = nothing recorded. vk_crt_idle: this frame's picture is the game's own HDR one,
// which the filter skips (logged once); it hands the filter's images back. vk_crt_release: before the device goes away.
int vk_crt_record(VkCommandBuffer cb, VkImage dst, const int to[4]);
void vk_crt_idle(void);
void vk_crt_release(void);
// Frame generation (vk_framegen.c, DKB_FRAME_GEN = auto or 2x to 8x), called by the present thread. vk_fg_record:
// before the game's frame is presented, copies the crop of src (the window texture, in GENERAL, fmt its format, w x h)
// into its history and, when the frame before is there, makes the frames between them; frame_no names the game's
// flight thumbnail (0: none). fi: the scene's depth and motion of this frame (vk_fsr3fi_take), NULL or not
// valid for none: at 2x with frame_gen_by = fsr3, AMD FSR 3.1's interpolation makes the frame from them (vk_fsr3fi.c).
// Returns 1 at 2x when a made frame exists (then the caller calls vk_fg_show in
// place of the blit), 2 when the frames go to the display thread, which presents them (the caller neither blits nor
// flips), 0 for the plain present (off, no history, a hitch, a failure). The game's texture is read only by the command
// buffer it submits. vk_fg_show: presents the made frame, then the game's, whose flip waits half a frame interval, or
// until pending() says another job is waiting. antilag (both): the game frame's AMD Anti-Lag 2 index, given as its
// present stage right before the game's own frame is presented (vk_fg_show, or the display thread for a set); made
// frames get none.
int vk_fg_record(VkImage src, VkFormat fmt, int w, int h, const int crop[4], const VkFiInputs *fi, uint64_t frame_no, uint64_t antilag);
void vk_fg_show(int (*pending)(void), uint64_t frame, uint64_t antilag);
void vk_fg_release(void);   // before the device goes away
// Made frames presented so far (any thread): the performance overlay's frames-on-screen rate.
uint64_t vk_fg_made_total(void);
// AMD Anti-Lag 2 (vk_antilag.c, DKB_ANTILAG). vk_antilag_available: the device can run it (0 before the device).
// vk_antilag_frame: the index of the game frame being made now (its input stage was given), 0 while off or none; a
// present job keeps it. vk_antilag_input: after the game presented, the next frame's input stage, where the driver
// waits until that frame should start. vk_antilag_present: before the present of game frame `frame` (0: none, as for
// a made frame), its present stage.
int vk_antilag_available(void);
uint64_t vk_antilag_frame(void);
void vk_antilag_input(void);
void vk_antilag_present(uint64_t frame);
void vk_antilag_release(void);   // before the device goes (vk_shutdown): the next device starts it afresh
// Colour adjustment on the present (vk_color.c): with DKB_COLOR_* away from their defaults, records a pass that writes
// src's crop rectangle {x, y, w, h}, adjusted, into an RGBA16F image of that size in GENERAL and returns it (the caller
// scales that one instead, crop {0, 0, w, h}); VK_NULL_HANDLE = nothing recorded. src is in GENERAL, fmt its format.
VkImage vk_color_record(VkCommandBuffer cb, unsigned slot, VkImage src, VkFormat fmt, const int crop[4]);
void vk_color_release(void);   // before the device goes away
// HDR output (vk_hdr.c). vk_hdr_wanted: hdr, read once. vk_hdr_surface_format: the HDR10 surface format when wanted
// and offered (1). vk_hdr_mid: the RGBA8 image the present chain (blit or FSR, SMAA) writes in place of the HDR10
// swapchain image, in TRANSFER_DST_OPTIMAL; vk_hdr_record: the HDR pass from it onto the swapchain image (1; 0: nothing
// recorded), lifting the highlights toward the display's peak unless lift is 0 (the start-up screen).
// vk_hdr_ui_target / vk_hdr_ui_compose: the in-game menu's RGBA8 target, then blended onto the swapchain image.
// vk_hdr_to_srgb8: 10-bit PQ pixels to sRGB bytes.
int vk_hdr_wanted(void);
void vk_hdr_off(void);   // probes that read back 8-bit swapchain pixels, or a failed HDR setup: SDR whatever the setting
int vk_hdr_surface_format(const VkSurfaceFormatKHR *f, uint32_t n, VkSurfaceFormatKHR *out);
void vk_hdr_metadata(VkSwapchainKHR sc, int new_sc);
VkImage vk_hdr_mid(VkCommandBuffer cb, uint32_t w, uint32_t h);
int vk_hdr_record(VkCommandBuffer cb, VkImage dst, VkImageView dst_view, VkFormat fmt, uint32_t w, uint32_t h, int lift);
VkImageView vk_hdr_ui_target(VkCommandBuffer cb, uint32_t w, uint32_t h);
void vk_hdr_ui_compose(VkCommandBuffer cb, VkImageView dst_view, VkFormat fmt, uint32_t w, uint32_t h);
void vk_hdr_to_srgb8(const uint8_t *in, uint8_t *out, size_t px, int a2r);
float vk_hdr_game_nits(void);   // hdr_game_nits, the paper white (vk_framegen.c compares the HDR picture by it)
void vk_hdr_release(void);   // before the device goes away
void vk_present_flip(void);
void vk_present_lock(void);     // the lock vk_present_release runs under (vk_framegen.c display_main)
// vk_present_image under vk_present_lock, gfx_window_start called before the lock was taken (the start lock is never
// taken under the present lock). The return value and per-frame arguments are the same as vk_present_blit's.
int vk_present_image_held(VkImage src, VkImageLayout layout, VkFormat fmt, int w, int h, const int crop[4],
                          uint64_t thumbnail, uint64_t antilag);
// vk_backend.c: until kern_now_ns() reaches at: a sleep to 1 ms before it, then yields
void vk_wait_until(uint64_t at);
void vk_present_unlock(void);
// DKB_FLIGHT thumbnails (GfxBackend.thumbs_enable, thumbs_read; flight.c): the present thread blits every presented
// frame into a host-visible ring of n thumbnails.
void vk_thumbs_enable(int n);            // before the first present; n slots of FLIGHT_THUMB_W x FLIGHT_THUMB_H
// Copies frame's thumbnail as RGBA when the ring still holds it complete; 0 when it was never written, is still in
// flight or was overwritten. Takes the present lock for one slot copy (about 20 us); any thread.
int vk_thumbs_read(uint64_t frame, uint8_t *rgba);
// Every submission to ctx->gfx_queue (and xfer_queue when shared) takes this lock; vk_present_image and the swapchain
// rebuild do. Recursive.
void vk_queue_lock(void);
void vk_queue_unlock(void);
// Copy of the last presented swapchain image, for probes: on, the next presents read the image back into a host buffer
// and wait for the GPU. *px stays valid until the next present; the format is the swapchain's. Returns 0 with no frame.
void vk_present_capture(int on);
int vk_present_captured(const uint8_t **px, int *w, int *h, VkFormat *fmt);

// The start-up screen (vk_splash.c). vk_present_splash presents src, an RGBA8 image of the swapchain's size in GENERAL
// whose writes are submitted, as it is: no colour adjustment, scaling filter, SMAA, CRT filter, menu or thumbnail, only
// the HDR10 encoding when the swapchain is HDR. shot: a PNG path the presented image is also saved to (sRGB), or NULL.
// vk_present_extent: the swapchain's size, 0 x 0 before one. vk_splash: GfxBackend.splash. vk_splash_hold: the present
// thread, before the blit of each game frame: 1 while the screen stays and the frame must not be shown.
// vk_splash_up: 1 while the screen is up (the menu does not open over it). --probe-splash is probe_splash (host.h).
void vk_present_splash(VkImage src, int w, int h, const char *shot);
void vk_present_extent(uint32_t *w, uint32_t *h);
void vk_splash(int when);
int vk_splash_hold(VkImage image, VkFormat fmt, int w, int h);
int vk_splash_up(void);

// The window system's part of device creation (gfx_window_win.c with Win32, gfx_window_sdl.c with SDL): the instance
// extensions a surface needs (their count, at most max), and whether a queue family of pd can present to it.
int gfx_window_vk_extensions(const char **out, int max);
int gfx_window_vk_presentable(VkInstance inst, VkPhysicalDevice pd, uint32_t family);
void gfx_vsync_bind_counter(volatile int32_t *counter);  // host-side stand-in for a bound event: incremented per tick
// The Vulkan back end's window entries (GfxBackend.window_start, window_resize, present_mode, window_hdr10, exit_wait, exit_release;
// gfx.h). gfx_window_start calls the first under its start lock: the device, window, surface and swapchain, idempotent.
void vk_present_window_start(void);
void vk_present_window_resize(void);               // the window has its new size; the swapchain follows it
const char *vk_present_mode(void);                  // the present mode the swapchain got; "" before one
int vk_present_hdr10(void);                         // the swapchain is HDR10 now (any thread)
// exit_wait: the queued present goes out, before gfx_window.c's start lock (the present thread may be waiting for it).
void vk_present_exit_wait(void);
// exit_release, under that lock: the device lets go of the window (swapchain, surface, present objects).
void vk_present_exit_release(void);
void vk_present_release(void);                     // vk_shutdown calls it first: destroys swapchain, surface, present objects
long vk_validation_errors_total(void);             // validation errors since the first vk_init, across vk_shutdown

// ---- memory and textures (vk_memory.c, vk_texture.c)
// Guest or host threads; every call needs vk_init(). The first nine have the GfxBackend signatures of gfx.h; vk_backend.c builds
// gfx_vulkan_backend from them.
int  vk_pool_init(pool_t *p);              // CPU-visible: guest storage imported (VK_EXT_external_memory_host) as one
                                           // VkBuffer; physical: device-local memory; virtual: a 64 KiB page table
void vk_pool_fini(pool_t *p);              // drops images cut from the pool; waits for the GPU if it used the pool
int  vk_pool_map_virtual(pool_t *v, int n, const void *requests);   // nvn_mapping_t[n], checked by the front end
void vk_texture_register(const dpool_ref *pool, int id, const tex_t *t, const view_t *v);
void vk_sampler_register(const dpool_ref *pool, int id, const samp_par *s);
void vk_texture_release(const tex_t *t);   // TextureFinalize: the image stays for slots that still name its storage
void vk_read_texels(const tex_t *t, const view_t *v, const NVNcopyRegion *r, uint8_t *dst, uint64_t row, uint64_t img);
void vk_write_texels(const tex_t *t, const view_t *v, const NVNcopyRegion *r, const uint8_t *src, uint64_t row, uint64_t img);
void vk_guest_written(uint64_t addr, uint64_t size);   // a host write write-watch may miss: textures there re-upload

// GPU address -> backing (section 3.1). avail: bytes from offset that stay contiguous in buffer. alloc/alloc_offset:
// the device-local memory behind physical and (through the page table) virtual pool addresses, NULL for imported pools.
// cls: the pool class of the backing (VK_MCLS_*), for the traffic census.
typedef struct {
    VkBuffer buffer;
    VkDeviceSize offset, avail;
    VmaAllocation alloc;
    VkDeviceSize alloc_offset;
    int cls;
    void *pool;   // the imported pool record behind the span (NULL for device memory), for VK_MEM_BOUND
} VkMemSpan;

// Passive snapshot only, called on the serialized replay thread (mirror state belongs to that thread). Lookup holds
// the shared pool lock but does not resolve/use/pick a span, create/sync mirrors, touch shadows or mark pools used.
// Selects the normal one-byte lookup candidate, then requires the whole request to fit that pool/contiguous backing.
// avail is capped by that original registered pool and contiguous backing. No handles/pointers or storage bytes escape.
// Success describes a currently present normal backing buffer, not later descriptor/content/write/visibility validity.
enum { VK_MEM_INSPECT_POOL_IMPORT = 1, VK_MEM_INSPECT_POOL_PHYSICAL, VK_MEM_INSPECT_POOL_VIRTUAL };
enum { VK_MEM_INSPECT_MIRROR_NONE, VK_MEM_INSPECT_MIRROR_ON, VK_MEM_INSPECT_MIRROR_REFUSED };
typedef struct {
    uint64_t offset, avail;
    uint32_t pool_kind, pool_flags;
    int32_t cls;                        // VK_MCLS_* before optional mirror picking
    uint8_t mirror_state, mirror_present, shadow_storage, buffer_present;
} VkMemInspect;
int vk_mem_inspect(uint64_t addr, uint64_t size, VkMemInspect *out);   // nonnull out: zeroed on any failure

// Canonical descriptor bytes: imported storage uses its host address (storage 0); device storage a unique physical
// lifetime and byte offset. A virtual alias resolves to the same key as its physical storage. No GPU-use side effects.
typedef struct { uint64_t storage, offset; } VkDescKey;
int vk_mem_descriptor_key(uint64_t addr, uint64_t size, VkDescKey *out);
void vk_texture_descriptors_retire(uint64_t addr, uint64_t size, uint64_t storage);
// Traffic census (vk_memory.c vk_mem_census): bytes the replay binds or copies, by pool class and use. Imported pools by
// their CPU access flag; DEVICE is physical memory (directly or through a virtual pool); SCRATCH the replay's transient
// copies. CPU_READ counts bytes host code reads from pool storage in place of the GPU (misaligned binds, byte indices,
// counter words); GPU_WRITE what copies, fills, counter reports and uniform updates write.
enum { VK_MCLS_NONE, VK_MCLS_HOST_NOACC, VK_MCLS_HOST_UNC, VK_MCLS_HOST_CACHED, VK_MCLS_DEVICE, VK_MCLS_SCRATCH, VK_MCLS_N };
enum { VK_MUSE_VB, VK_MUSE_IB, VK_MUSE_UBO, VK_MUSE_SSBO, VK_MUSE_IND, VK_MUSE_COPY_SRC, VK_MUSE_GPU_WRITE,
       VK_MUSE_CPU_READ, VK_MUSE_N };
void vk_mem_count(int cls, int use, uint64_t bytes);
// DKB_TRACE=perf dirty census (vk_memory.c): the replay notes each imported pool it binds as a vertex, index, uniform,
// storage or indirect buffer; at the start of every submit the pages the CPU wrote in such pools since the previous
// submit are counted from the shared page generations and logged as `mem: dirty` every 60 frames. Nothing when tracing
// is off: VK_MEM_BOUND is one flag test at the call site.
void vk_mem_bound_note(void *pool);
#define VK_MEM_BOUND(sp) do { if ((rt_trace & RT_TRACE_PERF) && (sp).pool) vk_mem_bound_note((sp).pool); } while (0)
void vk_mem_dirty_submit(void);                   // vk_sync_submit, under its lock, before the replay
// VRAM mirror of buffer-bound pools (vk_memory.c). vk_mirror_on: DKB_MEMORY=mirror|verify, or the
// device class is discrete and DKB_MEMORY is unset or auto; set at device selection. The replay (submitting thread
// under vk_sync_submit's lock) calls:
// - VK_MEM_USE at a vertex, index, uniform, storage or indirect binding of a span vk_mem_resolve returned: the pool's
//   mirror is created on first use and sp.buffer becomes it (same offsets); a pool that stays imported keeps its buffer.
// - VK_MEM_PICK where a copy, fill or update reads or writes a span: the mirror if the pool has one, never a new one,
//   except for a staged pool (DKB_MIRROR_STAGED), whose spans resolve with a null buffer: both give it its mirror, or
//   import it when it cannot have one. Code that uses sp.buffer calls one of them first, and skips the span when
//   sp.buffer is still null after it (a staged pool with neither a mirror nor an import: vk_memory.c staged_import
//   leaves it unbacked, as a pool whose first-use import failed), as it does a span vk_mem_resolve did not return.
// - vk_mem_gpu_wrote after recording a GPU write of [sp.offset, sp.offset + size) into sp.buffer: a mirror's bytes go
//   back to guest memory at the end of the submission. No-op for imported buffers.
// - vk_mem_mirror_begin at the start of a submission's recording, vk_mem_mirror_end (records the write-backs; returns
//   the commands recorded) after its last barrier.
// vk_sync.c records the copies the mirrors' first accesses queued (vk_mem_mirror_pending) into a prologue command
// buffer with vk_mem_mirror_prologue and submits it right before each part.
extern int vk_mirror_on;
void vk_mem_use(VkMemSpan *sp);
void vk_mem_pick(VkMemSpan *sp);
#define VK_MEM_USE(sp) do { if (vk_mirror_on && (sp).pool) vk_mem_use(&(sp)); } while (0)
#define VK_MEM_PICK(sp) do { if (vk_mirror_on && (sp).pool) vk_mem_pick(&(sp)); } while (0)
void vk_mem_gpu_wrote(const VkMemSpan *sp, uint64_t size);
void vk_mem_gpu_wrote_many(void *pool, VkBuffer buffer, const uint64_t (*runs)[2], uint32_t n);
int vk_mem_gpu_kept(const VkMemSpan *sp, uint64_t size);    // as vk_mem_gpu_wrote, but whole pages stay in the mirror; 0: none did
int vk_mem_kept_overlaps(uint64_t addr, uint64_t size);     // a kept GPU write lies in the range
uint64_t vk_mem_mirror_gen(void);   // changes whenever a mirror is made or dropped, and with every submission
int vk_mem_shadow_on(void);         // shadow storage is in use (DKB_SHADOW)
void vk_mem_threads(void);         // the workers of sliced passes bind mirrors too (vk_exec.c), from now on
// The calling thread's vk_mem_count calls count nothing while on (the slices of a parallel pass, vk_exec.c par_record:
// the census is single-writer).
void vk_mem_count_quiet(int on);
// Uniform blocks as of the submit call (vk_usnap.c): vk_exec_record copies the uniform ranges a submission binds before
// it records, ubo bindings take the copy (0: not copied, bind memory), GPU writes of the replay drop the copies they touch.
void vk_usnap_begin(const uint64_t *handles, int n, uint64_t fence);
void vk_usnap_end(uint64_t fence);
int vk_usnap_find(uint64_t addr, uint64_t n, uint64_t align, VkDescriptorBufferInfo *out);
void vk_usnap_quiet(int on);   // the calling thread's finds are not counted while on (slices of a parallel pass)
// The number of drops made so far, and, on a recording thread, the drops its lookups follow: those numbered below upto
// (vk_usnap_drops() + 1 at a pass's start), 0 all.
uint64_t vk_usnap_drops(void);
void vk_usnap_view(uint64_t upto);
const void *vk_usnap_bytes(uint64_t addr, uint64_t n);   // the copy's bytes for the CPU; NULL: not copied or dropped
const void *vk_usnap_bytes_aligned(uint64_t addr, uint64_t n, uint64_t align);   // same, requiring arena offset % align == 0
// cached host copies for the next submissions: 1, of the c4 regions; 2, also of the blocks DKB_OBJMV reads (vk_usnap.c)
void vk_usnap_cpu_reads(int on);
int vk_usnap_covers(uint64_t addr, uint64_t n);   // a copy of this submission overlaps the range
void vk_usnap_drop(uint64_t addr, uint64_t n);   // the replay makes the GPU write [addr, addr+n) of guest memory
void vk_usnap_drop_many(const uint64_t (*r)[2], uint32_t n);   // vk_usnap_drop of each [r[i][0], r[i][1]), one lock
int vk_usnap_gpu_writing(uint64_t addr, uint64_t n);   // a noted GPU write not done yet overlaps the range
uint64_t vk_usnap_arena_bytes(void);                 // arenas created so far (all kept until shutdown)
uint64_t vk_usnap_gen(void);                      // changes whenever a binding may resolve differently
void vk_usnap_shutdown(void);                     // vk_exec_draw_shutdown: frees the arenas
void vk_mem_mirror_begin(void);
int vk_mem_mirror_end(VkCommandBuffer cb, uint64_t fence);
// DKB_WB_EARLY: the least KiB of noted GPU writes worth a held part's write-back (vk_mem_mirror_wb_held; 0: off).
int vk_mem_wb_early_min(void);
// The write-back tag of the calling thread's GPU writes from now on (vk_exec.c: the walk's place among held pass ends);
// returns the previous one. vk_mem_mirror_wb_held: once a held part is submitted, the writes tagged upto or lower go
// back from a command buffer of a write-back thread's, submitted after it.
uint32_t vk_mem_wb_tag(uint32_t tag);
void vk_mem_mirror_wb_held(uint64_t fence, uint32_t upto, uint64_t min_bytes);
int vk_mem_mirror_pending(void);
int vk_mem_mirror_pending_for(uint32_t upto);
void vk_mem_mirror_part_done(uint32_t upto);
void vk_mem_mirror_prologue(VkCommandBuffer cb, uint64_t fence, uint32_t upto);   // fence: the value of the part's submission
// Shadow storage (vk_memory.c): vk_sync.c calls vk_mem_shadow_sync right before each submit; the replay notes every GPU
// write into CPU-visible memory at record time (vk_mem_gpu_pending) and reports it at the fence with vk_gpu_written,
// which copies the bytes back into guest memory before telling the texture cache (vk_guest_written).
void vk_mem_shadow_sync(void);         // vk_mem_shadow_sync_pools, then vk_mem_shadow_sync_done
void vk_mem_shadow_sync_pools(void);   // the pools resolved, or queued for their mirror, since the last call take the
                                       // CPU's writes
void vk_mem_shadow_sync_done(void);    // the part these syncs precede is submitted next
void vk_mem_gpu_pending(uint64_t addr, uint64_t size);
void vk_gpu_written(uint64_t addr, uint64_t size);
// One range of a submission's GPU writes: {address, size, buffer the GPU wrote or VK_NULL_HANDLE}.
typedef struct { uint64_t addr, size; VkBuffer buf; } VkGpuWrite;
// As vk_gpu_written for a write into buffer buf (VK_NULL_HANDLE: unknown). When buf is the VRAM mirror of the range's
// pool, the mirror's next sync does not copy the pages in again while that write is their newest.
void vk_gpu_written_into(uint64_t addr, uint64_t size, VkBuffer buf);
// vk_gpu_written_into for the n ranges of one submission, in one pass. With the shadow storage: one lock hold, the pages
// made writable in runs before the copies, and the pending list searched once. Without it, the page stamps are taken in
// batches of ranges under one hold of the locks (DKB_STAMP_BATCH; 0: one vk_gpu_written_into per range).
void vk_gpu_written_many(const VkGpuWrite *w, int n);
// Or-ed into a range's size for vk_gpu_written_many: a storage buffer a shader wrote, which the game rarely reads on
// the CPU. With the lazy write-back on (vk_memory.c, DKB_WB_LAZY), such a range may be copied back at the first CPU
// access to its pages instead of at the fence.
#define VK_WB_LAZY (1ull << 63)
int vk_mem_mirror_probe(uint64_t addr);   // --probe-vkexec: the pool at addr gets its mirror as on a first buffer use;
                                          // 1 when it has one
// --probe-vkexec: whether a page the mirror's sync queues after a shadow sync took the pool's touch is in the shadow
// after the next shadow sync (1 or 0; -1 without shadow storage or a mirror). The caller submits afterwards.
int vk_mem_shadow_touch_probe(uint64_t addr);
void vk_mem_class_log(const VkPhysicalDeviceProperties *p, const VkPhysicalDeviceMemoryProperties *m);   // once
int vk_mem_class_of(uint64_t addr);               // VK_MCLS_* of the pool at addr (NONE when unbacked)
void vk_mem_census(uint64_t frame);               // at each present: pool census and traffic, logged at frame 1800 and,
                                                  // with DKB_TRACE=perf, every 1800 frames
// VRAM in use and its budget, summed over the DEVICE_LOCAL heaps. exact 1: VK_EXT_memory_budget (the whole process),
// 0: this allocator's own allocations against the heap sizes. 0 when unknown.
int vk_mem_vram(uint64_t *used, uint64_t *budget, int *exact);
// VRAM headroom (vk_headroom.c): the VMA callbacks that see new device memory, and the thread that allocates the next
// block of each memory type in use ahead of the render thread.
const VmaDeviceMemoryCallbacks *vk_headroom_callbacks(void);
void vk_headroom_start(void);
void vk_headroom_stop(void);   // before vmaDestroyAllocator
int vk_mem_resolve(uint64_t addr, uint64_t size, VkMemSpan *out);   // 1 when all of [addr, addr+size) is backed
// As vk_mem_resolve, and when the pool overlaps no other index entry sets [*lo_out, *hi_out) and *base_out so a caller
// scanning addresses in the same pool_gen can reuse the span without resolving each one; zeros them otherwise.
int vk_mem_resolve_range(uint64_t addr, uint64_t size, VkMemSpan *out,
                         uint64_t *lo_out, uint64_t *hi_out, uint64_t *base_out);
// Changes whenever vk_mem_resolve plus VK_MEM_USE may give another span for an address: a pool added, finalized or
// mapped, a mirror created, refused or forgotten, a submission started.
uint64_t vk_mem_gen(void);
// Changes whenever a GPU address may map to other storage (vk_mem_descriptor_key): a pool added, finalized or mapped.
// Not at a submission's start and not with the mirrors, which change buffer spans only.
uint64_t vk_mem_pool_gen(void);
// Page write generations over guest memory (mem_written_pages plus vk_guest_written). Returns 1 when a page of the
// range was written after generation `since`, 0 when not, -1 when the range is not write-watched (treat as written);
// *now is the generation to pass next time.
int vk_mem_changed(uint64_t addr, uint64_t size, uint32_t since, uint32_t *now);
// The same answer from per-epoch write-watch snapshots of 2 MiB regions: no system call once the regions were queried in
// this epoch (a guest submission). For checks that may see writes made during the epoch one epoch late.
int vk_mem_changed_snap(uint64_t addr, uint64_t size, uint32_t since, uint32_t epoch, uint32_t *now);
void vk_mem_snap_stats(uint64_t *checks, uint64_t *calls, uint64_t *untracked);   // since the last call

// Upload batch: one command buffer on gfx_queue that texture uploads and texel copies record into. begin/end bracket
// the recording (recursive lock); vk_staging (between them) returns a mapped host buffer that lives until the batch
// completes, or, with alloc non-NULL, until the caller's vmaDestroyBuffer after vk_upload_flush(1). The replay calls
// vk_upload_flush(0) before each submission that may read uploaded images; queue order and the batch's closing
// barrier make the uploads visible to it. Returns the batch sequence number; wait=1 blocks until it completed.
// DKB_FIX_ZERO (default 1): physical pools are zeroed once at creation and GPU-only images with memory of their own
// are cleared when created; 0 leaves both as the driver hands them out.
int vk_fix_zero(void);
VkCommandBuffer vk_upload_begin(void);
void vk_upload_end(void);
void *vk_staging(VkDeviceSize size, VkBuffer *buf, VmaAllocation *alloc);
uint64_t vk_upload_flush(int wait);
int vk_upload_done(uint64_t seq);                 // the upload batch seq (vk_upload_flush's value) has completed
void vk_upload_wait(uint64_t seq);                // waits for the batches up to seq, submitting it if open; not later ones
// The sequence number of the open upload batch, the value vk_upload_flush will return for it. Only between
// vk_upload_begin and vk_upload_end.
uint64_t vk_upload_seq(void);
// Upload batch figures since the previous call (the perf line): GPU time of the timed ones, batches submitted, time
// threads waited in vk_upload_flush(1), bytes of staging allocated.
void vk_upload_perf(uint64_t *gpu_ns, uint64_t *timed, uint64_t *batches, uint64_t *wait_ns, uint64_t *bytes);
// A timestamp query pool of `pairs` pairs on the graphics queue, or VK_NULL_HANDLE without 64-bit timestamps.
VkQueryPool vk_ts_pool(uint32_t pairs, float *period);
// Deferred destruction: freed once the upload batches recorded so far and the timeline value last noted have completed.
void vk_defer_image(VkImage img, VmaAllocation alloc);   // alloc NULL: vkDestroyImage only
void vk_defer_view(VkImageView view);
void vk_exec_image_gone(VkImage image);   // destroy_tex, texture lock held: the replay's views of image go with it
void vk_defer_buffer(VkBuffer buf, VmaAllocation alloc);
// ---- ASTC (vk_astc.c). DKB_ASTC = auto | gpu | native | cpu | check; see vk_astc.c.
enum { VK_ASTC_CPU, VK_ASTC_GPU, VK_ASTC_NATIVE, VK_ASTC_CHECK };
int vk_astc_mode(void);                 // decided once per device (logged); VK_ASTC_CPU before vk_init
int vk_astc_native(VkFormat astc_fmt);  // 1: images of this ASTC format are created as such and get the raw blocks
int vk_astc_gpu(void);                  // 1: ASTC images decoded to RGBA8 by the compute decoder (vk_astc_record)
int vk_astc_bc(void);                   // 1: those images are BC3 instead, encoded after the decode (DKB_ASTC_BC=1)
// 1: with vk_astc_bc, an image whose blocks are all opaque may be BC1 (vk_astc_record bc 2; DKB_ASTC_BC1=0: off)
int vk_astc_bc1(void);
// One image region decoded from raw blocks: tight rows of 16-byte blocks at byte src of the source buffer (slices one
// after the other), w x h texels and slices deep, written at offset of level / layer.
typedef struct { VkDeviceSize src; uint32_t w, h, slices, level, layer; VkOffset3D offset; } VkAstcRegion;
// Records into cb, the open upload batch (between vk_upload_begin and vk_upload_end): src (TRANSFER_SRC, src_size
// bytes of blocks) goes to a device-local scratch buffer, a dispatch per region decodes it, and the texels are copied
// into img (VK_IMAGE_LAYOUT_GENERAL). The caller records its usual barriers around an image copy before and after the
// call. readback (optional, host-visible, TRANSFER_DST): also gets the decoded texels, the regions one after the other.
// bc: img is BC3 (TexVkFormat.astc_bc); the texels are encoded to BC3 blocks before the copy, and readback is ignored.
// 0 when the decoder is unavailable or the scratch buffer cannot be allocated (nothing recorded).
int vk_astc_record(VkCommandBuffer cb, VkBuffer src, VkDeviceSize src_size, const VkAstcRegion *rg, int n, uint32_t bw,
                   uint32_t bh, int srgb, int bc, VkImage img, VkImageAspectFlags aspect, VkBuffer readback);
void vk_astc_stats(uint64_t *dispatches, uint64_t *texels);   // since start
// DKB_ASTC_TIME=1: GPU timestamps around each vk_astc_record's dispatches (logged per footprint and the largest one)
void vk_astc_time_enable(int on);
int vk_astc_time_get(uint32_t bw, uint32_t bh, uint64_t *texels, uint64_t *calls, double *us);   // totals so far
void vk_astc_time_summary(void);        // logs the totals
// Before the Vulkan instance of the game exists: the largest device-local heap (MiB) of the best GPU (the discrete one,
// else an integrated one; DKB_GPU_INDEX picks), whether it is integrated and whether it is NVIDIA's. Makes and drops
// an instance of its own. 0 when no GPU answers (vk_device.c).
int vk_hw_probe(unsigned *vram_mib, int *integrated, int *nvidia);
void vk_astc_release(void);             // vk_device.c, before the device goes: frees the decoder's objects
// Protect objects retired from here on until this timeline value completes. Announce before recording their users;
// this is a destruction frontier, not a report that the value was submitted or issued.
void vk_mem_protect_until(uint64_t timeline_value);
void vk_mem_collect(void);                         // frees what has completed
void vk_mem_pressure_check(void);                  // Linux memory pressure, at most once a second (vk_mem_pressure.c)
void vk_mem_trim_after(const char *what);          // gives the heap's freed pages back after a precompile (Linux)
typedef struct { uint64_t imported_pools, physical_pools, virtual_pools, import_failures, upload_batches; } VkMemStats;
void vk_mem_stats(VkMemStats *s);
void vk_mem_gpu_summary(char *out, size_t n);      // "; gpu: ..." for mem_commit_report: VMA, mirrors, staging, usnap
void vk_mem_shutdown(void);                        // before vk_shutdown: waits idle, frees every memory and texture object

// Textures. Images are keyed by storage GPU address plus descriptor and stay in VK_IMAGE_LAYOUT_GENERAL. A mirrored
// texture (CPU-written pool storage, MNG tex_mirrored) is uploaded on first use and again when its storage pages were
// written; once the GPU wrote it (vk_texture_gpu_written) the image is its content. A returned pointer stays valid
// until the next call that may drop textures (release, pool fini); copy what outlives that.
typedef struct {
    VkImage image;
    VkFormat format;               // after the fallbacks of tex_vk_format (ASTC -> RGBA8, RGB -> RGBA)
    VkImageType type;
    VkImageViewType view_type;     // view of the whole image
    VkImageAspectFlags aspect;
    VkImageUsageFlags usage;
    uint32_t width, height, depth, levels, layers, samples;
    uint64_t addr;                 // storage GPU address
    uint8_t alpha_one;             // X format: sample alpha as 1 through the view swizzle
    uint8_t chan[4];               // TexVkFormat.chan: component order of a stand-in format, applied by the view swizzle
    uint8_t mirrored, gpu_owned;
    uint8_t bound;                 // aliases physical-pool memory (physical and virtual pools)
    uint8_t block_views;           // BC image that renders through uncompressed views of its blocks (BLOCK_TEXEL_VIEW_
                                   // COMPATIBLE + EXTENDED_USAGE: only those views may use COLOR_ATTACHMENT)
    uint8_t swz[4];               // NVN texture swizzle selectors (nvnTextureBuilderSetSwizzle); a view swizzle replaces them
    uint8_t fb_usage;              // created with ATTACHMENT_FEEDBACK_LOOP usage (VK_FEEDBACK_LAYOUT, attachable images)
    uint8_t fb_learned;            // a draw sampled it while it was a written attachment of the open pass: its passes
                                   // attach it in ATTACHMENT_FEEDBACK_LOOP_OPTIMAL_EXT (vk_exec.c vk_exec_pass_begin).
                                   // Read and set through vk_tex_fb_learned and vk_tex_fb_learn
} VkTexImage;
// vk_astc_bc1.c: the ASTC textures kept as BC (DKB_ASTC_BC) and the format their images are in (astc_bc 1 = BC3,
// 2 = BC1). kinds: whether an upload counts the kinds of the blocks it writes. scan: the count of them, stopping at
// the first block that may carry alpha. choice: what the count says about an entry's image. bc3: the BC1 -> BC3
// change a write into a BC1 image needs. Each takes what it needs from the entry and puts what it changes back:
// the new memory through io_alloc, the new format through out_format, the kind the entry is kept in through
// io_bc, the "stay as it is for good" flag through io_settled; the image itself and its format go to img->image
// and img->format. Each returns 1 when the caller may go on with the image and 0 when it could not be made again:
// not a 2D single-sample one, one bound into pool memory, one with no memory of its own, or no memory for the new
// image. A new image holds nothing and is in VK_IMAGE_LAYOUT_UNDEFINED: its owner transitions it, uploads every
// level and layer into it and bumps the generation the descriptor memos look it up by.
int vk_astc_bc_kinds(int agpu, uint8_t astc_bc, const VkTexImage *img, VmaAllocation alloc,
                     VmaAllocation bound_to, uint8_t bc_settled);
void vk_astc_bc_scan(AstcOpaqueScan *s, const uint8_t *p, uint64_t n);
int vk_astc_bc_choice(VkTexImage *img, VkImageCreateFlags flags, VkImageUsageFlags usage, int srgb,
                      const AstcOpaqueScan *s, VmaAllocation *io_alloc, VkFormat *out_format, uint8_t *io_bc,
                      uint8_t *io_settled);
int vk_astc_bc3(VkTexImage *img, VkImageCreateFlags flags, VkImageUsageFlags usage, int srgb,
                VmaAllocation *io_alloc, VkFormat *out_format, uint8_t *io_bc, uint8_t *io_settled);
// fb_learned is set by the replay thread (vk_exec_draw.c feedback_prepare) while the helper threads (vk_spec.h) read
// it for the draws they translate and the passes they begin, so it is loaded and stored atomically. A helper part that
// read it before the store is dropped: the store is followed by vk_spec_world_changed.
static inline int vk_tex_fb_learned(const VkTexImage *img) { return __atomic_load_n(&img->fb_learned, __ATOMIC_ACQUIRE); }
static inline void vk_tex_fb_learn(VkTexImage *img) { __atomic_store_n(&img->fb_learned, 1, __ATOMIC_RELEASE); }
// The walk with a pass end held back (vk_exec.c par_defer) waits here for the held slices before it changes something
// they read outside the texture cache's own calls (a learned feedback target, a new mirror); a texture lock it holds
// is let go for the wait (vk_texture.c hold_barrier). Any other thread, or no held slice left: returns at once.
void vk_texture_hold_barrier(void);
const VkTexImage *vk_texture_get(const tex_t *t);   // created and made current; NULL for BUFFER or unmapped formats
const VkTexImage *vk_texture_get_target(const tex_t *t);   // vk_texture_get for a render target (resolve_target)
uint64_t vk_texture_takebacks(void);                // non-waiting takebacks so far (for vk_texture_view)
void vk_texture_view(uint64_t upto);                // held slice: hide takebacks with live_seq >= upto; 0 sees all
int vk_texture_view_active(void);                   // 1 on a held slice thread with a non-zero view cutoff
// An ASTC image kept as BC1 made BC3 again and uploaded whole, before texels that may carry alpha are written into it
// (vk_exec_xfer.c's copies into a decoded ASTC image, WriteTexels). Any other image is left as it is. 1 when the image
// is BC3 and the copy may go on; 0 when it is a BC1 image whose remake failed, or there is no image at all, since a
// BC1 block is 8 bytes and holds no alpha for the copy's texels.
int vk_texture_astc_bc3(const VkTexImage *img);
// A texture slot; a slot whose texture was finalized follows the live texture at the same storage (hle_nvn.c).
const VkTexImage *vk_texture_by_id(const dpool_ref *pool, int id, view_t *view, int *has_view);
// The replay looks up many slots per draw: it takes the texture lock once around them (vk_texture_lock) and uses the
// _locked lookups; vk_texture_slots_gen changes whenever a slot may resolve to another image or view.
void vk_texture_lock(void);
void vk_texture_unlock(void);
const VkTexImage *vk_texture_by_id_locked(const dpool_ref *pool, int id, view_t *view, int *has_view);
const VkTexImage *vk_texture_peek_by_id_locked(const dpool_ref *pool, int id, view_t *view, int *has_view, int *target);
VkSampler vk_sampler_by_id_locked(const dpool_ref *pool, int id);
// The slot's sampler with nearest filtering and no anisotropy: a depth texture read without a compare lands on one texel
// on the Switch although the game binds a linear sampler, and MacNativeGames samples it the same way. VK_NULL_HANDLE
// for an empty slot.
VkSampler vk_sampler_point_by_id_locked(const dpool_ref *pool, int id);
uint32_t vk_texture_slots_gen(void);
// What vk_texture_by_id(id) returns can change only when this does: the slot is registered again, or a texture entry at
// its storage address is created, dropped, released or taken back into use. Unlocked; read it before the lookup it
// guards (a lookup may create an entry). 0 when the slot was never registered: nothing is kept under 0.
uint64_t vk_texture_slot_token(const dpool_ref *pool, int id);
// What a token was read from, so that it can be checked again without the texture lock: vk_texture_slot_token_again
// gives the slot's token while it was not registered again or retired since (the address generation read anew), else 0.
typedef struct { uint32_t serial, ridx, rgen, aidx, valid; } VkSlotStamp;
uint64_t vk_texture_slot_token_stamped(const dpool_ref *pool, int id, VkSlotStamp *st);
uint64_t vk_texture_slot_token_again(const VkSlotStamp *st);
uint32_t vk_sampler_gen(void);                      // changes whenever a sampler slot is registered
// Whether the registration with this serial (a token's high half) had its once-a-submission storage check in submission
// epoch (vk_texture_epoch), so that vk_texture_by_id_locked has nothing left to do for it while its token holds.
// Unlocked; 0 may also mean the answer was overwritten by another registration's.
int vk_texture_slot_checked(uint32_t serial, uint32_t epoch);
void vk_texture_gpu_written(const tex_t *t);        // rendered or copied into by the GPU: no re-upload from storage
// The same for a part the helper thread recorded (vk_spec.h): _ready asks, on the helper, whether the marking can wait
// until the replay thread takes the part; _late does it then, and only for an entry that is still GPU-owned.
int vk_texture_gpu_written_ready(const tex_t *t);
void vk_texture_gpu_written_late(const tex_t *t);
void vk_texture_storage_bound_locked(const VkTexImage *img);   // bound as a storage image in the recording submission
uint64_t vk_texture_last_write(const tex_t *t);    // timeline value of the newest submission recorded to write it; 0: none
size_t vk_texture_texel_span(const tex_t *t, const view_t *v, const NVNcopyRegion *r, uint64_t row, uint64_t img);   // bytes ReadTexels spans; 0 for a bad region
int vk_texture_small_dirty(void);                   // a small mirrored target holds GPU texels its storage lacks
void vk_texture_write_back_small(uint64_t fence);   // writes those rendered by work up to fence back to storage
void vk_texture_debug(const VkTexImage *img, uint32_t *uploads, int *last_change, int *pages_written);   // vk_dump
int vk_texture_slot_swz(const dpool_ref *pool, int id, uint8_t swz[4]);
int vk_texture_read_image(const tex_t *t, const view_t *v, const NVNcopyRegion *r, uint8_t *dst, uint64_t row,
                          uint64_t img);            // always from the image (GPU copy, waited for); 0 on failure
int vk_texture_cpu_stale(uint64_t addr, uint64_t size);    // a GPU-written mirrored texture there has stale storage
uint64_t vk_texture_dirty_fence(uint64_t addr, uint64_t size);   // newest recorded writer of such a texture; 0: none
void vk_texture_write_back(uint64_t addr, uint64_t size);   // writes those images back into their storage (waits)
// The replay's deferred-read write-back (DKB_WB_ASYNC, default on): copies recorded and submitted without waiting,
// written to the storage by a later vk_texture_wb_poll once they completed. DKB_WB_ASYNC=0: vk_texture_write_back.
void vk_texture_write_back_async(uint64_t addr, uint64_t size);
int vk_texture_wb_async_on(void);                   // DKB_WB_ASYNC: vk_texture_write_back_async does not wait
void vk_texture_wb_poll(void);                      // finishes the asynchronous write-backs whose copies completed
// The submitting thread, once the guest submission of value fence is on the queue: queues the copies of the targets it
// rendered that waited reads hit lately, behind it (DKB_WB_AHEAD).
void vk_texture_copy_ahead(uint64_t fence);
void vk_texture_range_gone(uint64_t lo, uint64_t size, VmaAllocation alloc);   // vk_pool_fini: drop the images there
void vk_texture_stats(uint64_t *images, uint64_t *uploads, uint64_t *reuploads);
// Entries now, live and released (TextureFinalize, kept until sweep_released), with the bytes of their own memory
// (images not bound into pool memory).
typedef struct { uint64_t live, released, own_live, own_released, bytes_live, bytes_released; } VkTexCensus;
void vk_texture_census(VkTexCensus *s);
void vk_texture_shutdown(void);                     // vk_mem_shutdown calls it
void vk_texture_new_submit(void);                   // a queue submit starts: draw bindings check storage again
uint32_t vk_texture_epoch(void);                    // the write-watch snapshot epoch vk_texture_new_submit started
VkSampler vk_sampler_by_id(const dpool_ref *pool, int id);
VkSampler vk_sampler_for(const samp_par *s);        // cached by content
int vk_sampler_params(const dpool_ref *pool, int id, samp_par *out);
// DLSS in place of the game's upscaler (vk_dlss.c, upscaler = dlss, experimental, NVIDIA on Windows). vk_dlss_wanted:
// the setting asks for it and nothing has failed yet. vk_dlss_instance_exts / vk_dlss_device_exts: the extensions NVIDIA
// NGX asks for (at most max into out; the instance call loads the NGX core first). vk_dlss_record: DLSS of in (sampled,
// GENERAL) into out (storage, GENERAL), recorded into cb, the replay's command buffer, behind the caller's full barrier;
// fence is the value its submission signals. 1 = recorded (the caller forgets the bound state and puts a full barrier
// after it); 0 = nothing recorded, the game's upscaler runs (after a failure for the rest of the run); -1 = NGX failed
// after it may have recorded its own binds: the caller forgets the bound state and binds again before the game's one.
int vk_dlss_wanted(void);
int vk_dlss_instance_exts(const char **out, int max);
int vk_dlss_device_exts(const char **out, int max);
int vk_dlss_record(VkCommandBuffer cb, uint64_t fence, const VkTexImage *in, const VkTexImage *out);
int vk_dlss_warm(VkCommandBuffer cb, uint64_t fence);   // once, at the first compute dispatch: NGX and the model
                                                      // load; 1 when it recorded into cb (rebind after it)
void vk_dlss_release(void);   // device idle, before it goes away

// The inputs both temporal upscalers take, DLSS above and FSR 3.1 below (vk_dlss.c): the scene's jitter, depth and camera
// motion vectors, made from what the replay noted at the scene's draws. vk_temporal_inputs fills t for one frame of
// inputs w x h upscaled to ow x oh and records the vector pass into cb; fresh: the upscaler has no history. 1 = filled
// in, 0 = the vector image could not be made. temporal: a scene was noted at the input size (otherwise no depth, zero
// vectors, reset). reset: the history is not to be used. depth is a sampled view in GENERAL; mv holds the motion in
// render pixels (previous position minus this one, jitter taken off); proj is the scene's projection, row-major, as the
// game fills it. vk_temporal_done after the evaluation moves the jitter and the camera on to the next frame.
typedef struct {
    int temporal, reset;
    float jx, jy;                 // pixels, the viewport offset the scene was drawn with
    uint32_t phases;              // the jitter sequence's length
    VkImageView depth, mv;
    VkImage depth_image, mv_image;
    VkFormat depth_format;
    uint32_t depth_level, depth_layer;
    float proj[16];
    double vp[16];                // for vk_temporal_done
    float view[12];               // the rows of the scene's view matrix [R | t]
    double to_prev[16];           // this frame's clip space to the last one's, row-major; meaningful when reset is 0
} VkTemporalIn;
int vk_temporal_inputs(VkCommandBuffer cb, uint32_t w, uint32_t h, uint32_t ow, uint32_t oh, int fresh, VkTemporalIn *t);
void vk_temporal_done(const VkTemporalIn *t, uint32_t w, uint32_t h, uint32_t ow);
// The reactive mask for FSR 3.1 (vk_reactive.c, reactive_mask = on|view|ab, off by default, #580): where this
// frame's picture does not match the last frame's at the place the camera-only vectors point to, something moved on
// its own. vk_reactive_mode: 0 off, 1 on, 2 view (read once a frame; ab is 1 in the B blocks of DKB_AB, else 0).
// vk_reactive_record: the mask of this frame's colour (a sampled view of w x h in GENERAL, of format color_format) and
// inputs t (after vk_temporal_inputs, with t->temporal set), recorded into cb; fence is the value its submission
// signals. The mask's view (R8 UNORM, w x h, GENERAL, 0 to 1), or NULL when the setting is off or the pass could not be
// made (nothing recorded then; with the setting itself off, the images go). Called at every FSR 3.1 evaluation, with
// the mask off too. vk_reactive_show (view): the picture (a sampled view of ow x oh) in grey with the last recorded
// mask over it in red into out (a storage view). vk_reactive_idle_release: the images go (FSR 3.1 let its own go, or no
// temporal upscaler is chosen), the log line naming why with what ("FSR 3.1 not used" or "no upscaler chosen") and the
// frame count; vk_reactive_release: everything, device idle.
int vk_reactive_mode(void);
VkImageView vk_reactive_record(VkCommandBuffer cb, uint64_t fence, VkImageView color, VkFormat color_format,
                               const VkTemporalIn *t, uint32_t w, uint32_t h);
void vk_reactive_show(VkCommandBuffer cb, VkImageView picture, VkImageView out, uint32_t ow, uint32_t oh);
void vk_reactive_idle_release(const char *what);
void vk_reactive_release(void);
// AMD FSR 3.1 frame interpolation (vk_fsr3fi.c, frame_gen_by = fsr3), over the inputs above. vk_fsr3fi_wanted: the
// setting asks for it and the device can run it. vk_fsr3fi_note: vk_temporal_done's hand-over of this frame's inputs
// (w x h: the render size) for the frame's present. vk_fsr3fi_take: the inputs noted since the last take, once
// (vk_backend.c present_image, on the thread that recorded the frame); 0 when none. vk_fsr3fi_generate: records the
// frame between `previous` and `color` (sampled views of width x height images in GENERAL) into `out` (a storage and
// sampled view, 8-bit UNORM, GENERAL), on a command buffer whose earlier use is done; hudless and hudless_previous: the
// same two frames before the game's HUD was drawn, in the same size, or NULL for none; 1 when it made it, 0 when it did
// not (not wanted, no inputs, a reset), which leaves the frame to the caller. vk_fsr3fi_note_picture: after a temporal
// upscaler (vk_fsr3.c, vk_fsr4.c, vk_dlss.c) wrote the game's upscale output `out` and called vk_temporal_done: with
// frame_gen_by = fsr3 at 2x, records a copy of it into cb, before the game draws its HUD into that image, and notes the
// copy with this frame's inputs (VkFiInputs.picture). vk_fsr3_camera_factors (vk_fsr3.c): the camera factors of a
// projection for the passes, 0 for one they cannot use.
int vk_fsr3fi_wanted(void);
void vk_fsr3fi_note(const VkTemporalIn *t, uint32_t w, uint32_t h);
int vk_fsr3fi_take(VkFiInputs *out);
int vk_fsr3fi_generate(VkCommandBuffer cb, const VkFiInputs *in, VkImageView color, VkImageView previous,
                       VkImageView hudless, VkImageView hudless_previous, VkImageView out, uint32_t width,
                       uint32_t height);
void vk_fsr3fi_note_picture(VkCommandBuffer cb, const VkTexImage *out);
void vk_fsr3fi_release(void);   // device idle, before it goes away
int vk_fsr3_camera_factors(const float p[16], float f[4]);

// FSR 3.1 in place of the game's upscaler (vk_fsr3.c, upscaler = fsr3), over the inputs above. vk_fsr3_wanted: the
// setting asks for it (read once a frame) and nothing has failed. vk_fsr3_record is vk_dlss_record's counterpart with
// the same results: 1 = recorded (the caller forgets the bound state and puts a full barrier after it), 0 = nothing
// recorded, the game's upscaler runs (no scene at the input size, an unsupported size or GPU), -1 = it failed after
// recording some of its work. vk_fsr3_release: device idle, before it goes away (logs the summary).
int vk_fsr3_wanted(void);
int vk_fsr3_record(VkCommandBuffer cb, uint64_t fence, const VkTexImage *in, const VkTexImage *out);
void vk_fsr3_release(void);
// The output pass of vk_fsr3.c, which upscaler = fsr4 (vk_fsr4.c) shares so both end the same way. vk_fsr3_io_init:
// makes it (1 when it can be used; 0 without push descriptors or when it cannot be made). vk_fsr3_io_out: the
// upscaler's picture src (sampled view of an image in GENERAL, the output size) into the game's output image, ov (a
// storage view).
int vk_fsr3_io_init(void);
void vk_fsr3_io_out(VkCommandBuffer cb, VkImageView src, VkImageView ov, uint32_t ow, uint32_t oh);
// FSR 4 through AMD's own library (vk_fsr4.c, upscaler = fsr4: the DLLs on Windows, a Vulkan FSR 4 build on Linux),
// over the same inputs. vk_fsr4_wanted: the setting asks for it, the library and a 4.x provider are there and nothing
// has failed; when not, upscaler = fsr4 runs vk_fsr3.c instead (vk_fsr3_wanted). vk_fsr4_record and vk_fsr4_release as
// the FSR 3.1 ones. vk_fsr4_wants_descriptor_buffer: before the device is made, whether VK_EXT_descriptor_buffer should
// be enabled for the library (Linux, upscaler = fsr4 at the start, the library found); vk_fsr4_descriptor_buffer:
// whether it was. vk_fsr4_linear_derivatives reports whether the Linux device enabled linear compute derivatives.
int vk_fsr4_wanted(void);
int vk_fsr4_record(VkCommandBuffer cb, uint64_t fence, const VkTexImage *in, const VkTexImage *out);
int vk_fsr4_wants_descriptor_buffer(void);
void vk_fsr4_descriptor_buffer(int enabled);
#ifdef __linux__
void vk_fsr4_linear_derivatives(int enabled);
#endif
void vk_fsr4_release(void);
// An upscaler the setting no longer chooses gives back what it holds (temporal_idle.h for the rule).
// vk_temporal_idle_tick (vk_dlss.c) asks once per presented frame, on the replay thread, from op_dispatch; fence is
// the submission being recorded, which everything that may still use the released objects was recorded in or before.
// xxx_holding: there is something to give back. xxx_idle_release: gives it back once the GPU is done with it
// (vk_defer_*, or the fence), and does nothing while the upscaler is chosen again. The next evaluation makes it again.
// FSR 4's has only its context (its images are the temporal inputs of vk_dlss.c, which the tick frees once no temporal
// upscaler is chosen).
void vk_temporal_idle_tick(uint64_t fence);
int vk_fsr3_holding(void);
void vk_fsr3_idle_release(void);
int vk_fsr4_holding(void);
void vk_fsr4_idle_release(uint64_t fence);
// An FSR upscaler (3.1 or 4) is chosen: the scene's draws are jittered and noted for it.
static inline int vk_fsr_wanted(void) { return vk_fsr3_wanted() || vk_fsr4_wanted(); }
// Any temporal upscaler is chosen.
static inline int vk_temporal_wanted(void) { return vk_dlss_wanted() || vk_fsr_wanted(); }

// ---- submission, synchronisation, completion (vk_sync.c, vk_backend.c)
// Fence values are ctx->timeline values: each submission signals the next one, in submit order. A value counts as done
// once the GPU reached it and the completion thread ran its side effects. Guest or host threads.
void vk_sync_start(void);                  // vk_init (fatal without a device) and the completion thread; idempotent
uint64_t vk_sync_submit_guest(const uint64_t *handles, int n, uint64_t submitted_ticks);
uint64_t vk_sync_submit(const uint64_t *handles, int n, uint64_t submitted_ticks); // immutable front-end entry tick
uint64_t vk_sync_reserve(void);            // asynchronous replay: the value the next queued submission signals
int vk_sync_fence_wait(uint64_t value, uint64_t timeout_ns);   // 1 when done; 0 on timeout or a value never submitted
uint64_t vk_sync_fence_done(void);         // highest done value
uint64_t vk_sync_issued(void);             // newest submitted value (the one being recorded is this + 1)
// vkQueueSubmit2 on the graphics queue under vk_queue_lock; a call over 10 ms is logged with value, the timeline value
// the part belongs to. vk_sync.c and the recorder thread (vk_rec.c) submit their parts through it.
VkResult vk_sync_queue_submit(const VkSubmitInfo2 *si, VkFence fence, uint64_t value);
void vk_sync_finish(void);                 // every submitted value done
void vk_sync_shutdown(void);               // finish, stop the completion thread, free the command buffers
// The op-stream replay (vk_exec.c): records the command handles of one submission into cb, which the caller has
// begun and ends. fence is the value this submission will signal. Returns the number of commands recorded into the
// command buffer it holds at the end (0: that one stays empty and is not submitted). A weak vk_sync.c version accepts
// empty streams only.
int vk_exec_record(VkCommandBuffer cb, const uint64_t *handles, int n, uint64_t fence, uint64_t submitted_ticks);
// Record internal GPU work through the same submission and completion lifetime as NVN command handles. CPU
// recording is synchronous. Only the queue owner or an exclusively drained/idle backend may call it, without
// simultaneous producers. Preserve queued-fence order; never nest submission or replay inside the callback.
typedef int (*VkSyncRecordFn)(VkCommandBuffer cb, uint64_t fence, uint64_t submitted_ticks, void *context);
uint64_t vk_sync_submit_record(VkSyncRecordFn record, void *context, uint64_t submitted_ticks);
// Inside vk_exec_record, outside a render pass: ends the command buffer recorded so far, submits it (after the upload
// batch) without a signal, and returns a new begun one for the rest of the submission. The submission's timeline value
// is signalled by its last part, whose signal covers every earlier part in submission order.
VkCommandBuffer vk_sync_split(void);
// Inside vk_exec_record, right after vk_sync_split: submits cb, a finished command buffer the helper thread recorded
// (vk_spec.h), as the next part of the submission, after the upload batch and the mirror copies it needs. No signal.
void vk_sync_split_insert(VkCommandBuffer cb);
// Submit the recorded prefix and wait for its dedicated fence, without advancing the full submission's timeline.
// Replay thread, outside a render pass. Returns a fresh recording command buffer; old resources keep their lifetime.
VkCommandBuffer vk_sync_split_wait(void);
// A split whose part cannot go to the queue yet (vk_exec.c par_defer: the end of a sliced pass whose slices are still
// being recorded): the recorder finishes the part's queued calls and the part stays open, and a new begun one is
// returned for the rest of the submission. Up to 8 parts may be held. vk_sync_split_finish then has tail make the
// held-back calls into the oldest held part on the calling thread, ends it and submits it ahead of every later part:
// the replay finishes every held part before any other split and before its submission ends, and does nothing in
// between that needs a held part on the GPU.
VkCommandBuffer vk_sync_split_defer(uint32_t wb_tag);
void vk_sync_split_finish(void (*tail)(VkCommandBuffer cb, void *arg), void *arg);
// DKB_TRACE=perf: the replay notes each draw or dispatch of the part being timed (kind 0 draw, 1 indirect draw, 2
// dispatch, 3 indirect dispatch; a, b: the NVN 2 names of its vertex and fragment stages, or its compute stage and 0;
// work: vertices x instances or groups, 0 when indirect), so a slow part can name its work. vk_sync_noting: 1 while
// the part is timed. vk_sync_note_args: the indirect draw just noted takes its VkDrawIndexedIndirectCommand from this
// host address (an imported pool); a slow part reads them back once the GPU is done with it. vk_sync_note_write: a
// stage named `stage` stores into [addr, addr+size) of guest memory, so a slow part can tell which shader of the part
// wrote its largest indirect draw's arguments.
int vk_sync_noting(void);
void vk_sync_mark(VkCommandBuffer cb, uint64_t key);   // DKB_PASS_GPU: a timestamp at a pass edge (vk_sync.c)
void vk_sync_note(int kind, uint64_t a, uint64_t b, uint64_t work);
void vk_sync_note_args(uint64_t addr);
void vk_sync_note_write(uint64_t addr, uint64_t size, uint64_t stage);
// A slice of a sliced pass notes into its own note, not the part's, which the replay thread keeps recording meanwhile.
// vk_sync_slice_note_begin(on), on the thread that records the slice: from here to vk_sync_slice_note_end, this
// thread's notes go to the note it returns (NULL, and nothing noted, when !on: the pass's part is untimed). The replay
// thread passes each to vk_sync_note_merge in slice order, which adds it to the part that executes the slices (the
// oldest held part when held_front, else the part being recorded) and frees it.
typedef struct VkSyncNote VkSyncNote;
VkSyncNote *vk_sync_slice_note_begin(int on);
void vk_sync_slice_note_end(void);
void vk_sync_note_merge(VkSyncNote *n, int held_front);
// Runs fn(arg) on the completion thread once fence is done on the GPU (event writes, counter reports, sync state).
// Callbacks run in the order they were added, after those of earlier values; a value already done runs at once there.
void vk_completion_add(uint64_t fence, void (*fn)(void *), void *arg);
// gfx_vulkan_backend (vk_backend.c): presents go to a present thread and run after the submissions made before them.
void rdoc_init(void);                     // runtime/rdoc.c: DKB_RDOC debug capture; before vkCreateInstance
int rdoc_active(void);
void rdoc_after_present(uint64_t frame);
void vk_present_drain(void);               // returns once every queued present was submitted to gfx_queue
int vk_replay_async(void);                 // DKB_REPLAY_ASYNC (default 0): submissions replay on the replay thread
void vk_program_release(const prog_t *p);  // GfxBackend.program_release: vk_pipeline.c; weak no-op in vk_backend.c
void vk_backend_shutdown(void);            // presents, vk_sync_shutdown, vk_spec_shutdown, vk_mem_shutdown, vk_shutdown in that order

// ---- pipelines (vk_pipeline.c)
// Binding model (comment block at the top of vk_pipeline.c): one descriptor set, set 0, per pipeline. Binding 0 is
// Ryujinx's support buffer (a uniform buffer every stage shares); the vertex stage keeps its own bindings, the fragment
// stage's follow them (its SPIR-V is renumbered). Set 0 is a push-descriptor set unless the pipeline needs more than
// maxPushDescriptors (32 here) descriptors; VkPipeInfo.bindings says what goes where. No push constants.
// Everything a graphics pipeline depends on, as the op stream carries it. Fields covered by dynamic state are read by
// vk_pipeline_set_dynamic only and left out of the pipeline key.
typedef struct VkPipeState {
    const GfxShader *vs, *fs;              // gfx_shader_get results; fs NULL: no fragment stage (depth only)
    int32_t color_fmt[8];                  // NVNformat of colour target i (OP_SET_RT), 0 none
    int32_t depth_fmt;                     // NVNformat of the depth/stencil target, 0 none
    uint8_t samples;                       // sample count of the targets; 0 or 1 single-sampled
    uint8_t prim;                          // NVN_DRAW_PRIMITIVE_* of the draw
    uint8_t depth_minus_w;                 // nvn_depth_minus_w(): clip-space depth is -w..w
    uint8_t depth_clamp, raster_discard;   // OP_DEPTH_CLAMP, OP_RASTER_DISCARD
    uint8_t y_flip;                        // the replay's viewports have negative heights (upper-left origin): the
                                           // front face is not mirrored
    uint8_t prim_restart;                  // the draw's indices restart its strip or fan at the all-ones value
                                           // (OP_PRIM_RESTART, set by op_draw_idx); dynamic state only
    uint8_t feedback;                      // the fragment shader samples an attachment of the pass in the feedback
                                           // layout: 1 colour, 2 depth/stencil (VK_PIPELINE_CREATE_*_FEEDBACK_LOOP_BIT_EXT)
    blend_st blend[8];                    // OP_BIND_STATE kind 0, indexed by blend_st.target
    color_st color;                        // kinds 1-5
    chmask_st chmask;
    ms_st ms;
    poly_st poly;
    ds_st ds;
    uint32_t vattr[16];                    // OP_BIND_VATTR: va_st words; attribute i feeds vertex shader Location i
    vs_st vstream[16];                     // OP_BIND_VSTREAM
    // Keep the legacy fields above byte-for-byte stable for pipeline-key records.
    const GfxShader *gs;                   // experimental ordinary GS; NULL keeps the existing VS/FS paths
    float alpha_ref;                       // OP_BIND_STATE kind 7: reference of color.alpha_func's test. After gs, so not in
                                           // the pipeline-key records: a prebuilt alpha-test pipeline has reference 0 and
                                           // goes unused, and the draw builds its own
} VkPipeState;
void vk_pipe_state_defaults(VkPipeState *s);   // NVN defaults of every state object (shaders and formats left 0)
enum { VK_PIPE_SUPPORT = GFX_RES_KINDS };      // VkPipeBinding.kind of the support buffer
#define VK_PIPE_ZERO_BINDING 16                // vertex binding of shader inputs without an attribute: bind a zeroed
                                               // buffer of at least 16 bytes there (stride 0)
typedef struct {
    uint16_t binding;                      // in its set
    uint8_t stage;                         // GFX_STAGE_* that declared it (support buffer: the first stage)
    uint8_t kind;                          // GFX_RES_* or VK_PIPE_SUPPORT
    VkDescriptorType type;
    uint16_t count;
    VkShaderStageFlags stages;
    const GfxShaderRes *res;               // the stage's reflection entry; NULL for the support buffer
    uint8_t set;                           // descriptor set: 0, or 1 for the fragment stage with independent layouts
} VkPipeBinding;
typedef struct {
    VkPipeline pipeline;                   // VK_NULL_HANDLE when creation failed
    VkPipelineLayout layout;
    VkDescriptorSetLayout set_layout;      // set 0
    int push;                              // 1: write set 0 with vkCmdPushDescriptorSetKHR; 0: allocate and bind a set
    VkPipelineBindPoint bind_point;
    uint32_t n_bindings;
    const VkPipeBinding *bindings;
    uint32_t vs_inputs;                    // Locations the vertex shader reads
    // Independent layouts (vk_caps.gpl): set 0 holds the vertex stage's bindings, set 1 the fragment stage's; bindings
    // are ordered by set. One of the two sets at most is a push set. n_sets 1: everything in set 0 (DKB_GPL=0, compute).
    VkDescriptorSetLayout set_layout1;
    int push1;
    uint32_t n_sets;
    // Descriptor update template per set (vk_pipeline.c make_tpl): reads one VkDescSlot per descriptor, in binding order,
    // from the start of the set's descriptors. VK_NULL_HANDLE: the set is written with VkWriteDescriptorSet structs.
    VkDescriptorUpdateTemplate tpl[2];
} VkPipeInfo;
// One descriptor of the packed array a descriptor update template reads (VkPipeInfo.tpl), 24 bytes for every type; the
// bytes a type leaves unused are zero, so equal descriptors compare equal byte for byte.
typedef union { VkDescriptorImageInfo image; VkDescriptorBufferInfo buffer; VkBufferView view; uint64_t w[3]; } VkDescSlot;
// The most uniform buffers of one set the pipelines make UNIFORM_BUFFER_DYNAMIC (DKB_DYN_UBO, vk_pipeline.c).
#define VK_DYN_UBO_MAX 32
// Both return the cached pipeline (created on first use; failures are cached and logged once). info: may be NULL.
// Valid until vk_pipeline_shutdown; thread-safe.
VkPipeline vk_pipeline_graphics(const VkPipeState *s, const VkPipeInfo **info);
// The replay's variant: after vk_pipeline_async_enable a missing pipeline is built by background workers and this
// returns VK_NULL_HANDLE with *pending 1 until it is ready (the draw is skipped); otherwise as vk_pipeline_graphics.
// wait_ms > 0 waits up to that long for a pending pipeline first. Pipelines built in a run are recorded to
// pipeline-keys.bin next to the pipeline cache and prebuilt at the next boot (DKB_PIPE_PREBUILD=0: not).
VkPipeline vk_pipeline_graphics_async(const VkPipeState *s, const VkPipeInfo **info, int *pending, uint32_t wait_ms);
// vk_exec.c vk_exec_lookahead: s is a guess at a later draw's state. A missing pipeline is entered and queued as
// vk_pipeline_graphics_async would with wait 0, but no stat counts it and its key reaches the key file only once a
// draw asks for the pipeline. vk_pipeline_guess_counts: such keys queued, and those a draw asked for since.
void vk_pipeline_graphics_guess(const VkPipeState *s);
void vk_pipeline_guess_counts(uint64_t *queued, uint64_t *used);
// rt_boot calls it unless --shot is given; DKB_PIPE_SYNC=1 makes it a no-op. Probes never call it.
void vk_pipeline_async_enable(void);
int vk_pipeline_async_on(void);   // 1 after vk_pipeline_async_enable: graphics shaders are translated in the background too
// Boot prewarm, before the guest runs (rt_boot): loads the shaders pipeline-keys.bin names, translating the ones not
// cached under the current translator from their stored inputs, and builds every recorded pipeline, on all cores.
// No-op without vk_pipeline_async_enable, with DKB_PIPE_PREBUILD=0 or with DKB_GPU=null.
void vk_pipeline_prewarm(void);
VkPipeline vk_pipeline_compute(const GfxShader *cs, const VkPipeInfo **info);
// Records every dynamic state that VkPipeState determines, after binding a graphics pipeline: cull mode, front face,
// topology, depth and stencil tests and ops, depth bias enable, rasterizer discard, vertex input, and, where the GPU
// has them dynamic, depth clamp, polygon mode, blend enables, equations, write masks and alpha to coverage. The replay
// sets the rest: vkCmdSetViewportWithCount, vkCmdSetScissorWithCount, depth bias, blend constants, stencil compare and
// write masks and references; vertex buffers with vkCmdBindVertexBuffers2 (strides NULL when
// vk_pipeline_vertex_input_dynamic(), else from VkPipeState.vstream).
void vk_pipeline_set_dynamic(VkCommandBuffer cb, const VkPipeState *s);
// The same, recording only the states whose inputs differ from prev, the state last recorded into cb (NULL: all).
void vk_pipeline_set_dynamic_from(VkCommandBuffer cb, const VkPipeState *s, const VkPipeState *prev);
int vk_pipeline_vertex_input_dynamic(void);    // 1: vertex input is VK_EXT_vertex_input_dynamic_state
// Translator answers from the bound state: attr_type from the vertex attribute formats (vs), frag_out_type from the
// colour target formats (fs). Other fields are left as they are; either pointer may be NULL.
void vk_pipeline_answers(const VkPipeState *s, GfxShaderAnswers *vs, GfxShaderAnswers *fs);
int vk_pipeline_tex_type(int nvn_target);      // NVN_TEXTURE_TARGET_* -> GFX_TEX_* (GfxShaderAnswers.tex_type)
uint32_t vk_pipeline_target_wmask(const VkPipeState *s, int i);   // colour write mask of target i the pipeline uses
VkPrimitiveTopology vk_pipeline_topology(int nvn_prim);   // quads -> triangle list, line loop -> strip: the replay
                                                          // rewrites those draws; polygon -> fan
int vk_geometry_supported(void);                   // 1: the device has geometryShader (MoltenVK does not)
uint8_t vk_geometry_input(uint32_t nvn_primitive);    // GFX_GEOMETRY_*; 0 for unsupported/emulated input primitives
// DKB_DUMP=key (vk_dump.c): F9 in the game window dumps the frame after next; the window calls this on the key.
void vk_dump_request(void);
VkFormat vk_vertex_format(int nvn_format, int *type);     // attribute format (supported fallback), GFX_TYPE_* in *type
PFN_vkCmdPushDescriptorSetKHR vk_pipeline_push_fn(void);  // after the first vk_pipeline_* call
// Descriptor update templates (after the first vk_pipeline_* call): NULL when templates are off (DKB_DESC_TEMPLATE=0,
// a device below Vulkan 1.1) or, for the push variant, vkCmdPushDescriptorSetWithTemplateKHR is missing.
PFN_vkCmdPushDescriptorSetWithTemplateKHR vk_pipeline_push_tpl_fn(void);
PFN_vkUpdateDescriptorSetWithTemplate vk_pipeline_update_tpl_fn(void);
// Probe only: 1 selects stage-independent layouts for pipelines looked up from now on, 0 the shared set 0; returns
// the previous mode. 1 needs vk_caps.gpl (the independent-sets flag comes with the extension).
int vk_pipeline_set_indep(int on);
typedef struct { uint64_t graphics, compute, failures, hits, layouts, push_layouts, async_built, pending_skips; } VkPipeStats;
void vk_pipeline_stats(VkPipeStats *s);
void vk_pipeline_save(void);               // writes the VkPipelineCache to pipeline-cache.bin next to dkb.exe
void vk_pipeline_autosave(void);           // vk_pipeline_save at most every 20 s, when pipelines were built since
void vk_pipeline_shutdown(void);           // waits for background builds, saves, destroys pipelines, layouts and the
                                           // cache; before vk_shutdown
int vk_pipeline_selftest(void);            // one graphics and one compute pipeline from census shaders; 0 on success

// Original fixed-function clear helper. Caller supplies a one-layer view and orders it with surrounding work.
void vk_clear_stencil_masked(VkCommandBuffer cb, VkFormat format, uint32_t samples, VkImageAspectFlags aspect,
                             VkImageView view, uint32_t width, uint32_t height, VkRect2D scissor,
                             uint32_t mask, uint32_t value);
void vk_clear_shutdown(VkDevice device);   // after device idle, before destroying the device

#include "vk_rec.h"   // last: its macros route the vkCmd* calls of every file that includes vk.h
