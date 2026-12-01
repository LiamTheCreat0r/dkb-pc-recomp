// The Vulkan back end's window side: surface, swapchain, present blit, capture, flight thumbnails and the in-game menu
// overlay. The window itself and the shared window state (focus, close and exit, settings, vsync, aspect) are
// gfx_window.c's; gfx_window_start takes the start lock and calls vk_present_window_start below.
// Swapchain set-up ported from LAS Recomp, runtime/nvn/vulkan/device.c:254-330 (https://github.com/peiikai/LASRecomp @
// da35b83a9611d046a9a681aae668d7085954d37f, MIT, Copyright (c) 2026 Peiikai). Focus and vsync behaviour from
// MacNativeGames, games/totk/runtime/frontend.m:88-97, 175-176, 350-352 (https://github.com/ly05010419/MacNativeGames @
// b75be8cfa704df3701e86130c8ced268e79d6b11, MIT, Copyright (c) 2026 MacNativeGames contributors).
//
// Threads: presents come from any host thread (the back end's present worker) and take g_pl; every queue submission
// takes the recursive queue lock (vk_queue_lock). The swapchain is rebuilt lazily: a resize only marks it dirty
// (gfx_window_mark_dirty), the next present (or gfx_window_resize) rebuilds it.
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "cfg.h"
#include "flight.h"
#include "gfx.h"
#include "gfx_wsys.h"
#include "nvn_api.h"
#include "ui/menu.h"
#include "vk.h"
#include "vk_dlssg.h"
#include "platform/platform.h"

#define FRAMES 2
#define MAX_IMAGES 16
#define OFF_IMAGES 4   // the DKB_HEADLESS offscreen pool: two present slots, two frames of headroom

// ---- queue lock
static PlatRMutex g_ql;
void vk_queue_lock(void) { plat_rmutex_lock(&g_ql); }
void vk_queue_unlock(void) { plat_rmutex_unlock(&g_ql); }

// ---- the device's window state
static VkSurfaceKHR g_surface;
static int g_started;
static int g_headless;               // DKB_HEADLESS: the "swapchain" is a pool of offscreen images

// ---- swapchain and present state (g_pl)
static PlatRMutex g_pl;
static VkSwapchainKHR g_sc;
static VkFormat g_sc_fmt;
static int g_sc_hdr;                        // HDR10 (hdr, vk_hdr.c): PQ code values in Rec. 2020; stored atomically
static VkExtent2D g_sc_ext;
static int g_scaler;                        // the last present: 0 the picture 1:1, 1 blit, 2 FSR 1, 3 to 5 window pass
static uint32_t g_sc_n;
static VkImage g_sc_img[MAX_IMAGES];
static VmaAllocation g_sc_img_alloc[MAX_IMAGES];   // the offscreen pool's images (g_headless)
static VkImageView g_sc_view[MAX_IMAGES];   // colour attachment views for the menu overlay
static VkSemaphore g_render_done[MAX_IMAGES];
static VkCommandPool g_pool;
static VkCommandBuffer g_cb[FRAMES];
static VkFence g_fence[FRAMES];
static VkSemaphore g_acquire[FRAMES];
// The perf line's present figure (perf_present_gpu): the blit, colour adjustment, FSR and overlay go to the queue
// outside vk_sync.c's timed submissions. Each slot's pair is read when its fence is waited for again.
static VkQueryPool g_ts_pool;
static int g_ts_state;   // 0 not set up, 1 ready, -1 no timestamps
static float g_ts_period;
static uint8_t g_ts_on[FRAMES];
static unsigned g_frame;
static int g_capture;
static VkBuffer g_cap_buf;
static VmaAllocation g_cap_alloc;
static uint8_t *g_cap_ptr;
static VkDeviceSize g_cap_size;
static int g_cap_w, g_cap_h, g_cap_valid;
static int g_flip_on;            // vk_present_blit submitted the blit of swapchain image g_flip_idx; vk_present_flip presents it
static uint32_t g_flip_idx;
static uint64_t g_flip_antilag;  // the game-frame marker belonging to this queued flip, zero for a generated frame

// ---- DKB_FLIGHT thumbnails (flight.c; g_pl): each present also blits the swapchain image down into slot frame % g_th_n
// of a host-visible ring. A slot's tag names the frame it holds complete; submitting a new frame clears the tag first,
// and the tag is set once the fence of that present has signalled.
#define TH_BYTES ((VkDeviceSize)FLIGHT_THUMB_W * FLIGHT_THUMB_H * 4)
static int g_th_n, g_th_failed;
static uint64_t *g_th_tag;                 // per ring slot
static uint64_t g_th_pending[FRAMES];      // per fence slot: the frame whose thumbnail its submission writes
static VkImage g_th_img;
static VmaAllocation g_th_img_alloc;
static VkFormat g_th_fmt;
static VkBuffer g_th_buf;
static VmaAllocation g_th_alloc;
static uint8_t *g_th_ptr;

// Present path (g_pl held): a settings change (cfg_version) reaches the window thread, which applies a changed size or
// fullscreen; a changed DKB_VK_PRESENT rebuilds the swapchain at this present.
static void window_settings_live(void) {
    static unsigned seen;
    static int started;
    static char present[16];   // the DKB_VK_PRESENT the swapchain was made with
    unsigned v = cfg_version();
    if (started && v == seen) return;
    seen = v;
    res_fov_live();
    const char *e = cfg_value("DKB_VK_PRESENT");
    if (!started || strncmp(e, present, sizeof present - 1)) {
        snprintf(present, sizeof present, "%s", e);
        if (started) gfx_window_mark_dirty();
    }
    if (started) gfx_window_apply_settings();
    started = 1;
}

// ---- swapchain
static const char *g_present_got = "";   // the DKB_VK_PRESENT value of the mode the swapchain got; "" before one

static VkPresentModeKHR pick_present_mode(VkPhysicalDevice pd) {
    const char *e = cfg_value("DKB_VK_PRESENT");
    VkPresentModeKHR want = !strcmp(e, "mailbox") ? VK_PRESENT_MODE_MAILBOX_KHR
                          : !strcmp(e, "immediate") ? VK_PRESENT_MODE_IMMEDIATE_KHR : VK_PRESENT_MODE_FIFO_KHR;
    uint32_t n = 0;
    vkGetPhysicalDeviceSurfacePresentModesKHR(pd, g_surface, &n, NULL);
    VkPresentModeKHR m[16];
    if (n > 16) n = 16;
    vkGetPhysicalDeviceSurfacePresentModesKHR(pd, g_surface, &n, m);
    VkPresentModeKHR got = VK_PRESENT_MODE_FIFO_KHR;
    for (uint32_t i = 0; i < n; i++) if (m[i] == want) got = want;
    const char *name = got == VK_PRESENT_MODE_MAILBOX_KHR ? "mailbox" : got == VK_PRESENT_MODE_IMMEDIATE_KHR ? "immediate" : "fifo";
    __atomic_store_n(&g_present_got, name, __ATOMIC_RELEASE);
    static int logged = -1;   // the mode last logged: a change from the menu shows in the log
    if ((int)got != logged) {
        logged = (int)got;
        rt_log("gfx: present mode %s (DKB_VK_PRESENT=%s)", name, e);
    }
    return got;
}

const char *vk_present_mode(void) { return __atomic_load_n(&g_present_got, __ATOMIC_ACQUIRE); }

// Queues the present of a blit vk_present_blit left waiting (g_pl held). A swapchain rebuild and the next blit flush it
// first; the device release drops it.
static void flip_locked(void) {
    if (!g_flip_on || gfx_window_exiting()) return;
    g_flip_on = 0;
    if (!g_sc) return;
    VkPresentInfoKHR pi = {.sType = VK_STRUCTURE_TYPE_PRESENT_INFO_KHR, .waitSemaphoreCount = 1,
                           .pWaitSemaphores = &g_render_done[g_flip_idx], .swapchainCount = 1, .pSwapchains = &g_sc,
                           .pImageIndices = &g_flip_idx};
    if (g_flip_antilag) vk_antilag_present(g_flip_antilag);
    vk_queue_lock();
    VkResult r = vkQueuePresentKHR(vk_ctx()->gfx_queue, &pi);
    vk_queue_unlock();
    vk_device_fault_report(r);
    if (r == VK_ERROR_OUT_OF_DATE_KHR || r == VK_SUBOPTIMAL_KHR) gfx_window_mark_dirty();
}

static void free_capture(void) {
    VkCtx *c = vk_ctx();
    if (g_cap_buf && c) vmaDestroyBuffer(c->vma, g_cap_buf, g_cap_alloc);
    g_cap_buf = VK_NULL_HANDLE;
    g_cap_ptr = NULL;
    g_cap_size = 0;
    g_cap_valid = 0;
}


// DKB_HEADLESS: the "swapchain" is a pool of plain images at the offscreen picture's size, with no surface and no
// present. The images have the same usages as a swapchain's (the blit writes them, the menu overlay draws into
// them), so the present path below runs the same code as with a window. The pool is all-or-nothing: a failed
// build keeps the previous one.
static int build_offscreen(void) {
    VkCtx *c = vk_ctx();
    int cw = 0, ch = 0;
    wsys_client_size(&cw, &ch);
    if (!cw || !ch) return 0;
    vk_queue_lock();
    vkDeviceWaitIdle(c->device);
    VkFormat fmt = VK_FORMAT_B8G8R8A8_UNORM;
    VkImage new_img[OFF_IMAGES] = {0};
    VmaAllocation new_alloc[OFF_IMAGES] = {0};
    VkImageView new_view[OFF_IMAGES] = {0};
    VkImageCreateInfo ci = {.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, .imageType = VK_IMAGE_TYPE_2D, .format = fmt,
                            .extent = {(uint32_t)cw, (uint32_t)ch, 1}, .mipLevels = 1, .arrayLayers = 1,
                            .samples = VK_SAMPLE_COUNT_1_BIT, .tiling = VK_IMAGE_TILING_OPTIMAL,
                            .usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                                     VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT,
                            .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED};
    VmaAllocationCreateInfo ai = {.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE};
    for (uint32_t i = 0; i < OFF_IMAGES; i++) {
        if (vmaCreateImage(c->vma, &ci, &ai, &new_img[i], &new_alloc[i], NULL) != VK_SUCCESS) break;
        VkImageViewCreateInfo vi = {.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, .image = new_img[i],
                                    .viewType = VK_IMAGE_VIEW_TYPE_2D, .format = fmt,
                                    .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
        if (vkCreateImageView(c->device, &vi, NULL, &new_view[i]) != VK_SUCCESS) {
            vmaDestroyImage(c->vma, new_img[i], new_alloc[i]);
            new_img[i] = VK_NULL_HANDLE;
            break;
        }
    }
    for (uint32_t i = 0; i < OFF_IMAGES; i++) {
        if (!new_view[i]) {   // a failed image: free what was made, the old pool (if any) stays
            for (uint32_t j = 0; j < i; j++) {
                vkDestroyImageView(c->device, new_view[j], NULL);
                vmaDestroyImage(c->vma, new_img[j], new_alloc[j]);
            }
            vk_queue_unlock();
            return 0;
        }
    }
    for (uint32_t i = 0; i < g_sc_n; i++) {
        if (g_sc_view[i]) vkDestroyImageView(c->device, g_sc_view[i], NULL);
        if (g_sc_img_alloc[i]) vmaDestroyImage(c->vma, g_sc_img[i], g_sc_img_alloc[i]);
    }
    memcpy(g_sc_img, new_img, sizeof new_img);
    for (uint32_t i = 0; i < OFF_IMAGES; i++) {
        g_sc_img_alloc[i] = new_alloc[i];
        g_sc_view[i] = new_view[i];
        if (!g_render_done[i]) {
            VkSemaphoreCreateInfo semi = {.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
            vkCreateSemaphore(c->device, &semi, NULL, &g_render_done[i]);
        }
    }
    g_sc_fmt = fmt;
    g_sc_ext = (VkExtent2D){(uint32_t)cw, (uint32_t)ch};
    g_sc_n = OFF_IMAGES;
    __atomic_store_n(&g_present_got, "offscreen", __ATOMIC_RELEASE);
    free_capture();
    vk_queue_unlock();
    return 1;
}
static int build_swapchain(void) {
    flip_locked();   // the acquired image goes out before its swapchain is replaced
    VkCtx *c = vk_ctx();
    VkSurfaceCapabilitiesKHR caps;
    if (vkGetPhysicalDeviceSurfaceCapabilitiesKHR(c->phys, g_surface, &caps) != VK_SUCCESS) return 0;
    int cw = 0, ch = 0;
    wsys_client_size(&cw, &ch);
    VkExtent2D ext = caps.currentExtent.width != UINT32_MAX ? caps.currentExtent
                                                            : (VkExtent2D){(uint32_t)cw, (uint32_t)ch};
    if (!ext.width || !ext.height) return 0;
    uint32_t nf = 0;
    vkGetPhysicalDeviceSurfaceFormatsKHR(c->phys, g_surface, &nf, NULL);
    VkSurfaceFormatKHR fmts[64];
    if (nf > 64) nf = 64;
    vkGetPhysicalDeviceSurfaceFormatsKHR(c->phys, g_surface, &nf, fmts);
    if (!nf) return 0;
    // UNORM: the blit writes the bytes the game wrote (no sRGB encode). hdr = 1: HDR10 when the surface offers it.
    VkSurfaceFormatKHR sf = fmts[0];
    int hdr = vk_hdr_surface_format(fmts, nf, &sf), found = hdr;
    for (uint32_t i = 0; i < nf && !found; i++)
        if (fmts[i].format == VK_FORMAT_B8G8R8A8_UNORM && fmts[i].colorSpace == VK_COLOR_SPACE_SRGB_NONLINEAR_KHR) { sf = fmts[i]; found = 1; }
    for (uint32_t i = 0; i < nf && !found; i++)
        if (fmts[i].format == VK_FORMAT_R8G8B8A8_UNORM && fmts[i].colorSpace == VK_COLOR_SPACE_SRGB_NONLINEAR_KHR) { sf = fmts[i]; found = 1; }
    uint32_t count = caps.minImageCount + 1;
    if (caps.maxImageCount && count > caps.maxImageCount) count = caps.maxImageCount;
    if (count > 8) count = 8;

    vk_queue_lock();
    vkDeviceWaitIdle(c->device);
    VkSwapchainKHR old = g_sc;
    VkSwapchainCreateInfoKHR ci = {
        .sType = VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR, .surface = g_surface, .minImageCount = count,
        .imageFormat = sf.format, .imageColorSpace = sf.colorSpace, .imageExtent = ext, .imageArrayLayers = 1,
        .imageUsage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                      VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT,   // every surface supports it (the menu overlay draws into it)
        .imageSharingMode = VK_SHARING_MODE_EXCLUSIVE, .preTransform = caps.currentTransform,
        .compositeAlpha = VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR, .presentMode = pick_present_mode(c->phys), .clipped = VK_TRUE,
        .oldSwapchain = old};
    VkResult r = vkCreateSwapchainKHR(c->device, &ci, NULL, &g_sc);
    if (r != VK_SUCCESS) {
        rt_log("gfx: vkCreateSwapchainKHR failed (%d)", (int)r);
        // A failed create still retires the swapchain it was given as oldSwapchain: that one can neither be acquired
        // from nor passed as oldSwapchain again (VUID-VkSwapchainCreateInfoKHR-oldSwapchain-01933). It goes with its
        // views and semaphores, and vk_present_frame builds a new one from nothing on a later frame. Hookshot does the
        // same (gpu/vk/vk_main.cpp create_swapchain).
        for (uint32_t i = 0; i < g_sc_n; i++) {
            vkDestroySemaphore(c->device, g_render_done[i], NULL);
            if (g_sc_view[i]) vkDestroyImageView(c->device, g_sc_view[i], NULL);
            g_sc_view[i] = VK_NULL_HANDLE;
        }
        if (old) vkDestroySwapchainKHR(c->device, old, NULL);
        g_sc = VK_NULL_HANDLE;
        if (g_sc_hdr) vk_hdr_release();   // the device is idle here
        __atomic_store_n(&g_sc_hdr, 0, __ATOMIC_RELEASE);
        g_sc_n = 0;
        vk_queue_unlock();
        if (hdr) {   // once: vk_hdr_off makes the next pick SDR
            rt_log("hdr: the HDR10 swapchain could not be created; trying SDR");
            vk_hdr_off();
            return build_swapchain();
        }
        return 0;
    }
    for (uint32_t i = 0; i < g_sc_n; i++) {
        vkDestroySemaphore(c->device, g_render_done[i], NULL);
        if (g_sc_view[i]) vkDestroyImageView(c->device, g_sc_view[i], NULL);
        g_sc_view[i] = VK_NULL_HANDLE;
    }
    if (old) vkDestroySwapchainKHR(c->device, old, NULL);
    if (g_sc_hdr && !hdr) vk_hdr_release();   // the HDR passes' images; the device is idle here
    g_sc_fmt = sf.format;
    __atomic_store_n(&g_sc_hdr, hdr, __ATOMIC_RELEASE);   // vk_present_hdr10 reads it from guest threads
    if (hdr) vk_hdr_metadata(g_sc, 1);
    g_sc_ext = ext;
    g_sc_n = MAX_IMAGES;
    vkGetSwapchainImagesKHR(c->device, g_sc, &g_sc_n, g_sc_img);
    VkSemaphoreCreateInfo semi = {.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
    for (uint32_t i = 0; i < g_sc_n; i++) {
        vkCreateSemaphore(c->device, &semi, NULL, &g_render_done[i]);
        VkImageViewCreateInfo vi = {.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, .image = g_sc_img[i],
                                    .viewType = VK_IMAGE_VIEW_TYPE_2D, .format = sf.format,
                                    .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
        if (vkCreateImageView(c->device, &vi, NULL, &g_sc_view[i]) != VK_SUCCESS) g_sc_view[i] = VK_NULL_HANDLE;
    }
    free_capture();
    vk_queue_unlock();
    return 1;
}

// Whether the swapchain is HDR10 at the moment (any thread; GfxBackend.window_hdr10)
int vk_present_hdr10(void) { return __atomic_load_n(&g_sc_hdr, __ATOMIC_ACQUIRE); }

// Returns 1 with a usable swapchain, 0 when the window has no area (minimised). Called with g_pl held. The stale mark
// goes before the surface is read: a resize during the build keeps it. The switch to fullscreen at start lands there
// on the window thread, and the driver does not report the swapchain as out of date.
static int create_swapchain(void) {
    gfx_window_take_dirty();
    if (g_headless) {
        int b = build_offscreen();
        if (!b) gfx_window_mark_dirty();   // a failed build keeps g_sc_n at 0: mark for retry, as the window branch does
        return b;
    }
    if (build_swapchain()) return 1;
    gfx_window_mark_dirty();
    return 0;
}

// The HDR setup failed on an HDR10 swapchain: SDR from now on, and the swapchain is rebuilt to pick an SDR format.
static void hdr_fallback(void) {
    vk_hdr_off();
    gfx_window_mark_dirty();
}

static void sync_barrier(VkCommandBuffer cb, VkImage img, VkImageLayout from, VkImageLayout to, VkPipelineStageFlags2 s0,
                         VkAccessFlags2 a0, VkPipelineStageFlags2 s1, VkAccessFlags2 a1) {
    VkImageMemoryBarrier2 b = {.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2, .srcStageMask = s0, .srcAccessMask = a0,
                               .dstStageMask = s1, .dstAccessMask = a1, .oldLayout = from, .newLayout = to,
                               .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED, .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                               .image = img, .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
    VkDependencyInfo d = {.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .imageMemoryBarrierCount = 1, .pImageMemoryBarriers = &b};
    vkCmdPipelineBarrier2(cb, &d);
}

static int ensure_capture_buffer(void) {
    VkCtx *c = vk_ctx();
    VkDeviceSize need = (VkDeviceSize)g_sc_ext.width * g_sc_ext.height * 4;
    if (g_cap_buf && g_cap_size == need) return 1;
    free_capture();
    VkBufferCreateInfo bi = {.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = need, .usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT};
    VmaAllocationCreateInfo ai = {.usage = VMA_MEMORY_USAGE_AUTO_PREFER_HOST,
                                  .flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT};
    VmaAllocationInfo info;
    if (vmaCreateBuffer(c->vma, &bi, &ai, &g_cap_buf, &g_cap_alloc, &info) != VK_SUCCESS) { g_cap_buf = VK_NULL_HANDLE; return 0; }
    g_cap_ptr = info.pMappedData;
    g_cap_size = need;
    return g_cap_ptr != NULL;
}

void vk_thumbs_enable(int n) {
    plat_rmutex_lock(&g_pl);
    if (!g_th_n && n > 0 && (g_th_tag = calloc((size_t)n, sizeof *g_th_tag))) g_th_n = n;
    plat_rmutex_unlock(&g_pl);
}

static void free_thumbs(void) {
    VkCtx *c = vk_ctx();
    if (g_th_img && c) vmaDestroyImage(c->vma, g_th_img, g_th_img_alloc);
    if (g_th_buf && c) vmaDestroyBuffer(c->vma, g_th_buf, g_th_alloc);
    g_th_img = VK_NULL_HANDLE, g_th_buf = VK_NULL_HANDLE, g_th_ptr = NULL;
    if (g_th_tag) memset(g_th_tag, 0, sizeof *g_th_tag * (size_t)g_th_n);
    memset(g_th_pending, 0, sizeof g_th_pending);
}

// The ring and the blit target in the swapchain's format; allocated on the first present, the image again when the
// swapchain format changes. A failure turns the thumbnails off for the session.
static int ensure_thumbs(void) {
    if (!g_th_n || g_th_failed) return 0;
    VkCtx *c = vk_ctx();
    if (!g_th_buf) {
        VkBufferCreateInfo bi = {.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = TH_BYTES * (VkDeviceSize)g_th_n,
                                 .usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT};
        VmaAllocationCreateInfo ai = {.usage = VMA_MEMORY_USAGE_AUTO_PREFER_HOST,
                                      .flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT};
        VmaAllocationInfo info;
        if (vmaCreateBuffer(c->vma, &bi, &ai, &g_th_buf, &g_th_alloc, &info) != VK_SUCCESS || !info.pMappedData) {
            if (g_th_buf) vmaDestroyBuffer(c->vma, g_th_buf, g_th_alloc);
            g_th_buf = VK_NULL_HANDLE;
            g_th_failed = 1;
            rt_log("gfx: flight thumbnails off: no host-visible ring of %llu MB", (unsigned long long)(bi.size >> 20));
            return 0;
        }
        g_th_ptr = info.pMappedData;
    }
    // an HDR10 swapchain blits into RGBA8: its PQ codes, flat-looking but readable as bytes
    VkFormat tf = g_sc_hdr ? VK_FORMAT_R8G8B8A8_UNORM : g_sc_fmt;
    if (g_th_img && g_th_fmt != tf) {
        vmaDestroyImage(c->vma, g_th_img, g_th_img_alloc);   // the previous present's fence was waited for: idle
        g_th_img = VK_NULL_HANDLE;
    }
    if (!g_th_img) {
        VkImageCreateInfo ci = {.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, .imageType = VK_IMAGE_TYPE_2D, .format = tf,
                                .extent = {FLIGHT_THUMB_W, FLIGHT_THUMB_H, 1}, .mipLevels = 1, .arrayLayers = 1,
                                .samples = VK_SAMPLE_COUNT_1_BIT, .tiling = VK_IMAGE_TILING_OPTIMAL,
                                .usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                                .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED};
        VmaAllocationCreateInfo ai = {.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE};
        if (vmaCreateImage(c->vma, &ci, &ai, &g_th_img, &g_th_img_alloc, NULL) != VK_SUCCESS) {
            g_th_img = VK_NULL_HANDLE;
            g_th_failed = 1;
            rt_log("gfx: flight thumbnails off: no %ux%u image", FLIGHT_THUMB_W, FLIGHT_THUMB_H);
            return 0;
        }
        g_th_fmt = tf;
    }
    return 1;
}

// dst (TRANSFER_SRC, the swapchain image just written) -> thumbnail image -> the game's frame in the ring.
static void record_thumb(VkCommandBuffer cb, VkImage dst, uint64_t frame) {
    unsigned ring = (unsigned)(frame % (uint64_t)g_th_n);
    sync_barrier(cb, g_th_img, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_PIPELINE_STAGE_2_TRANSFER_BIT,
                 0, VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT);
    VkImageBlit region = {
        .srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, .srcOffsets = {{0, 0, 0}, {(int)g_sc_ext.width, (int)g_sc_ext.height, 1}},
        .dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, .dstOffsets = {{0, 0, 0}, {FLIGHT_THUMB_W, FLIGHT_THUMB_H, 1}}};
    vkCmdBlitImage(cb, dst, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, g_th_img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region,
                   VK_FILTER_LINEAR);
    sync_barrier(cb, g_th_img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                 VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_2_TRANSFER_BIT,
                 VK_ACCESS_2_TRANSFER_READ_BIT);
    VkBufferImageCopy bc = {.bufferOffset = TH_BYTES * ring, .imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
                            .imageExtent = {FLIGHT_THUMB_W, FLIGHT_THUMB_H, 1}};
    vkCmdCopyImageToBuffer(cb, g_th_img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, g_th_buf, 1, &bc);
    VkMemoryBarrier2 mb = {.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2, .srcStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT,
                           .srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT, .dstStageMask = VK_PIPELINE_STAGE_2_HOST_BIT,
                           .dstAccessMask = VK_ACCESS_2_HOST_READ_BIT};
    VkDependencyInfo d = {.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .memoryBarrierCount = 1, .pMemoryBarriers = &mb};
    vkCmdPipelineBarrier2(cb, &d);
}

int vk_thumbs_read(uint64_t frame, uint8_t *rgba) {
    int ok = 0;
    plat_rmutex_lock(&g_pl);
    if (g_th_n && g_th_ptr && frame) {
        unsigned ring = (unsigned)(frame % (uint64_t)g_th_n);
        if (g_th_tag[ring] == frame) {
            VkCtx *c = vk_ctx();
            vmaInvalidateAllocation(c->vma, g_th_alloc, TH_BYTES * ring, TH_BYTES);
            memcpy(rgba, g_th_ptr + TH_BYTES * ring, TH_BYTES);
            ok = g_th_fmt == VK_FORMAT_B8G8R8A8_UNORM || g_th_fmt == VK_FORMAT_B8G8R8A8_SRGB ? 2 : 1;
        }
    }
    plat_rmutex_unlock(&g_pl);
    if (ok == 2)
        for (size_t i = 0; i < TH_BYTES; i += 4) {
            uint8_t t = rgba[i];
            rgba[i] = rgba[i + 2], rgba[i + 2] = t;
        }
    return ok != 0;
}

void vk_present_capture(int on) {
    plat_rmutex_lock(&g_pl);
    g_capture = on;
    if (!on) g_cap_valid = 0;
    plat_rmutex_unlock(&g_pl);
}

int vk_present_captured(const uint8_t **px, int *w, int *h, VkFormat *fmt) {
    plat_rmutex_lock(&g_pl);
    int ok = g_cap_valid;
    if (ok) { *px = g_cap_ptr; *w = g_cap_w; *h = g_cap_h; *fmt = g_sc_fmt; }
    plat_rmutex_unlock(&g_pl);
    return ok;
}

// The captured swapchain image as a PNG (the menu's test hook), RGBA with opaque alpha.
static void save_capture(const char *path) {
    size_t n = (size_t)g_cap_w * (size_t)g_cap_h * 4;
    uint8_t *px = malloc(n);
    if (!px) return;
    int bgra = g_sc_fmt == VK_FORMAT_B8G8R8A8_UNORM || g_sc_fmt == VK_FORMAT_B8G8R8A8_SRGB;
    if (g_sc_hdr) vk_hdr_to_srgb8(g_cap_ptr, px, n / 4, g_sc_fmt == VK_FORMAT_A2R10G10B10_UNORM_PACK32);
    else for (size_t i = 0; i < n; i += 4) {
        px[i] = g_cap_ptr[i + (bgra ? 2 : 0)];
        px[i + 1] = g_cap_ptr[i + 1];
        px[i + 2] = g_cap_ptr[i + (bgra ? 0 : 2)];
        px[i + 3] = 255;
    }
    rt_write_png(path, px, (uint32_t)g_cap_w, (uint32_t)g_cap_h);
    free(px);
    rt_log("gfx: menu test shot %s (%dx%d)", path, g_cap_w, g_cap_h);
}

// The rectangle {x, y, w, h} of a dw x dh swapchain image the cw x ch picture goes into; gfx_window.c fits it.
// plain: the start-up screen's picture (vk_present_splash), which is ours and already of the window's size: none of the
// steps made for the game's picture (settings, colour, window scaling, SMAA, CRT, menu, thumbnail) run, only the blit and
// the HDR10 pass; shot names a PNG the presented image goes to.
static int present_image(VkImage src, VkImageLayout layout, VkFormat fmt, int w, int h, const int crop[4], int defer,
                         int held, int plain, const char *shot, uint64_t thumbnail, uint64_t antilag) {
    if (gfx_window_exiting()) return 0;
    int ret = 0;
    int general = layout == VK_IMAGE_LAYOUT_GENERAL;
    if (hdr_trace_on()) {   // DKB_HDR_TRACE: the window texture's format when it changes (HDR10 in the game's HDR mode)
        static int last_fmt = -1, last_w, last_h;
        if ((int)fmt != last_fmt || w != last_w || h != last_h) {
            rt_log("present: window texture VkFormat %d, %dx%d", (int)fmt, w, h);
            last_fmt = (int)fmt, last_w = w, last_h = h;
        }
    }
    if (!held) gfx_window_start();   // held: the caller started the window before it took the present lock
    VkCtx *c = vk_ctx();
    plat_rmutex_lock(&g_pl);
    if (gfx_window_exiting()) { plat_rmutex_unlock(&g_pl); return 0; }
    flip_locked();
    if (gfx_window_dirty() || (!g_sc && !g_headless)) {
        if (!wsys_minimized() && !create_swapchain() && !g_sc && !g_headless) goto out;
    }
    if (wsys_minimized() || (!g_sc && !g_headless) || !g_sc_n) goto out;

    unsigned slot = g_frame % FRAMES;
    if (!g_fence[slot] || !g_acquire[slot]) {   // left empty by a failed submit below: create them again, or skip the frame
        VkFenceCreateInfo fi = {.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO, .flags = VK_FENCE_CREATE_SIGNALED_BIT};
        VkSemaphoreCreateInfo semi = {.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
        if (!g_fence[slot] && vkCreateFence(c->device, &fi, NULL, &g_fence[slot]) != VK_SUCCESS)
            g_fence[slot] = VK_NULL_HANDLE;
        if (!g_acquire[slot] && vkCreateSemaphore(c->device, &semi, NULL, &g_acquire[slot]) != VK_SUCCESS)
            g_acquire[slot] = VK_NULL_HANDLE;
        if (!g_fence[slot] || !g_acquire[slot]) { ret = -1; goto out; }
    }
    VkResult fw = vkWaitForFences(c->device, 1, &g_fence[slot], VK_TRUE, 5000000000ull);
    if (fw != VK_SUCCESS) {   // the slot's command buffer may still run: this frame is skipped, nothing is reused
        vk_device_fault_report(fw);
        rt_log("gfx: present fence wait %s (%d, slot=%u, frame=%u)", fw == VK_TIMEOUT ? "timed out" : "failed",
               (int)fw, slot, g_frame);
        ret = -1;
        goto out;
    }
    uint64_t tv[2];
    if (g_ts_on[slot] && vkGetQueryPoolResults(c->device, g_ts_pool, 2 * slot, 2, sizeof tv, tv, sizeof tv[0],
                                               VK_QUERY_RESULT_64_BIT) == VK_SUCCESS && tv[1] >= tv[0])
        perf_present_gpu((uint64_t)((double)(tv[1] - tv[0]) * g_ts_period));
    g_ts_on[slot] = 0;
    uint32_t idx = 0;
    VkResult r = VK_SUCCESS;
    if (g_headless) {
        idx = g_frame % g_sc_n;   // the pool's round robin; each slot's fence was waited for before its reuse
    } else {
        r = vkAcquireNextImageKHR(c->device, g_sc, 1000000000ull, g_acquire[slot], VK_NULL_HANDLE, &idx);
        if (r == VK_ERROR_OUT_OF_DATE_KHR) {
            gfx_window_mark_dirty();
            if (!create_swapchain()) goto out;
            r = vkAcquireNextImageKHR(c->device, g_sc, 1000000000ull, g_acquire[slot], VK_NULL_HANDLE, &idx);
        }
        vk_device_fault_report(r);
        if (r != VK_SUCCESS && r != VK_SUBOPTIMAL_KHR) {     // lost, timeout, not ready: skip the frame
            if (r == VK_TIMEOUT) {
                rt_log("gfx: present acquire timed out (%d, slot=%u, frame=%u)", (int)r, slot, g_frame);
                ret = -1;
            }
            goto out;
        }
        if (r == VK_SUBOPTIMAL_KHR) gfx_window_mark_dirty();
    }
    if (g_sc_hdr) vk_hdr_metadata(g_sc, 0);   // a changed peak or white goes to the display
    if (g_th_pending[slot]) {   // that fence has signalled: the thumbnail its submission wrote is complete
        g_th_tag[g_th_pending[slot] % (uint64_t)g_th_n] = g_th_pending[slot];
        g_th_pending[slot] = 0;
    }

    int cx = 0, cy = 0, cw = w, ch = h;
    if (crop && crop[2] > 0 && crop[3] > 0) { cx = crop[0]; cy = crop[1]; cw = crop[2]; ch = crop[3]; }
    if (cx < 0) cx = 0;
    if (cy < 0) cy = 0;
    if (cx + cw > w) cw = w - cx;
    if (cy + ch > h) ch = h - cy;
    if (!plain) window_settings_live();
    // The menu overlay: laid out before recording (its first frame starts the ImGui back end and uploads the font)
    const char *menu_shot = shot;
    MenuTarget mt = {c->instance, c->phys, c->device, c->gfx_family, c->gfx_queue,
                     g_sc_hdr ? VK_FORMAT_R8G8B8A8_UNORM : g_sc_fmt, g_sc_ext.width,
                     g_sc_ext.height, cw, ch, g_scaler};
    int overlay = !plain && g_sc_view[idx] &&
                  menu_overlay_frame(__atomic_load_n(&gfx_counters.frames, __ATOMIC_RELAXED), &mt, &menu_shot);
    int cap = (g_capture || menu_shot) && ensure_capture_buffer();
    VkFormatProperties sfp;
    vkGetPhysicalDeviceFormatProperties(c->phys, g_sc_fmt, &sfp);   // the thumbnail is a blit from the swapchain image
    int thumb = thumbnail && (sfp.optimalTilingFeatures & VK_FORMAT_FEATURE_BLIT_SRC_BIT) && ensure_thumbs();

    VkCommandBuffer cb = g_cb[slot];
    vkResetCommandBuffer(cb, 0);
    VkCommandBufferBeginInfo bi = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
                                   .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT};
    vkBeginCommandBuffer(cb, &bi);
    if (perf_gpu_timing() && !g_ts_state) g_ts_state = (g_ts_pool = vk_ts_pool(FRAMES, &g_ts_period)) ? 1 : -1;
    int timed = perf_gpu_timing() && g_ts_state > 0;
    if (timed) {
        vkCmdResetQueryPool(cb, g_ts_pool, 2 * slot, 2);
        vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, g_ts_pool, 2 * slot);
    }
    uint64_t crumb = __atomic_load_n(&gfx_counters.frames, __ATOMIC_RELAXED);
    vk_crumb(cb, VK_CRUMB_PRESENT, crumb);
    VkImage dst = g_sc_img[idx];
    // Native HDR (DKB_HDR_NATIVE, ov_gfx.c hdr_native_on): in its HDR mode the game writes Rec. 2020 PQ code values
    // into an A2B10G10R10 window texture, which is what an HDR10 swapchain takes, so the picture goes to it as the
    // codes it is: blitted, or scaled and sharpened by vk_fsr.c's PQ pass when window_filter and Sharpness ask for it.
    // Colour adjustment, SMAA and the CRT filter are skipped: they expect a display-referred SDR picture, and PQ is not
    // one. The format alone does not say PQ (TotK presents through here too), hence the setting. The blit needs
    // BLIT_DST on the swapchain's format, which Vulkan does not require of A2R10G10B10; without it the output falls
    // back to SDR, the game is told so (gfx_window_hdr10) and switches back to its SDR picture.
    int native_hdr = !plain && g_sc_hdr && hdr_native_on() && fmt == VK_FORMAT_A2B10G10R10_UNORM_PACK32;
    if (native_hdr && !(sfp.optimalTilingFeatures & VK_FORMAT_FEATURE_BLIT_DST_BIT)) {
        static int logged;
        if (!logged) rt_log("hdr: swapchain format %d has no BLIT_DST for the game's HDR10 picture; falling back to SDR",
                            (int)g_sc_fmt);
        logged = 1;
        native_hdr = 0;
        hdr_fallback();
    }
    // HDR10 (vk_hdr.c): the chain below (blit or FSR, SMAA) works on an 8-bit sRGB image, hdr_img, and the HDR pass
    // writes dst from it; hdr_img is dst itself on an SDR swapchain and with native HDR
    VkImage hdr_img = g_sc_hdr && !native_hdr && g_sc_view[idx] ? vk_hdr_mid(cb, g_sc_ext.width, g_sc_ext.height)
                                                                 : VK_NULL_HANDLE;
    if (g_sc_hdr && !native_hdr && !hdr_img) hdr_fallback();   // this frame goes out unconverted; the next swapchain is SDR
    VkImage tgt = hdr_img ? hdr_img : dst;
    if (!hdr_img)
        sync_barrier(cb, dst, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_PIPELINE_STAGE_2_TRANSFER_BIT, 0,
                     VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT);
    const int rect[4] = {cx, cy, cw, ch};
    int to[4];   // where the picture goes in the swapchain image: {x, y, w, h}
    gfx_fit_rect(cw, ch, (int)g_sc_ext.width, (int)g_sc_ext.height, to);
    if (to[2] != (int)g_sc_ext.width || to[3] != (int)g_sc_ext.height) {   // black bars beside or above and below it
        VkClearColorValue black = {.float32 = {0, 0, 0, 1}};
        VkImageSubresourceRange all = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        vkCmdClearColorImage(cb, tgt, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &black, 1, &all);
        sync_barrier(cb, tgt, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                     VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_2_TRANSFER_BIT,
                     VK_ACCESS_2_TRANSFER_WRITE_BIT);
    }
    // Colour adjustment (DKB_COLOR_*, vk_color.c): an adjusted copy of the crop takes the game image's place below
    VkImage graded = general && !native_hdr && !plain ? vk_color_record(cb, slot, src, fmt, rect) : VK_NULL_HANDLE;
    const int grect[4] = {0, 0, cw, ch};
    VkImage psrc = graded ? graded : src;
    VkFormat pfmt = graded ? VK_FORMAT_R16G16B16A16_SFLOAT : fmt;
    const int *prect = graded ? grect : rect;
    // The window scaling (DKB_WINDOW_FILTER, DKB_SHARPNESS, vk_fsr.c): FSR 1 or the scaling pass when the setting and
    // the sizes need one (the game's own HDR picture: the pass for PQ codes, never FSR 1); else the plain bilinear blit
    int scaled = general && !plain
                     ? vk_fsr_record(cb, slot, psrc, pfmt, native_hdr, graded ? cw : w, graded ? ch : h, prect, tgt, to)
                     : 0;
    g_scaler = scaled ? scaled : cw != to[2] || ch != to[3];
    if (!scaled) {
        if (general)   // a GENERAL source (vk_texture.c images): earlier submissions' writes become visible to the blit here
            sync_barrier(cb, psrc, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                         VK_ACCESS_2_MEMORY_WRITE_BIT, VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_READ_BIT);
        VkImageBlit region = {
            .srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
            .srcOffsets = {{prect[0], prect[1], 0}, {prect[0] + cw, prect[1] + ch, 1}},
            .dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, .dstOffsets = {{to[0], to[1], 0}, {to[0] + to[2], to[1] + to[3], 1}}};
        vkCmdBlitImage(cb, psrc, general ? VK_IMAGE_LAYOUT_GENERAL : VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, tgt,
                       VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region, VK_FILTER_LINEAR);
        if (general)   // later submissions that write the source wait for the blit's read
            sync_barrier(cb, psrc, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_TRANSFER_BIT, 0,
                         VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, 0);
    }
    // SMAA (DKB_SMAA, vk_smaa.c) on the scaled picture, before the menu overlay; it leaves the image in TRANSFER_DST
    if (!native_hdr && !plain) vk_smaa_record(cb, tgt, to);
    // CRT filters (DKB_CRT_FILTER, vk_crt.c) after SMAA, on the same picture, also SDR only; same layout contract
    if (!native_hdr && !plain) vk_crt_record(cb, tgt, to);
    else if (!plain) vk_crt_idle();   // the game's own HDR picture skips the SDR filter: no images kept for it meanwhile
    // last: dst's layout, and the stage and access of its last write, as each step leaves it
    VkImageLayout last = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    VkPipelineStageFlags2 last_stage = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
    VkAccessFlags2 last_write = VK_ACCESS_2_TRANSFER_WRITE_BIT;
    // HDR pass (vk_hdr.c) after FSR, SMAA and the CRT filter, before the menu: hdr_img onto dst as PQ code values
    if (hdr_img) {
        if (vk_hdr_record(cb, dst, g_sc_view[idx], g_sc_fmt, g_sc_ext.width, g_sc_ext.height, !plain)) {
            last = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
            last_stage = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
            last_write = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT;
        } else {   // no pass: dst was never written; black this frame, SDR from the next swapchain
            hdr_fallback();
            VkClearColorValue black = {.float32 = {0, 0, 0, 1}};
            VkImageSubresourceRange all = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
            sync_barrier(cb, dst, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                         VK_PIPELINE_STAGE_2_TRANSFER_BIT, 0, VK_PIPELINE_STAGE_2_TRANSFER_BIT,
                         VK_ACCESS_2_TRANSFER_WRITE_BIT);
            vkCmdClearColorImage(cb, dst, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &black, 1, &all);
        }
    }
    // HDR10: the menu goes into vk_hdr.c's RGBA8 image, which is then blended onto the swapchain image at the HUD's white
    VkImageView menu_view = overlay && g_sc_hdr ? vk_hdr_ui_target(cb, g_sc_ext.width, g_sc_ext.height) : VK_NULL_HANDLE;
    if (overlay && g_sc_hdr && !menu_view) overlay = 0;
    if (overlay) {
        sync_barrier(cb, dst, last, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, last_stage, last_write,
                     VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                     VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);
        VkRenderingAttachmentInfo ca = {.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
                                        .imageView = menu_view ? menu_view : g_sc_view[idx],
                                        .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                                        .loadOp = menu_view ? VK_ATTACHMENT_LOAD_OP_CLEAR : VK_ATTACHMENT_LOAD_OP_LOAD,
                                        .storeOp = VK_ATTACHMENT_STORE_OP_STORE};
        VkRenderingInfo ri = {.sType = VK_STRUCTURE_TYPE_RENDERING_INFO, .renderArea = {{0, 0}, g_sc_ext}, .layerCount = 1,
                              .colorAttachmentCount = 1, .pColorAttachments = &ca};
        vkCmdBeginRendering(cb, &ri);
        menu_overlay_draw(cb);
        vkCmdEndRendering(cb);
        if (menu_view) vk_hdr_ui_compose(cb, g_sc_view[idx], g_sc_fmt, g_sc_ext.width, g_sc_ext.height);
        last = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        last_stage = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
        last_write = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT;
    }
    if (cap) {
        sync_barrier(cb, dst, last, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, last_stage, last_write,
                     VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_READ_BIT);
        VkBufferImageCopy bc = {.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
                                .imageExtent = {g_sc_ext.width, g_sc_ext.height, 1}};
        vkCmdCopyImageToBuffer(cb, dst, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, g_cap_buf, 1, &bc);
        last = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
        last_stage = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
        last_write = 0;
    }
    if (thumb) {
        if (last != VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL)
            sync_barrier(cb, dst, last, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, last_stage, last_write,
                         VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_READ_BIT);
        last = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
        last_stage = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
        last_write = 0;
        record_thumb(cb, dst, thumbnail);
    }
    sync_barrier(cb, dst, last, VK_IMAGE_LAYOUT_PRESENT_SRC_KHR, last_stage, last_write, VK_PIPELINE_STAGE_2_NONE, 0);
    vk_crumb(cb, VK_CRUMB_PRESENT_END, crumb);
    if (timed) vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, g_ts_pool, 2 * slot + 1);
    vkEndCommandBuffer(cb);

    VkSemaphoreSubmitInfo wait = {.sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO, .semaphore = g_acquire[slot],
                                  .stageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT |
                                               VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT};
    VkSemaphoreSubmitInfo sig = {.sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO, .semaphore = g_render_done[idx],
                                 .stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT};
    VkCommandBufferSubmitInfo cbi = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO, .commandBuffer = cb};
    VkSubmitInfo2 si = {.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2, .waitSemaphoreInfoCount = g_headless ? 0 : 1,
                        .pWaitSemaphoreInfos = &wait,
                        .commandBufferInfoCount = 1, .pCommandBufferInfos = &cbi, .signalSemaphoreInfoCount = g_headless ? 0 : 1,
                        .pSignalSemaphoreInfos = &sig};
    vkResetFences(c->device, 1, &g_fence[slot]);
    vk_queue_lock();
    r = vkQueueSubmit2(c->gfx_queue, 1, &si, g_fence[slot]);
    vk_queue_unlock();
    if (r == VK_SUCCESS) {
        if (thumb) {
            g_th_tag[thumbnail % (uint64_t)g_th_n] = 0;   // the copy is now in flight
            g_th_pending[slot] = thumbnail;
        }
        g_ts_on[slot] = (uint8_t)timed;
        g_flip_on = 1;
        g_flip_idx = idx;
        g_flip_antilag = antilag;
        if (!defer) flip_locked();
        g_frame++;
        ret = 1;
    } else {
        vk_device_fault_report(r);
        rt_log("gfx: present submit failed (%d, slot=%u, frame=%u)", (int)r, slot, g_frame);
        // Submit failed after vkResetFences and vkAcquireNextImageKHR: the acquire's signal on g_acquire[slot] may still
        // be pending (a failed submit leaves the semaphore as it was), so the device idles under the queue lock before
        // the pair is recreated: g_fence[slot] signalled so the next present does not stall 5 s on an unsignalled
        // fence, g_acquire[slot] unsignalled. The swapchain is marked dirty to reclaim the unpresented image idx.
        vk_queue_lock();
        vkDeviceWaitIdle(c->device);
        vk_queue_unlock();
        vkDestroyFence(c->device, g_fence[slot], NULL);
        vkDestroySemaphore(c->device, g_acquire[slot], NULL);
        g_fence[slot] = VK_NULL_HANDLE, g_acquire[slot] = VK_NULL_HANDLE;   // the top of the next present re-creates them
        if (r != VK_ERROR_DEVICE_LOST) gfx_window_mark_dirty();
        ret = -1;
    }
    if (cap && r == VK_SUCCESS) {
        // The capture is read only once the copy into it is done. A wait that fails leaves it unread and no capture
        // valid (the copy may still be writing the buffer); the next present of this slot waits for the fence again
        // before its command buffer is reused, and the buffer is replaced only after the device idles (build_swapchain).
        VkResult cw = vkWaitForFences(c->device, 1, &g_fence[slot], VK_TRUE, 5000000000ull);
        if (cw == VK_SUCCESS) {
            vmaInvalidateAllocation(c->vma, g_cap_alloc, 0, VK_WHOLE_SIZE);
            g_cap_w = (int)g_sc_ext.width;
            g_cap_h = (int)g_sc_ext.height;
            g_cap_valid = 1;
            if (menu_shot) save_capture(menu_shot);
        } else {
            vk_device_fault_report(cw);
            g_cap_valid = 0;
            rt_log("gfx: the capture of this present was not kept: %s (%d)",
                   cw == VK_TIMEOUT ? "its copy did not finish in 5 s" : "it failed", (int)cw);
        }
    }
out:
    plat_rmutex_unlock(&g_pl);
    return ret;
}

int vk_present_image(VkImage src, VkImageLayout layout, VkFormat fmt, int w, int h, const int crop[4]) {
    return present_image(src, layout, fmt, w, h, crop, 0, 0, 0, NULL, 0, 0);
}

// vk_present_image for a caller that holds the present lock and called gfx_window_start before it took it
// (vk_framegen.c display_main). gfx_window_start takes the start lock, which must never be taken under the present
// lock: the exit (gfx_exit_release) holds the start lock while vk_present_release waits for the present lock.
int vk_present_image_held(VkImage src, VkImageLayout layout, VkFormat fmt, int w, int h, const int crop[4],
                          uint64_t thumbnail, uint64_t antilag) {
    return present_image(src, layout, fmt, w, h, crop, 0, 1, 0, NULL, thumbnail, antilag);
}

int vk_present_blit(VkImage src, VkImageLayout layout, VkFormat fmt, int w, int h, const int crop[4],
                    uint64_t thumbnail, uint64_t antilag) {
    return present_image(src, layout, fmt, w, h, crop, 1, 0, 0, NULL, thumbnail, antilag);
}

void vk_present_splash(VkImage src, int w, int h, const char *shot) {
    present_image(src, VK_IMAGE_LAYOUT_GENERAL, VK_FORMAT_R8G8B8A8_UNORM, w, h, NULL, 0, 0, 1, shot, 0, 0);
}

void vk_present_extent(uint32_t *w, uint32_t *h) {
    plat_rmutex_lock(&g_pl);
    *w = g_sc || g_headless ? g_sc_ext.width : 0, *h = g_sc || g_headless ? g_sc_ext.height : 0;
    plat_rmutex_unlock(&g_pl);
}

// The present lock, for a caller that must not present after vk_present_release freed what it presents (vk_framegen.c
// display_main): the release runs under it. The caller presents with vk_present_image_held, having called
// gfx_window_start before taking it.
void vk_present_lock(void) { plat_rmutex_lock(&g_pl); }
void vk_present_unlock(void) { plat_rmutex_unlock(&g_pl); }

void vk_present_flip(void) {
    plat_rmutex_lock(&g_pl);
    flip_locked();
    plat_rmutex_unlock(&g_pl);
}

// GfxBackend.window_resize: the window has its new drawable size already (gfx_window.c called wsys_resize); the
// swapchain follows it.
void vk_present_window_resize(void) {
    if (gfx_window_exiting()) return;
    plat_rmutex_lock(&g_pl);
    if (gfx_window_exiting()) { plat_rmutex_unlock(&g_pl); return; }   // the exit released the surface meanwhile
    create_swapchain();
    plat_rmutex_unlock(&g_pl);
}

// GfxBackend.exit_wait, before gfx_window.c's start lock: the queued present goes out. The present thread starts the
// window through gfx_window_start, which waits for that lock, so this wait must not hold it.
void vk_present_exit_wait(void) { vk_present_drain(); }

// GfxBackend.exit_release, under gfx_window.c's start lock: the device lets go of the window.
void vk_present_exit_release(void) { vk_present_release(); }

// Called by vk_shutdown before the device goes away, and by vk_present_exit_release; the window and its thread stay.
void vk_present_release(void) {
    VkCtx *c = vk_ctx();
    plat_rmutex_lock(&g_pl);
    if (c && g_started) {
        vk_queue_lock();
        vkDeviceWaitIdle(c->device);
        vk_queue_unlock();
        g_flip_on = 0;   // its blit is done (device idle); the swapchain goes away unpresented
        menu_vk_release();
        vk_fsr_release();
        vk_smaa_release();
        vk_crt_release();
        vk_fg_release();
        vk_dlssg_release();   // after frame generation's: nothing records a set once that is let go
        vk_fsr3fi_release();
        vk_color_release();
        vk_hdr_release();
        free_capture();
        free_thumbs();
        for (int i = 0; i < FRAMES; i++) {
            vkDestroySemaphore(c->device, g_acquire[i], NULL);
            vkDestroyFence(c->device, g_fence[i], NULL);
        }
        for (uint32_t i = 0; i < g_sc_n; i++) {
            vkDestroySemaphore(c->device, g_render_done[i], NULL);
            g_render_done[i] = VK_NULL_HANDLE;   // a later offscreen build must create fresh ones
            if (g_sc_view[i]) vkDestroyImageView(c->device, g_sc_view[i], NULL);
            g_sc_view[i] = VK_NULL_HANDLE;
            if (g_sc_img_alloc[i]) {   // the offscreen pool's images (g_headless)
                vmaDestroyImage(c->vma, g_sc_img[i], g_sc_img_alloc[i]);
                g_sc_img_alloc[i] = VK_NULL_HANDLE;
            }
        }
        if (g_pool) vkDestroyCommandPool(c->device, g_pool, NULL);
        if (g_sc) vkDestroySwapchainKHR(c->device, g_sc, NULL);
        if (g_surface) vkDestroySurfaceKHR(c->instance, g_surface, NULL);
        g_sc = VK_NULL_HANDLE; g_surface = VK_NULL_HANDLE; g_pool = VK_NULL_HANDLE; g_sc_n = 0; g_headless = 0;
        g_started = 0;     // the window and its thread stay; the next gfx_window_start makes a new surface
    }
    plat_rmutex_unlock(&g_pl);
}

// GfxBackend.window_start, under gfx_window.c's start lock: the device, the window, its surface and the swapchain;
// idempotent.
void vk_present_window_start(void) {
    if (gfx_window_exiting()) return;   // the surface is gone for good
    if (!g_started) {
        if (!vk_init()) rt_fatal("gfx: no usable Vulkan device (see the vk: lines above)");
        VkCtx *c = vk_ctx();
        static int opened;
        if (!opened && !(opened = wsys_open())) rt_fatal("gfx: window creation failed");
        g_headless = cfg_get("DKB_HEADLESS") != NULL;
        g_surface = wsys_surface(c->instance);
        if (!g_surface && !g_headless) rt_fatal("gfx: no Vulkan surface for the window");

        VkCommandPoolCreateInfo pci = {.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
                                       .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT, .queueFamilyIndex = c->gfx_family};
        vkCreateCommandPool(c->device, &pci, NULL, &g_pool);
        VkCommandBufferAllocateInfo ai = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, .commandPool = g_pool,
                                          .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY, .commandBufferCount = FRAMES};
        vkAllocateCommandBuffers(c->device, &ai, g_cb);
        VkFenceCreateInfo fi = {.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO, .flags = VK_FENCE_CREATE_SIGNALED_BIT};
        VkSemaphoreCreateInfo semi = {.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
        for (int i = 0; i < FRAMES; i++) {
            vkCreateFence(c->device, &fi, NULL, &g_fence[i]);
            vkCreateSemaphore(c->device, &semi, NULL, &g_acquire[i]);
        }
        g_frame = 0;
        g_started = 1;
        plat_rmutex_lock(&g_pl);
        create_swapchain();
        plat_rmutex_unlock(&g_pl);
        int cw = 0, ch = 0;
        wsys_client_size(&cw, &ch);
        rt_log("gfx: window %dx%d at DPI %u, swapchain %ux%u format %d", cw, ch, gfx_window_dpi(), g_sc_ext.width,
               g_sc_ext.height, (int)g_sc_fmt);
    }
}
