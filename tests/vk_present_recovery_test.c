// Exercise the real blit, slot reuse and flip paths. The fake driver controls only their Vulkan results.
#include <assert.h>
#include "cfg.h"
#include "flight.h"
#include "gfx_wsys.h"
#include "nvn_api.h"
#include "ui/menu.h"
#include "vk.h"
#include "vk_dlssg.h"
#include "platform/platform.h"
#include "vk_present_recovery_stubs.h"
#include "vk_present.c"

#define HANDLE(type, value) ((type)(uintptr_t)(value))
static VkCtx ctx;
static uint64_t tags[8], marker, presented_marker[8];
static unsigned waits, acquires, submits, presents, markers;
static int dirty;
static uintptr_t next_handle = 100;
static VkResult wait_result, acquire_result, submit_result;

VkCtx *vk_ctx(void) { return &ctx; }
GfxStats gfx_counters;
static const char *present_value = "";   // DKB_VK_PRESENT as the test sets it
static unsigned settings_calls;
const char *cfg_value(const char *key) { return !strcmp(key, "DKB_VK_PRESENT") ? present_value : ""; }
// The present path hands its settings callback here on every present: first is 1 on the first call only, as
// gfx_window.c gfx_window_settings_live does when no change has been applied yet.
void gfx_window_settings_live(void (*backend)(int first)) { backend(settings_calls++ == 0); }
void gfx_fit_rect(int cw, int ch, int dw, int dh, int out[4]) {
    (void)cw; (void)ch;
    out[0] = out[1] = 0; out[2] = dw; out[3] = dh;
}
void gfx_window_mark_dirty(void) { dirty = 1; }
int gfx_window_dirty(void) { return dirty; }
int gfx_window_take_dirty(void) { int was = dirty; dirty = 0; return was; }
void wsys_client_size(int *w, int *h) { *w = *h = 16; }
void vk_antilag_present(uint64_t frame) {
    if (frame) { markers++; marker = frame; }
}
VKAPI_ATTR VkResult VKAPI_CALL vkGetPhysicalDeviceSurfaceCapabilitiesKHR(VkPhysicalDevice pd, VkSurfaceKHR surface,
                                                                        VkSurfaceCapabilitiesKHR *caps) {
    (void)pd; (void)surface;
    *caps = (VkSurfaceCapabilitiesKHR){.minImageCount = 1, .currentExtent = {16, 16}};
    return VK_SUCCESS;
}
VKAPI_ATTR VkResult VKAPI_CALL vkGetPhysicalDeviceSurfaceFormatsKHR(VkPhysicalDevice pd, VkSurfaceKHR surface,
                                                                   uint32_t *n, VkSurfaceFormatKHR *formats) {
    (void)pd; (void)surface;
    *n = 1;
    if (formats) *formats = (VkSurfaceFormatKHR){g_sc_fmt, VK_COLOR_SPACE_SRGB_NONLINEAR_KHR};
    return VK_SUCCESS;
}
VKAPI_ATTR VkResult VKAPI_CALL vkGetPhysicalDeviceSurfacePresentModesKHR(VkPhysicalDevice pd, VkSurfaceKHR surface,
                                                                        uint32_t *n, VkPresentModeKHR *modes) {
    (void)pd; (void)surface;
    *n = 1;
    if (modes) *modes = VK_PRESENT_MODE_FIFO_KHR;
    return VK_SUCCESS;
}
VKAPI_ATTR VkResult VKAPI_CALL vkCreateSwapchainKHR(VkDevice dev, const VkSwapchainCreateInfoKHR *ci,
                                                   const VkAllocationCallbacks *alloc, VkSwapchainKHR *sc) {
    (void)dev; (void)alloc;
    assert(ci->oldSwapchain == HANDLE(VkSwapchainKHR, 1));
    *sc = HANDLE(VkSwapchainKHR, 2);
    return VK_SUCCESS;
}
VKAPI_ATTR VkResult VKAPI_CALL vkGetSwapchainImagesKHR(VkDevice dev, VkSwapchainKHR sc, uint32_t *n, VkImage *images) {
    (void)dev;
    assert(sc == HANDLE(VkSwapchainKHR, 2) && *n >= FRAMES);
    *n = FRAMES;
    for (uint32_t i = 0; i < *n; ++i) images[i] = HANDLE(VkImage, next_handle++);
    return VK_SUCCESS;
}
VKAPI_ATTR VkResult VKAPI_CALL vkWaitForFences(VkDevice dev, uint32_t n, const VkFence *f, VkBool32 all, uint64_t ns) {
    (void)dev;
    assert(n == 1 && *f && all && ns == UINT64_C(5000000000));
    waits++;
    return wait_result;
}
VKAPI_ATTR VkResult VKAPI_CALL vkAcquireNextImageKHR(VkDevice dev, VkSwapchainKHR sc, uint64_t ns,
                                                     VkSemaphore sem, VkFence f, uint32_t *idx) {
    (void)dev;
    assert(sc == g_sc && ns == UINT64_C(1000000000) && sem && !f);
    acquires++;
    // This driver's successful acquire signals immediately.
    *idx = g_frame % g_sc_n;
    return acquire_result;
}
VKAPI_ATTR void VKAPI_CALL vkGetPhysicalDeviceFormatProperties(VkPhysicalDevice pd, VkFormat fmt, VkFormatProperties *p) {
    (void)pd; (void)fmt;
    *p = (VkFormatProperties){.optimalTilingFeatures = VK_FORMAT_FEATURE_BLIT_SRC_BIT};
}
VKAPI_ATTR VkResult VKAPI_CALL vkQueueSubmit2(VkQueue q, uint32_t n, const VkSubmitInfo2 *si, VkFence f) {
    (void)q;
    unsigned slot = g_frame % FRAMES;
    assert(n == 1 && f && f == g_fence[slot]);
    assert(si->waitSemaphoreInfoCount == 1 && si->pWaitSemaphoreInfos->semaphore == g_acquire[slot]);
    assert(si->signalSemaphoreInfoCount == 1 && si->pSignalSemaphoreInfos->semaphore == g_render_done[g_frame % g_sc_n]);
    submits++;
    return submit_result;
}
VKAPI_ATTR VkResult VKAPI_CALL vkQueuePresentKHR(VkQueue q, const VkPresentInfoKHR *pi) {
    (void)q;
    assert(pi->swapchainCount == 1 && *pi->pSwapchains == g_sc);
    assert(pi->waitSemaphoreCount == 1 && *pi->pWaitSemaphores == g_render_done[*pi->pImageIndices]);
    assert(presents < sizeof presented_marker / sizeof presented_marker[0]);
    presented_marker[presents++] = marker;
    marker = 0;
    return VK_SUCCESS;
}
VKAPI_ATTR VkResult VKAPI_CALL vkCreateFence(VkDevice dev, const VkFenceCreateInfo *ci,
                                              const VkAllocationCallbacks *alloc, VkFence *f) {
    (void)dev; (void)alloc;
    assert(ci->flags == VK_FENCE_CREATE_SIGNALED_BIT);
    *f = HANDLE(VkFence, next_handle++);
    return VK_SUCCESS;
}
VKAPI_ATTR VkResult VKAPI_CALL vkCreateSemaphore(VkDevice dev, const VkSemaphoreCreateInfo *ci,
                                                  const VkAllocationCallbacks *alloc, VkSemaphore *s) {
    (void)dev; (void)alloc;
    assert(!ci->flags);
    *s = HANDLE(VkSemaphore, next_handle++);
    return VK_SUCCESS;
}

static int blit(uint64_t frame, uint64_t anti) {
    return vk_present_blit(HANDLE(VkImage, 1), VK_IMAGE_LAYOUT_GENERAL, g_sc_fmt, 16, 16, NULL, frame, anti);
}
static int made(void) {
    return vk_present_image(HANDLE(VkImage, 2), VK_IMAGE_LAYOUT_GENERAL, g_sc_fmt, 16, 16, NULL);
}

int main(void) {
    g_sc = HANDLE(VkSwapchainKHR, 1);
    g_sc_n = FRAMES;
    g_sc_ext = (VkExtent2D){16, 16};
    g_sc_fmt = g_th_fmt = VK_FORMAT_B8G8R8A8_UNORM;
    for (int i = 0; i < FRAMES; ++i) {
        g_fence[i] = HANDLE(VkFence, next_handle++);
        g_acquire[i] = HANDLE(VkSemaphore, next_handle++);
        g_render_done[i] = HANDLE(VkSemaphore, next_handle++);
        g_sc_img[i] = HANDLE(VkImage, next_handle++);
        g_cb[i] = HANDLE(VkCommandBuffer, next_handle++);
    }
    g_th_buf = HANDLE(VkBuffer, 1); g_th_img = HANDLE(VkImage, 1);
    g_th_n = 8; g_th_tag = tags; tags[1] = 1;

    wait_result = VK_TIMEOUT;
    assert(blit(9, 19) == -1 && waits == 1 && !acquires && !submits);
    wait_result = VK_SUCCESS;
    acquire_result = VK_TIMEOUT;
    assert(blit(9, 19) == -1 && waits == 2 && acquires == 1 && !submits);
    acquire_result = VK_SUCCESS;
    assert(made() == 1 && presents == 1 && !markers && !g_th_pending[0]);

    // Failed submit after recording the thumbnail into slot 1. Its old image stays readable and no flip is queued.
    submit_result = VK_ERROR_OUT_OF_DEVICE_MEMORY;
    assert(blit(9, 19) == -1 && g_frame == 1 && !g_th_pending[1] && tags[1] == 1);
    vk_present_flip();
    assert(presents == 1 && !markers);

    // The next generated frame retries the slot. Its thumbnail and marker cannot inherit the failed frame's IDs.
    submit_result = VK_SUCCESS;
    assert(made() == 1 && g_frame == 2 && g_fence[1] && g_acquire[1]);
    assert(tags[1] == 1 && !g_th_pending[1] && !markers);
    assert(blit(17, 27) == 1 && g_th_pending[0] == 17 && !tags[1] && !markers);
    // A new present flushes the deferred game frame once with its own marker. A fence reuse publishes its thumbnail.
    assert(made() == 1 && presents == 4 && markers == 1 && presented_marker[2] == 27 && !presented_marker[3]);
    vk_present_flip();
    assert(made() == 1 && presents == 5 && markers == 1 && tags[1] == 17 && !g_th_pending[0]);
    // The presents passed the settings callback through. An unchanged DKB_VK_PRESENT leaves the window alone; a
    // changed one marks it dirty, so the next present rebuilds the swapchain in the new mode.
    assert(settings_calls >= 1 && !dirty);
    gfx_window_settings_live(present_setting_live);
    assert(!dirty);
    present_value = "mailbox";
    gfx_window_settings_live(present_setting_live);
    assert(gfx_window_take_dirty());
    gfx_window_settings_live(present_setting_live);
    assert(!dirty);
    puts("vk_present_recovery_test: ok");
    return 0;
}
