// SPDX-License-Identifier: GPL-3.0-or-later
// The reactive mask for FSR 3.1 (reactive_mask = on | view | ab, off by default; issue #580). The temporal
// upscalers get camera-only motion vectors (vk_dlss.c vk_temporal_inputs): a character that moves while the camera is
// still gets the camera's motion, its history shows the old pose, and the face smears. One compute pass at the render
// size, before the upscale (shaders/reactive_mask.comp), marks the pixels whose picture does not match the last frame's
// at the place the motion vector points to, and FSR 3.1 takes that mask through its transparency-and-composition input
// (vk_fsr3.c evaluate), which tightens the clamp of the history to this frame's neighbourhood and ends its locks there.
// With objmv the rigid meshes and terrain that moved have their own vectors in the same image, drawn before this pass
// (vk_objmv_pass.c, from vk_temporal_inputs), so the mask is left with what still has the camera's. view shows the
// mask in red over the picture in grey in place of the picture (shaders/reactive_view.comp); ab turns the mask on in
// the B blocks of DKB_AB only, to compare the picture with and without it at nearly the same moment.
//
// The pass keeps the last frame's blurred luma at the render size (two images, used in turn). A frame after a gap or an
// FSR 3.1 evaluation without the mask, a size change or a history reset compares nothing, and its mask is 0. Its GPU
// time is measured with two timestamps and logged with the frame count every 1800 frames. The images (about 5 bytes a
// render pixel) go when reactive_mask is set to off and when FSR 3.1 lets its own images go (vk_fsr3.c
// vk_fsr3_idle_release); the next frame with the mask makes them again.
#include <stdio.h>
#include <string.h>

#include "cfg.h"
#include "host.h"
#include "nvn_api.h"
#include "temporal_idle.h"
#include "vk.h"

#include "reactive_mask_spv.h"
#include "reactive_view_spv.h"

// The difference of blurred luma (0..1) where the mask starts and where it is full. In the scene of #580 at 1280x720
// these marked the moving faces and left 1 to 3% of the static floor and rock marked (the floor's own animated texture
// among them).
#define MASK_LO 0.02f
#define MASK_HI 0.08f
#define RING 8   // timed passes in flight

typedef struct {
    VkImage image;
    VmaAllocation mem;
    VkImageView view;
} Img;

typedef struct {
    VkDescriptorSetLayout set;
    VkPipelineLayout layout;
    VkPipeline pipe;
} Pipe;

static struct {
    int tried, ok;
    Pipe mask, view;
    VkSampler linear;
    Img luma[2], mask_img;
    uint32_t w, h, cur;   // the images' size; luma[cur] is the last frame's
    int laid_out;         // the images have their first layout
    int have;             // a frame was measured: its luma is in luma[cur]
    uint64_t evals;       // FSR 3.1 evaluations so far, with the mask or without (calls of vk_reactive_record)
    uint64_t kept;        // the evaluation whose luma is in luma[cur]
    float jx, jy;         // that frame's jitter
    VkQueryPool qp;       // the pass's GPU time: a pair of timestamps per slot, read once its submission is done
    uint64_t qfence[RING];
    double ns;
    uint64_t timed, runs;
} R;

static uint64_t frames_now(void) { return __atomic_load_n(&gfx_counters.frames, __ATOMIC_RELAXED); }

// reactive_mask is off itself, as vk_reactive_mode last read it: not ab in an A block of DKB_AB, where the mask comes
// back with the next B block.
static int setting_off;

int vk_reactive_mode(void) {
    static uint64_t seen = ~0ull;
    static int mode;
    uint64_t f = frames_now();
    if (f != seen) {   // once a frame: the menu or a DKB_AB block may change it
        const char *v = cfg_value("DKB_REACTIVE_MASK");
        const int ab = !strcmp(v, "ab");
        mode = !strcmp(v, "on") ? 1 : !strcmp(v, "view") ? 2 : ab ? rt_ab() : 0;
        setting_off = !mode && !ab;
        seen = f;
    }
    return R.tried && !R.ok ? 0 : mode;
}

static int make_pipe(Pipe *p, const uint32_t *spv, size_t bytes, const VkDescriptorType *types, uint32_t n,
                     uint32_t push) {
    VkDevice d = vk_ctx()->device;
    VkDescriptorSetLayoutBinding b[8];
    for (uint32_t i = 0; i < n; i++)
        b[i] = (VkDescriptorSetLayoutBinding){i, types[i], 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL};
    VkDescriptorSetLayoutCreateInfo li = {.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
                                          .flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR,
                                          .bindingCount = n, .pBindings = b};
    if (vkCreateDescriptorSetLayout(d, &li, NULL, &p->set) != VK_SUCCESS) return 0;
    VkPushConstantRange pr = {VK_SHADER_STAGE_COMPUTE_BIT, 0, push};
    VkPipelineLayoutCreateInfo pi = {.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, .setLayoutCount = 1,
                                     .pSetLayouts = &p->set, .pushConstantRangeCount = 1, .pPushConstantRanges = &pr};
    if (vkCreatePipelineLayout(d, &pi, NULL, &p->layout) != VK_SUCCESS) return 0;
    VkShaderModuleCreateInfo mi = {.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, .codeSize = bytes,
                                   .pCode = spv};
    VkShaderModule m = VK_NULL_HANDLE;
    if (vkCreateShaderModule(d, &mi, NULL, &m) != VK_SUCCESS) return 0;
    VkComputePipelineCreateInfo ci = {.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
                                      .stage = {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                                                .stage = VK_SHADER_STAGE_COMPUTE_BIT, .module = m, .pName = "main"},
                                      .layout = p->layout};
    VkResult r = vkCreateComputePipelines(d, VK_NULL_HANDLE, 1, &ci, NULL, &p->pipe);
    vkDestroyShaderModule(d, m, NULL);
    return r == VK_SUCCESS;
}

static const VkDescriptorType MASK_BINDS[] = {VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
                                              VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
                                              VK_DESCRIPTOR_TYPE_STORAGE_IMAGE};
static const VkDescriptorType VIEW_BINDS[] = {VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
                                              VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                                              VK_DESCRIPTOR_TYPE_STORAGE_IMAGE};

typedef struct {
    int32_t size[2];
    float jitter[2], prev_jitter[2], lo, hi;
    int32_t flags;
} MaskPush;
_Static_assert(sizeof(MaskPush) == 36, "the push constants of shaders/reactive_mask.comp");

// The pipelines, the view's sampler and the timestamps, once. The FSR 3.1 path checked push descriptors and the
// storage formats before (vk_fsr3.c supported).
static int init(void) {
    R.tried = 1;
    VkCtx *c = vk_ctx();
    VkSamplerCreateInfo si = {.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO, .magFilter = VK_FILTER_LINEAR,
                              .minFilter = VK_FILTER_LINEAR, .mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST,
                              .addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
                              .addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
                              .addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE};
    VkQueryPoolCreateInfo qi = {.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO, .queryType = VK_QUERY_TYPE_TIMESTAMP,
                                .queryCount = 2 * RING};
    R.ok = vk_pipeline_push_fn() && vkCreateSampler(c->device, &si, NULL, &R.linear) == VK_SUCCESS &&
           make_pipe(&R.mask, reactive_mask_spv, sizeof reactive_mask_spv, MASK_BINDS, 5, sizeof(MaskPush)) &&
           make_pipe(&R.view, reactive_view_spv, sizeof reactive_view_spv, VIEW_BINDS, 3, 8);
    if (R.ok && c->props.limits.timestampComputeAndGraphics &&
        vkCreateQueryPool(c->device, &qi, NULL, &R.qp) != VK_SUCCESS)
        R.qp = VK_NULL_HANDLE;   // no timing
    rt_log(R.ok ? "reactive: the mask pass is ready" : "reactive: the mask pass could not be made: no mask");
    return R.ok;
}

static void drop(Img *t) {
    if (!t->image) return;
    vk_defer_view(t->view);
    vk_defer_image(t->image, t->mem);
    memset(t, 0, sizeof *t);
}

static void drop_all(void) {
    drop(&R.luma[0]), drop(&R.luma[1]), drop(&R.mask_img);
    R.w = R.h = 0, R.have = 0, R.laid_out = 0;
}

// The images go while the mask cannot be used, once the work recorded so far is done (drop_all); the next frame with
// the mask makes them again and compares nothing.
static void let_go(const char *why) {
    if (!R.mask_img.image) return;
    rt_log("reactive: %s: the %ux%u mask images let go; the next frame with the mask makes them again", why, R.w, R.h);
    drop_all();
}

static int make_image(Img *t, VkFormat fmt, uint32_t w, uint32_t h) {
    VkCtx *c = vk_ctx();
    VkImageCreateInfo ii = {.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, .imageType = VK_IMAGE_TYPE_2D, .format = fmt,
                            .extent = {w, h, 1}, .mipLevels = 1, .arrayLayers = 1, .samples = VK_SAMPLE_COUNT_1_BIT,
                            .tiling = VK_IMAGE_TILING_OPTIMAL,
                            .usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT};
    VmaAllocationCreateInfo ai = {.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE};
    if (vmaCreateImage(c->vma, &ii, &ai, &t->image, &t->mem, NULL) != VK_SUCCESS) return memset(t, 0, sizeof *t), 0;
    VkImageViewCreateInfo vi = {.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, .image = t->image,
                                .viewType = VK_IMAGE_VIEW_TYPE_2D, .format = fmt,
                                .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
    return vkCreateImageView(c->device, &vi, NULL, &t->view) == VK_SUCCESS;
}

// The images for inputs of w x h, made again when the size changes (the game's dynamic resolution).
static int images(uint32_t w, uint32_t h) {
    if (R.w == w && R.h == h && R.mask_img.image) return 1;
    drop_all();
    if (!make_image(&R.luma[0], VK_FORMAT_R16_SFLOAT, w, h) || !make_image(&R.luma[1], VK_FORMAT_R16_SFLOAT, w, h) ||
        !make_image(&R.mask_img, VK_FORMAT_R8_UNORM, w, h)) {
        drop_all();
        rt_log("reactive: the %ux%u mask images were not made: no mask this frame", w, h);
        return 0;
    }
    R.w = w, R.h = h;
    return 1;
}

static void barrier(VkCommandBuffer cb, VkPipelineStageFlags2 ss, VkAccessFlags2 sa) {
    VkMemoryBarrier2 m = {.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2, .srcStageMask = ss, .srcAccessMask = sa,
                          .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                          .dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT};
    VkDependencyInfo di = {.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .memoryBarrierCount = 1, .pMemoryBarriers = &m};
    vkCmdPipelineBarrier2(cb, &di);
}

// One dispatch of w x h pixels: n descriptors pushed in binding order (an image view each, with the linear sampler for
// a combined one) through the recorder, as vk_fsr3.c run does, the push constants, and a barrier for what reads it.
static void run(VkCommandBuffer cb, const Pipe *p, const VkDescriptorType *types, const VkImageView *views, uint32_t n,
                const void *push, uint32_t push_bytes, uint32_t w, uint32_t h) {
    VkDescriptorImageInfo ii[8];
    VkWriteDescriptorSet wr[8];
    for (uint32_t i = 0; i < n; i++) {
        const VkSampler sampler = types[i] == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER ? R.linear : VK_NULL_HANDLE;
        ii[i] = (VkDescriptorImageInfo){sampler, views[i], VK_IMAGE_LAYOUT_GENERAL};
        wr[i] = (VkWriteDescriptorSet){.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = i,
                                       .descriptorCount = 1, .descriptorType = types[i], .pImageInfo = &ii[i]};
    }
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p->pipe);
    rec_push(vk_pipeline_push_fn(), cb, VK_PIPELINE_BIND_POINT_COMPUTE, p->layout, 0, n, wr);
    vkCmdPushConstants(cb, p->layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, push_bytes, push);
    vkCmdDispatch(cb, (w + 7) / 8, (h + 7) / 8, 1);
    barrier(cb, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_WRITE_BIT);
}

// Float and _SRGB colour holds light, not the perceptual values the comparison is made on (vk_fsr4.c perceptual).
static int linear_format(VkFormat f) {
    switch (f) {
    case VK_FORMAT_R16G16B16A16_SFLOAT: case VK_FORMAT_R32G32B32A32_SFLOAT: case VK_FORMAT_B10G11R11_UFLOAT_PACK32:
    case VK_FORMAT_R8G8B8A8_SRGB: case VK_FORMAT_B8G8R8A8_SRGB: case VK_FORMAT_A8B8G8R8_SRGB_PACK32:
        return 1;
    default:
        return 0;
    }
}

// The timestamps of slots whose submission is done go into the average; then this pass takes a free slot, or none.
static int time_slot(uint64_t fence) {
    if (!R.qp) return -1;
    uint64_t done = vk_sync_fence_done();
    int free_slot = -1;
    for (int i = 0; i < RING; i++) {
        if (R.qfence[i] && R.qfence[i] <= done) {
            uint64_t ts[2];
            if (vkGetQueryPoolResults(vk_ctx()->device, R.qp, 2 * (uint32_t)i, 2, sizeof ts, ts, sizeof ts[0],
                                      VK_QUERY_RESULT_64_BIT) == VK_SUCCESS && ts[1] > ts[0]) {
                R.ns += (double)(ts[1] - ts[0]) * vk_ctx()->props.limits.timestampPeriod;
                R.timed++;
            }
            R.qfence[i] = 0;
        }
        if (!R.qfence[i] && free_slot < 0) free_slot = i;
    }
    if (free_slot >= 0) R.qfence[free_slot] = fence;
    return free_slot;
}

VkImageView vk_reactive_record(VkCommandBuffer cb, uint64_t fence, VkImageView color, VkFormat color_format,
                               const VkTemporalIn *t, uint32_t w, uint32_t h) {
    const uint64_t eval = ++R.evals;   // vk_fsr3.c vk_fsr3_record calls this at each evaluation, mask or not
    if (!vk_reactive_mode()) {
        if (setting_off) let_go("reactive_mask is off");
        return VK_NULL_HANDLE;
    }
    if ((!R.tried && !init()) || !R.ok || !images(w, h)) return VK_NULL_HANDLE;
    const uint32_t cur = R.cur ^ 1u, prev = R.cur;
    // The luma compared must have been kept at the evaluation just before this one: the motion vectors lead back to
    // that evaluation's camera (vk_dlss.c vk_temporal_inputs, vk_temporal_done), and reset is set when there is none
    // (a frame without a scene just before, a gap of more than two presented frames). An evaluation with the mask off
    // in between (the setting off for a frame, an A block of ab) kept no luma. Evaluations are counted, not presented
    // frames (gfx_counters.frames): a presented frame without an evaluation (no upscale dispatch of the game's, a size
    // left to the game's upscaler) moves the frame count on, and the vectors still lead to the last evaluation.
    const int valid = R.have && !t->reset && R.kept == eval - 1;
    const MaskPush pc = {{(int32_t)w, (int32_t)h}, {t->jx, t->jy}, {R.jx, R.jy}, MASK_LO, MASK_HI,
                         valid | linear_format(color_format) << 1};
    const int slot = time_slot(fence);
    if (slot >= 0) {
        vkCmdResetQueryPool(cb, R.qp, 2 * (uint32_t)slot, 2);
        vkCmdWriteTimestamp2(cb, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, R.qp, 2 * (uint32_t)slot);
    }
    // The scene's colour and the motion pass are written by now (the caller's barriers); new images take their first
    // layout.
    barrier(cb, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_WRITE_BIT);
    if (!R.laid_out) {
        const Img *all[3] = {&R.luma[0], &R.luma[1], &R.mask_img};
        VkImageMemoryBarrier2 b[3];
        for (int i = 0; i < 3; i++)
            b[i] = (VkImageMemoryBarrier2){.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
                                           .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                                           .dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT,
                                           .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED, .newLayout = VK_IMAGE_LAYOUT_GENERAL,
                                           .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                                           .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED, .image = all[i]->image,
                                           .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
        VkDependencyInfo di = {.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .imageMemoryBarrierCount = 3,
                               .pImageMemoryBarriers = b};
        vkCmdPipelineBarrier2(cb, &di);
        R.laid_out = 1;
    }
    run(cb, &R.mask, MASK_BINDS,
        (VkImageView[]){color, t->mv, R.luma[prev].view, R.luma[cur].view, R.mask_img.view}, 5, &pc, sizeof pc, w, h);
    if (slot >= 0) vkCmdWriteTimestamp2(cb, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, R.qp, 2 * (uint32_t)slot + 1);
    R.cur = cur, R.have = 1, R.kept = eval, R.jx = t->jx, R.jy = t->jy;
    if (++R.runs == 1 || R.runs % 1800 == 0) {
        rt_log("reactive: %llu frames with the mask, %ux%u, colour format %d (%s); mask pass %.3f ms of GPU time a "
               "frame (%llu timed)", (unsigned long long)R.runs, w, h, (int)color_format,
               pc.flags & 2 ? "linear" : "perceptual", R.timed ? R.ns / 1e6 / (double)R.timed : 0.0,
               (unsigned long long)R.timed);
        R.ns = 0, R.timed = 0;
    }
    return R.mask_img.view;
}

void vk_reactive_show(VkCommandBuffer cb, VkImageView picture, VkImageView out, uint32_t ow, uint32_t oh) {
    const int32_t size[2] = {(int32_t)ow, (int32_t)oh};
    run(cb, &R.view, VIEW_BINDS, (VkImageView[]){picture, R.mask_img.view, out}, 3, size, sizeof size, ow, oh);
}

void vk_reactive_idle_release(const char *what) {
    char why[64];
    snprintf(why, sizeof why, "%s for %u frames", what, TEMPORAL_IDLE_FRAMES);
    let_go(why);
}

void vk_reactive_release(void) {   // device idle
    VkCtx *c = vk_ctx();
    if (!R.tried || !c) return;
    Img *all[3] = {&R.luma[0], &R.luma[1], &R.mask_img};
    for (int i = 0; i < 3; i++) {
        if (all[i]->view) vkDestroyImageView(c->device, all[i]->view, NULL);
        if (all[i]->image) vmaDestroyImage(c->vma, all[i]->image, all[i]->mem);
    }
    Pipe *pipes[2] = {&R.mask, &R.view};
    for (int i = 0; i < 2; i++) {
        if (pipes[i]->pipe) vkDestroyPipeline(c->device, pipes[i]->pipe, NULL);
        if (pipes[i]->layout) vkDestroyPipelineLayout(c->device, pipes[i]->layout, NULL);
        if (pipes[i]->set) vkDestroyDescriptorSetLayout(c->device, pipes[i]->set, NULL);
    }
    if (R.linear) vkDestroySampler(c->device, R.linear, NULL);
    if (R.qp) vkDestroyQueryPool(c->device, R.qp, NULL);
    memset(&R, 0, sizeof R);
}
