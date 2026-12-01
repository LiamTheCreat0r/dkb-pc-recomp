// DKB_OBJMV=2 and up (issue #580): motion vectors of the rigid meshes, terrain chunks and skinned characters that move
// by themselves. The temporal upscalers get vectors from the camera alone (vk_dlss.c vk_temporal_inputs,
// shaders/dlss_mv.comp): a pixel's depth is taken back through last frame's view-projection, so whatever moves on its
// own (the talking rock creature's beak, a rotating prop, a character's face) gets the motion of a still surface and
// smears. The store (vk_objmv.c) keeps each draw's 3x4 world matrix (a skinned draw's: its palette of bone matrices)
// and finds the same object's in the frame before. Here, right after the camera's pass, the draws whose transform
// changed are drawn again into the motion vector image, with this frame's and last frame's transforms and
// view-projections, so that their pixels get the object's own motion; every other pixel keeps the camera's vector.
//
// The vertex shader is our own (shaders/objmv_vs.vert): the draw's attribute 0 through the two object-to-clip matrices.
// It is right for the game's rigid and terrain shaders, which take location 0 through those matrices and nothing else
// (read in their SPIR-V); a shader that also moved its vertices would put our fragments elsewhere than the game's. The
// scene depth decides which fragments count (objmv_fs.frag): our float operations differ from the game's, so the depth
// is close but not equal, and a fragment is kept when its distance from the camera is within TOL of the scene's,
// relative to the distance. That also leaves out what the scene shows in front of the object, the holes an alpha test
// cut into it and any vertex the game's shader moved.
//
// Skinned meshes (a palette of 3x4 world-space bone matrices in c4) go through their own vertex shader
// (shaders/objmv_skin.vert): each vertex is skinned with this frame's palette for where it is and with last frame's
// for where it was, with the influences the game's shader reads (vk_objmv.c skin_note). Both palettes go into a
// host-visible buffer of the frame (Up), free again when the submission is done. A position stream the game rewrites
// every frame, alternating between two buffers (the faces' morph targets), is copied on the GPU at the end of the pass
// into the history (Hist), from which the next frame's pass takes last frame's positions. Of the up to three draws of
// a character mesh (a depth pre-pass, then an opaque and a blended draw in the main pass, which write no depth), the
// pass takes the one that writes depth: its geometry is what the scene depth holds. A mesh that is never drawn with
// depth writes (blended only) keeps the vector of what lies behind it, which for an eyelash or an eye highlight is
// the face it sits on.
//
// One pipeline per position format (Vulkan's vertex input converts it), one per skinned vertex layout (the position,
// index and weight formats), and one more of each for the readback's fragment shader: in the scenes measured every
// draw had RGB32F positions. The run's total in the log says how many it made and which formats its draws had.
//
// Conventions, as dlss_mv.comp: the same image (R16G16_SFLOAT, render pixels, last frame's position minus this one,
// both ends without the jitter), drawn with the jitter the scene's draws had (vk_exec_draw.c record_fixed: the viewport
// moved by it, the y flip of a negative height), and the same last view-projection (the one vk_temporal_inputs reads).
// So the upscalers take the image unchanged.
//
// Where it runs: vk_temporal_inputs, on the replay thread, as the game's upscale dispatch is replayed, after the camera
// pass and its full barrier, into the same command buffer. Every scene pass comes before that dispatch in the
// submission's order, sliced or not (the slices are executed in the primary where their pass was), so the depth and the
// camera's vectors are complete there, as the camera pass needs them to be. The draws come from the store, which
// noted them in the walk's order on the replay thread, with their buffers as guest addresses: they are resolved to
// buffers here, on the same thread, so nothing is held from the draw to the pass, and a pool that went away in between
// simply drops the draw. The replay's own bindings are forgotten after the upscaler's work (vk_exec_draw.c op_dispatch,
// vk_exec_draw_new_cb), which covers this pass's too.
//
// DKB_OBJMV_READ=w<lo>-<hi>:<step>[,...] (world-clock seconds, as DKB_SHOTS; up to eight windows): on the first frame
// at or after each step, the camera's vectors, the vectors after the pass and, per pixel, the draw nearest the scene's
// depth with its difference are copied out and written to objmv-f<frame>.bin in DKB_SHOTS_DIR (or the working folder)
// once the GPU is done, with a table of the drawn draws and their matrices (a skinned draw's: the first bone of each
// palette). Debug only; see objmv_check.frag.
//
// DKB_OBJMV=ab keeps the store and its geometry notes in every frame and draws the pass in the B blocks of DKB_AB only
// (perf.c rt_ab), so that one run's "perf: ab frames" line gives the pass's cost. The summary lines give its recording
// time on the replay thread and its GPU time (two timestamps around it).
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "cfg.h"
#include "gfx.h"
#include "host.h"
#include "platform/platform.h"
#include "vk.h"
#include "vk_exec.h"
#include "vk_objmv.h"
#include "vk_spec.h"

#include "objmv_check_spv.h"
#include "objmv_fs_spv.h"
#include "objmv_skin_spv.h"
#include "objmv_view_spv.h"
#include "objmv_vs_spv.h"

// Largest difference between our fragment's distance from the camera and the scene's, relative to the distance, for
// the fragment to count as what the scene shows (objmv_fs.frag). Where the pass's fragments meet the scene's surface
// they do so to about 1e-4 of the distance (DKB_OBJMV=4 with DKB_OBJMV_READ, the camera still and turning); every
// tolerance from 3e-4 to 1e-2 kept the same rigid pixels to within 0.3 %, and an exact depth test only 27 to 39 % of
// them. 2e-3 also covers the depth buffer's precision on surfaces 1,000 to 5,000 units away.
#define TOL 2e-3f
#define TOL_READ 1e-2f   // the readback frames keep every fragment this near, and record its difference
#define VIEW_SCALE 8.0f  // DKB_OBJMV=3: the vector length shown at full brightness, in render pixels
#define PIPES 32
#define JOBS 3
#define UPS 4                   // the frames' upload buffers (palettes) in flight
#define HIST_BYTES (4u << 20)   // a frame's history of moving position streams (those measured: 25 KB each)
#define HIST_N 128
#define SUMMARY_FRAMES 1800

typedef struct {   // the push constants of the shaders (objmv_vs.vert, objmv_skin.vert), 240 bytes
    float now[16], prev[16];   // object space -> clip space, GLSL column-major (skinned: world space, less the
                               // palette's origin, -> clip space)
    float a[4];                // jitter x, y; tolerance; NVN depth mode -w..w
    float b[4];                // P22, P23, P32 of the projection
    float c[4];                // depth range near, far; draw number; readback round
    float vp[4];               // viewport x, y, width, height
    uint32_t d[4];             // skinned: this frame's and last frame's palette (vec4 index into Up), influences | 256
                               // when the one influence has weight 1, bones in the palette
    float on[4], op[4];        // skinned: this frame's and last frame's palette origin (xyz; w unused)
} Push;
_Static_assert(sizeof(Push) == 240, "objmv push constants");

static struct {
    int ok;                    // -1 not tried, 0 failed (logged), 1 ready
    VkDescriptorSetLayout dsl;
    VkPipelineLayout pl;
    VkSampler samp;
    VkShaderModule vs, fs, fc, sk;
    struct { VkFormat f[5]; int check, skin; VkPipeline p; } pipe[PIPES];   // f: position, indices 0 and 1, weights
    int npipe;
    int vok;                   // the view's pipeline: -1 not tried, 0 failed, 1 ready
    VkDescriptorSetLayout vdsl;
    VkPipelineLayout vpl;
    VkPipeline vpipe;
} P = {.ok = -1, .vok = -1};

// The draws of this frame's pass
enum { VB_POS, VB_I0, VB_I1, VB_W0, VB_W1, VB_PREV, VBS };   // the vertex bindings of objmv_skin.vert (rigid: VB_POS)
typedef struct {
    uint32_t id;
    uint8_t kind, moved, nvb;
    VkPipeline pipe;
    VkBuffer vb[VBS], ib, ab;
    VkDeviceSize vo[VBS], vsz[VBS], vst[VBS], io, ao;
    VkIndexType itype;
    VkPrimitiveTopology topo;
    VkBool32 restart;
    const VkObjmvGeo *g;
    const float *mnow, *mprev;
    uint32_t psize;            // skinned: palette bytes
    uint8_t pstream;           // skinned: last frame's position comes from the history (Hist), not this frame's stream
    uint8_t keep;              // skinned: its stream moves; copied into this frame's history after the draws
    Push pc;
} Item;
static Item *items;
static uint32_t nitems, citems;

// The draws of one frame already taken, by index buffer, count, base, position stream and block: the pre-pass and the
// main pass draw most meshes into the same depth with the same block, and once is enough.
#define SEEN 8192
static struct { uint64_t h; uint32_t gen; } seen[SEEN];
static uint32_t seen_gen;

static struct {   // counts, for the summary lines (rigid and terrain; sk_*: skinned)
    uint64_t frames, considered, unpaired, nogeo, other_target, other_cam, still, dup, unresolved, drawn, moved;
    uint64_t indirect, verts;
    uint64_t sk_considered, sk_rule, sk_unpaired, sk_other_cam, sk_nodw, sk_still, sk_dup, sk_unresolved, sk_drawn;
    uint64_t sk_moved, sk_stream, sk_verts, sk_noup, up_bytes, sk_nohist, hist_bytes;
    uint64_t cpu_ns, gpu_ns, gpu_n;  // the pass's recording on the replay thread; its GPU time over gpu_n frames
} W, R;
static uint64_t win_start;

// The pass's GPU time, between a timestamp before its first command and one after its last, in a ring of QSLOTS
// pairs: a pair is read back when its slot comes round again, QSLOTS frames later, without waiting (one not ready yet
// is not counted). Two timestamps a frame; summed in W for the summary line.
#define QSLOTS 8
static VkQueryPool qpool;
static int q_tried;
static uint8_t q_pending[QSLOTS];

static uint32_t gpu_time_begin(VkCommandBuffer cb, uint64_t frame) {
    VkCtx *c = vk_ctx();
    if (!q_tried) {
        q_tried = 1;
        VkQueryPoolCreateInfo qi = {.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
                                    .queryType = VK_QUERY_TYPE_TIMESTAMP, .queryCount = 2 * QSLOTS};
        if (!c->props.limits.timestampComputeAndGraphics ||
            vkCreateQueryPool(c->device, &qi, NULL, &qpool) != VK_SUCCESS)
            qpool = VK_NULL_HANDLE;   // no timing
    }
    const uint32_t s = (uint32_t)(frame % QSLOTS);
    if (!qpool) return s;
    if (q_pending[s]) {
        uint64_t ts[2];
        if (vkGetQueryPoolResults(c->device, qpool, 2 * s, 2, sizeof ts, ts, sizeof ts[0], VK_QUERY_RESULT_64_BIT) ==
                VK_SUCCESS && ts[1] >= ts[0])
            W.gpu_ns += (uint64_t)((double)(ts[1] - ts[0]) * c->props.limits.timestampPeriod), W.gpu_n++;
        q_pending[s] = 0;
    }
    vkCmdResetQueryPool(cb, qpool, 2 * s, 2);
    vkCmdWriteTimestamp2(cb, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, qpool, 2 * s);
    return s;
}

static void gpu_time_end(VkCommandBuffer cb, uint32_t s) {
    if (!qpool) return;
    vkCmdWriteTimestamp2(cb, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, qpool, 2 * s + 1);
    q_pending[s] = 1;
}

// A frame's upload buffer: the palettes its skinned draws read, host-visible, busy until the submission that reads it
// is done (vk_completion_add, as the readbacks). Made at the first frame with a skinned draw to draw.
typedef struct {
    int busy;
    VkBuffer buf;
    VmaAllocation a;
    uint8_t *map;
    VkDeviceSize size, used;
} Up;
static Up ups[UPS];

// The history: the moving position streams (the faces' morph targets) as this frame's pass read them on the GPU, for
// the next frame's pass. The game writes each frame's morphed positions into one of two buffers in turn, and guest
// memory is no record of them: while a frame is replayed the CPU's bytes of its stream can already differ from what
// the GPU draws, so they are copied where the GPU reads them, after this frame's draws. Two buffers in turn: this
// frame's submission writes one and reads the other, on the one queue, behind the full barriers around the pass. An
// entry is found again through the draw's partner (vk_objmv_moving_partner). Each buffer is made when a stream first
// goes into it.
typedef struct {
    VkBuffer buf;
    VmaAllocation a;
    uint64_t frame;            // the frame whose streams it holds; 0: none
    uint32_t n;
    VkDeviceSize used;
    struct { uint32_t id, stride; VkDeviceSize off, size; } e[HIST_N];
} Hist;
static Hist hist[2];
static int hcur;

static VkImage best;   // DKB_OBJMV_READ: the per-pixel nearest draw (R32_UINT), made at the first readback
static VmaAllocation best_a;
static VkImageView best_v;
static uint32_t best_w, best_h;

typedef struct {   // one readback, written by the completion thread once its submission is done
    int busy;
    VkBuffer buf;
    VmaAllocation a;
    void *map;
    VkDeviceSize size;
    uint32_t w, h, n;
    uint64_t frame;
    int64_t world;
    float jx, jy;
    double vp[16], prev_vp[16];
    float proj[16];
    void *rows;
    uint32_t crows;
} Job;
static Job jobs[JOBS];
typedef struct {   // the readback file's draw table, one row per draw of the pass in the order of the draw numbers
    uint32_t id;
    uint8_t kind, moved, op, vfmt;
    int32_t count, base;
    uint64_t ibuf, vs, fs, ind;
    float now[12], prev[12];
} Row;

static uint64_t mix(uint64_t h, uint64_t w) {
    h ^= w * 0x9e3779b97f4a7c15ull;
    h = (h << 31 | h >> 33) * 0xbf58476d1ce4e5b9ull;
    return h ^ (h >> 29);
}

static int once_seen(uint64_t h) {
    if (!h) h = 1;
    for (uint32_t i = (uint32_t)h & (SEEN - 1), k = 0; k < 64; k++, i = (i + 1) & (SEEN - 1)) {
        if (seen[i].gen != seen_gen) {
            seen[i].gen = seen_gen, seen[i].h = h;
            return 0;
        }
        if (seen[i].h == h) return 1;
    }
    return 0;   // a full stretch: drawn twice rather than lost
}

static VkShaderModule module(const uint32_t *code, size_t bytes) {
    VkShaderModuleCreateInfo mi = {.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, .codeSize = bytes,
                                   .pCode = code};
    VkShaderModule m = VK_NULL_HANDLE;
    return vkCreateShaderModule(vk_ctx()->device, &mi, NULL, &m) == VK_SUCCESS ? m : VK_NULL_HANDLE;
}

static int fail(const char *why) {
    rt_log("objmv: the motion pass is off: %s; the camera's motion vectors stay", why);
    return P.ok = 0;
}

// The pass's layout (push descriptors: the scene depth, the readback's image, the upload buffer) and shaders, at its
// first frame.
static int init(void) {
    if (P.ok >= 0) return P.ok;
    VkCtx *c = vk_ctx();
    if (!vk_pipeline_push_fn()) return fail("no push descriptors");
    if (c->props.limits.maxPushConstantsSize < sizeof(Push)) return fail("too few push constant bytes");
    VkDescriptorSetLayoutBinding b[3] = {
        {0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, NULL},
        {1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_FRAGMENT_BIT, NULL},
        {2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_VERTEX_BIT, NULL}};
    VkDescriptorSetLayoutCreateInfo dci = {.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
                                           .flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR,
                                           .bindingCount = 3, .pBindings = b};
    VkPushConstantRange pr = {VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(Push)};
    VkSamplerCreateInfo si = {.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO, .magFilter = VK_FILTER_NEAREST,
                              .minFilter = VK_FILTER_NEAREST, .mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST,
                              .addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
                              .addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
                              .addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE};
    if (vkCreateDescriptorSetLayout(c->device, &dci, NULL, &P.dsl) != VK_SUCCESS)
        return fail("no descriptor set layout");
    VkPipelineLayoutCreateInfo li = {.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, .setLayoutCount = 1,
                                     .pSetLayouts = &P.dsl, .pushConstantRangeCount = 1, .pPushConstantRanges = &pr};
    if (vkCreatePipelineLayout(c->device, &li, NULL, &P.pl) != VK_SUCCESS ||
        vkCreateSampler(c->device, &si, NULL, &P.samp) != VK_SUCCESS)
        return fail("no pipeline layout or sampler");
    P.vs = module(objmv_vs_spv, sizeof objmv_vs_spv), P.fs = module(objmv_fs_spv, sizeof objmv_fs_spv);
    P.fc = module(objmv_check_spv, sizeof objmv_check_spv), P.sk = module(objmv_skin_spv, sizeof objmv_skin_spv);
    if (!P.vs || !P.fs || !P.fc || !P.sk) return fail("a shader module could not be made");
    return P.ok = 1;
}

// The pipeline for a vertex layout: f[0] the position format; skinned, f[1] and f[2] the two index attributes' formats
// and f[3] and f[4] the weights'. One vertex binding per attribute (skinned: VB_* order, last frame's position in the
// position's format; the strides set at the bind), the triangle topologies and primitive restart dynamic, no culling
// (the depth test keeps the side the scene shows), into one R16G16_SFLOAT target.
static VkPipeline pipe_for(const VkFormat f[5], int skin, int check) {
    const int nf = skin ? 5 : 1;
    for (int i = 0; i < P.npipe; i++)
        if (P.pipe[i].skin == skin && P.pipe[i].check == check && !memcmp(P.pipe[i].f, f, nf * sizeof *f))
            return P.pipe[i].p;
    if (P.npipe == PIPES) return VK_NULL_HANDLE;
    VkPipelineShaderStageCreateInfo st[2] = {
        {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = VK_SHADER_STAGE_VERTEX_BIT,
         .module = skin ? P.sk : P.vs, .pName = "main"},
        {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = VK_SHADER_STAGE_FRAGMENT_BIT,
         .module = check ? P.fc : P.fs, .pName = "main"}};
    VkVertexInputBindingDescription vb[VBS];
    VkVertexInputAttributeDescription va[VBS];
    const uint32_t n = skin ? VBS : 1;
    for (uint32_t i = 0; i < n; i++) {
        vb[i] = (VkVertexInputBindingDescription){i, 16, VK_VERTEX_INPUT_RATE_VERTEX};
        va[i] = (VkVertexInputAttributeDescription){i, i, i == VB_PREV ? f[0] : f[i], 0};
    }
    VkPipelineVertexInputStateCreateInfo vi = {.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
                                               .vertexBindingDescriptionCount = n, .pVertexBindingDescriptions = vb,
                                               .vertexAttributeDescriptionCount = n,
                                               .pVertexAttributeDescriptions = va};
    VkPipelineInputAssemblyStateCreateInfo ia = {.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
                                                 .topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST};
    VkPipelineViewportStateCreateInfo vps = {.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO};
    VkPipelineRasterizationStateCreateInfo rs = {.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
                                                 .polygonMode = VK_POLYGON_MODE_FILL, .cullMode = VK_CULL_MODE_NONE,
                                                 .frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE, .lineWidth = 1.0f};
    VkPipelineMultisampleStateCreateInfo ms = {.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
                                               .rasterizationSamples = VK_SAMPLE_COUNT_1_BIT};
    VkPipelineDepthStencilStateCreateInfo ds = {.sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
    VkPipelineColorBlendAttachmentState ba = {.colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT};
    VkPipelineColorBlendStateCreateInfo cb = {.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
                                              .attachmentCount = 1, .pAttachments = &ba};
    VkDynamicState dyn[] = {VK_DYNAMIC_STATE_VIEWPORT_WITH_COUNT, VK_DYNAMIC_STATE_SCISSOR_WITH_COUNT,
                            VK_DYNAMIC_STATE_PRIMITIVE_TOPOLOGY, VK_DYNAMIC_STATE_PRIMITIVE_RESTART_ENABLE,
                            VK_DYNAMIC_STATE_VERTEX_INPUT_BINDING_STRIDE};
    VkPipelineDynamicStateCreateInfo dy = {.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
                                           .dynamicStateCount = sizeof dyn / sizeof *dyn, .pDynamicStates = dyn};
    VkFormat cf = VK_FORMAT_R16G16_SFLOAT;
    VkPipelineRenderingCreateInfo ri = {.sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO,
                                        .colorAttachmentCount = 1, .pColorAttachmentFormats = &cf};
    VkGraphicsPipelineCreateInfo gi = {.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO, .pNext = &ri,
                                       .stageCount = 2, .pStages = st, .pVertexInputState = &vi,
                                       .pInputAssemblyState = &ia, .pViewportState = &vps, .pRasterizationState = &rs,
                                       .pMultisampleState = &ms, .pDepthStencilState = &ds, .pColorBlendState = &cb,
                                       .pDynamicState = &dy, .layout = P.pl};
    VkPipeline p = VK_NULL_HANDLE;
    if (vkCreateGraphicsPipelines(vk_ctx()->device, VK_NULL_HANDLE, 1, &gi, NULL, &p) != VK_SUCCESS) {
        rt_log("objmv: no pipeline for position format %d%s: its draws keep the camera's motion", (int)f[0],
               skin ? " (skinned)" : "");
        p = VK_NULL_HANDLE;
    }
    memset(P.pipe[P.npipe].f, 0, sizeof P.pipe[P.npipe].f);
    memcpy(P.pipe[P.npipe].f, f, nf * sizeof *f);
    P.pipe[P.npipe].skin = skin, P.pipe[P.npipe].check = check, P.pipe[P.npipe++].p = p;
    return p;
}

static void barrier_all(VkCommandBuffer cb, VkPipelineStageFlags2 dst_stage, VkAccessFlags2 dst_access) {
    VkMemoryBarrier2 m = {.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
                          .srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                          .srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT, .dstStageMask = dst_stage,
                          .dstAccessMask = dst_access};
    VkDependencyInfo di = {.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .memoryBarrierCount = 1, .pMemoryBarriers = &m};
    vkCmdPipelineBarrier2(cb, &di);
}

static void full_barrier(VkCommandBuffer cb) {
    barrier_all(cb, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT);
}

// a row-major 4x4 (double) times a 3x4 row-major world matrix (rows 0-2, row 3 0 0 0 1), into GLSL's column-major
static void mvp(const double vp[16], const float *m, float out[16]) {
    for (int r = 0; r < 4; r++)
        for (int c = 0; c < 4; c++) {
            double v = vp[r * 4 + 3] * (c == 3);
            for (int k = 0; k < 3; k++) v += vp[r * 4 + k] * (double)m[k * 4 + c];
            out[c * 4 + r] = (float)v;
        }
}

// a row-major 4x4 (double) times a translation by o, into GLSL's column-major: a skinned draw's palette goes to the GPU
// less its origin o, so that the shader's float sums stay small (up_palette)
static void vp_at(const double vp[16], const double o[3], float out[16]) {
    for (int r = 0; r < 4; r++) {
        for (int c = 0; c < 3; c++) out[c * 4 + r] = (float)vp[r * 4 + c];
        out[12 + r] = (float)(vp[r * 4 + 3] + vp[r * 4] * o[0] + vp[r * 4 + 1] * o[1] + vp[r * 4 + 2] * o[2]);
    }
}

// ---- the readback (DKB_OBJMV_READ)

// Up to eight windows, separated by commas, each read like DKB_SHOTS's world form
#define WINDOWS 8
static struct { int parsed, n; int64_t lo[WINDOWS], hi[WINDOWS], step[WINDOWS], next[WINDOWS]; const char *dir; } RB;

static int read_wanted(void) {
    if (!RB.parsed) {
        RB.parsed = 1;
        const char *e = cfg_get("DKB_OBJMV_READ");
        for (const char *p = e; p && *p && RB.n < WINDOWS; p = strchr(p, ',') ? strchr(p, ',') + 1 : NULL) {
            double l, h, s;
            if (p[0] != 'w' || sscanf(p + 1, "%lf-%lf:%lf", &l, &h, &s) != 3 || !(s > 0)) {
                rt_log("objmv: DKB_OBJMV_READ=%s is not w<lo>-<hi>:<step>[,...] (world seconds): no readback", e);
                RB.n = 0;
                break;
            }
            RB.lo[RB.n] = RB.next[RB.n] = (int64_t)(l * 1e6), RB.hi[RB.n] = (int64_t)(h * 1e6);
            RB.step[RB.n++] = (int64_t)(s * 1e6);
        }
        RB.dir = cfg_get("DKB_SHOTS_DIR") ? cfg_get("DKB_SHOTS_DIR") : ".";
        if (RB.n) plat_file_mkdir_p(RB.dir);
    }
    int64_t w = RB.n ? frame_step_world_us() : -1;
    int due = 0;
    for (int i = 0; i < RB.n && w >= 0; i++) {
        if (w < RB.next[i] || RB.next[i] > RB.hi[i]) continue;
        while (RB.next[i] <= w) RB.next[i] += RB.step[i];
        due = 1;
    }
    return due;
}

static int best_image(uint32_t w, uint32_t h, VkCommandBuffer cb) {
    if (best && best_w == w && best_h == h) return 1;
    VkCtx *c = vk_ctx();
    if (best) vk_defer_view(best_v), vk_defer_image(best, best_a), best = VK_NULL_HANDLE;
    VkImageCreateInfo ii = {.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, .imageType = VK_IMAGE_TYPE_2D,
                            .format = VK_FORMAT_R32_UINT, .extent = {w, h, 1}, .mipLevels = 1, .arrayLayers = 1,
                            .samples = VK_SAMPLE_COUNT_1_BIT,
                            .usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                                     VK_IMAGE_USAGE_TRANSFER_DST_BIT};
    VmaAllocationCreateInfo ai = {.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE};
    if (vmaCreateImage(c->vma, &ii, &ai, &best, &best_a, NULL) != VK_SUCCESS) return best = VK_NULL_HANDLE, 0;
    VkImageViewCreateInfo vi = {.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, .image = best,
                                .viewType = VK_IMAGE_VIEW_TYPE_2D, .format = VK_FORMAT_R32_UINT,
                                .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
    if (vkCreateImageView(c->device, &vi, NULL, &best_v) != VK_SUCCESS) {
        vk_defer_image(best, best_a), best = VK_NULL_HANDLE;
        return 0;
    }
    VkImageMemoryBarrier2 b = {.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
                               .dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                               .dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT,
                               .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED, .newLayout = VK_IMAGE_LAYOUT_GENERAL,
                               .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                               .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED, .image = best,
                               .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
    VkDependencyInfo di = {.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .imageMemoryBarrierCount = 1,
                           .pImageMemoryBarriers = &b};
    vkCmdPipelineBarrier2(cb, &di);
    best_w = w, best_h = h;
    return 1;
}

static Job *job_take(uint32_t w, uint32_t h) {
    VkDeviceSize need = 4ull * 4 * w * h;
    for (int i = 0; i < JOBS; i++) {
        Job *j = &jobs[i];
        if (__atomic_load_n(&j->busy, __ATOMIC_ACQUIRE)) continue;
        if (j->buf && j->size < need) vmaDestroyBuffer(vk_ctx()->vma, j->buf, j->a), j->buf = VK_NULL_HANDLE;
        if (!j->buf) {
            VkBufferCreateInfo bi = {.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = need,
                                     .usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT};
            VmaAllocationCreateInfo ai = {.usage = VMA_MEMORY_USAGE_AUTO,
                                          .flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT |
                                                   VMA_ALLOCATION_CREATE_MAPPED_BIT};
            VmaAllocationInfo info;
            if (vmaCreateBuffer(vk_ctx()->vma, &bi, &ai, &j->buf, &j->a, &info) != VK_SUCCESS || !info.pMappedData) {
                j->buf = VK_NULL_HANDLE;
                return NULL;
            }
            j->map = info.pMappedData, j->size = need;
        }
        j->w = w, j->h = h;
        return j;
    }
    return NULL;
}

static void copy_out(VkCommandBuffer cb, VkImage img, VkBuffer buf, VkDeviceSize at, uint32_t w, uint32_t h) {
    VkBufferImageCopy r = {.bufferOffset = at, .imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
                           .imageExtent = {w, h, 1}};
    vkCmdCopyImageToBuffer(cb, img, VK_IMAGE_LAYOUT_GENERAL, buf, 1, &r);
}

// The completion thread, once the submission with the copies is done: the file, then the job is free again.
static void job_write(void *arg) {
    Job *j = arg;
    vmaInvalidateAllocation(vk_ctx()->vma, j->a, 0, VK_WHOLE_SIZE);
    char path[PLAT_PATH_MAX];
    snprintf(path, sizeof path, "%s/objmv-f%06llu.bin", RB.dir, (unsigned long long)j->frame);
    FILE *f = fopen(path, "wb");
    if (f) {
        // header: magic, w, h, draws, frame, world us, jitter, tolerances, view-projections now and last, projection;
        // then the camera's vectors (w*h half2), the vectors after the pass (half2), the nearest draw per pixel (u32),
        // the scene depth (f32; zero when it could not be copied) and the table (Row)
        uint32_t hd[4] = {0x564d424fu, j->w, j->h, j->n};
        uint64_t fw[2] = {j->frame, (uint64_t)j->world};
        float fl[4] = {j->jx, j->jy, TOL, TOL_READ};
        fwrite(hd, sizeof hd, 1, f), fwrite(fw, sizeof fw, 1, f), fwrite(fl, sizeof fl, 1, f);
        fwrite(j->vp, sizeof j->vp, 1, f), fwrite(j->prev_vp, sizeof j->prev_vp, 1, f);
        fwrite(j->proj, sizeof j->proj, 1, f);
        fwrite(j->map, 4ull * 4 * j->w * j->h, 1, f);
        fwrite(j->rows, sizeof(Row), j->n, f);
        fclose(f);
    }
    __atomic_store_n(&j->busy, 0, __ATOMIC_RELEASE);
}

// ---- the pass

static void summary(const char *what, const typeof(W) *s) {
    if (!s->frames) return;
    double n = (double)s->frames;
    rt_log("objmv: motion pass, %s: %llu frames; per frame %.2f rigid and terrain draws not drawable (no depth test, "
           "instanced, byte indices, other primitives), %.1f into other depth targets, %.1f into the scene depth; of "
           "these %.1f without a partner, %.2f drawn with another camera, %.1f did not move (not drawn but in "
           "DKB_OBJMV=4), %.1f drawn twice in the frame (once is enough), %.2f whose buffers did not resolve; drawn "
           "%.2f (%.2f that moved, %.2f indirect), %.0f vertices of the direct ones", what,
           (unsigned long long)s->frames, s->nogeo / n, s->other_target / n, s->considered / n, s->unpaired / n,
           s->other_cam / n, s->still / n, s->dup / n, s->unresolved / n, s->drawn / n, s->moved / n, s->indirect / n,
           s->verts / n);
    rt_log("objmv: motion pass, %s, skinned draws: per frame %.1f into the scene depth; of these %.2f not taken by the "
           "bone rule (vk_objmv.c skin_note), %.2f without a partner, %.2f with another camera, %.1f that write no "
           "depth (%s), %.2f did not move, %.2f drawn twice in the frame, %.2f whose buffers did not resolve, %.2f "
           "without an upload buffer; drawn %.2f (%.2f that moved, %.2f with last frame's position stream from the "
           "history), %.0f vertices; %.1f KiB uploaded, %.1f KiB of moving streams kept in the history (%.2f that did "
           "not fit)", what, s->sk_considered / n, s->sk_rule / n, s->sk_unpaired / n, s->sk_other_cam / n,
           s->sk_nodw / n, vk_objmv_mode == VK_OBJMV_MODE_CHECK ? "drawn too in DKB_OBJMV=4" : "not drawn: the pass "
           "takes the mesh's draw that writes depth", s->sk_still / n, s->sk_dup / n, s->sk_unresolved / n,
           s->sk_noup / n, s->sk_drawn / n, s->sk_moved / n, s->sk_stream / n, s->sk_verts / n,
           (double)s->up_bytes / n / 1024, (double)s->hist_bytes / n / 1024, s->sk_nohist / n);
    rt_log("objmv: motion pass, %s, time: %.3f ms a frame recording it on the replay thread, %.3f ms of GPU time a "
           "frame (%llu frames timed)%s", what, (double)s->cpu_ns / n / 1e6,
           s->gpu_n ? (double)s->gpu_ns / (double)s->gpu_n / 1e6 : 0.0, (unsigned long long)s->gpu_n,
           vk_objmv_ab ? "; DKB_OBJMV=ab: the frames and draws above are the B blocks'" : "");
}

// The position formats (attribute 0's NVN vertex format) of the draws the pass took, by kind, for the run's log: how
// many it drew and how many item_make refused (a format that is not float, skinned an index format that is not
// unsigned or a weight format that is not float, a pipeline that could not be made, a buffer that did not resolve)
#define FMTS 16
static struct { uint8_t kind, vfmt; uint64_t drawn, failed; } fmts[FMTS];
static int nfmts;

static void fmt_count(uint8_t kind, uint8_t vfmt, int drawn) {
    int i = 0;
    while (i < nfmts && (fmts[i].kind != kind || fmts[i].vfmt != vfmt)) i++;
    if (i == nfmts) {
        if (nfmts == FMTS) return;
        fmts[nfmts++] = (typeof(fmts[0])){kind, vfmt, 0, 0};
    }
    if (drawn) fmts[i].drawn++;
    else fmts[i].failed++;
}

void vk_objmv_pass_log(const char *what) {
    typeof(W) t = R;
    const uint64_t *a = (const uint64_t *)&W;
    uint64_t *d = (uint64_t *)&t;
    for (size_t i = 0; i < sizeof t / sizeof *d; i++) d[i] += a[i];
    summary(what, &t);
    // The pipelines the pass made (the cost of the pass beside its draws), and the formats they were made for
    int made = 0;
    for (int i = 0; i < P.npipe; i++) made += P.pipe[i].p != VK_NULL_HANDLE;
    char line[1024];
    size_t o = 0;
    for (int i = 0; i < nfmts && o < sizeof line - 96; i++) {
        int type = GFX_TYPE_FLOAT;
        VkFormat f = vk_vertex_format(fmts[i].vfmt, &type);
        const char *k = fmts[i].kind == VK_OBJMV_SKINNED ? "skinned" : fmts[i].kind == VK_OBJMV_TERRAIN ? "terrain"
                                                                                                  : "rigid";
        o += (size_t)snprintf(line + o, sizeof line - o, "%s %s 0x%02x (VkFormat %d): drawn %llu, refused %llu",
                              i ? ";" : "", k, fmts[i].vfmt, (int)f, (unsigned long long)fmts[i].drawn,
                              (unsigned long long)fmts[i].failed);
    }
    rt_log("objmv: motion pass, %s, pipelines: %d made (one per position format and one per skinned vertex layout, "
           "and one more of each for DKB_OBJMV_READ's frames), %d could not be made; position formats of the draws "
           "taken:%s", what, made, P.npipe - made, nfmts ? line : " none");
}

static int resolve(uint64_t addr, uint64_t size, VkBuffer *b, VkDeviceSize *o, VkDeviceSize *avail) {
    VkMemSpan sp;
    if (!addr || !vk_mem_resolve(addr, size, &sp)) return 0;
    VK_MEM_USE(sp);
    if (!sp.buffer) return 0;
    *b = sp.buffer, *o = sp.offset;
    if (avail) *avail = sp.avail;
    return 1;
}

// The size in bytes of an attribute in one of the formats vk_pipeline.c vk_vertex_format returns (its table, and the
// 4-component formats it widens the 3-component 8- and 16-bit ones to); 0 for any other format.
static uint32_t attr_bytes(VkFormat f) {
    switch (f) {
    case VK_FORMAT_R8_UNORM: case VK_FORMAT_R8_SNORM: case VK_FORMAT_R8_USCALED: case VK_FORMAT_R8_SSCALED:
    case VK_FORMAT_R8_UINT: case VK_FORMAT_R8_SINT:
        return 1;
    case VK_FORMAT_R8G8_UNORM: case VK_FORMAT_R8G8_SNORM: case VK_FORMAT_R8G8_USCALED: case VK_FORMAT_R8G8_SSCALED:
    case VK_FORMAT_R8G8_UINT: case VK_FORMAT_R8G8_SINT: case VK_FORMAT_R16_SFLOAT: case VK_FORMAT_R16_UNORM:
    case VK_FORMAT_R16_SNORM: case VK_FORMAT_R16_USCALED: case VK_FORMAT_R16_SSCALED: case VK_FORMAT_R16_UINT:
    case VK_FORMAT_R16_SINT:
        return 2;
    case VK_FORMAT_R8G8B8_UNORM: case VK_FORMAT_R8G8B8_SNORM: case VK_FORMAT_R8G8B8_USCALED:
    case VK_FORMAT_R8G8B8_SSCALED: case VK_FORMAT_R8G8B8_UINT: case VK_FORMAT_R8G8B8_SINT:
        return 3;
    case VK_FORMAT_R8G8B8A8_UNORM: case VK_FORMAT_R8G8B8A8_SNORM: case VK_FORMAT_R8G8B8A8_USCALED:
    case VK_FORMAT_R8G8B8A8_SSCALED: case VK_FORMAT_R8G8B8A8_UINT: case VK_FORMAT_R8G8B8A8_SINT:
    case VK_FORMAT_B8G8R8A8_UNORM: case VK_FORMAT_R16G16_SFLOAT: case VK_FORMAT_R16G16_UNORM:
    case VK_FORMAT_R16G16_SNORM: case VK_FORMAT_R16G16_USCALED: case VK_FORMAT_R16G16_SSCALED:
    case VK_FORMAT_R16G16_UINT: case VK_FORMAT_R16G16_SINT: case VK_FORMAT_R32_SFLOAT: case VK_FORMAT_R32_UINT:
    case VK_FORMAT_R32_SINT: case VK_FORMAT_A2B10G10R10_UNORM_PACK32: case VK_FORMAT_A2B10G10R10_SNORM_PACK32:
    case VK_FORMAT_A2B10G10R10_USCALED_PACK32: case VK_FORMAT_A2B10G10R10_SSCALED_PACK32:
    case VK_FORMAT_A2B10G10R10_UINT_PACK32: case VK_FORMAT_A2B10G10R10_SINT_PACK32:
    case VK_FORMAT_B10G11R11_UFLOAT_PACK32:
        return 4;
    case VK_FORMAT_R16G16B16_SFLOAT: case VK_FORMAT_R16G16B16_UNORM: case VK_FORMAT_R16G16B16_SNORM:
    case VK_FORMAT_R16G16B16_USCALED: case VK_FORMAT_R16G16B16_SSCALED: case VK_FORMAT_R16G16B16_UINT:
    case VK_FORMAT_R16G16B16_SINT:
        return 6;
    case VK_FORMAT_R16G16B16A16_SFLOAT: case VK_FORMAT_R16G16B16A16_UNORM: case VK_FORMAT_R16G16B16A16_SNORM:
    case VK_FORMAT_R16G16B16A16_USCALED: case VK_FORMAT_R16G16B16A16_SSCALED: case VK_FORMAT_R16G16B16A16_UINT:
    case VK_FORMAT_R16G16B16A16_SINT: case VK_FORMAT_R32G32_SFLOAT: case VK_FORMAT_R32G32_UINT:
    case VK_FORMAT_R32G32_SINT:
        return 8;
    case VK_FORMAT_R32G32B32_SFLOAT: case VK_FORMAT_R32G32B32_UINT: case VK_FORMAT_R32G32B32_SINT:
        return 12;
    case VK_FORMAT_R32G32B32A32_SFLOAT: case VK_FORMAT_R32G32B32A32_UINT: case VK_FORMAT_R32G32B32A32_SINT:
        return 16;
    default:
        return 0;
    }
}

// One vertex binding of an item: the stream at addr (size bytes from it, 0: to the end of its backing), its stride,
// read as format f at offset 0. A stride is 0 or at least the attribute's extent, which at offset 0 is the format's
// size (VUID-vkCmdBindVertexBuffers2-pStrides-06209); a stride of 0 would read every vertex at one place, so it is
// refused too, as is a format of unknown size.
static int item_vb(Item *it, int k, VkFormat f, uint64_t addr, uint32_t size, uint32_t stride) {
    const uint32_t ab = attr_bytes(f);
    if (!ab || stride < ab) return 0;
    VkDeviceSize avail;
    if (!resolve(addr, 1, &it->vb[k], &it->vo[k], &avail)) return 0;
    it->vsz[k] = size && size < avail ? size : avail, it->vst[k] = stride;
    return 1;
}

// The draw's buffers and pipeline into it; 0 when it cannot be drawn. Skinned (s, its bone attributes): the bindings
// of objmv_skin.vert, the second index or weight attribute bound as the first when the draw has one (the shader reads
// only nb influences), the weights as the position when there are none (wone), last frame's position as this frame's
// (vk_objmv_pass puts last frame's stream from the history there when there is one).
static int item_make(Item *it, const VkObjmvGeo *g, const VkObjmvSkin *s, int check) {
    int type = GFX_TYPE_FLOAT;
    VkFormat f[5] = {vk_vertex_format(g->vfmt, &type)};
    if (f[0] == VK_FORMAT_UNDEFINED || type != GFX_TYPE_FLOAT ||
        !item_vb(it, VB_POS, f[0], g->vaddr, g->vsize, g->vstride))
        return 0;
    it->nvb = 1;
    if (s) {
        for (int k = 0; k < 2; k++) {
            const int a = k < s->na ? k : 0;
            f[1 + k] = vk_vertex_format(s->ifmt[a], &type);
            if (f[1 + k] == VK_FORMAT_UNDEFINED || type != GFX_TYPE_UINT ||
                !item_vb(it, VB_I0 + k, f[1 + k], s->iaddr[a], s->isize[a], s->istride[a]))
                return 0;
            if (s->wone) {
                f[3 + k] = f[0], it->vb[VB_W0 + k] = it->vb[VB_POS], it->vo[VB_W0 + k] = it->vo[VB_POS];
                it->vsz[VB_W0 + k] = it->vsz[VB_POS], it->vst[VB_W0 + k] = it->vst[VB_POS];
                continue;
            }
            f[3 + k] = vk_vertex_format(s->wfmt[a], &type);
            if (f[3 + k] == VK_FORMAT_UNDEFINED || type != GFX_TYPE_FLOAT ||
                !item_vb(it, VB_W0 + k, f[3 + k], s->waddr[a], s->wsize[a], s->wstride[a]))
                return 0;
        }
        it->vb[VB_PREV] = it->vb[VB_POS], it->vo[VB_PREV] = it->vo[VB_POS], it->vsz[VB_PREV] = it->vsz[VB_POS];
        it->vst[VB_PREV] = it->vst[VB_POS];
        it->nvb = VBS;
    }
    if (g->op != OP_DRAW) {
        uint32_t isz = g->itype == NVN_INDEX_TYPE_UNSIGNED_SHORT ? 2 : 4;
        it->itype = isz == 2 ? VK_INDEX_TYPE_UINT16 : VK_INDEX_TYPE_UINT32;
        uint64_t bytes = g->op == OP_DRAW_IDX ? (uint64_t)g->count * isz : 1;
        if (!resolve(g->ibuf, bytes, &it->ib, &it->io, NULL) || it->io % isz) return 0;
        if (g->op == OP_DRAW_IDX_IND &&
            (!resolve(g->ind, sizeof(VkDrawIndexedIndirectCommand), &it->ab, &it->ao, NULL) || it->ao % 4))
            return 0;
    }
    it->pipe = pipe_for(f, s != NULL, check);
    if (!it->pipe) return 0;
    it->topo = g->prim == NVN_DRAW_PRIMITIVE_TRIANGLE_STRIP ? VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP
                                                             : VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    // Lists restart only with primitiveTopologyListRestart, as the replay draws them (vk_exec_draw.c restart_for)
    it->restart = g->restart && (it->topo == VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP || vk_ctx()->has_list_restart);
    return 1;
}

// ---- skinned draws: the upload buffer and the history

static Up *up_take(VkDeviceSize need) {
    for (int i = 0; i < UPS; i++) {
        Up *u = &ups[i];
        if (__atomic_load_n(&u->busy, __ATOMIC_ACQUIRE)) continue;
        if (u->buf && u->size < need) vmaDestroyBuffer(vk_ctx()->vma, u->buf, u->a), u->buf = VK_NULL_HANDLE;
        if (!u->buf) {
            VkDeviceSize size = need < (1u << 20) ? (1u << 20) : (need + 0xffff) & ~(VkDeviceSize)0xffff;
            VkBufferCreateInfo bi = {.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = size,
                                     .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT};
            VmaAllocationCreateInfo ai = {.usage = VMA_MEMORY_USAGE_AUTO,
                                          .flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT |
                                                   VMA_ALLOCATION_CREATE_MAPPED_BIT};
            VmaAllocationInfo info;
            if (vmaCreateBuffer(vk_ctx()->vma, &bi, &ai, &u->buf, &u->a, &info) != VK_SUCCESS || !info.pMappedData) {
                u->buf = VK_NULL_HANDLE;
                return NULL;
            }
            u->map = info.pMappedData, u->size = size;
        }
        u->used = 0;
        return u;
    }
    return NULL;
}

static void up_done(void *arg) { __atomic_store_n(&((Up *)arg)->busy, 0, __ATOMIC_RELEASE); }

// What this frame uploaded, so that the draws of one skeleton share one copy (the store keeps one per palette)
#define UPLOADS 256
static struct { const void *src; uint32_t at; double o[3]; } upl[UPLOADS];
static uint32_t nupl;

// A palette (size bytes of 3x4 matrices) into u less its origin, bone 0's translation, so that the shader's float
// arithmetic works on numbers near zero: its vec4 index and the origin in o
static uint32_t up_palette(Up *u, const float *m, uint32_t size, double o[3]) {
    for (uint32_t i = 0; i < nupl; i++)
        if (upl[i].src == m) return memcpy(o, upl[i].o, sizeof upl[i].o), upl[i].at;
    for (int k = 0; k < 3; k++) o[k] = m[4 * k + 3];
    float *d = (float *)(u->map + u->used);
    for (uint32_t b = 0; b < size / 48; b++)
        for (int r = 0; r < 3; r++) {
            const float *s = m + 12 * b + 4 * r;
            float *t = d + 12 * b + 4 * r;
            t[0] = s[0], t[1] = s[1], t[2] = s[2], t[3] = (float)((double)s[3] - o[r]);
        }
    uint32_t at = (uint32_t)(u->used / 16);
    u->used += size;
    if (nupl < UPLOADS) upl[nupl].src = m, upl[nupl].at = at, memcpy(upl[nupl++].o, o, sizeof upl[0].o);
    return at;
}

static int hist_buf(Hist *h) {
    if (h->buf) return 1;
    VkBufferCreateInfo bi = {.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = HIST_BYTES,
                             .usage = VK_BUFFER_USAGE_VERTEX_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                                      VK_BUFFER_USAGE_TRANSFER_SRC_BIT};
    VmaAllocationCreateInfo ai = {.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE};
    if (vmaCreateBuffer(vk_ctx()->vma, &bi, &ai, &h->buf, &h->a, NULL) == VK_SUCCESS) return 1;
    h->buf = VK_NULL_HANDLE;
    return 0;
}

// ---- the draws

// rd: the readback's round (objmv_check.frag: 0 finds each pixel's nearest fragment, 1 writes its vector), -1 none;
// u: this frame's upload buffer (the palettes of its skinned draws), NULL without skinned draws
static void draw_items(VkCommandBuffer cb, const VkTemporalIn *t, VkImageView zv, int rd, const Up *u) {
    VkPipeline cur = VK_NULL_HANDLE;
    for (uint32_t i = 0; i < nitems; i++) {
        Item *it = &items[i];
        const VkObjmvGeo *g = it->g;
        if (it->pipe != cur) {
            cur = it->pipe;
            vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, cur);
            VkDescriptorImageInfo zi = {P.samp, zv, VK_IMAGE_LAYOUT_GENERAL};
            VkDescriptorImageInfo bi = {VK_NULL_HANDLE, best_v, VK_IMAGE_LAYOUT_GENERAL};
            VkDescriptorBufferInfo ui = {u ? u->buf : VK_NULL_HANDLE, 0, VK_WHOLE_SIZE};
            VkWriteDescriptorSet wr[3] = {
                {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 0, .descriptorCount = 1,
                 .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &zi}};
            uint32_t nw = 1;
            if (rd >= 0)
                wr[nw++] = (VkWriteDescriptorSet){.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 1,
                                                  .descriptorCount = 1,
                                                  .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
                                                  .pImageInfo = &bi};
            if (u)
                wr[nw++] = (VkWriteDescriptorSet){.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 2,
                                                  .descriptorCount = 1,
                                                  .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                                                  .pBufferInfo = &ui};
            rec_push(vk_pipeline_push_fn(), cb, VK_PIPELINE_BIND_POINT_GRAPHICS, P.pl, 0, nw, wr);
        }
        // The scene's viewport for this draw, moved by the jitter as vk_exec_draw.c record_fixed moves it
        float w = g->vp[2] < 1 ? 1 : g->vp[2], h = g->vp[3] < 1 ? 1 : g->vp[3];
        VkViewport v = {g->vp[0] + t->jx, g->vp[1] + h + t->jy, w, -h, g->dr[0], g->dr[1]};
        vkCmdSetViewportWithCount(cb, 1, &v);
        vkCmdSetPrimitiveTopology(cb, it->topo);
        vkCmdSetPrimitiveRestartEnable(cb, it->restart);
        vkCmdBindVertexBuffers2(cb, 0, it->nvb, it->vb, it->vo, it->vsz, it->vst);
        it->pc.c[3] = rd > 0 ? 1.0f : 0.0f;
        vkCmdPushConstants(cb, P.pl, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof it->pc,
                           &it->pc);
        if (g->op == OP_DRAW) {
            vkCmdDraw(cb, (uint32_t)g->count, 1, (uint32_t)g->base, (uint32_t)g->binst);
        } else {
            vkCmdBindIndexBuffer(cb, it->ib, it->io, it->itype);
            if (g->op == OP_DRAW_IDX)
                vkCmdDrawIndexed(cb, (uint32_t)g->count, 1, 0, g->base, (uint32_t)g->binst);
            else
                vkCmdDrawIndexedIndirect(cb, it->ab, it->ao, 1, sizeof(VkDrawIndexedIndirectCommand));
        }
    }
}

void vk_objmv_pass(VkCommandBuffer cb, const VkTemporalIn *t, const double prev_vp[16], VkImageView zv,
                   const VkTexImage *z, uint32_t level, uint32_t layer, uint32_t w, uint32_t h, uint64_t frame) {
    uint64_t zaddr = z->addr;
    if (vk_objmv_mode < VK_OBJMV_MODE_VECTORS || vk_spec_helper() || !t->mv_image || !zv) return;
    if (!win_start) win_start = frame;
    if (frame - win_start >= SUMMARY_FRAMES) {
        summary("the last 1800 frames", &W);
        const uint64_t *a = (const uint64_t *)&W;
        uint64_t *d = (uint64_t *)&R;
        for (size_t i = 0; i < sizeof R / sizeof *d; i++) d[i] += a[i];
        memset(&W, 0, sizeof W);
        win_start = frame;
    }
    if (vk_objmv_ab && !rt_ab()) return;   // DKB_OBJMV=ab: an A block, the camera's vectors alone
    uint32_t n = vk_objmv_frame_draws(frame);
    // The projection: perspective, clip w from view z alone (row 3 = 0 0 P32 0), so that a depth gives a distance
    const float *pj = t->proj;
    if (!n || pj[12] != 0 || pj[13] != 0 || pj[15] != 0 || pj[14] == 0 || !init()) return;
    W.frames++;
    const uint64_t t_cpu = kern_now_ns();   // the recording's time, for the summary line
    int check = vk_objmv_mode == VK_OBJMV_MODE_CHECK;
    float vpf[16];
    for (int i = 0; i < 16; i++) vpf[i] = (float)t->vp[i];   // the camera block's floats, which t->vp widened
    uint64_t cam = vk_objmv_cam_hash(vpf);
    int reading = read_wanted() && best_image(w, h, cb);
    Job *job = reading ? job_take(w, h) : NULL;
    if (!job) reading = 0;
    if (!++seen_gen) seen_gen = 1;
    nitems = 0;
    VkDeviceSize need = 0;   // the upload buffer's bytes at most (before draws of one skeleton share a copy)
    uint32_t nskin = 0;
    // The history: last frame's (hp, when the pass ran in the frame just before) and this frame's (hc)
    hcur ^= 1;
    Hist *hc = &hist[hcur], *hp = &hist[hcur ^ 1];
    const int hp_ok = hp->buf && hp->frame + 1 == frame;
    hc->frame = 0, hc->n = 0, hc->used = 0;
    for (uint32_t id = 0; id < n; id++) {
        VkObjmvDraw d;
        if (!vk_objmv_get(id, &d) ||
            (d.kind != VK_OBJMV_RIGID && d.kind != VK_OBJMV_TERRAIN && d.kind != VK_OBJMV_SKINNED))
            continue;
        const int skin = d.kind == VK_OBJMV_SKINNED;
        const VkObjmvGeo *g = vk_objmv_geo(id);
        const VkObjmvSkin *s = skin ? vk_objmv_skin(id) : NULL;
        if (!g || (skin && !s)) {   // not drawable (vk_objmv.c geo_note, skin_note), into whichever target
            if (skin) W.sk_rule++;
            else W.nogeo++;
            continue;
        }
        if (g->zaddr != zaddr || g->zw != w || g->zh != h) {   // the probes' faces, smaller passes
            W.other_target++;
            continue;
        }
        if (skin) W.sk_considered++;
        else W.considered++;
        if (d.status != VK_OBJMV_PAIRED || !d.now.m || !d.prev.m) {
            if (skin) W.sk_unpaired++;
            else W.unpaired++;
            continue;
        }
        if (g->cam != cam) {   // drawn with another camera block than the scene's (whose last frame we lack)
            if (skin) W.sk_other_cam++;
            else W.other_cam++;
            continue;
        }
        if (skin && !g->dw) {   // a character's main-pass draws: its pre-pass draw gave the depth, and is taken
            W.sk_nodw++;
            if (!check) continue;
        }
        // A moving position stream: last frame's entry in the history, found through the partner
        const uint32_t pid = skin ? vk_objmv_moving_partner(id) : VK_OBJMV_NONE;
        int hprev = -1;
        for (uint32_t k = 0; pid != VK_OBJMV_NONE && hp_ok && k < hp->n && hprev < 0; k++)
            if (hp->e[k].id == pid && hp->e[k].stride == g->vstride) hprev = (int)k;
        // (a moving stream counts as moved even without history: it must be drawn to be kept for the next frame)
        const int moved = memcmp(d.now.m, d.prev.m, d.now.size) != 0 || pid != VK_OBJMV_NONE;
        if (!moved && !check) {
            if (skin) W.sk_still++;
            else W.still++;
            continue;
        }
        if (once_seen(mix(mix(mix(mix(g->ibuf, (uint64_t)(uint32_t)g->count), (uint64_t)(uint32_t)g->base), g->vaddr),
                          d.now.addr))) {
            if (skin) W.sk_dup++;
            else W.dup++;
            continue;
        }
        if (nitems == citems) {
            uint32_t c = citems ? 2 * citems : 1024;
            Item *m = realloc(items, c * sizeof *m);
            if (!m) break;
            items = m, citems = c;
        }
        Item *it = &items[nitems];
        memset(it, 0, sizeof *it);
        if (!item_make(it, g, s, reading)) {
            if (skin) W.sk_unresolved++;
            else W.unresolved++;
            fmt_count(d.kind, g->vfmt, 0);
            continue;
        }
        fmt_count(d.kind, g->vfmt, 1);
        it->id = id, it->kind = d.kind, it->moved = (uint8_t)moved, it->g = g, it->mnow = d.now.m, it->mprev = d.prev.m;
        it->pc.a[0] = t->jx, it->pc.a[1] = t->jy, it->pc.a[2] = reading ? TOL_READ : TOL;
        it->pc.a[3] = (float)nvn_depth_minus_w();
        it->pc.b[0] = pj[10], it->pc.b[1] = pj[11], it->pc.b[2] = pj[14];
        it->pc.c[0] = g->dr[0], it->pc.c[1] = g->dr[1], it->pc.c[2] = (float)(nitems & 0xfff);
        memcpy(it->pc.vp, g->vp, sizeof it->pc.vp);
        if (skin) {   // the palettes and matrices once the upload buffer is known (below)
            it->psize = d.now.size, it->pc.d[2] = g->nb | (s->wone ? 256u : 0), it->pc.d[3] = d.now.size / 48;
            need += 2ull * d.now.size;
            nskin++;
            // the same range in last frame's buffer: the draw fetches the same vertices from it
            if (hprev >= 0 && hp->e[hprev].size == it->vsz[VB_POS]) {
                it->vb[VB_PREV] = hp->buf, it->vo[VB_PREV] = hp->e[hprev].off, it->vsz[VB_PREV] = hp->e[hprev].size;
                it->pstream = 1;
            }
            it->keep = pid != VK_OBJMV_NONE && it->vsz[VB_POS] <= (1u << 20);
        } else {
            mvp(t->vp, d.now.m, it->pc.now);
            mvp(prev_vp, d.prev.m, it->pc.prev);
            W.drawn++, W.moved += moved, W.indirect += g->op == OP_DRAW_IDX_IND;
            if (g->op != OP_DRAW_IDX_IND) W.verts += (uint64_t)g->count;
        }
        nitems++;
    }
    // The skinned draws' palettes into this frame's upload buffer; without one they are left out, and the draw numbers
    // (pc.c[2]) follow the items that stay
    Up *u = nskin ? up_take(need) : NULL;
    if (nskin) {
        nupl = 0;
        uint32_t k = 0;
        for (uint32_t i = 0; i < nitems; i++) {
            Item *it = &items[i];
            if (it->kind == VK_OBJMV_SKINNED) {
                if (!u) {
                    W.sk_noup++;
                    continue;
                }
                double on[3], op[3];
                it->pc.d[0] = up_palette(u, it->mnow, it->psize, on);
                it->pc.d[1] = up_palette(u, it->mprev, it->psize, op);
                vp_at(t->vp, on, it->pc.now);
                vp_at(prev_vp, op, it->pc.prev);
                for (int j = 0; j < 3; j++) it->pc.on[j] = (float)on[j], it->pc.op[j] = (float)op[j];
                W.sk_stream += it->pstream;
                W.sk_drawn++, W.sk_moved += it->moved;
                if (it->g->op != OP_DRAW_IDX_IND) W.sk_verts += (uint64_t)it->g->count;
            }
            if (k != i) {
                items[k] = *it;
                items[k].pc.c[2] = (float)(k & 0xfff);
            }
            k++;
        }
        nitems = k;
        if (u) {
            vmaFlushAllocation(vk_ctx()->vma, u->a, 0, u->used);
            W.up_bytes += u->used;
            __atomic_store_n(&u->busy, 1, __ATOMIC_RELAXED);   // up_done's release store publishes
            vk_completion_add(vk_objmv_fence(), up_done, u);
        }
    }
    if (!nitems) {
        W.cpu_ns += kern_now_ns() - t_cpu;
        return;
    }
    const uint32_t qslot = gpu_time_begin(cb, frame);
    if (reading) {   // the camera's vectors as they are, and the nearest-draw image cleared
        copy_out(cb, t->mv_image, job->buf, 0, w, h);
        VkClearColorValue all = {.uint32 = {0xffffffffu, 0, 0, 0}};
        VkImageSubresourceRange rg = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        vkCmdClearColorImage(cb, best, VK_IMAGE_LAYOUT_GENERAL, &all, 1, &rg);
        full_barrier(cb);
    }
    VkRenderingAttachmentInfo ca = {.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO, .imageView = t->mv,
                                    .imageLayout = VK_IMAGE_LAYOUT_GENERAL, .loadOp = VK_ATTACHMENT_LOAD_OP_LOAD,
                                    .storeOp = VK_ATTACHMENT_STORE_OP_STORE};
    VkRenderingInfo ri = {.sType = VK_STRUCTURE_TYPE_RENDERING_INFO, .renderArea = {{0, 0}, {w, h}}, .layerCount = 1,
                          .colorAttachmentCount = 1, .pColorAttachments = &ca};
    VkRect2D sc = {{0, 0}, {w, h}};
    if (reading) {   // round 0 records the nearest fragment per pixel; it writes no colour
        vkCmdBeginRendering(cb, &ri);
        vkCmdSetScissorWithCount(cb, 1, &sc);
        draw_items(cb, t, zv, 0, u);
        vkCmdEndRendering(cb);
        full_barrier(cb);
    }
    vkCmdBeginRendering(cb, &ri);
    vkCmdSetScissorWithCount(cb, 1, &sc);
    draw_items(cb, t, zv, reading ? 1 : -1, u);
    vkCmdEndRendering(cb);
    full_barrier(cb);
    // This frame's moving streams into the history, for the next frame's pass
    int copied = 0;
    for (uint32_t i = 0; i < nitems; i++) {
        const Item *it = &items[i];
        const VkDeviceSize sz = it->vsz[VB_POS];
        if (!it->keep || hc->n == HIST_N || hc->used + sz > HIST_BYTES || !hist_buf(hc)) {
            W.sk_nohist += it->keep;
            continue;
        }
        VkBufferCopy c = {it->vo[VB_POS], hc->used, sz};
        vkCmdCopyBuffer(cb, it->vb[VB_POS], hc->buf, 1, &c);
        hc->e[hc->n].id = it->id, hc->e[hc->n].stride = (uint32_t)it->vst[VB_POS], hc->e[hc->n].off = hc->used;
        hc->e[hc->n++].size = sz;
        hc->used += (sz + 15) & ~(VkDeviceSize)15, W.hist_bytes += sz, copied = 1;
    }
    hc->frame = frame;
    if (copied) full_barrier(cb);
    gpu_time_end(cb, qslot);
    if (reading) {
        copy_out(cb, t->mv_image, job->buf, 4ull * w * h, w, h);
        copy_out(cb, best, job->buf, 8ull * w * h, w, h);
        // Only level 0: w and h are its size, and the reader keeps its w x h layout (a smaller extent at a higher level
        // would pack the rows narrower). No draw is taken at a higher level anyway (g->zw, g->zh against w, h).
        if (level == 0 && (z->usage & VK_IMAGE_USAGE_TRANSFER_SRC_BIT) &&
            (z->format == VK_FORMAT_D32_SFLOAT || z->format == VK_FORMAT_D32_SFLOAT_S8_UINT)) {
            VkBufferImageCopy r = {.bufferOffset = 12ull * w * h,
                                   .imageSubresource = {VK_IMAGE_ASPECT_DEPTH_BIT, level, layer, 1},
                                   .imageExtent = {w, h, 1}};
            vkCmdCopyImageToBuffer(cb, z->image, VK_IMAGE_LAYOUT_GENERAL, job->buf, 1, &r);
        } else {
            vkCmdFillBuffer(cb, job->buf, 12ull * w * h, 4ull * w * h, 0);
        }
        barrier_all(cb, VK_PIPELINE_STAGE_2_HOST_BIT, VK_ACCESS_2_HOST_READ_BIT);
        if (job->crows < nitems) {
            free(job->rows);
            job->rows = calloc(nitems, sizeof(Row));
            job->crows = job->rows ? nitems : 0;
        }
        if (job->rows) {
            Row *rows = job->rows;
            for (uint32_t i = 0; i < nitems; i++) {
                const Item *it = &items[i];
                Row *r = &rows[i];
                r->id = it->id, r->kind = it->kind, r->moved = it->moved, r->op = it->g->op, r->vfmt = it->g->vfmt;
                r->count = it->g->count, r->base = it->g->base, r->ind = it->g->ind;
                vk_objmv_key(it->id, &r->ibuf, &r->vs, &r->fs);
                memcpy(r->now, it->mnow, sizeof r->now), memcpy(r->prev, it->mprev, sizeof r->prev);
            }
            job->n = nitems, job->frame = frame, job->world = frame_step_world_us(), job->jx = t->jx, job->jy = t->jy;
            memcpy(job->vp, t->vp, sizeof job->vp), memcpy(job->prev_vp, prev_vp, sizeof job->prev_vp);
            memcpy(job->proj, t->proj, sizeof job->proj);
            job->busy = 1;
            vk_completion_add(vk_objmv_fence(), job_write, job);
        }
    }
    W.cpu_ns += kern_now_ns() - t_cpu;
}

// ---- the debug view (DKB_OBJMV=3 and 4)

static int view_init(void) {
    if (P.vok >= 0) return P.vok;
    P.vok = 0;
    VkDevice d = vk_ctx()->device;
    if (!vk_pipeline_push_fn()) return 0;
    VkDescriptorSetLayoutBinding b[2] = {{0, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL},
                                         {1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL}};
    VkDescriptorSetLayoutCreateInfo dci = {.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
                                           .flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR,
                                           .bindingCount = 2, .pBindings = b};
    VkPushConstantRange pr = {VK_SHADER_STAGE_COMPUTE_BIT, 0, 20};
    if (vkCreateDescriptorSetLayout(d, &dci, NULL, &P.vdsl) != VK_SUCCESS) return 0;
    VkPipelineLayoutCreateInfo li = {.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, .setLayoutCount = 1,
                                     .pSetLayouts = &P.vdsl, .pushConstantRangeCount = 1, .pPushConstantRanges = &pr};
    VkShaderModule m = module(objmv_view_spv, sizeof objmv_view_spv);
    if (!m || vkCreatePipelineLayout(d, &li, NULL, &P.vpl) != VK_SUCCESS) return 0;
    VkComputePipelineCreateInfo ci = {.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
                                      .stage = {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                                                .stage = VK_SHADER_STAGE_COMPUTE_BIT, .module = m, .pName = "main"},
                                      .layout = P.vpl};
    VkResult r = vkCreateComputePipelines(d, VK_NULL_HANDLE, 1, &ci, NULL, &P.vpipe);
    vkDestroyShaderModule(d, m, NULL);
    if (r != VK_SUCCESS) return 0;
    return P.vok = 1;
}

void vk_objmv_view(VkCommandBuffer cb, const VkTemporalIn *t, uint32_t w, uint32_t h, VkImageView out, uint32_t ow,
                   uint32_t oh) {
    if (vk_objmv_mode < VK_OBJMV_MODE_VIEW || !t->temporal || !t->mv || !out || !view_init()) return;
    full_barrier(cb);
    struct { int32_t ow, oh, w, h; float scale; } pc = {(int32_t)ow, (int32_t)oh, (int32_t)w, (int32_t)h, VIEW_SCALE};
    VkDescriptorImageInfo ii[2] = {{VK_NULL_HANDLE, t->mv, VK_IMAGE_LAYOUT_GENERAL},
                                   {VK_NULL_HANDLE, out, VK_IMAGE_LAYOUT_GENERAL}};
    VkWriteDescriptorSet wr[2] = {
        {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 0, .descriptorCount = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, .pImageInfo = &ii[0]},
        {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 1, .descriptorCount = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, .pImageInfo = &ii[1]}};
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, P.vpipe);
    rec_push(vk_pipeline_push_fn(), cb, VK_PIPELINE_BIND_POINT_COMPUTE, P.vpl, 0, 2, wr);
    vkCmdPushConstants(cb, P.vpl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof pc, &pc);
    vkCmdDispatch(cb, (ow + 7) / 8, (oh + 7) / 8, 1);
    full_barrier(cb);
}

void vk_objmv_release(void) {   // device idle; the completion thread (readbacks, upload buffers) has stopped
    VkCtx *c = vk_ctx();
    if (!c) return;
    VkDevice d = c->device;
    for (int i = 0; i < P.npipe; i++)
        if (P.pipe[i].p) vkDestroyPipeline(d, P.pipe[i].p, NULL);
    if (P.vs) vkDestroyShaderModule(d, P.vs, NULL);
    if (P.fs) vkDestroyShaderModule(d, P.fs, NULL);
    if (P.fc) vkDestroyShaderModule(d, P.fc, NULL);
    if (P.sk) vkDestroyShaderModule(d, P.sk, NULL);
    if (P.pl) vkDestroyPipelineLayout(d, P.pl, NULL);
    if (P.dsl) vkDestroyDescriptorSetLayout(d, P.dsl, NULL);
    if (P.samp) vkDestroySampler(d, P.samp, NULL);
    if (P.vpipe) vkDestroyPipeline(d, P.vpipe, NULL);
    if (P.vpl) vkDestroyPipelineLayout(d, P.vpl, NULL);
    if (P.vdsl) vkDestroyDescriptorSetLayout(d, P.vdsl, NULL);
    memset(&P, 0, sizeof P);
    P.ok = P.vok = -1;
    if (best_v) vkDestroyImageView(d, best_v, NULL);
    if (best) vmaDestroyImage(c->vma, best, best_a);
    best = VK_NULL_HANDLE, best_v = VK_NULL_HANDLE, best_a = NULL, best_w = best_h = 0;
    for (int i = 0; i < JOBS; i++) {
        if (jobs[i].buf) vmaDestroyBuffer(c->vma, jobs[i].buf, jobs[i].a);
        free(jobs[i].rows);
        memset(&jobs[i], 0, sizeof jobs[i]);
    }
    if (qpool) vkDestroyQueryPool(d, qpool, NULL);
    qpool = VK_NULL_HANDLE, q_tried = 0;
    memset(q_pending, 0, sizeof q_pending);
    for (int i = 0; i < UPS; i++) {   // device idle: no submission reads them any more
        if (ups[i].buf) vmaDestroyBuffer(c->vma, ups[i].buf, ups[i].a);
        memset(&ups[i], 0, sizeof ups[i]);
    }
    for (int i = 0; i < 2; i++) {
        if (hist[i].buf) vmaDestroyBuffer(c->vma, hist[i].buf, hist[i].a);
        memset(&hist[i], 0, sizeof hist[i]);
    }
    hcur = 0, nupl = 0;
}
