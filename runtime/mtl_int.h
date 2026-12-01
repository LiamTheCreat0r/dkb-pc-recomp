// The Metal back end's own interfaces between its Objective-C files (mtl_*.m). Objective-C only: mtl.h is the plain C
// side that mtl_backend.m's table and C callers use.
#pragma once
#import <Metal/Metal.h>

#include <stdint.h>
#include <vulkan/vulkan.h>   // VkFormat: the shared NVN format tables name formats by it (mtl_format.m)

#include "gfx.h"

// ---- mtl_format.m
typedef struct {
    VkFormat vk;                            // the shared table's format the Metal one stands for
    uint8_t chan[4];                        // nonzero chan[0]: the components are held in another order (TexVkFormat.chan)
    uint8_t expand_rgb, alpha_one;          // TexVkFormat's: 3 components stored as 4; alpha reads 1
    uint8_t depth, stencil;
} MtlFormatInfo;
MTLPixelFormat mtl_pixel_format(VkFormat f);                       // MTLPixelFormatInvalid when Metal has none
MTLPixelFormat mtl_nvn_format(int nvn_format, MtlFormatInfo *info);   // an NVN format's texture or target format
MTLVertexFormat mtl_vertex_format(VkFormat f);                     // MTLVertexFormatInvalid when Metal has none

// ---- mtl_present.m: the device and the queue
int mtl_device_init(void);                 // the Metal 4 device and queue; 0 (logged) when this Mac has none. Idempotent.
id<MTLDevice> mtl_device(void);            // nil before mtl_device_init succeeded
id<MTL4CommandQueue> mtl_queue(void);

// ---- mtl_shader.m: one translator shader as a Metal function
// Each stage reads its resources from one argument buffer, bound at [[buffer(MTL_ARG_BUFFER)]] of its stage. The
// SPIR-V's set 0 becomes that buffer; every descriptor of the stage's reflection gets 8 bytes in it, in reflection
// order after the support buffer (binding 0): a buffer's GPU address, or a texture's or sampler's MTLResourceID. A
// combined texture's samplers follow its textures.
#define MTL_ARG_BUFFER 0
#define MTL_SIZES_BUFFER 30                 // the buffer sizes SPIR-V's OpArrayLength reads (when MtlShader.sizes)
enum { MTL_ARG_SUPPORT = GFX_RES_KINDS };   // MtlArg.kind of the support buffer
typedef struct {
    uint8_t kind;                           // GFX_RES_* or MTL_ARG_SUPPORT
    uint16_t count;                         // descriptors
    uint32_t at;                            // byte offset of the first descriptor in the argument buffer
    uint32_t samp_at;                       // GFX_RES_TEX combined: byte offset of its first sampler; ~0u otherwise
    uint32_t size_slot;                     // SSBO: its index in the buffer-size list (MtlShader.n_sizes); ~0u otherwise
    const GfxShaderRes *res;                // the reflection entry; NULL for the support buffer
} MtlArg;
typedef struct MtlShader {
    const GfxShader *src;
    int stage;                              // GFX_STAGE_*
    id<MTLLibrary> lib;
    NSString *entry;                        // the entry point's MSL name ("main0")
    uint32_t n_args, arg_bytes;             // the argument buffer's descriptors and size
    MtlArg *args;
    // The stage reads storage buffers' lengths: the argument buffer holds, at byte sizes_at, the address of a list of
    // n_sizes 32-bit byte sizes indexed by descriptor id (MtlArg.size_slot); the list is also bound at
    // [[buffer(MTL_SIZES_BUFFER)]], which the entry point declares. n_sizes 0: no list.
    uint32_t n_sizes, sizes_at;
    uint32_t vs_inputs;                     // VS: the attribute Locations it reads
    // direct: no argument buffer; MtlArg.at is a buffer slot (buffers) or texture slot (textures, images) and samp_at
    // a sampler slot, set in the stage's argument table (mtl_shader.m plan_direct); the size list is indexed by buffer slot
    int direct;
} MtlShader;
// What a pipeline changes in one of its stages before the translation (the word-level rewrites of spirv_rewrite.c, as
// vk_pipeline.c create_graphics applies them). Zero-filled: the stage as the translator wrote it.
typedef struct {
    // Vertex stage. flip_y: negate the position's y. Metal's clip space has y up where Vulkan's has it down, so a
    // Vulkan viewport of positive height is a Metal one with the position flipped, and one of negative height
    // (VkPipeState.y_flip) a Metal one as it is. add_mask: varyings the fragment stage reads and this stage does not
    // write, added with the types in add_io (spirv_add_outputs): Metal refuses a pipeline whose fragment inputs lack
    // a vertex output.
    uint8_t flip_y;
    // points (vertex stage): the pipeline draws points, so the stage's point size stays an output; Metal refuses a
    // point size from a pipeline of another topology class.
    uint8_t points;
    // minus_w (vertex stage): the game's clip depth runs from -w to w (DeviceSetDepthMode NEAR_IS_MINUS_W,
    // VkPipeState.depth_minus_w), which Vulkan keeps with depth clip control (vk_pipeline.c, negativeOneToOne) and the
    // translator does not convert: the stage maps it to Metal's 0..w, z = (z + w) / 2.
    uint8_t minus_w;
    // Fragment stage: alpha test NVN_ALPHA_FUNC_* against alpha_ref (spirv_alpha_test), 0 none; dual_src: output 1
    // becomes the second blend source of output 0 (spirv_dual_source).
    uint8_t alpha_func, dual_src;
    float alpha_ref;
    uint32_t add_mask;
    GfxShaderIo add_io[32];
} MtlVariant;
// The Metal function of s in variant v (NULL: none), translated and compiled at the first call and kept; NULL (logged
// once) when a rewrite, the MSL translation or the Metal compile fails. Thread-safe.
const MtlShader *mtl_shader(const GfxShader *s, const MtlVariant *v);
// The Metal shading language source of s in variant v (for the tools); NULL with why filled when the translation
// fails. Caller frees.
char *mtl_shader_msl(const GfxShader *s, const MtlVariant *v, char *why, size_t cap);
void mtl_shader_counts(uint64_t *built, uint64_t *failed);

// ---- mtl_pipeline.m
// Vertex stream b is bound at [[buffer(MTL_VBUF0 + b)]] of the vertex stage, the constant zero that attributes without
// a usable NVN attribute read at MTL_VBUF_ZERO (at least 16 zero bytes).
#define MTL_VBUF0 1
#define MTL_VBUF_ZERO (MTL_VBUF0 + 16)
typedef struct {
    id<MTLRenderPipelineState> pso;
    const MtlShader *vs, *fs;
    uint32_t streams;                       // vertex streams the attributes read
    int zero;                               // an attribute reads MTL_VBUF_ZERO
    uint32_t wmask;                         // colour write mask of target i at bits 4i..4i+3 (0: the draw leaves it)
} MtlPipe;
typedef struct {
    id<MTLComputePipelineState> pso;
    const MtlShader *cs;
    uint32_t local[3];                      // threads per threadgroup
} MtlCompute;
struct VkPipeState;
// The cached pipeline for a draw's state (built at the first call); NULL when it cannot be built (logged once per
// state) or needs a geometry stage. Thread-safe.
const MtlPipe *mtl_pipeline_graphics(const struct VkPipeState *s);
const MtlCompute *mtl_pipeline_compute(const GfxShader *cs);
// The depth-stencil state of NVN's depth-stencil state object with the stencil masks of OP_STENCIL (front, back), for
// a pass with (depth, stencil) aspects. Cached; thread-safe.
id<MTLDepthStencilState> mtl_depth_stencil(const ds_st *ds, const uint32_t vmask[2], const uint32_t wmask[2], int depth,
                                           int stencil);
void mtl_pipeline_counts(uint64_t *rbuilt, uint64_t *rfailed, uint64_t *cbuilt, uint64_t *cfailed);
void mtl_keys_note(const struct VkPipeState *s);   // mtl_tools.m: a draw built this render pipeline; recorded for the next boot

// ---- mtl_present.m: the queue's residency set. Every buffer and texture the GPU reads is added once; the set's
// changes are committed before the next command buffer commits.
void mtl_residency_add(id<MTLAllocation> a);
void mtl_residency_remove(id<MTLAllocation> a);
void mtl_residency_commit(void);

// ---- mtl_menu.m: the menu and performance overlay (ui/menu.cpp) drawn into the drawable by the present
#define MTL_MENU_SLOTS 3   // mtl_present.m FRAMES: one vertex buffer per allocator slot
// Lays out this present's overlay for a w x h drawable showing an image_w x image_h picture (scaler as MenuTarget's);
// 1 when there is something to draw. *shot: the test hook's path for this frame's picture, else NULL.
int mtl_menu_frame(uint64_t frame, int w, int h, int image_w, int image_h, int scaler, const char **shot);
void mtl_menu_draw(id<MTL4RenderCommandEncoder> enc, int slot);   // inside the present's pass, after the picture

// ---- mtl_post.m: the present's colour adjustment, window scaling (FSR 1 or the scaling pass) and SMAA, recorded into
// cb ahead of the present's pass. src's rectangle crop is shown at `to` in the drawable; returns the texture to draw
// there and its rectangle in rect (src and crop when no pass runs), and sets *scaler as MenuTarget.scaler.
id<MTLTexture> mtl_post_record(id<MTL4CommandBuffer> cb, int slot, id<MTLTexture> src, const int crop[4],
                               const int to[4], int rect[4], int *scaler);

// ---- mtl_memory.m: NVN pools (GfxBackend.pool_*) and GPU addresses
typedef struct {
    id<MTLBuffer> buf;
    uint64_t off;                           // of the address in buf
    uint64_t avail;                         // bytes from the address that stay contiguous in buf
    uint8_t *host;                          // the CPU's view of the address (unified memory)
    int short_;                             // avail is less than the size asked for
} MtlRange;
int mtl_pool_init(pool_t *p);
void mtl_pool_fini(pool_t *p);
int mtl_pool_map_virtual(pool_t *v, int n, const void *requests);
int mtl_mem_resolve(uint64_t addr, uint64_t size, MtlRange *out);   // 0: no pool holds addr (or it has no memory)
uint64_t mtl_mem_gpu_address(uint64_t addr, uint64_t size);         // the GPU address Metal shaders use; 0 none
void *mtl_mem_host(uint64_t addr, uint64_t size);                   // NULL unless all of the range is contiguous
void mtl_memory_frame(uint64_t done_frames);   // presents the GPU finished: buffers of pools released before them go

// ---- mtl_texture.m: textures, descriptor slots, samplers (GfxBackend.texture_register and the like)
typedef struct MtlTex MtlTex;
void mtl_tex_lock(void);                   // the texture lock (recursive); every call below takes it itself
void mtl_tex_unlock(void);
MtlTex *mtl_texture_get(const tex_t *t);   // the texture's entry, made and its upload queued at the first call
MtlTex *mtl_texture_by_id(const dpool_ref *pool, int slot, view_t *v, int *has_view);   // a slot's entry and view
// The view of e a binding of shader type stype (GfxShaderRes.type, 0: the texture's own) reads through NVN view v;
// storage: a writable view (images). nil when Metal has no such view.
id<MTLTexture> mtl_texture_view(MtlTex *e, const view_t *v, int has_view, uint16_t stype, int storage);
id<MTLTexture> mtl_texture_image(const MtlTex *e);
MTLPixelFormat mtl_texture_format(const MtlTex *e);
const tex_t *mtl_texture_obj(const MtlTex *e);
void mtl_texture_written(MtlTex *e);       // the GPU rendered or copied into it
id<MTLTexture> mtl_texture_dummy(uint16_t stype, int storage);   // a zero texture for bindings with nothing behind them
void mtl_texture_register(const dpool_ref *pool, int slot, const tex_t *t, const view_t *v);
void mtl_sampler_register(const dpool_ref *pool, int slot, const samp_par *p);
void mtl_texture_release(const tex_t *t);
void mtl_texture_guest_written(uint64_t addr, uint64_t size);
id<MTLSamplerState> mtl_sampler_by_id(const dpool_ref *pool, int slot);
id<MTLSamplerState> mtl_sampler_default(void);
// Uploads queued by the calls above; mtl_texture_flush records them into enc (outside a pass) and adds the staging
// buffers to keep, which lives until the command buffer completes.
int mtl_texture_pending(void);
void mtl_texture_flush(id<MTL4ComputeCommandEncoder> enc, NSMutableArray *keep);

// ---- mtl_exec.m: the replay (GfxBackend.submit, fence_wait, fence_done, finish)
uint64_t mtl_exec_submit(const uint64_t *handles, int n, uint64_t submitted_ticks);
int mtl_exec_fence_wait(uint64_t value, uint64_t timeout_ns);
uint64_t mtl_exec_fence_done(void);
uint64_t mtl_exec_fence_issued(void);
uint64_t mtl_exec_fence_reserve(void);   // the next submission's value, handed out at enqueue (mtl_backend.m)
void mtl_exec_finish(void);
id<MTLTexture> mtl_texture_present_view(MtlTex *e);   // what the present draws: 2D, first level, sRGB read as plain
void mtl_texels(const tex_t *t, const view_t *v, const NVNcopyRegion *r, uint8_t *rows, uint64_t row, uint64_t img,
                int to_linear);   // ReadTexels (to_linear 1) / WriteTexels (0) through the storage
id<MTLTexture> mtl_texture_target_view(MtlTex *e, const view_t *v, int has_view);   // what a pass attaches
// ReadTexels of a texture the GPU rendered (mtl_exec.m): a copy after every earlier submission, waited for; 1 done.
int mtl_exec_read_texture(MtlTex *e, const view_t *v, int hv, const NVNcopyRegion *r, uint8_t *dst, uint64_t row,
                          uint64_t img);
int mtl_texture_gpu_written(const tex_t *t, MtlTex **e);   // the entry of t when the GPU wrote it, else 0
const GfxExecFrame *mtl_exec_frame(void);   // GfxBackend.exec_frame
void mtl_exec_frame_log(uint64_t frame, const tex_t *presented);     // the present: the replay counters every 600 frames
void mtl_texture_new_epoch(void);
uint32_t mtl_texture_generation(void);   // a new submission: bound textures' storage is checked again (mtl_texture.m fresh)
id<MTLSamplerState> mtl_sampler_point_by_id(const dpool_ref *pool, int slot);   // depth read without a compare
id<MTLTexture> mtl_exec_present_copy(id<MTLTexture> src);   // the present's copy of the picture, in queue order
