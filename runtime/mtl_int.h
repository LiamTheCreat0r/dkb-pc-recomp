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
