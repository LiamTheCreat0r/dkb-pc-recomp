// The in-game menu and performance overlay on the Metal back end (DKB_GPU=metal): ui/menu.cpp lays the frame out with
// Dear ImGui as on Vulkan, and this file draws its lists into the drawable inside the present's render pass
// (mtl_present.m present_frame). ImGui's own Metal renderer records into Metal 3 command buffers, which the Metal 4
// present cannot take, so the lists are drawn here: one pipeline (position, UV and colour, the font texture modulated
// by the colour, alpha blending as imgui_impl_vulkan.cpp sets it), the lists' vertices and indices copied into a
// buffer of the present's allocator slot (indices widened to 32 bits), and one indexed draw per command, clipped by its
// scissor.
#include "gfx.h"   // DKB_METAL4
#if DKB_METAL4    // the macOS 26 SDK's Metal 4; an older SDK builds this file empty

#import <Metal/Metal.h>

#include <string.h>

#include "host.h"
#include "mtl_int.h"
#include "platform/platform.h"
#include "ui/menu.h"

static const char menu_msl[] =
    "#include <metal_stdlib>\n"
    "using namespace metal;\n"
    "struct V { packed_float2 pos; packed_float2 uv; uint col; };\n"
    "struct O { float4 pos [[position]]; float2 uv; float4 col; };\n"
    "vertex O menu_vs(uint vid [[vertex_id]], const device V *v [[buffer(0)]], constant float4 &xf [[buffer(1)]]) {\n"
    "    V a = v[vid];\n"
    "    O o;\n"
    "    o.pos = float4(float2(a.pos) * xf.xy + xf.zw, 0, 1);\n"
    "    o.uv = float2(a.uv);\n"
    "    o.col = unpack_unorm4x8_to_float(a.col);\n"
    "    return o;\n"
    "}\n"
    "fragment float4 menu_fs(O i [[stage_in]], texture2d<float> t [[texture(0)]], sampler s [[sampler(0)]]) {\n"
    "    return i.col * t.sample(s, i.uv);\n"
    "}\n";

static id<MTLRenderPipelineState> g_pso;
static id<MTL4ArgumentTable> g_tab;
static id<MTLSamplerState> g_samp;
static id<MTLTexture> g_font;
static id<MTLBuffer> g_buf[MTL_MENU_SLOTS];        // per present slot: transform, vertices, then indices
static int g_failed;

static uint64_t font_upload(const uint8_t *rgba, int w, int h) {
    MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                                                  width:(NSUInteger)w
                                                                                 height:(NSUInteger)h
                                                                              mipmapped:NO];
    d.usage = MTLTextureUsageShaderRead;
    d.storageMode = MTLStorageModeShared;   // filled by the CPU; the atlas is small and made once per scale
    id<MTLTexture> t = [mtl_device() newTextureWithDescriptor:d];
    if (!t) return 0;
    [t replaceRegion:MTLRegionMake2D(0, 0, (NSUInteger)w, (NSUInteger)h) mipmapLevel:0 withBytes:rgba
         bytesPerRow:(NSUInteger)w * 4];
    mtl_residency_add(t);
    // The old atlas may still be read by a present in flight: it stays resident (a few hundred KiB once per window
    // height change) and goes with the object.
    g_font = t;
    return (uint64_t)(uintptr_t)(__bridge void *)t;
}

static int init(void) {
    if (g_pso || g_failed) return g_pso != nil;
    g_failed = 1;
    id<MTLDevice> dev = mtl_device();
    NSError *err = nil;
    id<MTLLibrary> lib = [dev newLibraryWithSource:@(menu_msl) options:nil error:&err];
    if (!lib) {
        rt_log("mtl: the menu shader does not compile (%s)", err.localizedDescription.UTF8String);
        return 0;
    }
    id<MTL4Compiler> c = [dev newCompilerWithDescriptor:[MTL4CompilerDescriptor new] error:&err];
    MTL4RenderPipelineDescriptor *d = [MTL4RenderPipelineDescriptor new];
    MTL4LibraryFunctionDescriptor *vf = [MTL4LibraryFunctionDescriptor new], *ff = [MTL4LibraryFunctionDescriptor new];
    vf.library = lib, vf.name = @"menu_vs", ff.library = lib, ff.name = @"menu_fs";
    d.vertexFunctionDescriptor = vf, d.fragmentFunctionDescriptor = ff;
    MTL4RenderPipelineColorAttachmentDescriptor *a = d.colorAttachments[0];
    a.pixelFormat = MTLPixelFormatBGRA8Unorm;
    a.blendingState = MTL4BlendStateEnabled;
    a.rgbBlendOperation = a.alphaBlendOperation = MTLBlendOperationAdd;
    a.sourceRGBBlendFactor = MTLBlendFactorSourceAlpha, a.destinationRGBBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
    a.sourceAlphaBlendFactor = MTLBlendFactorOne, a.destinationAlphaBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
    g_pso = c ? [c newRenderPipelineStateWithDescriptor:d compilerTaskOptions:nil error:&err] : nil;
    if (!g_pso) {
        rt_log("mtl: the menu pipeline failed (%s)", err.localizedDescription.UTF8String);
        return 0;
    }
    MTL4ArgumentTableDescriptor *td = [MTL4ArgumentTableDescriptor new];
    td.maxBufferBindCount = 2, td.maxTextureBindCount = 1, td.maxSamplerStateBindCount = 1;
    g_tab = [dev newArgumentTableWithDescriptor:td error:&err];
    MTLSamplerDescriptor *sd = [MTLSamplerDescriptor new];
    sd.minFilter = sd.magFilter = MTLSamplerMinMagFilterLinear;
    sd.sAddressMode = sd.tAddressMode = MTLSamplerAddressModeClampToEdge;
    sd.supportArgumentBuffers = YES;
    g_samp = [dev newSamplerStateWithDescriptor:sd];
    if (!g_tab || !g_samp) return 0;
    g_failed = 0;
    return 1;
}

int mtl_menu_frame(uint64_t frame, int w, int h, int image_w, int image_h, int scaler, const char **shot) {
    *shot = NULL;
    if (!menu_font_upload) menu_font_upload = font_upload;
    MenuTarget t = {0};
    t.format = VK_FORMAT_B8G8R8A8_UNORM, t.width = (uint32_t)w, t.height = (uint32_t)h;
    t.image_w = image_w, t.image_h = image_h, t.scaler = scaler;
    t.gpu_name = mtl_device().name.UTF8String;
    return menu_overlay_frame(frame, &t, shot) && init();
}

void mtl_menu_draw(id<MTL4RenderCommandEncoder> enc, int slot) {
    uint64_t t0 = plat_now_ns();
    float disp[4];
    int n = menu_draw_lists(disp);
    if (!g_font || n <= 0 || disp[2] <= 0 || disp[3] <= 0) return;   // no atlas yet: nothing the lists can show
    uint64_t vbytes = 0, ibytes = 0;
    for (int i = 0; i < n; i++) {
        uint32_t nv, ni;
        const uint16_t *idx;
        menu_draw_list(i, &nv, &idx, &ni);
        vbytes += (uint64_t)nv * 20, ibytes += (uint64_t)ni * 4;
    }
    uint64_t need = 256 + ((vbytes + 255) & ~255ull) + ibytes;
    id<MTLBuffer> b = g_buf[slot];
    if (!b || b.length < need) {   // the slot's previous frame is done (present_frame waited for it)
        if (b) mtl_residency_remove(b);
        b = [mtl_device() newBufferWithLength:need * 2 options:MTLResourceStorageModeShared];
        if (!b) return;
        mtl_residency_add(b);
        mtl_residency_commit();
        g_buf[slot] = b;
    }
    uint8_t *p = b.contents;
    float *xf = (float *)p;   // NDC from the display rectangle, y down
    xf[0] = 2.0f / disp[2], xf[1] = -2.0f / disp[3];
    xf[2] = -1.0f - disp[0] * xf[0], xf[3] = 1.0f - disp[1] * xf[1];
    uint64_t vat = 256, iat = 256 + ((vbytes + 255) & ~255ull), base = b.gpuAddress;
    [enc setRenderPipelineState:g_pso];
    [enc setViewport:(MTLViewport){0, 0, disp[2], disp[3], 0, 1}];
    [g_tab setAddress:base atIndex:1];
    [g_tab setSamplerState:g_samp.gpuResourceID atIndex:0];
    for (int i = 0; i < n; i++) {
        uint32_t nv, ni;
        const uint16_t *idx;
        const void *v = menu_draw_list(i, &nv, &idx, &ni);
        memcpy(p + vat, v, (size_t)nv * 20);
        uint32_t *ix = (uint32_t *)(p + iat);   // 32-bit: every command's first index stays 4-byte aligned
        for (uint32_t k = 0; k < ni; k++) ix[k] = idx[k];
        MenuDrawCmd cmds[256];
        int nc = menu_draw_cmds(i, cmds, 256);
        for (int k = 0; k < nc; k++) {
            const MenuDrawCmd *c = &cmds[k];
            float x0 = c->clip[0] - disp[0], y0 = c->clip[1] - disp[1], x1 = c->clip[2] - disp[0], y1 = c->clip[3] - disp[1];
            if (x0 < 0) x0 = 0;
            if (y0 < 0) y0 = 0;
            if (x1 > disp[2]) x1 = disp[2];
            if (y1 > disp[3]) y1 = disp[3];
            if (x1 <= x0 || y1 <= y0 || !c->tex) continue;
            id<MTLTexture> tex = (__bridge id<MTLTexture>)(void *)(uintptr_t)c->tex;
            [enc setScissorRect:(MTLScissorRect){(NSUInteger)x0, (NSUInteger)y0, (NSUInteger)(x1 - x0), (NSUInteger)(y1 - y0)}];
            [g_tab setTexture:tex.gpuResourceID atIndex:0];
            [g_tab setAddress:base + vat + (uint64_t)c->vtx_off * 20 atIndex:0];
            [enc setArgumentTable:g_tab atStages:MTLRenderStageVertex | MTLRenderStageFragment];
            [enc drawIndexedPrimitives:MTLPrimitiveTypeTriangle indexCount:c->count indexType:MTLIndexTypeUInt32
                           indexBuffer:base + iat + (uint64_t)c->idx_off * 4
                     indexBufferLength:(NSUInteger)(ni - c->idx_off) * 4];
        }
        vat += (uint64_t)nv * 20, iat += (uint64_t)ni * 4;
    }
    menu_overlay_drawn(t0);
}

#endif   // DKB_METAL4
