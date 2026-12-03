// The Metal back end's formats. NVN formats go through the table every back end shares (vk_formats.c tex_vk_format
// for textures and targets, vk_pipeline.c vk_vertex_format for vertex attributes), which names them by VkFormat;
// this file turns that VkFormat into Metal's. The Vulkan names are only labels here: no Vulkan device is involved, and
// without one the shared table makes no device-dependent substitution. ASTC stays ASTC (TexVkFormat.ideal): every
// Apple silicon GPU samples it, as it samples BC.
#include "gfx.h"   // DKB_METAL4
#if DKB_METAL4    // the macOS 26 SDK's Metal 4; an older SDK builds this file empty

#import <Metal/Metal.h>

#include "mtl_int.h"
#include "tex.h"

MTLPixelFormat mtl_pixel_format(VkFormat f) {
    switch (f) {
    case VK_FORMAT_R8_UNORM: return MTLPixelFormatR8Unorm;
    case VK_FORMAT_R8_SNORM: return MTLPixelFormatR8Snorm;
    case VK_FORMAT_R8_UINT: return MTLPixelFormatR8Uint;
    case VK_FORMAT_R8_SINT: return MTLPixelFormatR8Sint;
    case VK_FORMAT_R16_SFLOAT: return MTLPixelFormatR16Float;
    case VK_FORMAT_R16_UNORM: return MTLPixelFormatR16Unorm;
    case VK_FORMAT_R16_SNORM: return MTLPixelFormatR16Snorm;
    case VK_FORMAT_R16_UINT: return MTLPixelFormatR16Uint;
    case VK_FORMAT_R16_SINT: return MTLPixelFormatR16Sint;
    case VK_FORMAT_R32_SFLOAT: return MTLPixelFormatR32Float;
    case VK_FORMAT_R32_UINT: return MTLPixelFormatR32Uint;
    case VK_FORMAT_R32_SINT: return MTLPixelFormatR32Sint;
    case VK_FORMAT_R8G8_UNORM: return MTLPixelFormatRG8Unorm;
    case VK_FORMAT_R8G8_SNORM: return MTLPixelFormatRG8Snorm;
    case VK_FORMAT_R8G8_UINT: return MTLPixelFormatRG8Uint;
    case VK_FORMAT_R8G8_SINT: return MTLPixelFormatRG8Sint;
    case VK_FORMAT_R16G16_SFLOAT: return MTLPixelFormatRG16Float;
    case VK_FORMAT_R16G16_UNORM: return MTLPixelFormatRG16Unorm;
    case VK_FORMAT_R16G16_SNORM: return MTLPixelFormatRG16Snorm;
    case VK_FORMAT_R16G16_UINT: return MTLPixelFormatRG16Uint;
    case VK_FORMAT_R16G16_SINT: return MTLPixelFormatRG16Sint;
    case VK_FORMAT_R32G32_SFLOAT: return MTLPixelFormatRG32Float;
    case VK_FORMAT_R32G32_UINT: return MTLPixelFormatRG32Uint;
    case VK_FORMAT_R32G32_SINT: return MTLPixelFormatRG32Sint;
    case VK_FORMAT_R8G8B8A8_UNORM: return MTLPixelFormatRGBA8Unorm;
    case VK_FORMAT_R8G8B8A8_SNORM: return MTLPixelFormatRGBA8Snorm;
    case VK_FORMAT_R8G8B8A8_UINT: return MTLPixelFormatRGBA8Uint;
    case VK_FORMAT_R8G8B8A8_SINT: return MTLPixelFormatRGBA8Sint;
    case VK_FORMAT_R8G8B8A8_SRGB: return MTLPixelFormatRGBA8Unorm_sRGB;
    case VK_FORMAT_B8G8R8A8_UNORM: return MTLPixelFormatBGRA8Unorm;
    case VK_FORMAT_B8G8R8A8_SRGB: return MTLPixelFormatBGRA8Unorm_sRGB;
    case VK_FORMAT_R16G16B16A16_SFLOAT: return MTLPixelFormatRGBA16Float;
    case VK_FORMAT_R16G16B16A16_UNORM: return MTLPixelFormatRGBA16Unorm;
    case VK_FORMAT_R16G16B16A16_SNORM: return MTLPixelFormatRGBA16Snorm;
    case VK_FORMAT_R16G16B16A16_UINT: return MTLPixelFormatRGBA16Uint;
    case VK_FORMAT_R16G16B16A16_SINT: return MTLPixelFormatRGBA16Sint;
    case VK_FORMAT_R32G32B32A32_SFLOAT: return MTLPixelFormatRGBA32Float;
    case VK_FORMAT_R32G32B32A32_UINT: return MTLPixelFormatRGBA32Uint;
    case VK_FORMAT_R32G32B32A32_SINT: return MTLPixelFormatRGBA32Sint;
    // VK_FORMAT_A2B10G10R10 is R in bits 0-9, as Metal's RGB10A2
    case VK_FORMAT_A2B10G10R10_UNORM_PACK32: return MTLPixelFormatRGB10A2Unorm;
    case VK_FORMAT_A2B10G10R10_UINT_PACK32: return MTLPixelFormatRGB10A2Uint;
    case VK_FORMAT_B10G11R11_UFLOAT_PACK32: return MTLPixelFormatRG11B10Float;
    case VK_FORMAT_E5B9G9R9_UFLOAT_PACK32: return MTLPixelFormatRGB9E5Float;
    // 16-bit packed formats, named from the most significant bit in Vulkan and from the least in Metal
    case VK_FORMAT_A4B4G4R4_UNORM_PACK16: return MTLPixelFormatABGR4Unorm;   // R in bits 0-3
    case VK_FORMAT_B5G6R5_UNORM_PACK16: return MTLPixelFormatB5G6R5Unorm;      // R in bits 0-4
    case VK_FORMAT_A1B5G5R5_UNORM_PACK16_KHR: return MTLPixelFormatA1BGR5Unorm;
    case VK_FORMAT_R5G5B5A1_UNORM_PACK16: return MTLPixelFormatBGR5A1Unorm;
    case VK_FORMAT_S8_UINT: return MTLPixelFormatStencil8;
    case VK_FORMAT_D16_UNORM: return MTLPixelFormatDepth16Unorm;
    case VK_FORMAT_D32_SFLOAT: return MTLPixelFormatDepth32Float;
    case VK_FORMAT_D24_UNORM_S8_UINT:   // Apple silicon has no 24-bit depth
    case VK_FORMAT_D32_SFLOAT_S8_UINT: return MTLPixelFormatDepth32Float_Stencil8;
    case VK_FORMAT_BC1_RGB_UNORM_BLOCK:
    case VK_FORMAT_BC1_RGBA_UNORM_BLOCK: return MTLPixelFormatBC1_RGBA;
    case VK_FORMAT_BC1_RGB_SRGB_BLOCK:
    case VK_FORMAT_BC1_RGBA_SRGB_BLOCK: return MTLPixelFormatBC1_RGBA_sRGB;
    case VK_FORMAT_BC2_UNORM_BLOCK: return MTLPixelFormatBC2_RGBA;
    case VK_FORMAT_BC2_SRGB_BLOCK: return MTLPixelFormatBC2_RGBA_sRGB;
    case VK_FORMAT_BC3_UNORM_BLOCK: return MTLPixelFormatBC3_RGBA;
    case VK_FORMAT_BC3_SRGB_BLOCK: return MTLPixelFormatBC3_RGBA_sRGB;
    case VK_FORMAT_BC4_UNORM_BLOCK: return MTLPixelFormatBC4_RUnorm;
    case VK_FORMAT_BC4_SNORM_BLOCK: return MTLPixelFormatBC4_RSnorm;
    case VK_FORMAT_BC5_UNORM_BLOCK: return MTLPixelFormatBC5_RGUnorm;
    case VK_FORMAT_BC5_SNORM_BLOCK: return MTLPixelFormatBC5_RGSnorm;
    case VK_FORMAT_BC6H_SFLOAT_BLOCK: return MTLPixelFormatBC6H_RGBFloat;
    case VK_FORMAT_BC6H_UFLOAT_BLOCK: return MTLPixelFormatBC6H_RGBUfloat;
    case VK_FORMAT_BC7_UNORM_BLOCK: return MTLPixelFormatBC7_RGBAUnorm;
    case VK_FORMAT_BC7_SRGB_BLOCK: return MTLPixelFormatBC7_RGBAUnorm_sRGB;
    case VK_FORMAT_ASTC_4x4_UNORM_BLOCK: return MTLPixelFormatASTC_4x4_LDR;
    case VK_FORMAT_ASTC_4x4_SRGB_BLOCK: return MTLPixelFormatASTC_4x4_sRGB;
    case VK_FORMAT_ASTC_5x4_UNORM_BLOCK: return MTLPixelFormatASTC_5x4_LDR;
    case VK_FORMAT_ASTC_5x4_SRGB_BLOCK: return MTLPixelFormatASTC_5x4_sRGB;
    case VK_FORMAT_ASTC_5x5_UNORM_BLOCK: return MTLPixelFormatASTC_5x5_LDR;
    case VK_FORMAT_ASTC_5x5_SRGB_BLOCK: return MTLPixelFormatASTC_5x5_sRGB;
    case VK_FORMAT_ASTC_6x5_UNORM_BLOCK: return MTLPixelFormatASTC_6x5_LDR;
    case VK_FORMAT_ASTC_6x5_SRGB_BLOCK: return MTLPixelFormatASTC_6x5_sRGB;
    case VK_FORMAT_ASTC_6x6_UNORM_BLOCK: return MTLPixelFormatASTC_6x6_LDR;
    case VK_FORMAT_ASTC_6x6_SRGB_BLOCK: return MTLPixelFormatASTC_6x6_sRGB;
    case VK_FORMAT_ASTC_8x5_UNORM_BLOCK: return MTLPixelFormatASTC_8x5_LDR;
    case VK_FORMAT_ASTC_8x5_SRGB_BLOCK: return MTLPixelFormatASTC_8x5_sRGB;
    case VK_FORMAT_ASTC_8x6_UNORM_BLOCK: return MTLPixelFormatASTC_8x6_LDR;
    case VK_FORMAT_ASTC_8x6_SRGB_BLOCK: return MTLPixelFormatASTC_8x6_sRGB;
    case VK_FORMAT_ASTC_8x8_UNORM_BLOCK: return MTLPixelFormatASTC_8x8_LDR;
    case VK_FORMAT_ASTC_8x8_SRGB_BLOCK: return MTLPixelFormatASTC_8x8_sRGB;
    case VK_FORMAT_ASTC_10x5_UNORM_BLOCK: return MTLPixelFormatASTC_10x5_LDR;
    case VK_FORMAT_ASTC_10x5_SRGB_BLOCK: return MTLPixelFormatASTC_10x5_sRGB;
    case VK_FORMAT_ASTC_10x6_UNORM_BLOCK: return MTLPixelFormatASTC_10x6_LDR;
    case VK_FORMAT_ASTC_10x6_SRGB_BLOCK: return MTLPixelFormatASTC_10x6_sRGB;
    case VK_FORMAT_ASTC_10x8_UNORM_BLOCK: return MTLPixelFormatASTC_10x8_LDR;
    case VK_FORMAT_ASTC_10x8_SRGB_BLOCK: return MTLPixelFormatASTC_10x8_sRGB;
    case VK_FORMAT_ASTC_10x10_UNORM_BLOCK: return MTLPixelFormatASTC_10x10_LDR;
    case VK_FORMAT_ASTC_10x10_SRGB_BLOCK: return MTLPixelFormatASTC_10x10_sRGB;
    case VK_FORMAT_ASTC_12x10_UNORM_BLOCK: return MTLPixelFormatASTC_12x10_LDR;
    case VK_FORMAT_ASTC_12x10_SRGB_BLOCK: return MTLPixelFormatASTC_12x10_sRGB;
    case VK_FORMAT_ASTC_12x12_UNORM_BLOCK: return MTLPixelFormatASTC_12x12_LDR;
    case VK_FORMAT_ASTC_12x12_SRGB_BLOCK: return MTLPixelFormatASTC_12x12_sRGB;
    default: return MTLPixelFormatInvalid;
    }
}

MTLPixelFormat mtl_nvn_format(int nvn_format, MtlFormatInfo *info) {
    TexVkFormat t;
    MtlFormatInfo dummy;
    if (!info) info = &dummy;
    memset(info, 0, sizeof *info);
    if (!nvn_format || !tex_vk_format(nvn_format, &t)) return MTLPixelFormatInvalid;
    VkFormat f = t.astc_bw ? t.ideal : t.vk;   // ASTC: the blocks as they are
    MTLPixelFormat m = mtl_pixel_format(f);
    // Packed 16-bit formats whose exact order Metal has: the shared table's stand-in order is not needed
    if (t.chan[0] && (t.ideal == VK_FORMAT_A4B4G4R4_UNORM_PACK16 || t.ideal == VK_FORMAT_B5G6R5_UNORM_PACK16)) {
        m = mtl_pixel_format(t.ideal);
    } else if (t.chan[0]) {
        memcpy(info->chan, t.chan, 4);
    }
    info->expand_rgb = t.expand_rgb, info->alpha_one = t.alpha_one;
    info->depth = t.depth, info->stencil = t.stencil;
    info->vk = f;
    return m;
}

MTLVertexFormat mtl_vertex_format(VkFormat f) {
    switch (f) {
    case VK_FORMAT_R8_UNORM: return MTLVertexFormatUCharNormalized;
    case VK_FORMAT_R8_SNORM: return MTLVertexFormatCharNormalized;
    case VK_FORMAT_R8_UINT: return MTLVertexFormatUChar;
    case VK_FORMAT_R8_SINT: return MTLVertexFormatChar;
    case VK_FORMAT_R8_USCALED: return MTLVertexFormatUChar;   // integer read as float: the shader converts
    case VK_FORMAT_R8_SSCALED: return MTLVertexFormatChar;
    case VK_FORMAT_R8G8_UNORM: return MTLVertexFormatUChar2Normalized;
    case VK_FORMAT_R8G8_SNORM: return MTLVertexFormatChar2Normalized;
    case VK_FORMAT_R8G8_UINT: case VK_FORMAT_R8G8_USCALED: return MTLVertexFormatUChar2;
    case VK_FORMAT_R8G8_SINT: case VK_FORMAT_R8G8_SSCALED: return MTLVertexFormatChar2;
    case VK_FORMAT_R8G8B8_UNORM: return MTLVertexFormatUChar3Normalized;
    case VK_FORMAT_R8G8B8_SNORM: return MTLVertexFormatChar3Normalized;
    case VK_FORMAT_R8G8B8_UINT: case VK_FORMAT_R8G8B8_USCALED: return MTLVertexFormatUChar3;
    case VK_FORMAT_R8G8B8_SINT: case VK_FORMAT_R8G8B8_SSCALED: return MTLVertexFormatChar3;
    case VK_FORMAT_R8G8B8A8_UNORM: return MTLVertexFormatUChar4Normalized;
    case VK_FORMAT_R8G8B8A8_SNORM: return MTLVertexFormatChar4Normalized;
    case VK_FORMAT_R8G8B8A8_UINT: case VK_FORMAT_R8G8B8A8_USCALED: return MTLVertexFormatUChar4;
    case VK_FORMAT_R8G8B8A8_SINT: case VK_FORMAT_R8G8B8A8_SSCALED: return MTLVertexFormatChar4;
    case VK_FORMAT_B8G8R8A8_UNORM: return MTLVertexFormatUChar4Normalized_BGRA;
    case VK_FORMAT_R16_SFLOAT: return MTLVertexFormatHalf;
    case VK_FORMAT_R16_UNORM: return MTLVertexFormatUShortNormalized;
    case VK_FORMAT_R16_SNORM: return MTLVertexFormatShortNormalized;
    case VK_FORMAT_R16_UINT: case VK_FORMAT_R16_USCALED: return MTLVertexFormatUShort;
    case VK_FORMAT_R16_SINT: case VK_FORMAT_R16_SSCALED: return MTLVertexFormatShort;
    case VK_FORMAT_R16G16_SFLOAT: return MTLVertexFormatHalf2;
    case VK_FORMAT_R16G16_UNORM: return MTLVertexFormatUShort2Normalized;
    case VK_FORMAT_R16G16_SNORM: return MTLVertexFormatShort2Normalized;
    case VK_FORMAT_R16G16_UINT: case VK_FORMAT_R16G16_USCALED: return MTLVertexFormatUShort2;
    case VK_FORMAT_R16G16_SINT: case VK_FORMAT_R16G16_SSCALED: return MTLVertexFormatShort2;
    case VK_FORMAT_R16G16B16_SFLOAT: return MTLVertexFormatHalf3;
    case VK_FORMAT_R16G16B16_UNORM: return MTLVertexFormatUShort3Normalized;
    case VK_FORMAT_R16G16B16_SNORM: return MTLVertexFormatShort3Normalized;
    case VK_FORMAT_R16G16B16_UINT: case VK_FORMAT_R16G16B16_USCALED: return MTLVertexFormatUShort3;
    case VK_FORMAT_R16G16B16_SINT: case VK_FORMAT_R16G16B16_SSCALED: return MTLVertexFormatShort3;
    case VK_FORMAT_R16G16B16A16_SFLOAT: return MTLVertexFormatHalf4;
    case VK_FORMAT_R16G16B16A16_UNORM: return MTLVertexFormatUShort4Normalized;
    case VK_FORMAT_R16G16B16A16_SNORM: return MTLVertexFormatShort4Normalized;
    case VK_FORMAT_R16G16B16A16_UINT: case VK_FORMAT_R16G16B16A16_USCALED: return MTLVertexFormatUShort4;
    case VK_FORMAT_R16G16B16A16_SINT: case VK_FORMAT_R16G16B16A16_SSCALED: return MTLVertexFormatShort4;
    case VK_FORMAT_R32_SFLOAT: return MTLVertexFormatFloat;
    case VK_FORMAT_R32_UINT: return MTLVertexFormatUInt;
    case VK_FORMAT_R32_SINT: return MTLVertexFormatInt;
    case VK_FORMAT_R32G32_SFLOAT: return MTLVertexFormatFloat2;
    case VK_FORMAT_R32G32_UINT: return MTLVertexFormatUInt2;
    case VK_FORMAT_R32G32_SINT: return MTLVertexFormatInt2;
    case VK_FORMAT_R32G32B32_SFLOAT: return MTLVertexFormatFloat3;
    case VK_FORMAT_R32G32B32_UINT: return MTLVertexFormatUInt3;
    case VK_FORMAT_R32G32B32_SINT: return MTLVertexFormatInt3;
    case VK_FORMAT_R32G32B32A32_SFLOAT: return MTLVertexFormatFloat4;
    case VK_FORMAT_R32G32B32A32_UINT: return MTLVertexFormatUInt4;
    case VK_FORMAT_R32G32B32A32_SINT: return MTLVertexFormatInt4;
    case VK_FORMAT_A2B10G10R10_UNORM_PACK32: return MTLVertexFormatUInt1010102Normalized;
    case VK_FORMAT_A2B10G10R10_SNORM_PACK32: return MTLVertexFormatInt1010102Normalized;
    case VK_FORMAT_B10G11R11_UFLOAT_PACK32: return MTLVertexFormatFloatRG11B10;
    default: return MTLVertexFormatInvalid;
    }
}

#endif   // DKB_METAL4
