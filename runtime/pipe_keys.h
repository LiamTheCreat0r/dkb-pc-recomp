// The record format of pipeline-keys.bin, shared by the back ends that read and write it (vk_pipeline.c, the Metal
// back end's mtl_tools.m), so a KEYS_VERSION bump changes both and neither calls the other's file "another format".
// What a record means and when to bump the version: vk_pipeline.c, "pipeline keys".
#pragma once
#include <stddef.h>
#include <stdint.h>

#include "vk.h"   // VkPipeState

#define KEYS_VERSION 3                 // 3: shaders named by input id (gfx_shader.c); flags is a forward-compatible extension of the former padding word
#define KEYS_MAGIC "TOTKPKEY"          // KeysHeader.magic, without the terminating zero
enum { KEY_VS_INST_C4 = 1u << 0, KEY_FS_INST_C4 = 1u << 1 };
typedef struct { char magic[8]; uint32_t version, rec_size; } KeysHeader;
typedef struct {
    uint8_t vs[32], fs[32];            // gfx_shader_input_id of each stage; fs all zero with has_fs 0
    uint32_t has_fs, flags;            // flags: KEY_*_INST_C4 (0 in earlier v3 files, where this word was pad)
    // Frozen two-stage prefix. Adding the experimental GS pointer must not
    // change existing version-3 records or reinterpret their bytes at boot.
    _Alignas(VkPipeState) uint8_t state[offsetof(VkPipeState, gs)];
} KeyRec;
