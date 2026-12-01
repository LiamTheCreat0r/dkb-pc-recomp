// The Metal back end (DKB_GPU=metal, macOS 26 and later on Apple silicon): what mtl_backend.m, the GfxBackend table,
// asks of mtl_present.m, the device and window side. Plain C, so the table's file and later C callers can include it.
#pragma once
#include <stddef.h>
#include <stdint.h>

// GfxBackend.window_start, under gfx_window.c's start lock: the Metal 4 device and queue, the window and its
// CAMetalLayer; idempotent. Ends the process when there is no Metal 4 device.
void mtl_window_start(void);
void mtl_window_resize(void);              // GfxBackend.window_resize: the layer's drawable follows the window's new size
const char *mtl_present_mode(void);        // GfxBackend.present_mode: "" before the layer, "fifo" with it, "none" after it
// GfxBackend.present, after the frame count: the present thread draws texture t (cropped to crop, NULL: whole) into a
// drawable and presents it. Returns at once; presents that arrive while one is being made go out as one, the newest.
void mtl_present_queue(const void *t, const int crop[4]);   // t: the game's tex_t
void mtl_exit_wait(void);                  // GfxBackend.exit_wait: the queued present goes out and the GPU finishes it
void mtl_exit_release(void);               // GfxBackend.exit_release: the layer and the window's Metal view go
int mtl_device_text(char *buf, size_t n);  // GfxBackend.device_text: the GPU and driver lines; 0 before the device
void mtl_boot_prewarm(void);               // GfxBackend.boot_prewarm (mtl_tools.m): the pipeline records are read
void mtl_boot_async(void);                 // GfxBackend.boot_async: they are built in the background
void mtl_keys_flush(void);                 // pending pipeline records and shader answers go to disk
int mtl_shader_tool(int tool);             // GfxBackend.shader_tool (mtl_tools.m): GFX_TOOL_WARM_SHADERS only
