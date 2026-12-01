// The in-game menu (ui/menu.cpp, Dear ImGui) and its seams to the platform side: the window and its input (ui/menu_win.cpp
// on Windows, ui/menu_sdl.cpp with SDL), the gamepad (input_pad_read, input.h) and the present path
// (vk_present.c). The menu core calls no window system: events come in through menu_event_*, the drawing happens in the
// present path's command buffer.
//
// F1 or Esc on the keyboard and the controller Guide/Home button open the menu. By default, the mapped Plus+Minus
// combo also opens or closes it; opting into PAD_FULLSCREEN_HOLD replaces that combo with the physical fullscreen hold.
// F1, Guide/Home, Esc, B or "Continue" close it. While it is open the game gets no input (input_menu, input.h) and keeps
// running; the cursor is released from the mouse camera. Tabs Screen, Game, Sound, Controls and Menu (L / R or Q / E
// switch them) hold option rows (ui/option_rows.h) over the cfg settings; the bottom row has "Continue" and "Quit game".
// Test hooks (ui/menu.cpp): DKB_MENU_TEST=<frame>[:<frames per page>] opens the menu at that presented frame and saves
// one swapchain shot per tab into DKB_MENU_TEST_DIR; DKB_MENU_TEST_SET=<frame>:<key>=<value>[,...][;...] sets settings
// at given frames without input (SAVE=1 writes dkb.ini).
//
// Threads: the event functions are called by the window thread, menu_toggle by whichever thread polls the pad, the
// overlay functions by the present path under its lock. ImGui itself runs on the present path only.
#pragma once
#include <stdint.h>
#include <vulkan/vulkan.h>

#ifdef __cplusplus
extern "C" {
#endif

// ---- state, any thread
int menu_is_open(void);
void menu_toggle(void);                   // F1 / Esc, Guide/Home, or the default mapped Plus+Minus combo
void menu_perf_cycle(void);               // F10: the performance overlay off, fps, full, breakdown

// ---- events from the window adapter, used only while the menu is open. key: an ImGuiKey; coordinates in pixels of the
// window's client area, which is the swapchain image.
void menu_event_key(int key, int down);
void menu_event_mouse_pos(float x, float y);
void menu_event_mouse_button(int button, int down);   // 0 left, 1 right, 2 middle
void menu_event_wheel(float dx, float dy);
void menu_event_focus(int focused);

// ---- the overlay, drawn into the swapchain image after the game image (vk_present.c, present lock held)
typedef struct {
    VkInstance instance;
    VkPhysicalDevice phys;
    VkDevice device;
    uint32_t queue_family;
    VkQueue queue;                        // submissions take vk_queue_lock
    VkFormat format;                      // of the swapchain image, a colour attachment
    uint32_t width, height;
    int image_w, image_h;                 // the game image this present shows (its crop)
    int scaler;                           // how the last present scaled it to the window: 0 not, 1 bilinear blit, 2 FSR 1, 3 to 5 scaling pass
    // The Metal back end (mtl_menu.m) leaves the Vulkan handles above NULL and names its device here; it draws the
    // overlay itself from the draw lists below, and its font texture comes from menu_font_upload.
    const char *gpu_name;
} MenuTarget;
// Lays out this frame's overlay; 1 when there is something to draw. frame: the presented frame (0 unknown). *shot: a
// path when the test hook wants this frame's swapchain image saved, else NULL. The first open starts ImGui's Vulkan
// back end and uploads the font. With the menu closed it costs two loads and a compare.
int menu_overlay_frame(uint64_t frame, const MenuTarget *t, const char **shot);
// Records the frame menu_overlay_frame laid out into cb, which is inside dynamic rendering on the image.
void menu_overlay_draw(VkCommandBuffer cb);
void menu_vk_release(void);               // before the device goes away (vk_present_release)

// ---- the overlay for a back end without ImGui's Vulkan renderer (MenuTarget.instance NULL): this frame's draw data
// in C. Vertices are ImDrawVert (x, y, u, v as floats, then RGBA8 colour: 20 bytes), indices 16-bit.
typedef struct {
    float clip[4];                        // x0, y0, x1, y1 in the window's pixels
    uint64_t tex;                         // the ImTextureID menu_font_upload returned
    uint32_t idx_off, vtx_off, count;
} MenuDrawCmd;
int menu_draw_lists(float display[4]);    // display: x, y, width, height; returns the number of lists
const void *menu_draw_list(int list, uint32_t *nvtx, const uint16_t **idx, uint32_t *nidx);
int menu_draw_cmds(int list, MenuDrawCmd *out, int cap);   // the list's draw commands, up to cap; returns how many
void menu_overlay_drawn(uint64_t t0);     // the draw lists were recorded, starting at plat_now_ns() t0 (the cost log)
// Set by that back end: makes a texture of the font atlas (RGBA8, w x h) and returns its ImTextureID, 0 on failure.
extern uint64_t (*menu_font_upload)(const uint8_t *rgba, int w, int h);
// The check the font atlas runs on a system font, on the embedded font and damaged copies of it: 1 when it takes the
// whole font and refuses a cut-off one, one without a character map and one with an unknown tag (--probe-window).
int menu_font_check(void);

// ---- what the menu asks of the platform side (gfx_window_win.c, gfx_window_sdl.c)
void gfx_window_apply_settings(void);     // DKB_FULLSCREEN or DKB_WINDOW_SIZE changed: the window follows
void gfx_window_toggle_fullscreen(void); // any thread: post the same window-mode toggle as F11
// any thread: a window that covers the monitor is minimised, so that a window the menu just had another program open
// (plat_open_folder) is not left behind the game; a window that does not cover the monitor stays
void gfx_window_step_aside(void);
void gfx_window_request_close(void);      // as the window's close button: the process ends
int gfx_cfg_window_mode(void);               // 0 windowed, 1 borderless, 2 fullscreen
int gfx_cfg_fullscreen(void);                // the window covers the monitor: mode 1 or 2
int gfx_window_monitor_size(int *w, int *h);   // pixels of the monitor the window is on; 0 when unknown
double gfx_window_refresh_hz(void);            // its refresh rate (DKB_FPS_LIMIT=display); 0 when unknown
unsigned gfx_window_dpi(void);                 // the window's DPI (96 at 100% display scale); any thread
// The present mode the swapchain got, as a DKB_VK_PRESENT value ("fifo" when mailbox is missing); "" before the first
// swapchain. Any thread.
const char *gfx_window_present_mode(void);

#ifdef __cplusplus
}
#endif
