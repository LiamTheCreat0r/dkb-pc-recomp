// The in-game menu core: Dear ImGui state, the event queue the window adapter fills, gamepad navigation, the Vulkan back
// end on our device and the menu's pages. Free of any window system (menu.h). ImGui runs on the present path only,
// under vk_present.c's present lock; the event functions only queue.
//
// The Vulkan set-up follows LAS Recomp's runtime/nvn/vulkan/imgui_glue.cpp (https://github.com/peiikai/LASRecomp @
// da35b83a9611d046a9a681aae668d7085954d37f, MIT, Copyright (c) 2026 Peiikai): dynamic rendering into the swapchain
// image, an internal descriptor pool, vertex buffers rotated over more frames than are in flight.
//
// The look (colours, rounding, the tab bar with L / R and Q / E, the window over a dimmed game) follows
// SavageWindRecomp's runtime/ui/menu.mm (https://github.com/Revivedx/SavageWindRecomp @
// 575ad88e02f9a89a9a885d90039d48af33c982f4, MIT, Copyright (c) 2026 Revivedx and the Savage Wind Recomp contributors,
// Copyright (c) 2026 Peiikai); the pages are rows of option_rows.cpp.
#include <atomic>
#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "imgui.h"
#include "imgui_internal.h"   // SetFocusID, NavCursorVisible
#include "backends/imgui_impl_vulkan.h"
// A private copy of stb_truetype, the parser Dear ImGui builds its font atlas with, to check a system font before the
// atlas gets it (font_usable). Its asserts only mark the font bad here.
static int g_font_bad;
#define STBTT_STATIC
#define STB_TRUETYPE_IMPLEMENTATION
#define STBTT_assert(x) ((x) ? (void)0 : (void)(g_font_bad = 1))
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wunused-function"
#include "imstb_truetype.h"
#pragma clang diagnostic pop
#include "ui/binds_page.h"
#include "ui/option_rows.h"
#include "ui/perf_counter.h"

extern "C" {
#include "cfg.h"
#include "input.h"
#include "input_map.h"
#include "mods.h"
#include "perfmon.h"
#include "platform/platform.h"
#include "report.h"
#include "sysinfo.h"
#include "ov.h"
#include "ui/menu.h"
#include "ui_text.h"
#include "window_filter.h"
// host.h and vk.h pull in cpu.h, which is C only: the functions the menu needs from them, as declared there.
void rt_log(const char *fmt, ...) __attribute__((format(printf, 1, 2)));
void vk_queue_lock(void);
void vk_queue_unlock(void);
int vk_antilag_available(void);   // vk_antilag.c: the device can run AMD Anti-Lag 2; its row is shown only then
int vk_splash_up(void);           // vk_splash.c: the start-up screen is up
void gfx_fit_rect(int cw, int ch, int dw, int dh, int out[4]);
int res_sizes(unsigned out[2], unsigned scene[2]);
double frame_step_limit_hz(void);
int frame_step_realtime(void);
int rt_patch_set(const char *name);
extern const int rt_game_version;
extern const char rt_game_target[];   // build target: dkb100, dkb458752 or a TotK one
int hdr_native_on(void);       // ov_gfx.c: the game's own HDR picture is in effect (3.2.0, hdr and hdr_native)
int gfx_window_hdr10(void);    // gfx.h: the swapchain is HDR10 now (the CRT row's bypass note)
// fs.h (romfs.c): romfs-patches-xbox was next to romfs-index.bin at start, and was loaded.
int romfs_xbox_prompts_ready(void);
int romfs_xbox_prompts_active(void);
int romfs_prompt_layout(void);
const char *romfs_prompt_style(void);
extern const char rt_port_version[];
extern const char rt_game_display[];
const char *rt_stale_tools(void);   // main.c: the setup tools' version when it differs from this build's, else NULL
}

// Roboto Medium (Apache-2.0, ui/fonts/LICENSE-Roboto.txt) with Latin and Cyrillic glyphs.
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wc23-extensions"   // #embed in C++
static const unsigned char roboto_ttf[] = {
#embed "fonts/Roboto-Medium.ttf"
};
#pragma clang diagnostic pop

// The start-up screen (splash_text.c) writes its text in the same font
extern "C" const unsigned char *menu_font_ttf(size_t *size) {
    *size = sizeof roboto_ttf;
    return roboto_ttf;
}

// ---- open state, any thread
static std::atomic<int> g_open;     // the menu is open
static std::atomic<int> g_reset;    // opened or closed since the last laid-out frame: drop stale input
static std::atomic<int> g_hint_gone;   // the start-up hint is over: it timed out or the menu was opened once
static std::atomic<int> g_stale_gone;  // the stale-build notice timed out (hint_alpha)

// g_open, the input block and the log line change together under open_lock, so they cannot disagree when the window thread
// (F1, Esc), the polling thread (combo) and the present path (Continue, B) race.
static PlatMutex open_lock = PLAT_MUTEX_INIT;

// want 0 or 1 sets the state; -1 flips it. Returns the new state.
static int change_open(int want) {
    plat_mutex_lock(&open_lock);
    int open = want < 0 ? !g_open.load() : want;
    if (open && vk_splash_up()) open = g_open.load();   // the start-up screen has no menu over it (vk_splash.c)
    if (g_open.load() != open) {
        g_open.store(open);
        if (open) g_hint_gone.store(1);   // the player found the menu: the start-up hint has done its job
        g_reset.store(1);
        input_menu(open);
        rt_log("menu: %s", open ? "open" : "closed");
    }
    plat_mutex_unlock(&open_lock);
    return open;
}

static void set_open(int open) { change_open(open); }

static int g_failed_flag();
extern "C" int menu_is_open(void) { return g_open.load(std::memory_order_relaxed); }
extern "C" void menu_toggle(void) {
    if (!g_failed_flag()) change_open(-1);
}

// ---- events from the window adapter, queued while the menu is open; the present path hands them to ImGui
enum { EV_KEY, EV_POS, EV_BUTTON, EV_WHEEL, EV_FOCUS, EV_MAX = 256 };
struct Ev { int type, a, b; float x, y; };
static PlatMutex ev_lock = PLAT_MUTEX_INIT;
static Ev ev_q[EV_MAX];
static int ev_n;

static void push(Ev e) {
    if (!menu_is_open()) return;
    plat_mutex_lock(&ev_lock);
    if (e.type == EV_POS && ev_n && ev_q[ev_n - 1].type == EV_POS) ev_q[ev_n - 1] = e;   // only the newest position
    else if (ev_n < EV_MAX) ev_q[ev_n++] = e;
    plat_mutex_unlock(&ev_lock);
}

extern "C" void menu_event_key(int key, int down) { push({EV_KEY, key, down, 0, 0}); }
extern "C" void menu_event_mouse_pos(float x, float y) { push({EV_POS, 0, 0, x, y}); }
extern "C" void menu_event_mouse_button(int button, int down) { push({EV_BUTTON, button, down, 0, 0}); }
extern "C" void menu_event_wheel(float dx, float dy) { push({EV_WHEEL, 0, 0, dx, dy}); }
extern "C" void menu_event_focus(int focused) { push({EV_FOCUS, focused, 0, 0, 0}); }

static void drain_events(ImGuiIO &io) {
    Ev q[EV_MAX];
    plat_mutex_lock(&ev_lock);
    int n = ev_n;
    for (int i = 0; i < n; i++) q[i] = ev_q[i];
    ev_n = 0;
    plat_mutex_unlock(&ev_lock);
    for (int i = 0; i < n; i++) {
        const Ev &e = q[i];
        switch (e.type) {
        case EV_KEY: io.AddKeyEvent((ImGuiKey)e.a, e.b != 0); break;
        case EV_POS: io.AddMousePosEvent(e.x, e.y); break;
        case EV_BUTTON: io.AddMouseButtonEvent(e.a, e.b != 0); break;
        case EV_WHEEL: io.AddMouseWheelEvent(e.x, e.y); break;
        case EV_FOCUS: io.AddFocusEvent(e.a != 0); break;
        }
    }
}

// ---- gamepad navigation: the Switch buttons of our SDL3 gamepad to ImGui's gamepad keys. Nintendo layout: A (east)
// activates, B (south) cancels.
static const struct { int bit; ImGuiKey key; } pad_keys[] = {
    {B_A, ImGuiKey_GamepadFaceDown}, {B_B, ImGuiKey_GamepadFaceRight}, {B_X, ImGuiKey_GamepadFaceUp},
    {B_Y, ImGuiKey_GamepadFaceLeft}, {B_L, ImGuiKey_GamepadL1}, {B_R, ImGuiKey_GamepadR1},
    {B_ZL, ImGuiKey_GamepadL2}, {B_ZR, ImGuiKey_GamepadR2}, {B_LEFT, ImGuiKey_GamepadDpadLeft},
    {B_UP, ImGuiKey_GamepadDpadUp}, {B_RIGHT, ImGuiKey_GamepadDpadRight}, {B_DOWN, ImGuiKey_GamepadDpadDown},
};
static uint64_t pad_prev;   // buttons at the last frame; a button held when the menu opened counts once released
static int pad_nav_layout = -1;
static bool pad_face_wait_release;
static int stick_dir = -1;  // the D-pad button the left stick holds, -1 none

// The left stick moves the cursor as the D-pad does (ImGui's own stick handling only scrolls the page): past half way
// it holds the D-pad direction of its larger axis, kept until that axis falls under 0.35; ImGui repeats a held one.
static int stick_to_dpad(int32_t lx, int32_t ly) {
    float x = lx / 32767.0f, y = ly / 32767.0f;   // y up
    float along = stick_dir == B_LEFT ? -x : stick_dir == B_RIGHT ? x : stick_dir == B_UP ? y : stick_dir == B_DOWN ? -y : 0;
    if (stick_dir >= 0 && along > 0.35f) return stick_dir;
    if (fmaxf(fabsf(x), fabsf(y)) < 0.5f) return -1;
    return fabsf(x) > fabsf(y) ? (x < 0 ? B_LEFT : B_RIGHT) : (y > 0 ? B_UP : B_DOWN);
}

static void pad_events(ImGuiIO &io, int reset) {
    uint64_t b;
    int32_t lx, ly;
    int have = input_pad_read(&b, &lx, &ly);
    const int layout = input_pad_layout();
    const uint64_t face = (1ull << B_A) | (1ull << B_B) | (1ull << B_X) | (1ull << B_Y);
    if (reset) pad_face_wait_release = false;
    else if (layout != pad_nav_layout && (pad_prev & face)) pad_face_wait_release = true;
    pad_nav_layout = layout;
    // A press that selected a new layout must release before it can act as a different menu button.
    if (pad_face_wait_release) {
        if (!(b & face)) pad_face_wait_release = false;
        b &= ~face;
    }
    if (have) io.BackendFlags |= ImGuiBackendFlags_HasGamepad;
    else io.BackendFlags &= ~ImGuiBackendFlags_HasGamepad;
    stick_dir = stick_to_dpad(lx, ly);
    if (stick_dir >= 0) b |= 1ull << stick_dir;
    if (reset) {
        pad_prev = b;
        return;
    }
    for (const auto &k : pad_keys) {
        uint64_t m = 1ull << k.bit;
        if ((b ^ pad_prev) & m) io.AddKeyEvent(k.key, (b & m) != 0);
    }
    pad_prev = b;
}

// ---- ImGui and its Vulkan back end (present path)
static int g_ctx_ok;              // context made
static std::atomic<int> g_failed; // set-up failed for good (the menu stays closed)
static int g_failed_flag() { return g_failed.load(std::memory_order_relaxed); }
static int g_vk_ok;               // back end initialised for g_vk_fmt
static VkFormat g_vk_fmt;
static float g_font_scale;        // the scale of the uploaded font atlas; 0 when none is uploaded
static float g_style_scale;       // the scale the style was last sized for
static ImGuiStyle g_base_style;   // the menu's style at 1080 lines
static int g_theme = -1;          // the DKB_MENU_THEME g_base_style was made for: 1 dk, 0 classic, -1 none yet
static uint64_t g_last_ns;
static uint64_t g_cost_ns, g_cost_frames;   // CPU time of layout and recording while open, logged per 600 frames

// Sizes are tuned for 1080 lines and follow the window's height. Under 720 lines at 100% display scale they stay at the
// 720 size; that floor grows with the window's DPI, so a small window on a 150% or 200% display (sizes are physical
// pixels) still gets text as large as the display scale asks for.
static float menu_scale(uint32_t h) {
    float least = 720.0f * (float)gfx_window_dpi() / 96.0f;
    return ((float)h >= least ? (float)h : least) / 1080.0f;
}

// DKB_MENU_THEME: "classic" the SavageWindRecomp colours (dark green panels, gold accents), anything else the Donkey Kong
// look (dk): jungle-bark panels with a lighter bark border, banana yellow for headings and the cursor, cream text, the
// DK tie's red for the tab underline and the header strip. The rows' own colours are option_rows.cpp's palettes.
static ImVec4 rgb(int r, int g, int b, float a = 1) { return ImVec4(r / 255.0f, g / 255.0f, b / 255.0f, a); }

static void style_dk(ImGuiStyle &s) {
    s.WindowRounding = 10; s.PopupRounding = 10; s.FrameRounding = 6; s.GrabRounding = 6; s.TabRounding = 6;
    s.ChildRounding = 8; s.ScrollbarRounding = 8;
    s.WindowBorderSize = 2; s.PopupBorderSize = 2; s.FrameBorderSize = 1;
    ImVec4 *c = s.Colors;
    ImVec4 banana = rgb(246, 197, 43), bark = rgb(107, 74, 42);
    c[ImGuiCol_WindowBg] = rgb(42, 26, 14, 0.96f);
    c[ImGuiCol_PopupBg] = rgb(42, 26, 14, 0.98f);
    c[ImGuiCol_Border] = bark;
    c[ImGuiCol_Text] = rgb(243, 233, 210);
    c[ImGuiCol_TextDisabled] = rgb(190, 168, 138);
    c[ImGuiCol_FrameBg] = rgb(59, 38, 20);
    c[ImGuiCol_FrameBgHovered] = rgb(82, 54, 28);
    c[ImGuiCol_FrameBgActive] = rgb(98, 64, 30);
    c[ImGuiCol_Button] = rgb(84, 54, 26);
    c[ImGuiCol_ButtonHovered] = rgb(122, 77, 28);
    c[ImGuiCol_ButtonActive] = rgb(138, 86, 28);
    c[ImGuiCol_Tab] = rgb(59, 38, 20);
    c[ImGuiCol_TabHovered] = rgb(122, 77, 28);
    c[ImGuiCol_TabSelected] = rgb(92, 58, 26);
    c[ImGuiCol_TabDimmed] = c[ImGuiCol_Tab];
    c[ImGuiCol_TabDimmedSelected] = c[ImGuiCol_TabSelected];
    c[ImGuiCol_TabSelectedOverline] = c[ImGuiCol_TabDimmedSelectedOverline] = ImVec4(0, 0, 0, 0);   // layout_menu draws a red underline
    c[ImGuiCol_NavCursor] = banana;
    c[ImGuiCol_Separator] = bark;
    c[ImGuiCol_ScrollbarBg] = rgb(0, 0, 0, 0.25f);
    c[ImGuiCol_ScrollbarGrab] = rgb(140, 100, 56);
    c[ImGuiCol_ScrollbarGrabHovered] = rgb(190, 140, 70);
    c[ImGuiCol_ScrollbarGrabActive] = banana;
    c[ImGuiCol_ModalWindowDimBg] = rgb(0, 0, 0, 0.55f);
}

static void style_init(ImGuiStyle &s, bool dk) {
    ImGui::StyleColorsDark(&s);
    s.WindowRounding = 14; s.FrameRounding = 8; s.GrabRounding = 8; s.TabRounding = 8; s.ChildRounding = 10;
    s.WindowPadding = ImVec2(28, 22); s.FramePadding = ImVec2(14, 8); s.ItemSpacing = ImVec2(14, 12);
    s.WindowBorderSize = 0; s.ScrollbarSize = 18;
    ImVec4 *c = s.Colors;
    ImVec4 gold(0.93f, 0.76f, 0.33f, 1), green(0.15f, 0.36f, 0.25f, 1);
    c[ImGuiCol_WindowBg] = ImVec4(0.06f, 0.09f, 0.08f, 0.94f);
    c[ImGuiCol_ChildBg] = ImVec4(0, 0, 0, 0);
    c[ImGuiCol_Text] = ImVec4(0.96f, 0.94f, 0.88f, 1);
    c[ImGuiCol_TextDisabled] = ImVec4(0.62f, 0.64f, 0.58f, 1);
    c[ImGuiCol_Button] = ImVec4(0.14f, 0.22f, 0.18f, 1);
    c[ImGuiCol_ButtonHovered] = green;
    c[ImGuiCol_ButtonActive] = ImVec4(0.21f, 0.50f, 0.34f, 1);
    c[ImGuiCol_Tab] = ImVec4(0.12f, 0.18f, 0.15f, 1);
    c[ImGuiCol_TabHovered] = green;
    c[ImGuiCol_TabSelected] = ImVec4(0.21f, 0.44f, 0.31f, 1);
    c[ImGuiCol_TabSelectedOverline] = gold;
    c[ImGuiCol_NavCursor] = gold;
    c[ImGuiCol_Separator] = ImVec4(0.30f, 0.36f, 0.30f, 1);
    if (dk) style_dk(s);
    c[ImGuiCol_Header] = c[ImGuiCol_Button];
    c[ImGuiCol_HeaderHovered] = c[ImGuiCol_ButtonHovered];
    c[ImGuiCol_HeaderActive] = c[ImGuiCol_ButtonActive];
}

static void make_context(void) {
    ImGui::CreateContext();
    ImGuiIO &io = ImGui::GetIO();
    io.IniFilename = nullptr;
    io.LogFilename = nullptr;
    io.ConfigFlags |= ImGuiConfigFlags_NavEnableKeyboard | ImGuiConfigFlags_NavEnableGamepad;
    io.BackendPlatformName = "dkb_menu";
    style_init(g_base_style, true);   // overlay_frame makes it again for the theme in the settings
    ImGui::GetStyle() = g_base_style;
    g_ctx_ok = 1;
}

static void vk_down(void) {
    if (!g_vk_ok) return;
    ImGui_ImplVulkan_Shutdown();
    g_vk_ok = 0;
    g_font_scale = 0;
}

static int vk_up(const MenuTarget *t) {
    if (g_vk_ok && g_vk_fmt == t->format) return 1;
    if (g_vk_ok) {   // the swapchain changed format: pipelines for the new one
        vk_queue_lock();
        vkQueueWaitIdle(t->queue);
        vk_queue_unlock();
        vk_down();
    }
    ImGui_ImplVulkan_InitInfo ii = {};
    ii.ApiVersion = VK_API_VERSION_1_3;
    ii.Instance = t->instance;
    ii.PhysicalDevice = t->phys;
    ii.Device = t->device;
    ii.QueueFamily = t->queue_family;
    ii.Queue = t->queue;
    ii.DescriptorPoolSize = 16;
    ii.MinImageCount = 2;
    ii.ImageCount = 4;   // vertex buffers rotate per recorded frame: more than vk_present.c's 2 frames in flight
    ii.MSAASamples = VK_SAMPLE_COUNT_1_BIT;
    ii.UseDynamicRendering = true;
    g_vk_fmt = t->format;
    ii.PipelineRenderingCreateInfo.sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO;
    ii.PipelineRenderingCreateInfo.colorAttachmentCount = 1;
    ii.PipelineRenderingCreateInfo.pColorAttachmentFormats = &g_vk_fmt;
    if (!ImGui_ImplVulkan_Init(&ii)) return 0;
    g_vk_ok = 1;
    return 1;
}

// Roboto Medium (Latin, Cyrillic, dashes and quotes) at 26 px per 1080 lines, with the glyphs of the Japanese, Korean
// and Chinese language names merged in from a system font when there is one (each language is named in its own script);
// the Chinese catalog's own text comes from that font too, so the menu can switch language at any time.
// Made again when the window height changes; the old texture goes after the queue is idle (CreateFontsTexture).
static const ImWchar kRanges[] = {0x0020, 0x00FF, 0x0400, 0x052F, 0x2010, 0x2027, 0};
static const struct { const char *lang; UiTextId name; } kCjk[] = {
    {"ja", UI_MENU_LANGNAME_JA}, {"ko", UI_MENU_LANGNAME_KO}, {"zh-Hans", UI_MENU_LANGNAME_ZH_HANS},
    {"zh-Hant", UI_MENU_LANGNAME_ZH_HANT},
};

static uint32_t be32(const uint8_t *p) { return (uint32_t)p[0] << 24 | (uint32_t)p[1] << 16 | (uint32_t)p[2] << 8 | p[3]; }

// 1 when Dear ImGui can take this font file: more than the 100 bytes AddFontFromMemoryTTF asserts on, every table of its
// directory inside the file (stb_truetype reads tables without bounds checks, so a cut-off file faults when the glyphs
// are made), and stb_truetype parses it. ImGui asserts on a font it cannot parse, and an assert ends the process with
// 0xc0000409 and no line in the log.
static int font_usable(const uint8_t *d, uint64_t n) {
    if (!d || n <= 100 || n > INT_MAX) return 0;
    int off = stbtt_GetFontOffsetForIndex(d, 0);
    if (off < 0 || (uint64_t)off + 12 > n) return 0;
    uint32_t tables = (uint32_t)d[off + 4] << 8 | d[off + 5];
    if ((uint64_t)off + 12 + 16ull * tables > n) return 0;
    for (uint32_t i = 0; i < tables; i++) {
        const uint8_t *r = d + off + 12 + 16 * i;
        if ((uint64_t)be32(r + 8) + be32(r + 12) > n) return 0;
    }
    stbtt_fontinfo fi;
    g_font_bad = 0;
    return stbtt_InitFont(&fi, d, off) && !g_font_bad;
}

extern "C" int menu_font_check(void) {
    uint64_t n = sizeof roboto_ttf;
    uint8_t *bad = (uint8_t *)malloc(n);
    if (!bad) return 0;
    memcpy(bad, roboto_ttf, n);
    uint32_t tables = (uint32_t)bad[4] << 8 | bad[5];
    for (uint32_t i = 0; i < tables; i++)
        if (!memcmp(bad + 12 + 16 * i, "cmap", 4)) memset(bad + 12 + 16 * i, 0, 4);   // no character map
    int ok = font_usable(roboto_ttf, n) && !font_usable(roboto_ttf, 4096) && !font_usable(roboto_ttf, 100) &&
             !font_usable(bad, n);
    memset(bad, 0, 4);             // an unknown font tag
    ok = ok && !font_usable(bad, n);
    free(bad);
    return ok;
}

static int fonts_up(float scale) {
    enum { N = sizeof kCjk / sizeof *kCjk };
    ImFontAtlas *fa = ImGui::GetIO().Fonts;
    fa->Clear();
    ImFontConfig fc;
    fc.FontDataOwnedByAtlas = false;
    fa->AddFontFromMemoryTTF((void *)roboto_ttf, (int)sizeof roboto_ttf, 26.0f * scale, &fc, kRanges);
    uint8_t *data[N] = {};
    ImVector<ImWchar> ranges[N];
    int merged = 0;
    for (int i = 0; i < N; i++) {
        char path[512];
        uint64_t size = 0;
        if (!plat_font_path(kCjk[i].lang, path, sizeof path) || !(data[i] = plat_file_read(path, &size))) continue;
        if (!font_usable(data[i], size)) {
            rt_log("menu: system font %s left out: the font parser cannot read it (%llu bytes)", path,
                   (unsigned long long)size);
            free(data[i]);
            data[i] = NULL;
            continue;
        }
        merged++;
        ImFontGlyphRangesBuilder b;
        if (!strcmp(kCjk[i].lang, "zh-Hans"))
            for (int id = 0; id < UI_TEXT_COUNT; id++) b.AddText(ui_text_in("zh-Hans", (UiTextId)id));
        else
            b.AddText(ui_text_in("en", kCjk[i].name));
        b.BuildRanges(&ranges[i]);
        ImFontConfig mc;
        mc.MergeMode = true;
        mc.FontDataOwnedByAtlas = false;
        fa->AddFontFromMemoryTTF(data[i], (int)size, 26.0f * scale, &mc, ranges[i].Data);
    }
    vk_queue_lock();   // the upload submits on the queue and waits for it
    int ok = ImGui_ImplVulkan_CreateFontsTexture();
    vk_queue_unlock();
    fa->ClearInputData();   // the glyphs are in the texture: the font files and the pixels are not needed again
    fa->ClearTexData();
    for (uint8_t *d : data) free(d);
    rt_log("menu: font atlas at %.1f px, language names from %d of %d system fonts", 26.0f * scale, merged, (int)N);
    g_font_scale = ok ? scale : 0;
    return ok;
}

extern "C" void menu_vk_release(void) {
    if (g_ctx_ok) vk_down();
}

// ---- test hooks
// DKB_MENU_TEST=<frame>[:<frames per page>]: at that presented frame the menu opens on its first tab; each tab stays
// <frames per page> frames (default 30) and its last frame's swapchain image goes to DKB_MENU_TEST_DIR (default: the
// working directory) as menu-test-<frame>-<page>.png; after the last tab the menu closes.
// DKB_MENU_TEST_SET=<frame>:<key>=<value>[,<key>=<value>...][;<frame>:...]: cfg_set of each key (DKB_ prefix
// optional) at that presented frame; changes live settings with no input, menu open or not. dkb.ini is written only by
// the pseudo-key SAVE=1 (cfg_save, as a row change does; a failed write shows the menu's save note).
enum { TAB_DISPLAY, TAB_GRAPHICS, TAB_GAME, TAB_SOUND, TAB_CONTROLS, TAB_AMIIBO, TAB_MODS, TAB_MENU, TAB_ADVANCED, TAB_DEBUG, TAB_COUNT };
enum { TEST_PAGE_FRAMES = 30, TEST_SETS = 16 };
struct TestSet { uint64_t frame; char key[64], value[64]; };
static struct {
    int parsed;
    uint64_t at;          // DKB_MENU_TEST frame; 0 none
    uint64_t per_page;
    uint64_t opened;      // the frame the hook opened the menu; 0 not yet
    int page;             // the tab being shot; -1 none
    TestSet sets[TEST_SETS];
    int n_sets, next_set; // DKB_MENU_TEST_SET, in frame order
} g_test = {0, 0, 0, 0, -1, {}, 0, 0};

static void test_parse(void) {
    g_test.parsed = 1;
    if (const char *e = cfg_get("DKB_MENU_TEST")) {
        long long at = atoll(e), per = 0;
        if (const char *c = strchr(e, ':')) per = atoll(c + 1);
        g_test.at = at > 0 ? (uint64_t)at : 0;
        g_test.per_page = per > 0 ? (uint64_t)per : TEST_PAGE_FRAMES;
    }
    const char *s = cfg_get("DKB_MENU_TEST_SET");
    while (s && *s) {   // groups "<frame>:<key>=<value>,..." separated by ';'
        char *end;
        unsigned long long f = strtoull(s, &end, 10);
        if (*end != ':') break;
        s = end + 1;
        while (*s && *s != ';' && g_test.n_sets < TEST_SETS) {
            size_t n = strcspn(s, ",;");
            const char *eq = (const char *)memchr(s, '=', n);
            if (eq) {
                TestSet &t = g_test.sets[g_test.n_sets++];
                t.frame = f;
                int kn = (int)(eq - s), vn = (int)(s + n - eq - 1);
                snprintf(t.key, sizeof t.key, "%s%.*s", strncmp(s, "DKB_", 4) ? "DKB_" : "", kn, s);
                snprintf(t.value, sizeof t.value, "%.*s", vn, eq + 1);
            }
            s += n;
            if (*s == ',') s++;
        }
        while (*s && *s != ';') s++;
        if (*s == ';') s++;
    }
    if (g_test.at || g_test.n_sets)
        rt_log("menu: test hook: open at frame %llu, %llu frames per page, %d settings changes",
               (unsigned long long)g_test.at, (unsigned long long)g_test.per_page, g_test.n_sets);
}

static void test_apply_sets(uint64_t frame) {
    for (; g_test.next_set < g_test.n_sets && g_test.sets[g_test.next_set].frame <= frame; g_test.next_set++) {
        const TestSet &t = g_test.sets[g_test.next_set];
        rt_log("menu: test hook: frame %llu: %s=%s", (unsigned long long)frame, t.key, t.value);
        if (!strcmp(t.key, "DKB_SAVE")) rt_log("menu: test hook: cfg_save %s", cfg_save() ? "wrote" : "failed");
        else cfg_set(t.key, t.value);
    }
}

// ---- the lists the Screen and Game tabs build
enum { MAX_GPUS = 8 };
static char g_gpu_names[MAX_GPUS][VK_MAX_PHYSICAL_DEVICE_NAME_SIZE];
static int g_gpu_n = -1;   // -1: not listed yet

// The Vulkan devices in vkEnumeratePhysicalDevices order, which DKB_GPU_INDEX counts in (vk_device.c pick_device).
static void list_gpus(VkInstance inst) {
    if (g_gpu_n >= 0) return;
    VkPhysicalDevice pd[MAX_GPUS];
    uint32_t n = MAX_GPUS;
    if (vkEnumeratePhysicalDevices(inst, &n, pd) < 0) n = 0;   // VK_INCOMPLETE keeps the first MAX_GPUS
    for (uint32_t i = 0; i < n; i++) {
        VkPhysicalDeviceProperties p;
        vkGetPhysicalDeviceProperties(pd[i], &p);
        snprintf(g_gpu_names[i], sizeof g_gpu_names[i], "%s", p.deviceName);
    }
    g_gpu_n = (int)n;
}

// Window sizes: the common 16:9 sizes that fit the monitor, the 1920x1080 default and the current size.
static const int kSizes[][2] = {{1280, 720}, {1366, 768}, {1600, 900}, {1920, 1080}, {2560, 1440}, {3200, 1800},
                                {3840, 2160}};
enum { MAX_SIZES = sizeof kSizes / sizeof *kSizes + 1 };

static void row_window_size(void) {
    if (gfx_cfg_fullscreen()) opt_disable_next(UI_MENU_WINDOWED_ONLY);
    int sz[MAX_SIZES][2], n = 0, mw = 0, mh = 0, cw = 0, ch = 0;
    int have = gfx_window_monitor_size(&mw, &mh);
    int cur_ok = sscanf(cfg_value("DKB_WINDOW_SIZE"), "%dx%d", &cw, &ch) == 2;
    bool listed = false;
    for (size_t i = 0; i < sizeof kSizes / sizeof *kSizes; i++) {
        int w = kSizes[i][0], h = kSizes[i][1];
        bool cur = cur_ok && w == cw && h == ch;
        if (have && (w > mw || h > mh) && !cur && !(w == 1920 && h == 1080)) continue;
        listed |= cur;
        sz[n][0] = w, sz[n][1] = h, n++;
    }
    if (cur_ok && !listed) {   // the current size where its area puts it
        int at = n;
        while (at > 0 && (long)sz[at - 1][0] * sz[at - 1][1] > (long)cw * ch) at--;
        memmove(sz[at + 1], sz[at], sizeof sz[0] * (n - at));
        sz[at][0] = cw, sz[at][1] = ch, n++;
    }
    char vals[MAX_SIZES][24], shown[MAX_SIZES][32];
    const char *pv[MAX_SIZES], *pn[MAX_SIZES];
    for (int i = 0; i < n; i++) {
        snprintf(vals[i], sizeof vals[i], "%dx%d", sz[i][0], sz[i][1]);
        snprintf(shown[i], sizeof shown[i], "%d × %d", sz[i][0], sz[i][1]);   // U+00D7, the multiplication sign
        pv[i] = vals[i];
        pn[i] = shown[i];
    }
    opt_choice_list("DKB_WINDOW_SIZE", UI_MENU_WINDOW_SIZE, pv, pn, n, UI_MENU_WINDOW_SIZE_DESC);
}

// The game resolution (resolution.c): 16:9 sizes from its smallest, 1280x720 (for weak GPUs), up, the common 21:9 and
// 32:9 monitor sizes and the 16:10 screens of the Steam Deck, handhelds and laptops (the camera and the HUD follow
// another shape, resolution.c res_init; the installer lays the HUD out for each, installer/steps.py ASPECT_SIZES), and
// the current value when it is another size.
static void row_output_res(void) {
    static const char *const vals[] = {"1280x720", "1600x900", "1920x1080", "2560x1440", "3200x1800", "3840x2160",
                                       "2560x1080", "3440x1440", "3840x1600", "5120x2160", "3840x1080", "5120x1440",
                                       "1280x800", "1680x1050", "1920x1200", "2560x1600"};
    enum { N = sizeof vals / sizeof *vals };
    char shown[N][32];
    const char *names[N];
    for (int i = 0; i < N; i++) {
        int w = 0, h = 0;
        sscanf(vals[i], "%dx%d", &w, &h);
        snprintf(shown[i], sizeof shown[i], "%d × %d", w, h);   // U+00D7, the multiplication sign
        names[i] = shown[i];
    }
    opt_choice_list("DKB_OUTPUT_RES", UI_MENU_OUTPUT_RES, vals, names, N, UI_MENU_OUTPUT_RES_DESC);
}

static const char *const *dkb_render_sizes(bool ultrawide, int &count) {
    // The dkbwide patch grows the game's fixed render-target pool for larger sizes. The 16:10 sizes need no ultrawide:
    // dkb_wide.c gives them Vert+ and a centred 16:9 HUD.
    static const char *const standard[] = {"1280x720", "1600x900", "1920x1080", "2560x1440", "2880x1620", "3840x2160",
                                           "1280x800", "1920x1200", "2560x1600"};
    static const char *const wide[] = {"2560x1080", "3440x1440", "3840x1600", "5120x2160", "3840x1080", "5120x1440"};
    count = ultrawide ? sizeof wide / sizeof *wide : sizeof standard / sizeof *standard;
    return ultrawide ? wide : standard;
}

static void row_dkb_resolution(void) {
    int count;
    const char *const *sizes = dkb_render_sizes(cfg_bool("DKB_ULTRAWIDE"), count);
    opt_choice_list("DKB_OUTPUT_RES", UI_MENU_WIDE_RES, sizes, sizes, count, UI_MENU_WIDE_RES_DESC);
}

// Switching aspect keeps the nearest render height, preferring the monitor's aspect when widening.
static void row_dkb_ultrawide(void) {
    bool changed = opt_toggle("DKB_ULTRAWIDE", UI_MENU_ENABLE_ULTRAWIDE, UI_MENU_ULTRAWIDE_DESC);
    if (!changed || cfg_from_env("DKB_OUTPUT_RES")) return;
    bool enabled = cfg_bool("DKB_ULTRAWIDE");
    int count;
    const char *const *sizes = dkb_render_sizes(enabled, count);
    int old_w = 0, old_h = 1080, mw = 0, mh = 0, best = 0;
    sscanf(cfg_value("DKB_OUTPUT_RES"), "%dx%d", &old_w, &old_h);
    double aspect = 3440.0 / 1440;
    if (gfx_window_monitor_size(&mw, &mh) && mh > 0 && mw * 9 > mh * 16) aspect = (double)mw / mh;
    double best_score = 1e20;
    for (int i = 0; i < count; i++) {
        int w, h;
        sscanf(sizes[i], "%dx%d", &w, &h);
        double score = abs(h - old_h) + (enabled ? fabs((double)w / h - aspect) * 2000 : 0);
        if (score < best_score) best = i, best_score = score;
    }
    cfg_set("DKB_OUTPUT_RES", sizes[best]);
    opt_save_soon();
}

static void row_dkb_hud_position(void) {
    static const char *const positions[] = {"edges", "centered"};
    const char *names[] = {menu_text(UI_MENU_HUD_EDGES), menu_text(UI_MENU_HUD_CENTERED)};
    if (!cfg_bool("DKB_ULTRAWIDE")) opt_disable_next(UI_MENU_WIDE_DISABLED);
    opt_choice_list("DKB_HUD_POSITION", UI_MENU_HUD_POSITION, positions, names, 2, UI_MENU_HUD_POSITION_DESC);
}

static void row_render_scale(void) {
    static const char *const vals[] = {"game", "50", "59", "67", "75", "77", "100", "125", "150", "200"};
    // AMD's FSR 1 quality modes; they are brand names, so they stay untranslated
    static const char *const fsr[] = {"", " (Performance)", " (Balanced)", " (Quality)", "", " (Ultra quality)"};
    enum { N = sizeof vals / sizeof *vals };
    char shown[N][40];
    const char *names[N];
    names[0] = menu_text(UI_MENU_RENDER_SCALE_GAME);
    for (int i = 1; i < N; i++) {
        snprintf(shown[i], sizeof shown[i], "%s %%%s", vals[i], i < 6 ? fsr[i] : "");
        names[i] = shown[i];
    }
    opt_choice_list("DKB_RENDER_SCALE", UI_MENU_RENDER_SCALE, vals, names, N, UI_MENU_RENDER_SCALE_DESC);
}

static void row_gpu(void) {
    const char *vals[MAX_GPUS + 1], *names[MAX_GPUS + 1];
    char idx[MAX_GPUS][4];
    vals[0] = "";
    names[0] = menu_text(UI_MENU_GPU_AUTO);
    for (int i = 0; i < g_gpu_n; i++) {
        snprintf(idx[i], sizeof idx[i], "%d", i);
        vals[i + 1] = idx[i];
        names[i + 1] = g_gpu_names[i];
    }
    opt_choice_list("DKB_GPU_INDEX", UI_MENU_GPU, vals, names, g_gpu_n + 1, UI_MENU_GPU_DESC);
}

// The game language: one entry per language TotK ships (a Switch code that names it), each under its own name. The
// Switch's Portuguese is not among them.
static void row_game_lang(void) {
    static const struct { const char *code; UiTextId name; } langs[] = {
        {"en-US", UI_MENU_LANGNAME_EN}, {"ja", UI_MENU_LANGNAME_JA}, {"fr", UI_MENU_LANGNAME_FR},
        {"de", UI_MENU_LANGNAME_DE}, {"it", UI_MENU_LANGNAME_IT}, {"es", UI_MENU_LANGNAME_ES},
        {"nl", UI_MENU_LANGNAME_NL}, {"ru", UI_MENU_LANGNAME_RU},
        {"zh-Hans", UI_MENU_LANGNAME_ZH_HANS}, {"zh-Hant", UI_MENU_LANGNAME_ZH_HANT}, {"ko", UI_MENU_LANGNAME_KO},
    };
    enum { N = sizeof langs / sizeof *langs + 1 };
    const char *vals[N], *names[N];
    vals[0] = "";
    names[0] = menu_text(UI_MENU_GAME_LANG_AUTO);
    const char *now = cfg_value("DKB_LANG");
    int cur = *now ? -1 : 0;
    for (int i = 1; i < N; i++) {
        vals[i] = langs[i - 1].code;
        names[i] = menu_text(langs[i - 1].name);
        if (*now && !strcmp(ui_text_lang(now), ui_text_lang(vals[i]))) cur = i;   // en-GB is English too
    }
    opt_choice_list("DKB_LANG", UI_MENU_GAME_LANG, vals, names, N, UI_MENU_GAME_LANG_DESC, cur);
}

// The frame limit (frame_rate.c): unset, the older fps60 = 0 still means 30. The monitor choice shows the rate it gives.
static void row_fps_limit() {
    // 40 and 45: the Steam Deck's screen runs at 40 to 60 Hz (the OLED to 90); 40 divides 40 and 120 Hz evenly
    static const char *const vals[] = {"30", "40", "45", "60", "90", "120", "144", "display", "unlimited"};
    static const UiTextId ids[] = {UI_MENU_FPS_30, UI_MENU_FPS_40,  UI_MENU_FPS_45,  UI_MENU_FPS_60,
                                   UI_MENU_FPS_90, UI_MENU_FPS_120, UI_MENU_FPS_144, UI_MENU_FPS_DISPLAY,
                                   UI_MENU_FPS_UNLIMITED};
    enum { N = sizeof vals / sizeof *vals };
    const char *names[N];
    for (int i = 0; i < N; i++) names[i] = menu_text(ids[i]);
    static char display[64];
    double hz = gfx_window_refresh_hz();
    if (hz > 0) {
        snprintf(display, sizeof display, menu_text(UI_MENU_FPS_DISPLAY_HZ), hz);
        names[N - 2] = display;
    }
    if (!rt_game_version && !frame_step_realtime()) opt_disable_next(UI_MENU_FPS_NEEDS_REALTIME);   // Bananza follows the game's own timing
    const char *set = cfg_get("DKB_FPS_LIMIT"), *old = cfg_get("DKB_FPS60");
    int cur = (!set || !*set) && old && !strcmp(old, "0") ? 0 : -1;
    opt_choice_list("DKB_FPS_LIMIT", UI_MENU_FPS_LIMIT, vals, names, N,
                    rt_game_version ? UI_MENU_FPS_LIMIT_DESC : UI_MENU_DKB_FPS_LIMIT_DESC, cur);
}

// The menu's name of a DKB_VK_PRESENT mode (gfx_window_present_mode); NULL for another.
static const char *present_name(const char *mode) {
    static const struct { const char *mode; UiTextId name; } names[] = {
        {"mailbox", UI_MENU_PRESENT_MAILBOX}, {"fifo", UI_MENU_PRESENT_VSYNC}, {"immediate", UI_MENU_PRESENT_IMMEDIATE},
    };
    for (const auto &n : names)
        if (!strcmp(n.mode, mode)) return menu_text(n.name);
    return nullptr;
}

// "in use: VSync" under the frame sync label when the swapchain got another mode than the setting (a driver without
// mailbox gets fifo); NULL when they agree or before the first swapchain.
static const char *present_note(void) {
    const char *got = gfx_window_present_mode(), *name = present_name(got);
    if (!*got || !strcmp(got, cfg_value("DKB_VK_PRESENT")) || !name) return nullptr;
    static char note[96];
    snprintf(note, sizeof note, menu_text(UI_MENU_PRESENT_IN_USE), name);
    return note;
}

// Frame generation (vk_framegen.c, Bananza only): off, Auto (a frame for each of the display's refreshes) or a fixed
// 2x to 8x, live; the names follow the order of cfg.c's list of values. It makes no frames in VSync (fifo) mode, which
// the note under the value says while both are chosen. "Made by" (frame_gen_by: vk_fsr3fi.c, vk_dlssg.cpp) is shown at
// 2x only, the one multiplier AMD's interpolation and NVIDIA's DLSS Frame Generation make frames for; its note says what
// they need while one is chosen. NVIDIA's is offered on Windows only, where its D3D12 route exists.
static void rows_frame_gen(void) {
    static const UiTextId names[] = {UI_MENU_OFF, UI_MENU_AUTO, UI_MENU_FRAME_GEN_2X, UI_MENU_FRAME_GEN_3X,
                                     UI_MENU_FRAME_GEN_4X, UI_MENU_FRAME_GEN_5X, UI_MENU_FRAME_GEN_6X,
                                     UI_MENU_FRAME_GEN_7X, UI_MENU_FRAME_GEN_8X};
    const char *mode = cfg_value("DKB_FRAME_GEN");
    bool idle = strcmp(mode, "off") && !strcmp(gfx_window_present_mode(), "fifo");
    opt_choice("DKB_FRAME_GEN", UI_MENU_FRAME_GEN, names, 9, UI_MENU_FRAME_GEN_DESC,
               idle ? menu_text(UI_MENU_FRAME_GEN_VSYNC) : nullptr);
    if (!strcmp(mode, "2x")) {
        static const UiTextId by[] = {UI_MENU_FRAME_GEN_BUILTIN, UI_MENU_FRAME_GEN_FSR3, UI_MENU_FRAME_GEN_DLSS};
#ifdef _WIN32
        const int n_by = 3;
#else
        const int n_by = 2;   // NVIDIA's route is D3D12 (vk_dlssg.cpp)
#endif
        opt_choice("DKB_FRAME_GEN_BY", UI_MENU_FRAME_GEN_BY, by, n_by, UI_MENU_FRAME_GEN_BY_DESC,
                   strcmp(cfg_value("DKB_FRAME_GEN_BY"), "builtin") ? menu_text(UI_MENU_FRAME_GEN_BY_NEEDS) : nullptr);
    }
}

// ---- the tabs
// Colour adjustment (vk_color.c): a profile writes the four values (STS78721's presets, issue #136); moving one of them
// makes the profile Custom.
static void rows_color(void) {
    static const struct { const char *name, *b, *c, *s, *g; } presets[] = {
        {"default", "0", "100", "100", "1"}, {"vivid", "0", "115", "135", "0.95"}, {"clarity", "2", "110", "115", "1"}};
    static const UiTextId names[] = {UI_MENU_COLOR_DEFAULT, UI_MENU_COLOR_VIVID, UI_MENU_COLOR_CLARITY,
                                     UI_MENU_COLOR_CUSTOM};
    if (opt_choice("DKB_COLOR_PRESET", UI_MENU_COLOR_PRESET, names, 4, UI_MENU_COLOR_PRESET_DESC)) {
        const char *p = cfg_value("DKB_COLOR_PRESET");
        for (const auto &e : presets)
            if (!strcmp(p, e.name)) {
                cfg_set("DKB_COLOR_BRIGHTNESS", e.b), cfg_set("DKB_COLOR_CONTRAST", e.c);
                cfg_set("DKB_COLOR_SATURATION", e.s), cfg_set("DKB_COLOR_GAMMA", e.g);
                cfg_save();
            }
    }
    bool moved = opt_slider("DKB_COLOR_BRIGHTNESS", UI_MENU_COLOR_BRIGHTNESS, -30, 30, UI_MENU_COLOR_BRIGHTNESS_DESC, 1,
                            "%+.0f %%");
    moved |= opt_slider("DKB_COLOR_CONTRAST", UI_MENU_COLOR_CONTRAST, 70, 150, UI_MENU_COLOR_CONTRAST_DESC, 5, "%.0f %%");
    moved |= opt_slider("DKB_COLOR_SATURATION", UI_MENU_COLOR_SATURATION, 50, 200, UI_MENU_COLOR_SATURATION_DESC, 5,
                        "%.0f %%");
    moved |= opt_slider("DKB_COLOR_GAMMA", UI_MENU_COLOR_GAMMA, 0.8f, 1.2f, UI_MENU_COLOR_GAMMA_DESC, 0.02f, "%.2f");
    if (moved && strcmp(cfg_value("DKB_COLOR_PRESET"), "custom")) {
        cfg_set("DKB_COLOR_PRESET", "custom");
        cfg_save();
    }
}

// DKB_FULLSCREEN follows the row, so the older key and the profiles that set it stay true to the window.
static void row_window_mode(void) {
    static const char *const vals[] = {"windowed", "borderless", "fullscreen"};
    const char *names[] = {menu_text(UI_MENU_WINDOW_MODE_WINDOWED), menu_text(UI_MENU_WINDOW_MODE_BORDERLESS),
                           menu_text(UI_MENU_WINDOW_MODE_FULLSCREEN)};
    if (opt_choice_list("DKB_WINDOW_MODE", UI_MENU_WINDOW_MODE, vals, names, 3, UI_MENU_WINDOW_MODE_DESC,
                        gfx_cfg_window_mode()))
        cfg_set("DKB_FULLSCREEN", gfx_cfg_window_mode() ? "1" : "0");   // the save is already scheduled
}

static void rows_render_options(const MenuTarget &target) {
    if (rt_game_version) row_render_scale();
    else if (rt_patch_set("dkbscene") >= 0) {
        static const UiTextId scene[] = {UI_MENU_SCENE_RES_AUTO, UI_MENU_SCENE_RES_FULL};
        opt_choice("DKB_SCENE_RES", UI_MENU_SCENE_RES, scene, 2, UI_MENU_SCENE_RES_DESC);
    }
    // DLSS (runtime/vk_dlss.c) takes effect at the next start: NGX adds its Vulkan extensions when the device is made.
    // fsr and bilinear both mean the game's own upscaler (cfg.c UPSCALER): bilinear shows as the first choice
    static const struct { const char *value; UiTextId label; } choices[] = {
        {"fsr", UI_MENU_UPSCALER_GAME},
#if CFG_HAS_DLSS
        {"dlss", UI_MENU_UPSCALER_DLSS},
#endif
        {"fsr3", UI_MENU_UPSCALER_FSR3}, {"fsr4", UI_MENU_UPSCALER_FSR4}
    };
    enum { N = sizeof choices / sizeof *choices };
    const char *up_vals[N], *up_names[N];
    const char *requested = cfg_value("DKB_UPSCALER");
    bool unavailable = !CFG_HAS_DLSS && !strcmp(requested, "dlss");
    int up_cur = unavailable ? -1 : 0;   // keep a saved DLSS value visible until the player picks a replacement
    for (int i = 0; i < N; i++) {
        up_vals[i] = choices[i].value;
        up_names[i] = menu_text(choices[i].label);
        if (!strcmp(requested, up_vals[i])) up_cur = i;
    }
    int fitted[4];
    gfx_fit_rect(target.image_w, target.image_h, target.width, target.height, fitted);
    bool no_upscale = target.image_w > 0 && target.image_h > 0 &&
                      fitted[2] <= target.image_w && fitted[3] <= target.image_h;
    // On Bananza DLSS, FSR 3.1 (runtime/vk_fsr3.c) and FSR 4 (runtime/vk_fsr4.c) replace the game's own upscale inside its renderer, which runs
    // whether or not the final image fits the display, so the row stays open there: greyed out at the default
    // 2880x1620 virtual display on a 1440p or 1080p screen, it hid DLSS from the players of issues #152 and #306.
    if (no_upscale && rt_game_version) opt_disable_next(UI_MENU_NO_UPSCALING);
    opt_choice_list("DKB_UPSCALER", UI_MENU_UPSCALER, up_vals, up_names, N, UI_MENU_UPSCALER_DESC, up_cur,
                    unavailable ? menu_text(UI_MENU_DLSS_WINDOWS_ONLY) : nullptr);
    if (!rt_game_version && rt_patch_set("dkbscene") >= 0 && up_cur > 0) {   // dkb_wide.c dkb_scene_ratio
        static const UiTextId modes[] = {UI_MENU_AUTO, UI_MENU_DLSS_MODE_DLAA, UI_MENU_DLSS_MODE_QUALITY,
                                         UI_MENU_DLSS_MODE_BALANCED, UI_MENU_DLSS_MODE_PERFORMANCE,
                                         UI_MENU_DLSS_MODE_ULTRA_PERF};
        opt_choice("DKB_DLSS_MODE", UI_MENU_DLSS_MODE, modes, 6, UI_MENU_DLSS_MODE_DESC);
    }
    // The Window scaling filter (DKB_WINDOW_FILTER, live): how the finished picture is scaled to the window, with
    // every upscaler. While the window is the picture's size the row stays open with a note that the filter only
    // matters for Sharpness there (window_filter.h wf_plan: Linear, Catmull-Rom and Lanczos sharpen at any size, FSR 1
    // only where it enlarges). It shows the filter in effect (window_filter.h wf_resolve: upscaler = bilinear with no
    // filter chosen is Linear); choosing one while the upscaler is the legacy bilinear also writes upscaler = fsr, so
    // that alias stops mattering.
    static const char *const filter_vals[] = {"linear", "catmull_rom", "lanczos", "fsr1"};
    const char *filter_names[] = {menu_text(UI_MENU_FILTER_LINEAR), menu_text(UI_MENU_FILTER_CATMULL_ROM),
                                  menu_text(UI_MENU_FILTER_LANCZOS), menu_text(UI_MENU_FILTER_FSR1)};
    const bool sized = target.image_w > 0 && target.image_h > 0;
    const bool same_size = sized && !wf_needed(target.image_w, target.image_h, fitted[2], fitted[3]);
    int filter = wf_resolve(cfg_value("DKB_WINDOW_FILTER"), cfg_is_set("DKB_WINDOW_FILTER"), cfg_value("DKB_UPSCALER"));
    int filter_cur = filter == WF_BLIT ? WF_LINEAR : filter;   // the legacy plain blit is the linear filter without the pass
    if (opt_choice_list("DKB_WINDOW_FILTER", UI_MENU_FILTER, filter_vals, filter_names, 4, UI_MENU_FILTER_DESC, filter_cur,
                        same_size ? menu_text(UI_MENU_FILTER_SHARPNESS_ONLY) : nullptr) &&
        !strcmp(cfg_value("DKB_UPSCALER"), "bilinear"))
        cfg_set("DKB_UPSCALER", "fsr");
    // Sharpness (DKB_SHARPNESS, live): FSR 1's RCAS where it scales up, or, with another filter chosen, the window
    // pass's sharpen at any window size (vk_fsr.c, window_filter.h wf_plan). The note says when the filter in effect
    // takes no sharpen at this size (wf_sharpens, the plan vk_fsr.c vk_fsr_record makes for a non-zero slider); the
    // game's own HDR picture is in effect while the swapchain is HDR10, vk_present.c's native_hdr and the CRT row's test.
    const bool native_hdr = hdr_native_on() && gfx_window_hdr10();
    // again: the row above may have changed the filter this frame
    filter = wf_resolve(cfg_value("DKB_WINDOW_FILTER"), cfg_is_set("DKB_WINDOW_FILTER"), cfg_value("DKB_UPSCALER"));
    const bool no_sharpen = sized && !wf_sharpens(filter, native_hdr, target.image_w, target.image_h, fitted[2], fitted[3]);
    opt_slider("DKB_SHARPNESS", UI_MENU_SHARPNESS, 0, 100, UI_MENU_SHARPNESS_DESC, 5, "%.0f %%",
               no_sharpen ? menu_text(UI_MENU_SHARPNESS_NO_EFFECT) : nullptr);
    if (!rt_game_version) {   // the mip bias of a temporal upscale (vk_texture.c make_sampler), read at start
        static const UiTextId bias[] = {UI_MENU_OFF, UI_MENU_AUTO, UI_MENU_LOD_BIAS_AMD};
        opt_choice("DKB_LOD_BIAS", UI_MENU_LOD_BIAS, bias, 3, UI_MENU_LOD_BIAS_DESC);
    }
    static const UiTextId smaa[] = {UI_MENU_OFF, UI_MENU_SMAA_LOW, UI_MENU_SMAA_MEDIUM, UI_MENU_SMAA_HIGH};
    opt_choice("DKB_SMAA", UI_MENU_SMAA, smaa, 4, UI_MENU_SMAA_DESC);
    // CRT filter and CRT lines after SMAA, the order of the present chain (vk_crt.c); the game's own HDR picture
    // bypasses them (SDR shaders), which the note says
    static const UiTextId crt[] = {UI_MENU_OFF, UI_MENU_CRT_LOTTES_GRILLE, UI_MENU_CRT_LOTTES_TV, UI_MENU_CRT_HYLLIAN,
                                   UI_MENU_CRT_ZFAST};
    opt_choice("DKB_CRT_FILTER", UI_MENU_CRT, crt, 5, UI_MENU_CRT_DESC,
               native_hdr && strcmp(cfg_value("DKB_CRT_FILTER"), "off") ? menu_text(UI_MENU_CRT_NATIVE_HDR) : nullptr);
    if (strcmp(cfg_value("DKB_CRT_FILTER"), "off")) {
        static const UiTextId lines[] = {UI_MENU_CRT_LINES_240, UI_MENU_CRT_LINES_480, UI_MENU_CRT_LINES_720};
        opt_choice("DKB_CRT_LINES", UI_MENU_CRT_LINES, lines, 3, UI_MENU_CRT_LINES_DESC);
    }
    if (rt_patch_set("fov") >= 0 || (!rt_game_version && rt_patch_set("dkbtall") >= 0))
        opt_slider("DKB_FOV", UI_MENU_FOV, 70, 140, UI_MENU_FOV_DESC, 5, "%.0f %%");
}

static void rows_hdr(void) {
    opt_toggle("DKB_HDR", UI_MENU_HDR, UI_MENU_HDR_DESC);
    // native HDR is in effect on 3.2.0 only (ov_gfx.c hdr_native_on), so the row is shown only there
    if (!strcmp(rt_game_target, "dkb458752")) opt_toggle("DKB_HDR_NATIVE", UI_MENU_HDR_NATIVE, UI_MENU_HDR_NATIVE_DESC);
    opt_slider("DKB_HDR_PEAK_NITS", UI_MENU_HDR_PEAK, 400, 10000, UI_MENU_HDR_PEAK_DESC, 50, "%.0f");
    opt_slider("DKB_HDR_GAME_NITS", UI_MENU_HDR_GAME, 80, 500, UI_MENU_HDR_GAME_DESC, 5, "%.0f");
    opt_slider("DKB_HDR_UI_NITS", UI_MENU_HDR_UI, 80, 500, UI_MENU_HDR_UI_DESC, 5, "%.0f");
}

static void rows_display_output(void) {
    static const UiTextId aspect[] = {UI_MENU_ASPECT_FIT, UI_MENU_ASPECT_STRETCH};
    opt_choice("DKB_ASPECT", UI_MENU_ASPECT, aspect, 2, UI_MENU_ASPECT_DESC);
    static const UiTextId present[] = {UI_MENU_PRESENT_MAILBOX, UI_MENU_PRESENT_VSYNC, UI_MENU_PRESENT_IMMEDIATE};
    opt_choice("DKB_VK_PRESENT", UI_MENU_PRESENT, present, 3, UI_MENU_PRESENT_DESC, present_note());
    static const UiTextId perf[] = {UI_MENU_PERF_OFF, UI_MENU_PERF_FPS, UI_MENU_PERF_FULL,
                                     UI_MENU_PERF_BREAKDOWN, UI_MENU_PERF_COUNTER};
    opt_choice("DKB_PERF_OVERLAY", UI_MENU_PERF_OVERLAY, perf, 5, UI_MENU_PERF_OVERLAY_DESC);
    row_gpu();
}

// The folder in the file manager. A fullscreen game is minimised with it: the file manager's window opened behind the
// game, and the button seemed to do nothing.
static bool open_folder(const char *dir) {
    if (!plat_open_folder(dir)) return false;
    gfx_window_step_aside();
    return true;
}

static bool settings_section(UiTextId title, const char *id, bool first = false) {
    if (!first) ImGui::SetCursorPosY(ImGui::GetCursorPosY() + 2 * ImGui::GetStyle().ItemSpacing.y);
    char label[96];
    snprintf(label, sizeof label, "%s###%s", menu_text(title), id);
    bool open = ImGui::CollapsingHeader(label, ImGuiTreeNodeFlags_DefaultOpen);
    opt_focus_first_item();
    return open;
}

static void row_dkb_preset(void) {
    if (strcmp(cfg_device_profile(), "desktop")) {   // any handheld profile (cfg.c PROFILES)
        opt_disable_next(UI_MENU_PRESET_DECK_ACTIVE);
        opt_button("DKB_PRESET", UI_MENU_PRESET, UI_MENU_PRESET_DECK_DESC);
        return;
    }
    static const UiTextId presets[] = {UI_MENU_PRESET_CUSTOM, UI_MENU_PRESET_RECOMMENDED, UI_MENU_PRESET_MINIMUM,
                                       UI_MENU_PRESET_LOW, UI_MENU_PRESET_MEDIUM, UI_MENU_PRESET_HIGH,
                                       UI_MENU_PRESET_ULTRA};
    opt_choice("DKB_PRESET", UI_MENU_PRESET, presets, 7, UI_MENU_PRESET_DESC);
}

static void tab_display(float scale) {
    opt_begin("##screen", scale);
    if (settings_section(UI_MENU_RESOLUTION_GROUP, "resolution", true)) {
        if (!rt_game_version) row_dkb_preset();
        row_window_mode();
        if (!rt_game_version) row_dkb_resolution();
        else row_output_res();
        row_window_size();
    }
    if (!rt_game_version && settings_section(UI_MENU_FRAME_RATE_GROUP, "frame_rate")) {
        row_fps_limit();
        opt_toggle("DKB_REALTIME", UI_MENU_DKB_REALTIME, UI_MENU_DKB_REALTIME_DESC);
        if (vk_antilag_available()) opt_toggle("DKB_ANTILAG", UI_MENU_ANTILAG, UI_MENU_ANTILAG_DESC);   // vk_antilag.c
        rows_frame_gen();
    }
    if (!rt_game_version && settings_section(UI_MENU_ULTRAWIDE, "ultrawide")) {
        row_dkb_ultrawide();
        row_dkb_hud_position();
    }
    if (settings_section(UI_MENU_DISPLAY_OUTPUT, "display_output")) rows_display_output();
    opt_end();
}

static void tab_graphics(float scale, const MenuTarget &target) {
    opt_begin("##graphics", scale);
    if (settings_section(UI_MENU_RENDER_OPTIONS, "picture", true)) rows_render_options(target);
    if (settings_section(UI_MENU_COLOR, "color")) rows_color();
    if (settings_section(UI_MENU_HDR_GROUP, "hdr")) rows_hdr();
    opt_end();
}

// The amiibo at the game's NFC reader (ov_nfp.c): a folder of the player's tag files, then a file of it.
static void rows_amiibo(void) {
    enum { MAXF = 512, MAXT = 1024 };
    static const char *folders[MAXF + 1], *fnames[MAXF + 1], *paths[MAXT + 2], *names[MAXT + 2];   // +1 for "None", +1 for a file of another folder
    int nf = ov_nfp_folders(folders, MAXF);
    if (!nf) opt_text(UI_MENU_AMIIBO_EMPTY);
    // The folder the files are looked for in, made on the way: the player drops tag files into it
    // Under the label, only the end of the path (".../DKB/amiibo"): the whole path does not fit the row
    const char *dir = ov_nfp_dir(), *tail = dir + strlen(dir);
    for (int seps = 0; tail > dir; tail--)
        if ((tail[-1] == '/' || tail[-1] == '\\') && (++seps == 2 || dir + strlen(dir) - tail > 26)) break;
    char shown[48];
    snprintf(shown, sizeof shown, "%s%.40s", tail > dir ? "..." : "", tail > dir ? tail - 1 : dir);
    if (opt_action("##amiibo_open", UI_MENU_AMIIBO_OPEN, UI_MENU_AMIIBO_OPEN_DESC, UI_MENU_AMIIBO_OPEN_DO, shown)) {
        plat_file_mkdir_p(ov_nfp_dir());
        open_folder(ov_nfp_dir());
    }
    if (!nf) return;
    char folder_buf[1024];   // a copy: the list ov_nfp_folders returned is rebuilt by the next library scan
    snprintf(folder_buf, sizeof folder_buf, "%s", cfg_value("DKB_AMIIBO_FOLDER"));
    const char *folder = folder_buf;
    int cur = -1;
    for (int i = 0; i < nf; i++) {
        fnames[i] = *folders[i] ? folders[i] : menu_text(UI_MENU_AMIIBO_TOP);
        if (!strcmp(folders[i], folder)) cur = i;
    }
    if (cur < 0) cur = 0, snprintf(folder_buf, sizeof folder_buf, "%s", folders[0]);   // the folder went, or none was chosen yet: the first one
    // "" writes the key unset, which stands for the top folder; the others are written as they are
    if (nf > 1) opt_choice_list("DKB_AMIIBO_FOLDER", UI_MENU_AMIIBO_FOLDER, folders, fnames, nf, UI_MENU_AMIIBO_FOLDER_DESC, cur);
    paths[0] = "", names[0] = menu_text(UI_MENU_AMIIBO_NONE);
    int nt = ov_nfp_tags(folder, paths + 1, names + 1, MAXT) + 1;
    const char *now = cfg_value("DKB_AMIIBO");
    int at = *now ? -1 : 0;
    for (int i = 1; i < nt && at < 0; i++)
        if (!strcmp(paths[i], now)) at = i;
    if (at < 0) {   // a file of another folder, or one set by hand: shown by its name
        const char *base = now;
        for (const char *p = now; *p; p++)
            if (*p == '/' || *p == '\\') base = p + 1;
        paths[nt] = now, names[nt] = base, at = nt++;
    }
    opt_choice_list("DKB_AMIIBO", UI_MENU_AMIIBO, paths, names, nt, UI_MENU_AMIIBO_DESC, at);
}

static void tab_amiibo(float scale) {
    opt_begin("##amiibo", scale);
    rows_amiibo();
    opt_end();
}

static void tab_game(float scale) {
    opt_begin("##game", scale);
    if (rt_game_version) {
        row_fps_limit();
        opt_toggle("DKB_REALTIME", UI_MENU_REALTIME, UI_MENU_REALTIME_DESC);
        opt_toggle("DKB_CLOTH_REALTIME", UI_MENU_CLOTH_REALTIME, UI_MENU_CLOTH_REALTIME_DESC);
        opt_toggle("DKB_HIGHFPS_FIX", UI_MENU_HIGHFPS_FIX, UI_MENU_HIGHFPS_FIX_DESC);
    }
    row_game_lang();
    static const UiTextId mode[] = {UI_MENU_MODE_DOCKED, UI_MENU_MODE_HANDHELD};
    opt_choice("DKB_OPERATION_MODE", UI_MENU_OPERATION_MODE, mode, 2, UI_MENU_OPERATION_MODE_DESC);
    opt_toggle("DKB_ASSUME_FOCUS", UI_MENU_ASSUME_FOCUS, UI_MENU_ASSUME_FOCUS_DESC);
    opt_end();
}

static void tab_sound(float scale) {
    opt_begin("##sound", scale);
    opt_slider("DKB_VOLUME", UI_MENU_VOLUME, 0, 100, UI_MENU_VOLUME_DESC, 5, "%.0f %%");
    static const UiTextId channels[] = {UI_MENU_CHANNELS_AUTO, UI_MENU_CHANNELS_STEREO, UI_MENU_CHANNELS_51};
    opt_choice("DKB_AUDIO_CHANNELS", UI_MENU_AUDIO_CHANNELS, channels, 3, UI_MENU_AUDIO_CHANNELS_DESC);
    opt_end();
}

static bool pad_layout_prompts_pending(void) {
    const int boot_layout = romfs_prompt_layout();
    return !rt_game_version && boot_layout >= 0 &&
           boot_layout != input_pad_layout_pick(cfg_value("DKB_PAD_LAYOUT"), 0);
}

// Automatic shows the active mapping. In Tears of the Kingdom the combined Xbox option also reports its overlay state.
static const char *pad_layout_note(void) {
    bool want = !strcasecmp(cfg_value("DKB_PAD_LAYOUT"), "xbox_prompts");
    if (rt_game_version && want && !romfs_xbox_prompts_ready()) return menu_text(UI_MENU_PAD_LAYOUT_PROMPTS_MISSING);
    if (rt_game_version && want != (romfs_xbox_prompts_active() != 0)) return menu_text(UI_MENU_PAD_LAYOUT_PROMPTS_RESTART);
    int got = input_pad_layout();
    if (got < 0 || strcmp(cfg_value("DKB_PAD_LAYOUT"), "auto")) return nullptr;
    static char note[96];
    snprintf(note, sizeof note, menu_text(UI_MENU_PAD_LAYOUT_IN_USE),
             menu_text(got == PAD_LAYOUT_XBOX ? UI_MENU_PAD_LAYOUT_XBOX : UI_MENU_PAD_LAYOUT_NINTENDO));
    return note;
}

// Hide session IDs from players; only duplicate names need a short ordinal.
static void controller_display_name(const char *name, char *out, size_t size) {
    snprintf(out, size, "%s", name);
    char *suffix = strrchr(out, '(');
    if (suffix && suffix > out && (!strncmp(suffix, "(#", 2) || !strncmp(suffix, "(ID ", 4)))
        suffix[-1] = 0;
}

static void row_controller_device(bool player2) {
    static InputPadDevice *devices;
    static int count;
    static uint64_t next;
    uint64_t now = plat_now_ns();
    if (!next || now >= next) {
        free(devices);
        count = input_pad_devices(&devices);
        next = now + 1000000000ull;
    }
    // Extra slot for a saved, temporarily disconnected preference.
    const char **values = (const char **)malloc((size_t)(count + 2) * sizeof(char *));
    const char **names = (const char **)malloc((size_t)(count + 2) * sizeof(char *));
    char (*display)[256] = (char (*)[256])calloc((size_t)(count + 1), 256);
    if (!values || !names || !display) { free(values); free(names); free(display); return; }
    values[0] = "auto"; names[0] = menu_text(UI_MENU_AUTO);
    const bool coop = cfg_bool("DKB_COOP");
    const char *key = player2 ? "DKB_PAD2_DEVICE" : coop ? "DKB_COOP_PAD_DEVICE" : "DKB_PAD_DEVICE";
    const char *preferred = cfg_value(key);
    InputPadInfo info;
    const int connected = input_pad_info(&info);
    int found = !strcmp(preferred, "auto");
    int n = 1, cur = 0;
    for (int i = 0; i < count; i++) {
        controller_display_name(devices[i].name, display[i], sizeof display[i]);
        int duplicates = 0, ordinal = 0;
        for (int j = 0; j < count; j++) {
            char other[256];
            controller_display_name(devices[j].name, other, sizeof other);
            if (!strcmp(other, display[i])) { duplicates++; if (j <= i) ordinal++; }
        }
        if (duplicates > 1) {
            size_t used = strlen(display[i]);
            snprintf(display[i] + used, sizeof display[i] - used, " (%d)", ordinal);
        }
        if (player2 && connected && devices[i].id == info.id) continue;
        if (connected && devices[i].id == info.id) cur = n;
        values[n] = devices[i].key; names[n++] = display[i];
        if (!strcmp(preferred, devices[i].key)) found = 1;
    }
    if (!found) { values[n] = preferred; names[n++] = menu_text(UI_MENU_PAD_SAVED); }
    if (player2) {
        if (!coop) opt_disable_next(UI_MENU_PAD2_NEEDS_COOP);
        opt_choice_list(key, UI_MENU_PAD2_DEVICE, values, names, n, UI_MENU_PAD2_DEVICE_DESC);
        free(values); free(names); free(display);
        return;
    }
    if (input_pad_automatic()) {
        if (connected) {
            char auto_name[241];
            snprintf(auto_name, sizeof auto_name, "%.240s", info.name);
            snprintf(display[count], sizeof display[count], menu_text(UI_MENU_PAD_DEVICE_AUTO_FMT), auto_name);
            names[0] = display[count];
        }
        cur = 0;
    }
    const char *status = menu_text(connected ? UI_MENU_PAD_CONNECTED : UI_MENU_PAD_NONE);
    char detail[320];
    snprintf(detail, sizeof detail, "%s%s%s", status, connected ? ": " : "", connected ? info.name : "");
    if (opt_choice_list(key, UI_MENU_PAD_DEVICE, values, names, n, UI_MENU_PAD_DEVICE_DESC, cur, status, detail))
        input_pad_selection_changed();
    free(values); free(names); free(display);
}

static void rows_controller_layout(void) {
    static const UiTextId layout[] = {UI_MENU_PAD_LAYOUT_AUTO, UI_MENU_PAD_LAYOUT_NINTENDO, UI_MENU_PAD_LAYOUT_XBOX,
                                      UI_MENU_PAD_LAYOUT_XBOX_PROMPTS};
    if (rt_game_version) {
        opt_choice("DKB_PAD_LAYOUT", UI_MENU_PAD_LAYOUT, layout, 4, UI_MENU_PAD_LAYOUT_DESC, pad_layout_note());
        return;
    }
    const bool legacy = !strcasecmp(cfg_value("DKB_PAD_LAYOUT"), "xbox_prompts");
    const char *style = cfg_value("DKB_PAD_PROMPTS");
    static const char *const layouts[] = {"nintendo", "xbox"};
    const char *layout_names[] = {menu_text(UI_MENU_PAD_LAYOUT_NINTENDO), menu_text(UI_MENU_PAD_LAYOUT_XBOX)};
    const bool pending = pad_layout_prompts_pending();
    const char *layout_note = pending ? menu_text(UI_MENU_PAD_LAYOUT_PROMPTS_RESTART) : pad_layout_note();
    const char *layout_status = pending ? menu_text(UI_MENU_DKB_PAD_LAYOUT_RESTART_DETAIL) : nullptr;
    const bool layout_changed = opt_choice_list("DKB_PAD_LAYOUT", UI_MENU_PAD_LAYOUT, layouts, layout_names, 2,
                                                UI_MENU_DKB_PAD_LAYOUT_DESC, legacy ? 0 : -1, layout_note,
                                                layout_status, menu_text(UI_MENU_AUTO));
    if (layout_changed && legacy && !strcasecmp(style, "switch") && !cfg_from_env("DKB_PAD_PROMPTS")) {
        cfg_set("DKB_PAD_PROMPTS", "xbox");   // keep the letter style when leaving the old combined setting
        style = cfg_value("DKB_PAD_PROMPTS");
    }

    static const char *const styles[] = {"auto", "nintendo", "xbox", "playstation"};
    const char *style_names[] = {menu_text(UI_MENU_AUTO), menu_text(UI_MENU_PAD_PROMPTS_NINTENDO),
                                 menu_text(UI_MENU_PAD_PROMPTS_XBOX), menu_text(UI_MENU_PAD_PROMPTS_PLAYSTATION)};
    int current = !strcasecmp(style, "switch") ? (legacy && !layout_changed ? 2 : 1) : -1;
    const char *boot_style = romfs_prompt_style();
    const bool restart = boot_style && strcasecmp(style, boot_style) != 0;
    opt_choice_list("DKB_PAD_PROMPTS", UI_MENU_PAD_PROMPTS, styles, style_names, 4, UI_MENU_PAD_PROMPTS_DESC,
                    current, nullptr, nullptr, nullptr, restart);
}

static void rows_controller(void) {
    row_controller_device(false);
    if (!rt_game_version) {
        opt_toggle("DKB_COOP", UI_MENU_COOP, UI_MENU_COOP_DESC);
        row_controller_device(true);
    }
    rows_controller_layout();
    opt_toggle("DKB_MOTION", UI_MENU_MOTION, UI_MENU_MOTION_DESC);
    // Gyro bias calibration, from TotK Recomp's menu.cpp at 889da4e (pull request #1197, MIT)
    opt_toggle("DKB_GYRO_CALIBRATION", UI_MENU_GYRO_CALIBRATION, UI_MENU_GYRO_CALIBRATION_DESC);
    if (input_gyro_calibration_enabled()) {
        // The row exists only while the switch is on: with the bias not applied there is nothing to calibrate and no
        // state to show.
        char pad[128] = "";
        int st = input_motion_calib_state(pad, sizeof pad);
        char status[192] = "";
        if (st == MOTION_CALIB_COLLECTING)
            snprintf(status, sizeof status, "%s", menu_text(UI_MENU_GYRO_CALIBRATE_WAIT));
        else if (st == MOTION_CALIB_DONE)
            snprintf(status, sizeof status, menu_text(UI_MENU_GYRO_CALIBRATED), pad);
        else if (st == MOTION_CALIB_FAILED)
            snprintf(status, sizeof status, "%s", menu_text(UI_MENU_GYRO_CALIBRATE_FAILED));
        else if (st == MOTION_CALIB_MOVED)
            snprintf(status, sizeof status, "%s", menu_text(UI_MENU_GYRO_CALIBRATE_MOVED));
        if (opt_button("##gyro_calib", UI_MENU_GYRO_CALIBRATE, UI_MENU_GYRO_CALIBRATE_DESC, status))
            input_motion_calibrate();
    }
    opt_toggle("DKB_GYRO_AUTO_BIAS", UI_MENU_GYRO_AUTO_BIAS, UI_MENU_GYRO_AUTO_BIAS_DESC);
    opt_slider("DKB_RUMBLE_STRENGTH", UI_MENU_RUMBLE_STRENGTH, 0, 300, UI_MENU_RUMBLE_STRENGTH_DESC, 10, "%.0f %%");
    opt_slider("DKB_RUMBLE_CURVE", UI_MENU_RUMBLE_CURVE, 0.2f, 1.5f, UI_MENU_RUMBLE_CURVE_DESC, 0.05f, "%.2f");
    opt_toggle("DKB_RUMBLE_TRIGGERS", UI_MENU_RUMBLE_TRIGGERS, UI_MENU_RUMBLE_TRIGGERS_DESC);
#ifdef _WIN32
    {   // input.c loads renhdrum.dll once at startup (input_init), so the change applies at the next start
        static const UiTextId names[] = {UI_MENU_AUTO, UI_MENU_OFF};
        opt_choice("DKB_RENHDRUM", UI_MENU_RENHDRUM, names, 2, UI_MENU_RENHDRUM_DESC);
    }
#endif
    opt_toggle("DKB_SWITCH2", UI_MENU_SWITCH2, UI_MENU_SWITCH2_DESC);   // switch2.c, at the next start
    {   // input.c sets SDL_HINT_HIDAPI_LIBUSB before SDL_Init(SDL_INIT_GAMEPAD), so it applies at the next start
        static const UiTextId names[] = {UI_MENU_AUTO, UI_MENU_ON, UI_MENU_OFF};
        opt_choice("DKB_PAD_LIBUSB", UI_MENU_PAD_LIBUSB, names, 3, UI_MENU_PAD_LIBUSB_DESC);
    }
    opt_slider("DKB_STICK_DEADZONE", UI_MENU_STICK_DEADZONE, 0, 50, UI_MENU_STICK_DEADZONE_DESC, 1, "%.0f %%");
    opt_toggle("DKB_PAD_SHORTCUTS", UI_MENU_PAD_SHORTCUTS, UI_MENU_PAD_SHORTCUTS_DESC);
    opt_toggle("DKB_PAD_FULLSCREEN_HOLD", UI_MENU_PAD_FULLSCREEN_HOLD, UI_MENU_PAD_FULLSCREEN_HOLD_DESC);
    opt_toggle("DKB_PAD_BACKGROUND", UI_MENU_PAD_BACKGROUND, UI_MENU_PAD_BACKGROUND_DESC);
}

static void tab_controls(float scale) {
    if (ImGui::BeginTabBar("##input_devices")) {
        char controller[96], mouse_keys[96];
        snprintf(controller, sizeof controller, "%s###controller", menu_text(UI_MENU_CONTROLLER));
        snprintf(mouse_keys, sizeof mouse_keys, "%s###mouse_keys", menu_text(UI_MENU_MOUSE_KEYBOARD));
        if (ImGui::BeginTabItem(controller)) {
            opt_begin("##controller_settings", scale);
            rows_controller();
            binds_rows(scale, true);
            opt_end();
            ImGui::EndTabItem();
        }
        if (ImGui::BeginTabItem(mouse_keys)) {
            opt_begin("##mouse_keyboard_settings", scale);
            if (!rt_game_version) opt_toggle("DKB_MOUSE_CAMERA", UI_MENU_MOUSE_CAMERA, UI_MENU_MOUSE_CAMERA_DESC);
            opt_slider("DKB_MOUSE_SENS", UI_MENU_MOUSE_SENS, 0, 10, UI_MENU_MOUSE_SENS_DESC, 0.1f, "%.1f");
            binds_rows(scale, false);
            opt_end();
            ImGui::EndTabItem();
        }
        ImGui::EndTabBar();
    }
    binds_after_page();
}

static void tab_menu(float scale) {
    opt_begin("##menu", scale);
    static const UiTextId langs[] = {UI_MENU_MENU_LANG_AUTO, UI_MENU_LANGNAME_EN, UI_MENU_LANGNAME_RU,
                                     UI_MENU_LANGNAME_ZH_HANS};
    opt_choice("DKB_MENU_LANG", UI_MENU_MENU_LANG, langs, 4, UI_MENU_MENU_LANG_DESC);
    static const UiTextId themes[] = {UI_MENU_THEME_DK, UI_MENU_THEME_CLASSIC};
    opt_choice("DKB_MENU_THEME", UI_MENU_THEME, themes, 2, UI_MENU_THEME_DESC);
    opt_toggle("DKB_MENU_HINT", UI_MENU_HINT, UI_MENU_HINT_DESC);
    opt_end();
}

// ---- Advanced: the testing and troubleshooting keys, the bug report helpers and the reset of every setting
static bool g_modal;   // the reset confirmation is open: B and Esc close it, not the menu; L / R stay on the page

// A thread count with no fixed default: Automatic (unset), then the common counts.
static void row_threads(const char *key, UiTextId label, UiTextId desc) {
    static const char *const vals[] = {"", "1", "2", "4", "6", "8", "12", "16", "24", "32", "48", "64"};
    enum { N = sizeof vals / sizeof *vals };
    const char *names[N];
    names[0] = menu_text(UI_MENU_AUTO);
    for (int i = 1; i < N; i++) names[i] = vals[i];
    opt_choice_list(key, label, vals, names, N, desc);
}

// A free-text key shown as Off (unset) / On (value set): On writes on_value, any set value reads as On.
static void row_set_or_not(const char *key, UiTextId label, UiTextId desc, const char *on_value) {
    const char *vals[] = {"", on_value}, *names[] = {menu_text(UI_MENU_OFF), menu_text(UI_MENU_ON)};
    opt_choice_list(key, label, vals, names, 2, desc, *cfg_value(key) ? 1 : 0);
}

// DKB_MIRROR_BUDGET (vk_memory.c mirror_ceiling): unset no ceiling, auto a share of the card, or a number of MiB.
static void row_mirror_budget(void) {
    static const char *const vals[] = {"", "auto", "512", "1024", "2048", "3072", "4096"};
    enum { N = sizeof vals / sizeof *vals };
    static char mib[N][32];
    const char *names[N];
    names[0] = menu_text(UI_MENU_MIRROR_BUDGET_NONE);
    names[1] = menu_text(UI_MENU_AUTO);
    for (int i = 2; i < N; i++) {
        snprintf(mib[i], sizeof mib[i], menu_text(UI_MENU_FMT_MIB), vals[i]);
        names[i] = mib[i];
    }
    opt_choice_list("DKB_MIRROR_BUDGET", UI_MENU_MIRROR_BUDGET, vals, names, N, UI_MENU_MIRROR_BUDGET_DESC);
}

static bool validation_layer_present(void) {
    static int have = -1;
    if (have < 0) {
        uint32_t n = 0;
        vkEnumerateInstanceLayerProperties(&n, nullptr);
        VkLayerProperties *l = (VkLayerProperties *)calloc(n ? n : 1, sizeof *l);
        if (l && vkEnumerateInstanceLayerProperties(&n, l) >= 0)
            for (uint32_t i = 0; i < n && have <= 0; i++) have = !strcmp(l[i].layerName, "VK_LAYER_KHRONOS_validation");
        free(l);
        if (have < 0) have = 0;
    }
    return have != 0;
}

// Every setting the menu shows back to its default (the environment's keys stay), written to dkb.ini.
static void reset_all(void) {
    const char *keys[128];
    int n = 0;
    for (const CfgMeta *m; n < 128 && (m = cfg_meta_at(n)); n++) keys[n] = m->key;
    int done = cfg_reset(keys, n);
    opt_save_soon();
    rt_log("menu: reset %d settings to their defaults", done);
}

// A button's result shown in its value for a few seconds: 1 done (done_text), -1 failed.
struct ActionNote { uint64_t until; int result; };

static const char *action_value(const ActionNote &a, UiTextId done_text) {
    if (!a.result || plat_now_ns() > a.until) return "";
    return menu_text(a.result > 0 ? done_text : UI_MENU_ACTION_FAILED);
}

static void action_done(ActionNote &a, bool ok) { a = {plat_now_ns() + 3000000000ull, ok ? 1 : -1}; }

static void tab_advanced(float scale) {
    static ActionNote copy_note, log_note, report_note;
    opt_begin("##advanced", scale);
    opt_text(UI_MENU_ADV_WARNING, true);

    opt_group(UI_MENU_GROUP_SCHED);
    static const UiTextId preempt[] = {UI_MENU_PREEMPT_OFF, UI_MENU_PREEMPT_ON, UI_MENU_PREEMPT_INHERIT};   // 0|1|2
    opt_choice("DKB_ASYNC_PREEMPT", UI_MENU_ASYNC_PREEMPT, preempt, 3, UI_MENU_ASYNC_PREEMPT_DESC);
    opt_toggle("DKB_REPLAY_ASYNC", UI_MENU_REPLAY_ASYNC, UI_MENU_REPLAY_ASYNC_DESC);
    {
        static const char *const vals[] = {"", "0", "2", "4", "5", "6", "8", "12", "16"};   // "": vk_exec.c par_threads picks
        enum { N = sizeof vals / sizeof *vals };
        const char *names[N];
        names[0] = menu_text(UI_MENU_AUTO);
        names[1] = menu_text(UI_MENU_OFF);
        for (int i = 2; i < N; i++) names[i] = vals[i];
        opt_choice_list("DKB_REPLAY_THREADS", UI_MENU_REPLAY_THREADS, vals, names, N, UI_MENU_REPLAY_THREADS_DESC);
    }
    opt_toggle("DKB_TIMER_1MS", UI_MENU_TIMER_1MS, UI_MENU_TIMER_1MS_DESC);

    opt_group(UI_MENU_GROUP_SHADERS);
    static const UiTextId wait[] = {UI_MENU_PIPE_WAIT_DEFAULT, UI_MENU_PIPE_WAIT_DRAW};
    opt_choice("DKB_PIPE_WAIT", UI_MENU_PIPE_WAIT, wait, 2, UI_MENU_PIPE_WAIT_DESC);
    static const UiTextId skip[] = {UI_MENU_PIPE_SKIP_STRICT, UI_MENU_PIPE_SKIP_ANY, UI_MENU_PIPE_SKIP_FULLSCREEN};
    opt_choice("DKB_PIPE_SKIP", UI_MENU_PIPE_SKIP, skip, 3, UI_MENU_PIPE_SKIP_DESC);
    opt_toggle("DKB_LIB_PREBUILD", UI_MENU_LIB_PREBUILD, UI_MENU_LIB_PREBUILD_DESC);
    row_threads("DKB_LIB_PREBUILD_THREADS", UI_MENU_LIB_PREBUILD_THREADS, UI_MENU_LIB_PREBUILD_THREADS_DESC);
    opt_toggle("DKB_PIPE_PREBUILD", UI_MENU_PIPE_PREBUILD, UI_MENU_PIPE_PREBUILD_DESC);
    row_threads("DKB_PREWARM_XLATE", UI_MENU_PREWARM_XLATE, UI_MENU_PREWARM_XLATE_DESC);
    opt_toggle("DKB_GPL", UI_MENU_GPL, UI_MENU_GPL_DESC);

    opt_group(UI_MENU_GROUP_TEXMEM);
    static const UiTextId astc[] = {UI_MENU_ASTC_AUTO, UI_MENU_ASTC_GPU, UI_MENU_ASTC_NATIVE, UI_MENU_ASTC_CPU};
    opt_choice("DKB_ASTC", UI_MENU_ASTC, astc, 4, UI_MENU_ASTC_DESC);
    static const UiTextId mem[] = {UI_MENU_MEMORY_AUTO, UI_MENU_MEMORY_IMPORT, UI_MENU_MEMORY_MIRROR,
                                   UI_MENU_MEMORY_VERIFY};
    opt_choice("DKB_MEMORY", UI_MENU_MEMORY, mem, 4, UI_MENU_MEMORY_DESC);
    row_mirror_budget();
    opt_toggle("DKB_TEX_ALIAS", UI_MENU_TEX_ALIAS, UI_MENU_TEX_ALIAS_DESC);
    opt_slider("DKB_TEX_VRAM_PRESSURE", UI_MENU_TEX_VRAM_PRESSURE, 0, 100, UI_MENU_TEX_VRAM_PRESSURE_DESC, 1, "%.0f%%");
    opt_toggle("DKB_ASTC_BC", UI_MENU_ASTC_BC, UI_MENU_ASTC_BC_DESC);

    opt_group(UI_MENU_GROUP_FIXES);
    opt_toggle("DKB_LOD_GUARD", UI_MENU_LOD_GUARD, UI_MENU_LOD_GUARD_DESC);
    opt_toggle("DKB_FIX_C0", UI_MENU_FIX_C0, UI_MENU_FIX_C0_DESC);
    opt_toggle("DKB_FIX_ZERO", UI_MENU_FIX_ZERO, UI_MENU_FIX_ZERO_DESC);
    opt_toggle("DKB_LIST_RESTART", UI_MENU_LIST_RESTART, UI_MENU_LIST_RESTART_DESC);
    opt_toggle("DKB_BIND_SKIP", UI_MENU_BIND_SKIP, UI_MENU_BIND_SKIP_DESC);
    opt_toggle("DKB_SHADER_MEMO", UI_MENU_SHADER_MEMO, UI_MENU_SHADER_MEMO_DESC);
    opt_toggle("DKB_PIPE_MEMO", UI_MENU_PIPE_MEMO, UI_MENU_PIPE_MEMO_DESC);
    opt_toggle("DKB_TEX_MEMO", UI_MENU_TEX_MEMO, UI_MENU_TEX_MEMO_DESC);
    opt_toggle("DKB_DESC_TEMPLATE", UI_MENU_DESC_TEMPLATE, UI_MENU_DESC_TEMPLATE_DESC);
    opt_toggle("DKB_PUSH_SKIP", UI_MENU_PUSH_SKIP, UI_MENU_PUSH_SKIP_DESC);
    opt_slider("DKB_SPLIT_DRAWS", UI_MENU_SPLIT_DRAWS, 0, 1000, UI_MENU_SPLIT_DRAWS_DESC, 8, "%.0f");

    opt_group(UI_MENU_GROUP_VULKAN);
    if (!validation_layer_present() && !cfg_bool("DKB_VK_VALIDATION")) opt_disable_next(UI_MENU_VK_VALIDATION_MISSING);
    opt_toggle("DKB_VK_VALIDATION", UI_MENU_VK_VALIDATION, UI_MENU_VK_VALIDATION_DESC);
    static const UiTextId dyn[] = {UI_MENU_AUTO, UI_MENU_OFF, UI_MENU_ON};   // unset, 0, 1
    opt_choice("DKB_VK_DYN_VERTEX", UI_MENU_VK_DYN_VERTEX, dyn, 3, UI_MENU_VK_DYN_VERTEX_DESC);
    opt_choice("DKB_VK_DYN_A2C", UI_MENU_VK_DYN_A2C, dyn, 3, UI_MENU_VK_DYN_A2C_DESC);
    opt_toggle("DKB_VK_SUBGROUP_PIN", UI_MENU_VK_SUBGROUP_PIN, UI_MENU_VK_SUBGROUP_PIN_DESC);

    opt_group(UI_MENU_GROUP_DIAG);
    row_set_or_not("DKB_TRACE", UI_MENU_TRACE, UI_MENU_TRACE_DESC, "perf");
    opt_toggle("DKB_FLIGHT", UI_MENU_FLIGHT, UI_MENU_FLIGHT_DESC);
    opt_slider("DKB_FLIGHT_SPIKE_MS", UI_MENU_FLIGHT_SPIKE_MS, 20, 1000, UI_MENU_FLIGHT_SPIKE_MS_DESC, 10, "%.0f");
    static char rec_path[600];   // the recording goes beside the log
    if (!rec_path[0]) {
        char dir[512];
        snprintf(rec_path, sizeof rec_path, "%s/input-record.txt", sysinfo_log_folder(dir, sizeof dir) ? dir : ".");
    }
    row_set_or_not("DKB_INPUT_RECORD", UI_MENU_INPUT_RECORD, UI_MENU_INPUT_RECORD_DESC, rec_path);
    if (opt_button("##open_log", UI_MENU_OPEN_LOG, UI_MENU_OPEN_LOG_DESC, action_value(log_note, UI_MENU_OPEN_LOG))) {
        char dir[512];
        bool ok = sysinfo_log_folder(dir, sizeof dir) && open_folder(dir);
        if (!ok) action_done(log_note, false);   // success shows as the opened folder
    }
    if (opt_button("##copy_info", UI_MENU_COPY_INFO, UI_MENU_COPY_INFO_DESC,
                   action_value(copy_note, UI_MENU_COPY_INFO_DONE))) {
        static char text[16384];
        action_done(copy_note, sysinfo_text(text, sizeof text) > 0 && plat_clipboard_set(text));
    }
    if (opt_button("##save_report", UI_MENU_SAVE_REPORT, UI_MENU_SAVE_REPORT_DESC,
                   action_value(report_note, UI_MENU_SAVE_REPORT_DONE))) {
        char zip[600], dir[600];
        bool ok = report_save(zip, sizeof zip);
        if (ok) {   // the folder with the zip
            snprintf(dir, sizeof dir, "%s", zip);
            char *s = strrchr(dir, '/');
            if (s) *s = 0;
            ok = open_folder(dir);
        }
        action_done(report_note, ok);
    }
    bool ask = opt_button("##reset", UI_MENU_RESET, UI_MENU_RESET_DESC);
    opt_end();
    if (ask) ImGui::OpenPopup("##reset_confirm");   // at the level BeginPopupModal looks it up

    // the confirmation, over the menu; Cancel has the cursor first
    g_modal = false;
    ImGui::SetNextWindowPos(ImGui::GetMainViewport()->GetCenter(), ImGuiCond_Always, ImVec2(0.5f, 0.5f));
    if (ImGui::BeginPopupModal("##reset_confirm", nullptr,
                               ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_AlwaysAutoResize)) {
        g_modal = true;
        ImGui::TextUnformatted(menu_text(UI_MENU_RESET_CONFIRM));
        ImGui::Spacing();
        const char *yes = menu_text(UI_MENU_RESET_YES), *no = menu_text(UI_MENU_RESET_NO);
        const ImGuiStyle &st = ImGui::GetStyle();
        float bw = fmaxf(ImGui::CalcTextSize(yes).x, ImGui::CalcTextSize(no).x) + st.FramePadding.x * 4;
        bool close = false;
        if (ImGui::Button(no, ImVec2(bw, 0))) close = true;
        if (ImGui::IsWindowAppearing()) ImGui::SetItemDefaultFocus();
        ImGui::SameLine();
        if (ImGui::Button(yes, ImVec2(bw, 0))) {
            reset_all();
            close = true;
        }
        if (ImGui::IsKeyPressed(ImGuiKey_Escape, false) || ImGui::IsKeyPressed(ImGuiKey_GamepadFaceRight, false))
            close = true;
        if (close) {
            ImGui::CloseCurrentPopup();
            opt_focus_key("##reset");   // back on the row it came from
        }
        ImGui::EndPopup();
    }
}

// A hand of bananas drawn from crescents (quads along a curved centre line): three fanned out from a brown stem at
// stem, about 1.7 s wide.
static void draw_bananas(ImDrawList *dl, ImVec2 stem, float s) {
    const int N = 14;
    const float R = 0.95f * s, wmax = 0.34f * s, pi = 3.14159265f;
    const ImU32 cols[3] = {IM_COL32(222, 165, 30, 255), IM_COL32(255, 214, 80, 255), IM_COL32(246, 197, 43, 255)};
    const int order[3] = {0, 2, 1};   // the middle one on top
    for (int k = 0; k < 3; k++) {
        int b = order[k];
        float rot = (b - 1) * 0.5f, cr = cosf(rot), sr = sinf(rot);
        ImVec2 outer[N + 1], inner[N + 1];
        for (int i = 0; i <= N; i++) {
            float t = (float)i / N, a = pi - t * 1.45f, wd = wmax * (0.2f + 0.8f * sinf(pi * (0.1f + 0.8f * t)));
            float dx = cosf(a), dy = sinf(a), px = R + R * dx, py = R * dy;
            float ox = px + dx * wd * 0.5f, oy = py + dy * wd * 0.5f, ix = px - dx * wd * 0.5f, iy = py - dy * wd * 0.5f;
            outer[i] = ImVec2(stem.x + ox * cr - oy * sr, stem.y + ox * sr + oy * cr);
            inner[i] = ImVec2(stem.x + ix * cr - iy * sr, stem.y + ix * sr + iy * cr);
        }
        for (int i = 0; i < N; i++) {
            ImVec2 q[4] = {outer[i], outer[i + 1], inner[i + 1], inner[i]};
            dl->AddConvexPolyFilled(q, 4, cols[b]);
        }
        ImVec2 tip((outer[N].x + inner[N].x) * 0.5f, (outer[N].y + inner[N].y) * 0.5f);
        dl->AddCircleFilled(tip, wmax * 0.2f, IM_COL32(74, 47, 24, 255));
    }
    dl->AddRectFilled(ImVec2(stem.x - 0.12f * s, stem.y - 0.2f * s), ImVec2(stem.x + 0.12f * s, stem.y + 0.06f * s),
                      IM_COL32(92, 58, 26, 255), 0.05f * s);
}

// Text drawn bold (twice, a pixel apart) and letter-spaced, with a drop shadow; ASCII and two-byte characters only.
static float draw_display(ImDrawList *dl, ImVec2 pos, float size, ImU32 col, const char *text, float space, float px) {
    ImFont *font = ImGui::GetFont();
    float x = pos.x;
    for (const char *p = text; *p;) {
        int n = ((unsigned char)*p & 0xE0) == 0xC0 ? 2 : 1;
        char ch[3] = {p[0], n == 2 ? p[1] : '\0', 0};
        dl->AddText(font, size, ImVec2(x + px * 2, pos.y + px * 2), IM_COL32(0, 0, 0, 150), ch);
        dl->AddText(font, size, ImVec2(x, pos.y), col, ch);
        dl->AddText(font, size, ImVec2(x + px, pos.y), col, ch);
        x += font->CalcTextSizeA(size, FLT_MAX, 0, ch).x + space;
        p += n;
    }
    return x - pos.x;
}

// The dk theme's title strip: dark bark with the DK tie's red under it, the bananas, the game and port name in a bold
// display look (Roboto Medium, thickened and spaced) and the version at the right.
static void header_dk(float scale, const char *version) {
    ImDrawList *dl = ImGui::GetWindowDrawList();
    ImVec2 p = ImGui::GetCursorScreenPos();
    float w = ImGui::GetContentRegionAvail().x, fs = ImGui::GetFontSize(), hh = fs * 2.0f, tie = 4 * scale;
    dl->AddRectFilled(p, ImVec2(p.x + w, p.y + hh), IM_COL32(200, 40, 30, 255), 8 * scale);
    dl->AddRectFilled(p, ImVec2(p.x + w, p.y + hh - tie), IM_COL32(26, 15, 8, 255), 8 * scale, ImDrawFlags_RoundCornersTop);
    draw_bananas(dl, ImVec2(p.x + hh * 0.5f, p.y + hh * 0.14f), hh * 0.82f);
    float size = fs * 1.2f, tx = p.x + hh * 2.0f, ty = p.y + (hh - tie - size) * 0.5f;
    draw_display(dl, ImVec2(tx, ty), size, IM_COL32(246, 197, 43, 255), "DONKEY KONG BANANZA  \xC2\xB7  PC RECOMP", 2.5f * scale,
                 1.2f * scale);
    float vw = ImGui::CalcTextSize(version).x;
    dl->AddText(ImVec2(p.x + w - vw - 14 * scale, p.y + (hh - tie - fs) * 0.5f), ImGui::GetColorU32(ImGuiCol_TextDisabled),
                version);
    ImGui::Dummy(ImVec2(w, hh));
}

// ---- the Mods tab (mods.c): one row per mod in priority order. A or a click switches it on or off; left and right (the
// row's arrows) move it up or down. The scan is read again each time the tab is entered and after each change; dkb.ini
// gets mods_order and mods_disabled, which the next start reads.
struct ModRow { char id[300], title[220], note[500], body[1000]; };
enum { MODS_MAX = 256 };
static ModList g_mods;
static ModRow g_mod_rows[MODS_MAX];
static bool g_mods_stale = true, g_mods_on;
static int g_mods_frame = -10;

static void mods_text_add(char *dst, size_t cap, const char *piece) {
    size_t n = strlen(dst);
    snprintf(dst + n, cap - n, "%s%s", n ? "  |  " : "", piece);
}

static void mods_rescan(void) {
    mods_free(&g_mods);
    g_mods_on = romfs_mods_scan(&g_mods, 0) != 0;
    for (size_t i = 0; i < g_mods.n && i < MODS_MAX; i++) {
        const Mod &m = g_mods.mod[i];
        ModRow &r = g_mod_rows[i];
        char piece[300];
        snprintf(r.id, sizeof r.id, "##mod:%s", m.folder);
        snprintf(r.title, sizeof r.title, "%u. %s", (unsigned)i + 1, m.loose ? menu_text(UI_MENU_MODS_LOOSE) : m.name);
        r.note[0] = 0;
        if (m.author[0]) snprintf(piece, sizeof piece, menu_text(UI_MENU_MODS_BY), m.author), mods_text_add(r.note, sizeof r.note, piece);
        if (m.version[0]) mods_text_add(r.note, sizeof r.note, m.version);
        snprintf(piece, sizeof piece, menu_text(UI_MENU_MODS_FILES), (unsigned)m.files);
        mods_text_add(r.note, sizeof r.note, piece);
        if (m.overridden) {
            snprintf(piece, sizeof piece, menu_text(UI_MENU_MODS_OVERRIDDEN), (unsigned)m.overridden);
            mods_text_add(r.note, sizeof r.note, piece);
        }
        if (m.has_exefs) mods_text_add(r.note, sizeof r.note, menu_text(UI_MENU_MODS_PATCHES));
        snprintf(r.body, sizeof r.body, "%s%s", m.description, m.description[0] ? "\n\n" : "");
        size_t n = strlen(r.body);
        snprintf(r.body + n, sizeof r.body - n, menu_text(UI_MENU_MODS_DETAIL), (unsigned)m.replace, (unsigned)m.add,
                 m.loose ? "mods" : m.folder, m.layout);
    }
    g_mods_stale = false;
}

// Writes dkb.ini's mods_order (every mod folder in the order shown, the loose mod apart) and mods_disabled.
static void mods_write(int flip, int swap_with) {
    char order[4096] = "", off[4096] = "";
    int idx[MODS_MAX], n = 0;
    for (size_t i = 0; i < g_mods.n && i < MODS_MAX; i++)
        if (!g_mods.mod[i].loose) idx[n++] = (int)i;
    if (swap_with >= 0) {
        int a = flip, b = swap_with;   // positions in idx
        int t = idx[a];
        idx[a] = idx[b];
        idx[b] = t;
    }
    for (int k = 0; k < n; k++) {
        const Mod &m = g_mods.mod[idx[k]];
        bool on = m.enabled;
        if (swap_with < 0 && idx[k] == flip) on = !on;
        snprintf(order + strlen(order), sizeof order - strlen(order), "%s%s", *order ? "," : "", m.folder);
        if (!on) snprintf(off + strlen(off), sizeof off - strlen(off), "%s%s", *off ? "," : "", m.folder);
    }
    const char *keys[2] = {"DKB_MODS_ORDER", "DKB_MODS_DISABLED"}, *vals[2] = {order, off};
    for (int k = 0; k < 2; k++) {
        if (*vals[k]) cfg_set(keys[k], vals[k]);
        else cfg_reset(&keys[k], 1);
    }
    opt_save_soon();
    g_mods_stale = true;
}

static void tab_mods(float scale) {
    static ActionNote open_note;
    int frame = ImGui::GetFrameCount();
    if (frame != g_mods_frame + 1) g_mods_stale = true;   // entered the tab
    g_mods_frame = frame;
    if (g_mods_stale) mods_rescan();
    opt_begin("##mods", scale);
    opt_text(g_mods_on ? UI_MENU_MODS_NOTE : UI_MENU_MODS_OFF, !g_mods_on);
    if (g_mods_on && !g_mods.n) opt_text(UI_MENU_MODS_EMPTY);
    for (size_t i = 0; i < g_mods.n && i < MODS_MAX; i++) {
        const Mod &m = g_mods.mod[i];
        ModRow &r = g_mod_rows[i];
        int step = opt_text_row(r.id, r.title, r.note, r.body, m.enabled);
        if (m.loose || !step) continue;
        int pos = 0;   // among the folders: the loose mod is last and never moves
        for (size_t k = 0; k < i; k++) pos += !g_mods.mod[k].loose;
        int count = 0;
        for (size_t k = 0; k < g_mods.n; k++) count += !g_mods.mod[k].loose;
        if (step == 2) {
            mods_write((int)i, -1);
            opt_focus_key(r.id);
        } else if (step == -1 && pos > 0) {   // up: higher priority
            mods_write(pos, pos - 1);
            opt_focus_key(r.id);
        } else if (step == 1 && pos + 1 < count) {
            mods_write(pos, pos + 1);
            opt_focus_key(r.id);
        }
    }
    if (g_mods_on &&
        opt_button("##mods_open", UI_MENU_MODS_OPEN, UI_MENU_MODS_OPEN_DESC, action_value(open_note, UI_MENU_OPEN_LOG))) {
        char dir[1024];
        bool ok = romfs_mods_dir(dir, sizeof dir);
        if (ok) {
            plat_file_mkdir_p(dir);
            ok = open_folder(dir);
        }
        if (!ok) action_done(open_note, false);
    }
    opt_end();
}

static const UiTextId kTabNames[TAB_COUNT] = {UI_MENU_TAB_DISPLAY, UI_MENU_TAB_GRAPHICS, UI_MENU_TAB_GAME, UI_MENU_TAB_SOUND,
                                              UI_MENU_TAB_CONTROLS, UI_MENU_TAB_AMIIBO, UI_MENU_TAB_MODS, UI_MENU_TAB_MENU,
                                              UI_MENU_TAB_ADVANCED, UI_MENU_TAB_DEBUG};
static void tab_debug(float scale, const MenuTarget &target);
static void debug_perf_release(bool shown);
// The Debug tab is the last one and exists only with debug_menu = 1 (DKB_DEBUG_MENU).
static int tab_count(void) { return cfg_bool("DKB_DEBUG_MENU") ? TAB_COUNT : TAB_COUNT - 1; }
static int g_tab;               // the tab shown
static int g_tab_request = -1;  // select this tab at the next layout; -1 none
static int g_focus_page = -1;   // this tab's first row takes the cursor once it is shown; -1 none

// ---- the window: title, tabs (L / R or Q / E switch), the page, and the bottom row with "Continue" and "Quit game".
// B on the gamepad and Esc close it.
static void layout_menu(const MenuTarget &target, float scale, bool had_popup) {
    uint32_t w = target.width, h = target.height;
    ImGui::GetBackgroundDrawList()->AddRectFilled(ImVec2(0, 0), ImVec2((float)w, (float)h), IM_COL32(0, 0, 0, 120));
    float ww = fminf(w * 0.88f, 1400 * scale), wh = fminf(h * 0.86f, 820 * scale);
    ImGui::SetNextWindowPos(ImVec2(w * 0.5f, h * 0.5f), ImGuiCond_Always, ImVec2(0.5f, 0.5f));
    ImGui::SetNextWindowSize(ImVec2(ww, wh), ImGuiCond_Always);
    ImGui::Begin("##menu", nullptr, ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoMove |
                                        ImGuiWindowFlags_NoSavedSettings);
    // the port version and the game update, right-aligned on the title line: what a bug report needs first
    char version[96];
    snprintf(version, sizeof version, menu_text(UI_MENU_VERSION), rt_port_version, rt_game_display);
    if (g_theme == 1) {
        header_dk(scale, version);
    } else {
        ImGui::TextColored(opt_accent(), "%s", menu_text(UI_MENU_TITLE));
        ImGui::SameLine(ImGui::GetWindowWidth() - ImGui::GetStyle().WindowPadding.x - ImGui::CalcTextSize(version).x);
        ImGui::TextDisabled("%s", version);
    }

    int step = had_popup || g_modal || binds_modal()                                                     ? 0
             : ImGui::IsKeyPressed(ImGuiKey_GamepadR1, false) || ImGui::IsKeyPressed(ImGuiKey_E, false) ? 1
             : ImGui::IsKeyPressed(ImGuiKey_GamepadL1, false) || ImGui::IsKeyPressed(ImGuiKey_Q, false) ? -1
                                                                                                         : 0;
    if (step) g_tab_request = (g_tab + step + tab_count()) % tab_count();
    if (g_tab_request >= 0) g_focus_page = g_tab_request;   // the new page's first row takes the cursor

    const ImGuiStyle &st = ImGui::GetStyle();
    float bottom = ImGui::GetFrameHeight() + st.ItemSpacing.y * 2;
    if (ImGui::BeginTabBar("##tabs", ImGuiTabBarFlags_NoTabListScrollingButtons)) {
        for (int k = 0; k < tab_count(); k++) {
            char label[128];
            snprintf(label, sizeof label, "  %s  ###tab%d", menu_text(kTabNames[k]), k);   // the id stays per language
            if (!ImGui::BeginTabItem(label, nullptr, g_tab_request == k ? ImGuiTabItemFlags_SetSelected : 0)) continue;
            g_tab = k;
            if (g_theme == 1) {   // the DK tie's red under the selected tab
                ImVec2 a = ImGui::GetItemRectMin(), b = ImGui::GetItemRectMax();
                ImGui::GetWindowDrawList()->AddRectFilled(ImVec2(a.x + 6 * scale, b.y - 5 * scale),
                                                          ImVec2(b.x - 6 * scale, b.y - 1 * scale), IM_COL32(200, 40, 30, 255),
                                                          2 * scale);
            }
            if (g_focus_page == k) {
                opt_focus_first();
                g_focus_page = -1;
            }
            ImGui::Spacing();
            // the page's rows are a NavFlattened child of this window itself: ImGui clips the items of a direct child
            // only, so behind a second child level the rows scrolled out above the tabs won D-pad moves from the
            // buttons and the tabs (up from "Continue" went to the tabs, down from the tabs to "Continue")
            opt_reserve_bottom(bottom);
            switch (k) {
            case TAB_DISPLAY: tab_display(scale); break;
            case TAB_GRAPHICS: tab_graphics(scale, target); break;
            case TAB_GAME: tab_game(scale); break;
            case TAB_SOUND: tab_sound(scale); break;
            case TAB_CONTROLS: tab_controls(scale); break;
            case TAB_AMIIBO: tab_amiibo(scale); break;
            case TAB_MODS: tab_mods(scale); break;
            case TAB_MENU: tab_menu(scale); break;
            case TAB_ADVANCED: tab_advanced(scale); break;
            case TAB_DEBUG: tab_debug(scale, target); break;
            }
            ImGui::EndTabItem();
        }
        g_tab_request = -1;
        ImGui::EndTabBar();
    }

    // bottom row: the save status on the left, the two buttons on the right
    ImGui::Spacing();
    float y = ImGui::GetCursorPosY();
    if (!cfg_last_save_ok()) {   // stays until a save succeeds; the settings hold for the session
        ImGui::SetCursorPosY(y + st.FramePadding.y);
        ImGui::TextColored(g_theme == 1 ? opt_warn() : ImVec4(0.95f, 0.45f, 0.35f, 1), "%s", menu_text(UI_MENU_SAVE_FAILED));
    } else {   // a plain line, no link and no pop-up
        ImGui::SetCursorPosY(y + st.FramePadding.y);
        ImGui::TextDisabled("%s", menu_text(UI_MENU_SUPPORT));
    }
    const char *cont = menu_text(UI_MENU_CONTINUE), *quit = menu_text(UI_MENU_QUIT);
    float bw = fmaxf(ImGui::CalcTextSize(cont).x, ImGui::CalcTextSize(quit).x) + st.FramePadding.x * 4;
    ImGui::SetCursorPos(ImVec2(ImGui::GetWindowWidth() - st.WindowPadding.x - bw * 2 - st.ItemSpacing.x, y));
    if (ImGui::Button(cont, ImVec2(bw, 0))) set_open(0);
    ImGui::SameLine();
    if (ImGui::Button(quit, ImVec2(bw, 0))) gfx_window_request_close();
    bool was_modal = g_modal || binds_modal();
    if (g_tab != TAB_ADVANCED) g_modal = false;
    if (!was_modal && !had_popup &&
        (ImGui::IsKeyPressed(ImGuiKey_Escape, false) || ImGui::IsKeyPressed(ImGuiKey_GamepadFaceRight, false)))
        set_open(0);
    ImGui::End();
}

static int g_save_pending;   // a changed setting still waits for its write to dkb.ini (opt_save_tick)

// ---- the performance overlay (DKB_PERF_OVERLAY), in the top right corner. "fps": the frame rate over the presents of
// the last half second. "full": a panel of perfmon.c's numbers, in the style of SavageWindRecomp's perf_overlay_draw
// (menu.mm): the machine's load and temperatures, the frame rate and frame times with a graph, the render thread's waits.
// "breakdown": the full panel with each frame's parts stacked in the graph's columns (perfmon.h PERF_PART_*), and a
// legend of the parts' means.
// "counter": the same frame rate as "fps" (the game's own presents), drawn as a large outlined number with no plate
// (ui/perf_counter.cpp).
// Off, it costs a cfg_version load per present.
static unsigned g_perf_ver = ~0u;
static int g_perf_mode;                  // 0 off, 1 fps, 2 full, 3 breakdown, 4 counter
static std::atomic<int> g_perf_save;     // F10 changed the mode: dkb.ini is written on the present thread
static uint64_t g_perf_last_ns, g_perf_win_ns, g_perf_max_ns;
static int g_perf_frames;
static char g_perf_text[96];             // fps mode: the line; counter mode: the number alone

static int perf_mode_of(const char *s) {
    return !strcmp(s, "counter") ? 4 : !strcmp(s, "breakdown") ? 3 : !strcmp(s, "full") ? 2 : !strcmp(s, "fps") ? 1 : 0;
}

extern "C" void menu_perf_cycle(void) {
    static const char *const modes[] = {"off", "fps", "full", "breakdown", "counter"};
    cfg_set("DKB_PERF_OVERLAY", modes[(perf_mode_of(cfg_value("DKB_PERF_OVERLAY")) + 1) % 5]);
    g_perf_save.store(1);
}

// The device the game renders on, for perfmon's GPU counters (by LUID), NVML (by name) and ADL (by PCI bus, else
// name); once, before full mode.
static void perf_gpu_once(const MenuTarget *t) {
    static bool done;
    if (done) return;
    done = true;
    uint32_t ne = 0;
    vkEnumerateDeviceExtensionProperties(t->phys, NULL, &ne, NULL);
    VkExtensionProperties *ep = (VkExtensionProperties *)calloc(ne ? ne : 1, sizeof *ep);
    bool has_bus = false;
    if (ep && vkEnumerateDeviceExtensionProperties(t->phys, NULL, &ne, ep) >= 0)
        for (uint32_t i = 0; i < ne && !has_bus; i++) has_bus = !strcmp(ep[i].extensionName, VK_EXT_PCI_BUS_INFO_EXTENSION_NAME);
    free(ep);
    VkPhysicalDevicePCIBusInfoPropertiesEXT bus = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PCI_BUS_INFO_PROPERTIES_EXT};
    VkPhysicalDeviceIDProperties id = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES, has_bus ? &bus : nullptr};
    VkPhysicalDeviceProperties2 p2 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &id};
    vkGetPhysicalDeviceProperties2(t->phys, &p2);
    VkPhysicalDeviceMemoryProperties mp;
    vkGetPhysicalDeviceMemoryProperties(t->phys, &mp);
    uint64_t vram = 0;
    for (uint32_t h = 0; h < mp.memoryHeapCount; h++)
        if (mp.memoryHeaps[h].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) vram += mp.memoryHeaps[h].size;
    perfmon_set_gpu(p2.properties.deviceName, id.deviceLUIDValid ? id.deviceLUID : NULL, has_bus ? (int)bus.pciBus : -1,
                    (float)(vram >> 20));
}

extern "C" uint64_t vk_fg_made_total(void);

// Made frames shown a second (vk_framegen.c), over the last half second or more; 0 while frame generation makes none.
// The overlay then shows the frames on screen (the game's plus the made ones) with the game's own in brackets.
static double fg_made_rate(uint64_t now) {
    static uint64_t t0, n0;
    static double rate;
    uint64_t n = vk_fg_made_total();
    if (!t0 || now - t0 > 2000000000ull) t0 = now, n0 = n, rate = 0;   // first call, or a stall: start again
    else if (now - t0 >= 500000000ull) rate = (double)(n - n0) * 1e9 / (double)(now - t0), t0 = now, n0 = n;
    return rate >= 1 ? rate : 0;
}

static void perf_tick(uint64_t now, const MenuTarget *t) {
    debug_perf_release(g_open.load(std::memory_order_relaxed) && g_tab == TAB_DEBUG && cfg_bool("DKB_DEBUG_MENU"));
    if (cfg_version() != g_perf_ver) {
        g_perf_ver = cfg_version();
        int m = perf_mode_of(cfg_value("DKB_PERF_OVERLAY"));
        if (m != g_perf_mode) {
            g_perf_last_ns = 0, g_perf_text[0] = 0;
            if (m == 2 || m == 3) perf_gpu_once(t);
            perfmon_mode(m == 4 ? 1 : m);   // the counter only needs the presents' times, as fps
        }
        g_perf_mode = m;
    }
    if (g_perf_mode != 1 && g_perf_mode != 4) return;
    uint64_t d = now - g_perf_last_ns;
    if (!g_perf_last_ns || d > 2000000000ull) {   // first frame, or a stall the window should not average in
        g_perf_win_ns = g_perf_max_ns = 0;
        g_perf_frames = 0;
    } else {
        g_perf_win_ns += d;
        g_perf_frames++;
        if (d > g_perf_max_ns) g_perf_max_ns = d;
        if (g_perf_win_ns >= 500000000ull) {
            double fps = g_perf_frames * 1e9 / g_perf_win_ns, made = fg_made_rate(now);
            if (g_perf_mode == 4) snprintf(g_perf_text, sizeof g_perf_text, "%.0f", fps + made);
            else if (made > 0) snprintf(g_perf_text, sizeof g_perf_text, menu_text(UI_PERF_LINE_FPS_FG), fps + made, fps);
            else snprintf(g_perf_text, sizeof g_perf_text, menu_text(UI_PERF_LINE_FPS), fps);
            g_perf_win_ns = g_perf_max_ns = 0;
            g_perf_frames = 0;
        }
    }
    g_perf_last_ns = now;
}

// ---- the Debug tab (DKB_DEBUG_MENU=1, for testers a developer asked): live numbers from what the runtime already
// measures (perfmon.c's snapshot, perf.c, vk_pipeline.c, kernel.c's stall watchdog), the debug switches that exist as
// environment variables or dkb.ini keys, and the bug report and log folder buttons. The numbers need the performance
// counters, so while the tab is shown they are on as in the overlay's full mode (g_dbg_forced); debug_perf_release,
// called every frame from perf_tick's caller, puts the overlay's own mode back once the tab is left or the menu closed.
static bool g_dbg_forced;

static void debug_perf_release(bool shown) {
    if (g_dbg_forced && !shown) {
        g_dbg_forced = false;
        perfmon_mode(g_perf_mode == 4 ? 1 : g_perf_mode);
    }
}

static void tab_debug(float scale, const MenuTarget &target) {
    static ActionNote log_note, report_note;
    if (!g_dbg_forced && g_perf_mode != 2 && g_perf_mode != 3) {
        g_dbg_forced = true;
        perf_gpu_once(&target);   // the device's memory size for the VRAM row
        perfmon_mode(2);
    }
    static int mods_frame = -10, mods_active = -1;
    int frame = ImGui::GetFrameCount();
    if (frame != mods_frame + 1) {   // entered the tab: the scan reads the disk, so not on every frame
        ModList l = {};
        mods_active = romfs_mods_scan(&l, 0) ? 0 : -1;   // -1: mods are off
        for (size_t i = 0; i < l.n; i++) mods_active += l.mod[i].enabled != 0;
        mods_free(&l);
    }
    mods_frame = frame;

    PerfStats s;
    perfmon_snapshot(&s);
    uint64_t draws;
    int64_t built;
    perf_debug_totals(&draws, &built);
    static uint64_t prev_draws, prev_ns;
    static double draws_per_s;
    uint64_t now = plat_now_ns();
    if (!prev_ns || now - prev_ns > 2000000000ull) prev_draws = draws, prev_ns = now, draws_per_s = 0;
    else if (now - prev_ns >= 500000000ull)
        draws_per_s = (double)(draws - prev_draws) * 1e9 / (double)(now - prev_ns), prev_draws = draws, prev_ns = now;

    opt_begin("##debug", scale);
    opt_text(UI_MENU_DBG_NOTE, true);
    opt_group(UI_MENU_DBG_GROUP_LIVE);
    char v[96];
    snprintf(v, sizeof v, menu_text(UI_MENU_OV_FPS), s.fps);
    opt_button("##dbg_fps", UI_MENU_DBG_FPS, UI_MENU_DBG_COUNTER_DESC, v);
    snprintf(v, sizeof v, menu_text(UI_MENU_OV_FRAME_MS), s.frame_ms_avg);
    opt_button("##dbg_frame", UI_MENU_DBG_FRAME, UI_MENU_DBG_COUNTER_DESC, v);
    snprintf(v, sizeof v, menu_text(UI_MENU_OV_FRAME_MS), s.replay_ms);
    opt_button("##dbg_replay", UI_MENU_DBG_REPLAY, UI_MENU_DBG_COUNTER_DESC, v);
    snprintf(v, sizeof v, "%.0f", s.fps > 0 ? draws_per_s / s.fps : 0.0);
    opt_button("##dbg_draws", UI_MENU_DBG_DRAWS, UI_MENU_DBG_COUNTER_DESC, v);
    snprintf(v, sizeof v, "%lld", (long long)built);
    opt_button("##dbg_built", UI_MENU_DBG_PIPES_BUILT, UI_MENU_DBG_PIPES_DESC, v);
    snprintf(v, sizeof v, "%u", (unsigned)vk_pipeline_inflight());
    opt_button("##dbg_queued", UI_MENU_DBG_PIPES_QUEUED, UI_MENU_DBG_COUNTER_DESC, v);
    if (s.vram_used_mb >= 0 && s.vram_total_mb > 0) snprintf(v, sizeof v, "%.0f / %.0f MiB", s.vram_used_mb, s.vram_total_mb);
    else snprintf(v, sizeof v, "%s", menu_text(UI_MENU_OV_NONE));
    opt_button("##dbg_vram", UI_MENU_OV_VRAM, UI_MENU_DBG_COUNTER_DESC, v);
    snprintf(v, sizeof v, "%u", (unsigned)kern_stall_count());
    opt_button("##dbg_stalls", UI_MENU_DBG_STALLS, UI_MENU_DBG_STALLS_DESC, v);
    opt_button("##dbg_profile", UI_MENU_DBG_PROFILE, UI_MENU_DBG_COUNTER_DESC, cfg_device_profile());
    if (mods_active >= 0) snprintf(v, sizeof v, "%d", mods_active);
    else snprintf(v, sizeof v, "%s", menu_text(UI_MENU_OFF));
    opt_button("##dbg_mods", UI_MENU_DBG_MODS, UI_MENU_DBG_COUNTER_DESC, v);
    snprintf(v, sizeof v, "%s (%s)", rt_game_display, rt_game_target);
    opt_button("##dbg_build", UI_MENU_DBG_BUILD, UI_MENU_DBG_COUNTER_DESC, v);

    opt_group(UI_MENU_DBG_GROUP_SWITCHES);
    static const UiTextId vsf[] = {UI_MENU_OFF, UI_MENU_ON, UI_MENU_DBG_FIX_VS_FAULT_ALL};   // 0|1|all
    opt_choice("DKB_FIX_VS_FAULT", UI_MENU_DBG_FIX_VS_FAULT, vsf, 3, UI_MENU_DBG_FIX_VS_FAULT_DESC);
    if (!validation_layer_present() && !cfg_bool("DKB_VK_VALIDATION")) opt_disable_next(UI_MENU_VK_VALIDATION_MISSING);
    opt_toggle("DKB_VK_VALIDATION", UI_MENU_VK_VALIDATION, UI_MENU_VK_VALIDATION_DESC);
    opt_slider("DKB_STALL_DUMP", UI_MENU_DBG_STALL_DUMP, 0, 60, UI_MENU_DBG_STALL_DUMP_DESC, 1, "%.0f s");
    row_set_or_not("DKB_TRACE", UI_MENU_TRACE, UI_MENU_TRACE_DESC, "perf");
    opt_toggle("DKB_FLIGHT", UI_MENU_FLIGHT, UI_MENU_FLIGHT_DESC);

    opt_group(UI_MENU_DBG_GROUP_ACTIONS);
    if (opt_button("##dbg_report", UI_MENU_SAVE_REPORT, UI_MENU_SAVE_REPORT_DESC,
                   action_value(report_note, UI_MENU_SAVE_REPORT_DONE))) {
        char zip[600], dir[600];
        bool ok = report_save(zip, sizeof zip);
        if (ok) {
            snprintf(dir, sizeof dir, "%s", zip);
            char *sl = strrchr(dir, '/');
            if (sl) *sl = 0;
            ok = open_folder(dir);
        }
        action_done(report_note, ok);
    }
    if (opt_button("##dbg_log", UI_MENU_OPEN_LOG, UI_MENU_OPEN_LOG_DESC, action_value(log_note, UI_MENU_OPEN_LOG))) {
        char dir[512];
        bool ok = sysinfo_log_folder(dir, sizeof dir) && open_folder(dir);
        if (!ok) action_done(log_note, false);
    }
    opt_end();
}

// The panel keeps its width while the numbers change: every column is as wide as the widest text it can show, measured
// on samples of 8s (Roboto's digits share one width), and the numbers are right-aligned in it.
struct PerfCol { UiTextId fmt; float sample; };

static float perf_text_w(UiTextId fmt, float v) {
    char b[64];
    snprintf(b, sizeof b, menu_text(fmt), v);
    return ImGui::CalcTextSize(b).x;
}

// A fixed column as wide as the widest of the formats (with their samples) and labels given.
static void perf_column(const char *id, const PerfCol *cols, int n, const UiTextId *labels = nullptr, int nl = 0,
                        float min_w = 0) {
    float w = fmaxf(min_w, ImGui::CalcTextSize(menu_text(UI_MENU_OV_NONE)).x);
    for (int i = 0; i < n; i++) w = fmaxf(w, perf_text_w(cols[i].fmt, cols[i].sample));
    for (int i = 0; i < nl; i++) w = fmaxf(w, ImGui::CalcTextSize(menu_text(labels[i])).x);
    ImGui::TableSetupColumn(id, ImGuiTableColumnFlags_WidthFixed, w);
}

static void perf_right(const char *s, bool dim) {
    float pad = ImGui::GetContentRegionAvail().x - ImGui::CalcTextSize(s).x;
    if (pad > 0) ImGui::SetCursorPosX(ImGui::GetCursorPosX() + pad);
    if (dim) ImGui::TextDisabled("%s", s);
    else ImGui::TextUnformatted(s);
}

// One cell of the full panel's table: fmt (a catalog format, one number) with v, or "-" when the machine gives none.
static void perf_cell(UiTextId fmt, float v) {
    ImGui::TableNextColumn();
    if (v < 0) return perf_right(menu_text(UI_MENU_OV_NONE), true);
    char b[64];
    snprintf(b, sizeof b, menu_text(fmt), v);
    perf_right(b, false);
}

static void perf_label(UiTextId label, const ImVec4 &c) {
    ImGui::TableNextColumn();
    ImGui::TextColored(c, "%s", menu_text(label));
}

static float perf_gb(float mb) { return mb < 0 ? -1 : mb / 1024; }

// The picture lines: the window, the game image the present shows and the 3D scene it holds (resolution.c), how the
// present scales the image to the window (vk_present.c, the last present), the frame limit and the presentation mode
// in use.
static void perf_picture(const MenuTarget *t, const ImVec4 &c) {
    unsigned out[2], scene[2];
    int have = res_sizes(out, scene);
    char v[6][64];
    snprintf(v[0], sizeof v[0], menu_text(UI_MENU_OV_FMT_SIZE), t->width, t->height);
    snprintf(v[1], sizeof v[1], menu_text(UI_MENU_OV_FMT_SIZE), (unsigned)t->image_w, (unsigned)t->image_h);
    if (!have) snprintf(v[2], sizeof v[2], "%s", menu_text(UI_MENU_OV_NO_UPSCALER));   // Bananza, no upscaler dispatch lately
    else if (!rt_game_version)
        snprintf(v[2], sizeof v[2], menu_text(UI_MENU_OV_FMT_UPSCALE), scene[0], scene[1], out[0], out[1]);
    else snprintf(v[2], sizeof v[2], menu_text(UI_MENU_OV_FMT_SCENE), scene[0], scene[1], scene[0] * 100.0 / out[0]);
    if (t->scaler >= 2) {   // FSR 1 or the scaling pass: the filter's name and the slider
        static const UiTextId filters[] = {UI_MENU_FILTER_FSR1, UI_MENU_FILTER_LINEAR, UI_MENU_FILTER_CATMULL_ROM,
                                           UI_MENU_FILTER_LANCZOS};
        int s = cfg_int("DKB_SHARPNESS");
        snprintf(v[3], sizeof v[3], menu_text(UI_MENU_OV_FMT_SHARP), menu_text(filters[ImClamp(t->scaler - 2, 0, 3)]),
                 s < 0 ? 0 : s > 100 ? 100 : s);
    } else {
        snprintf(v[3], sizeof v[3], "%s", menu_text(t->scaler ? UI_MENU_OV_SCALE_BILINEAR : UI_MENU_OV_SCALE_NONE));
    }
    if (!rt_game_version && !frame_step_realtime()) {
        snprintf(v[4], sizeof v[4], "%s", menu_text(UI_MENU_OV_GAME_TIMING));
    } else {
        double hz = frame_step_limit_hz();
        if (hz > 0) snprintf(v[4], sizeof v[4], menu_text(UI_MENU_OV_FPS), hz);
        else snprintf(v[4], sizeof v[4], "%s", menu_text(UI_MENU_OV_NONE));
    }
    const char *pm = present_name(gfx_window_present_mode());
    snprintf(v[5], sizeof v[5], "%s", pm ? pm : menu_text(UI_MENU_OV_NONE));
    static const UiTextId labels[6] = {UI_MENU_OV_WINDOW, UI_MENU_OV_OUTPUT, UI_MENU_OV_SCENE,
                                       UI_MENU_OV_SCALING, UI_MENU_OV_LIMIT, UI_MENU_OV_PRESENT};
    if (!ImGui::BeginTable("##perfp", 2, ImGuiTableFlags_SizingFixedFit)) return;
    float vw = 0;
    for (auto &s : v) vw = fmaxf(vw, ImGui::CalcTextSize(s).x);
    ImGui::TableSetupColumn("##p0", ImGuiTableColumnFlags_WidthStretch);
    ImGui::TableSetupColumn("##p1", ImGuiTableColumnFlags_WidthFixed, vw);
    for (int i = 0; i < 6; i++) {
        perf_label(labels[i], c);
        ImGui::TableNextColumn();
        perf_right(v[i], false);
    }
    ImGui::EndTable();
}

// The Breakdown's colours, bottom to top (perfmon.h PERF_PART_*): blue the game's work and the frame prep, warm colours
// the waits on the renderer's own work, red the GPU, grey the present and the frame limit.
static const ImU32 perf_part_col[PERF_PARTS] = {
    IM_COL32(46, 150, 204, 255),  IM_COL32(120, 190, 240, 255), IM_COL32(237, 194, 84, 255), IM_COL32(242, 140, 51, 255),
    IM_COL32(178, 115, 217, 255), IM_COL32(230, 77, 77, 255),   IM_COL32(150, 150, 150, 255), IM_COL32(95, 95, 95, 255)};
static const UiTextId perf_part_label[PERF_PARTS] = {UI_MENU_OV_PART_GAME, UI_MENU_OV_REPLAY,    UI_MENU_OV_SHADER_WAIT,
                                                     UI_MENU_OV_PIPE_WAIT, UI_MENU_OV_PART_TEX,  UI_MENU_OV_PART_FENCE,
                                                     UI_MENU_OV_PART_PRESENT, UI_MENU_OV_PART_PACE};

// Each frame of the history a column of its parts, stacked from the bottom, and the frame time as a line over them; as
// wide as the panel, which it does not widen (as PlotLines in perf_full_draw)
static void perf_breakdown_graph(const PerfStats &s, float top, float height) {
    ImGuiWindow *win = ImGui::GetCurrentWindow();
    const float max_x = win->DC.CursorMaxPos.x;
    const ImVec2 p = ImGui::GetCursorScreenPos();
    const float w = ImGui::GetContentRegionAvail().x;
    ImGui::Dummy(ImVec2(w, height));
    win->DC.CursorMaxPos.x = max_x;
    ImDrawList *dl = ImGui::GetWindowDrawList();
    dl->AddRectFilled(p, ImVec2(p.x + w, p.y + height), IM_COL32(0, 0, 0, 90));
    const float cw = w / PERF_HISTORY, bottom = p.y + height;
    for (int i = 0; i < PERF_HISTORY; i++) {
        const float x0 = p.x + i * cw, x1 = x0 + cw;
        float y = bottom;
        for (int k = 0; k < PERF_PARTS && y > p.y; k++) {
            const float hh = s.frame_part[i][k] / top * height;
            if (hh <= 0) continue;
            const float y1 = y - hh > p.y ? y - hh : p.y;
            dl->AddRectFilled(ImVec2(x0, y1), ImVec2(x1, y), perf_part_col[k]);
            y = y1;
        }
    }
    for (int i = 1; i < PERF_HISTORY; i++) {
        if (s.frame_ms[i - 1] <= 0 || s.frame_ms[i] <= 0) continue;
        const float ya = bottom - (s.frame_ms[i - 1] < top ? s.frame_ms[i - 1] : top) / top * height;
        const float yb = bottom - (s.frame_ms[i] < top ? s.frame_ms[i] : top) / top * height;
        dl->AddLine(ImVec2(p.x + (i - 0.5f) * cw, ya), ImVec2(p.x + (i + 0.5f) * cw, yb), IM_COL32(140, 212, 79, 255));
    }
}

static void perf_full_draw(const MenuTarget *t, float scale) {
    float w = (float)t->width;
    PerfStats s;
    perfmon_snapshot(&s);
    ImGui::SetNextWindowPos(ImVec2(w - 12 * scale, 12 * scale), ImGuiCond_Always, ImVec2(1, 0));
    ImGui::SetNextWindowBgAlpha(0.6f);
    ImGui::Begin("##perf", nullptr, ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_AlwaysAutoResize |
                                        ImGuiWindowFlags_NoInputs | ImGuiWindowFlags_NoNav |
                                        ImGuiWindowFlags_NoFocusOnAppearing | ImGuiWindowFlags_NoSavedSettings);
    // under the menu while it is open (the settings stay readable), else over everything
    if (g_open.load(std::memory_order_relaxed)) ImGui::BringWindowToDisplayBack(ImGui::GetCurrentWindow());
    else ImGui::BringWindowToDisplayFront(ImGui::GetCurrentWindow());
    ImGui::SetWindowFontScale(0.72f);
    const ImVec4 gpu_c(0.55f, 0.83f, 0.31f, 1), cpu_c(0.18f, 0.59f, 0.80f, 1), ram_c(0.80f, 0.45f, 0.70f, 1),
        fps_c(0.95f, 0.95f, 0.95f, 1), wait_c(0.93f, 0.76f, 0.33f, 1), pic_c(0.62f, 0.70f, 0.95f, 1);
    if (ImGui::BeginTable("##perft", 4, ImGuiTableFlags_SizingFixedFit)) {
        static const UiTextId labels[] = {UI_MENU_OV_GPU, UI_MENU_OV_VRAM, UI_MENU_OV_CPU, UI_MENU_OV_RAM};
        static const PerfCol c0[] = {{UI_MENU_OV_FPS, 888}};
        static const PerfCol c1[] = {{UI_MENU_OV_FMT_PCT, 100}, {UI_MENU_OV_FMT_GB, 888.8f}, {UI_MENU_OV_FRAME_MS, 888.8f}};
        static const PerfCol c2[] = {{UI_MENU_OV_FMT_TEMP, 188}, {UI_MENU_OV_FMT_GB_OF, 888.8f}, {UI_MENU_OV_MAX_MS, 8888.8f}};
        static const PerfCol c3[] = {{UI_MENU_OV_FMT_POWER, 888}, {UI_MENU_OV_FMT_MHZ, 8888}, {UI_MENU_OV_GAME_PCT, 100},
                                     {UI_MENU_OV_GAME_GB, 888.8f}};
        char fgb[64];   // the frame row with frame generation: "888 (888) FG", two numbers, so measured here
        snprintf(fgb, sizeof fgb, menu_text(UI_MENU_OV_FPS_FG), 888.0, 888.0);
        const double made = fg_made_rate(plat_now_ns());
        perf_column("##c0", c0, 1, labels, 4, made > 0 ? ImGui::CalcTextSize(fgb).x : 0);
        perf_column("##c1", c1, 3);
        perf_column("##c2", c2, 3);
        perf_column("##c3", c3, 4);
        perf_label(UI_MENU_OV_GPU, gpu_c);
        perf_cell(UI_MENU_OV_FMT_PCT, s.gpu_pct);
        perf_cell(UI_MENU_OV_FMT_TEMP, s.gpu_temp_c);
        perf_cell(UI_MENU_OV_FMT_POWER, s.gpu_power_w);
        perf_label(UI_MENU_OV_VRAM, gpu_c);
        perf_cell(UI_MENU_OV_FMT_GB, perf_gb(s.vram_used_mb));
        perf_cell(UI_MENU_OV_FMT_GB_OF, perf_gb(s.vram_total_mb));
        perf_cell(UI_MENU_OV_FMT_MHZ, s.gpu_clock_mhz);
        perf_label(UI_MENU_OV_CPU, cpu_c);
        perf_cell(UI_MENU_OV_FMT_PCT, s.cpu_total_pct);
        perf_cell(UI_MENU_OV_FMT_TEMP, s.cpu_temp_c);
        perf_cell(UI_MENU_OV_GAME_PCT, s.cpu_game_pct);
        perf_label(UI_MENU_OV_RAM, ram_c);
        perf_cell(UI_MENU_OV_FMT_GB, perf_gb(s.ram_used_mb));
        perf_cell(UI_MENU_OV_FMT_GB_OF, perf_gb(s.ram_total_mb));
        perf_cell(UI_MENU_OV_GAME_GB, perf_gb(s.ram_game_mb));
        ImGui::TableNextColumn();   // the frame row: no label, the rate in its place
        char b[64];
        if (made > 0) snprintf(b, sizeof b, menu_text(UI_MENU_OV_FPS_FG), s.fps + made, (double)s.fps);
        else snprintf(b, sizeof b, menu_text(UI_MENU_OV_FPS), s.fps);
        ImGui::TextColored(fps_c, "%s", b);
        perf_cell(UI_MENU_OV_FRAME_MS, s.frame_ms_avg);
        perf_cell(UI_MENU_OV_MAX_MS, s.frame_ms_max);
        ImGui::EndTable();
    }
    float top = s.frame_ms_max > 50 ? s.frame_ms_max : 50;
    // as wide as the panel the tables size; the plot does not count toward that width, so the panel can still shrink
    ImGuiWindow *win = ImGui::GetCurrentWindow();
    float max_x = win->DC.CursorMaxPos.x;
    if (g_perf_mode == 3) perf_breakdown_graph(s, top, 64 * scale);
    else ImGui::PlotLines("##ft", s.frame_ms, PERF_HISTORY, 0, nullptr, 0, top, ImVec2(-FLT_MIN, 48 * scale));
    win->DC.CursorMaxPos.x = max_x;
    // Breakdown: the parts' means over the last second, each label in its colour, under the graph
    if (g_perf_mode == 3 && ImGui::BeginTable("##perfb", 2, ImGuiTableFlags_SizingFixedFit)) {
        static const PerfCol c1[] = {{UI_MENU_OV_FMT_MS, 888.88f}};
        ImGui::TableSetupColumn("##b0", ImGuiTableColumnFlags_WidthStretch);
        perf_column("##b1", c1, 1);
        for (int k = PERF_PARTS - 1; k >= 0; k--) {   // the legend in the graph's order, top first
            perf_label(perf_part_label[k], ImGui::ColorConvertU32ToFloat4(perf_part_col[k]));
            perf_cell(UI_MENU_OV_FMT_MS, s.part_ms[k]);
        }
        perf_label(UI_MENU_OV_GPU_TIME, gpu_c);
        perf_cell(UI_MENU_OV_FMT_MS, s.gpu_ms);
        ImGui::EndTable();
    }
    // per frame, averaged over the last half second; the labels' column stretches, so the numbers end at the panel's
    // right edge, and the table still asks for no more than its widest label and number
    if (g_perf_mode == 2 && ImGui::BeginTable("##perfw", 2, ImGuiTableFlags_SizingFixedFit)) {
        static const PerfCol c1[] = {{UI_MENU_OV_FMT_MS, 888.88f}, {UI_MENU_OV_PER_FRAME, 888.8f}};
        ImGui::TableSetupColumn("##w0", ImGuiTableColumnFlags_WidthStretch);
        perf_column("##w1", c1, 2);
        perf_label(UI_MENU_OV_REPLAY, wait_c);
        perf_cell(UI_MENU_OV_FMT_MS, s.replay_ms);
        perf_label(UI_MENU_OV_GPU_TIME, wait_c);
        perf_cell(UI_MENU_OV_FMT_MS, s.gpu_ms);
        perf_label(UI_MENU_OV_PIPE_WAIT, wait_c);
        perf_cell(UI_MENU_OV_FMT_MS, s.pipe_wait_ms);
        perf_label(UI_MENU_OV_SHADER_WAIT, wait_c);
        perf_cell(UI_MENU_OV_FMT_MS, s.xlate_ms);
        perf_label(UI_MENU_OV_TEX_UPLOADS, wait_c);
        perf_cell(UI_MENU_OV_PER_FRAME, s.tex_uploads);
        ImGui::EndTable();
    }
    perf_picture(t, pic_c);
    if (s.gpu_name[0]) ImGui::TextDisabled("%s", s.gpu_name);
    if (s.cpu_name[0]) ImGui::TextDisabled("%s", s.cpu_name);
    ImGui::End();
}

static void perf_draw(const MenuTarget *t, float scale) {
    if (g_perf_mode == 2 || g_perf_mode == 3) return perf_full_draw(t, scale);
    float w = (float)t->width;
    if (!g_perf_mode || !g_perf_text[0]) return;
    // with the menu open: under its window, over the dimming layout_menu drew before
    ImDrawList *dl = g_open.load(std::memory_order_relaxed) ? ImGui::GetBackgroundDrawList() : ImGui::GetForegroundDrawList();
    if (g_perf_mode == 4) return perf_counter_draw(dl, scale, w, g_perf_text, menu_text(UI_PERF_FPS_LABEL));
    ImVec2 sz = ImGui::CalcTextSize(g_perf_text);
    float pad = 6 * scale;
    ImVec2 p(w - 12 * scale - sz.x - pad * 2, 12 * scale);   // the top right corner: the game's HUD leaves it empty
    dl->AddRectFilled(p, ImVec2(p.x + sz.x + pad * 2, p.y + sz.y + pad * 2), IM_COL32(0, 0, 0, 150), 4 * scale);
    dl->AddText(ImVec2(p.x + pad, p.y + pad), IM_COL32(255, 255, 255, 235), g_perf_text);
}

// The start-up hint (DKB_MENU_HINT): opacity 0..1 for this frame. It shows for 15 seconds from the first frame after the
// start-up screen (vk_splash.c), which the menu cannot open over, fading out over the last second, and never again once
// the menu has been opened (change_open) or the time is up. When the setup tools that started the game are another
// version than this build (rt_stale_tools), the hint is the stale-build notice instead: 30 seconds, shown even with
// DKB_MENU_HINT off, and opening the menu does not end it.
static float hint_alpha(uint64_t now_ns) {
    static uint64_t t0;
    bool stale = rt_stale_tools() != NULL;
    if (vk_splash_up() || (stale ? g_stale_gone.load(std::memory_order_relaxed) : (g_hint_gone.load(std::memory_order_relaxed) || !cfg_bool("DKB_MENU_HINT")))) return 0;
    if (!t0) t0 = now_ns;
    double s = (now_ns - t0) / 1e9, len = stale ? 30 : 15;
    if (s >= len) {
        (stale ? g_stale_gone : g_hint_gone).store(1);
        return 0;
    }
    return s > len - 1 ? (float)(len - s) : 1.0f;
}

// A small box at the top left, the one corner the start-up notice and the title screen leave empty: the autosave icon
// takes the bottom left, the title screen's Options prompt the bottom right and the performance overlay the top right
// (perf_draw).
static void hint_draw(float alpha, float scale) {
    static char stale_text[256];
    const char *text = menu_text(UI_MENU_HINT_TEXT);
    if (const char *tools = rt_stale_tools()) {
        snprintf(stale_text, sizeof stale_text, menu_text(UI_MENU_STALE_BUILD), rt_port_version, tools);
        text = stale_text;
    }
    ImDrawList *dl = ImGui::GetForegroundDrawList();
    ImVec2 sz = ImGui::CalcTextSize(text);
    float pad = 6 * scale;
    ImVec2 p(12 * scale, 12 * scale);
    dl->AddRectFilled(p, ImVec2(p.x + sz.x + pad * 2, p.y + sz.y + pad * 2), IM_COL32(0, 0, 0, (int)(150 * alpha)), 4 * scale);
    dl->AddText(ImVec2(p.x + pad, p.y + pad), IM_COL32(255, 255, 255, (int)(235 * alpha)), text);
}

extern "C" int menu_overlay_frame(uint64_t frame, const MenuTarget *t, const char **shot) {
    *shot = NULL;
    if (!g_test.parsed) test_parse();
    if (g_test.next_set < g_test.n_sets && frame >= g_test.sets[g_test.next_set].frame) test_apply_sets(frame);
    if (g_perf_save.exchange(0)) cfg_save();
    perf_tick(plat_now_ns(), t);
    bool open = g_open.load(std::memory_order_relaxed);
    float hint = open ? 0.0f : hint_alpha(plat_now_ns());
    if (!open) {
        if (g_save_pending) g_save_pending = opt_save_tick(1);   // closed: the last change goes to dkb.ini now
        if (g_test.at && !g_test.opened && frame >= g_test.at) {
            g_test.opened = frame;
            g_test.page = 0;
            g_tab_request = 0;
            set_open(1);
            open = true;
        } else if (!g_perf_mode && hint <= 0) {
            return 0;
        }
    }
    if (g_failed_flag()) {
        set_open(0);
        return 0;
    }
    uint64_t t0 = plat_now_ns();
    if (!g_ctx_ok) make_context();
    float scale = menu_scale(t->height);
    if (!vk_up(t) || (g_font_scale != scale && !fonts_up(scale))) {
        rt_log("menu: Dear ImGui Vulkan back end set-up failed; the menu stays closed");
        g_failed.store(1);
        set_open(0);
        return 0;
    }
    int dk = strcmp(cfg_value("DKB_MENU_THEME"), "classic") != 0;   // live: the next frame has the new look
    if (dk != g_theme) {
        style_init(g_base_style, dk);
        opt_theme(dk);
        g_theme = dk;
        g_style_scale = 0;
    }
    if (g_style_scale != scale) {
        ImGui::GetStyle() = g_base_style;
        ImGui::GetStyle().ScaleAllSizes(scale);
        g_style_scale = scale;
    }
    list_gpus(t->instance);
    ImGuiIO &io = ImGui::GetIO();
    int reset = g_reset.exchange(0);
    if (reset) {
        io.ClearInputKeys();
        io.ClearInputMouse();
        g_last_ns = 0;
        g_focus_page = g_tab_request >= 0 ? g_tab_request : g_tab;   // opening: the first row has the cursor
        if (GImGui->OpenPopupStack.Size) ImGui::ClosePopupToLevel(0, false);   // a confirmation left open on closing
        g_modal = false;
    }
    io.DisplaySize = ImVec2((float)t->width, (float)t->height);
    double dt = g_last_ns ? (t0 - g_last_ns) / 1e9 : 1 / 60.0;
    io.DeltaTime = (float)(dt < 1e-4 ? 1e-4 : dt > 0.1 ? 0.1 : dt);
    g_last_ns = t0;
    if (!open) {   // the overlay alone: no input reaches ImGui
    } else if (g_test.page < 0) {
        drain_events(io);
        pad_events(io, reset);
    } else {   // the test hook's pages: the user's input in a background test window must not change settings
        plat_mutex_lock(&ev_lock);
        ev_n = 0;
        plat_mutex_unlock(&ev_lock);
    }
    ImGui_ImplVulkan_NewFrame();
    // NewFrame can dismiss a dropdown on Escape/B. That press belongs to the dropdown, not to the menu.
    bool had_popup = ImGui::IsPopupOpen(nullptr, ImGuiPopupFlags_AnyPopupId | ImGuiPopupFlags_AnyPopupLevel);
    ImGui::NewFrame();
    if (open) layout_menu(*t, scale, had_popup);
    perf_draw(t, scale);
    if (hint > 0 && !g_open.load(std::memory_order_relaxed)) hint_draw(hint, scale);
    ImGui::Render();
    if (open) g_save_pending = opt_save_tick(0);
    g_cost_ns += plat_now_ns() - t0;
    if (g_test.page >= 0 && frame >= g_test.opened + g_test.per_page * (uint64_t)(g_test.page + 1)) {
        static char path[512];   // this frame's image goes to a file; then the next tab, or the menu closes
        const char *dir = cfg_get("DKB_MENU_TEST_DIR");
        snprintf(path, sizeof path, "%s/menu-test-%llu-%d.png", dir ? dir : ".", (unsigned long long)frame, g_test.page);
        *shot = path;
        if (++g_test.page == tab_count()) {
            g_test.page = -1;
            set_open(0);   // the next frame lays out nothing
        } else {
            g_tab_request = g_test.page;
        }
    }
    return ImGui::GetDrawData()->TotalVtxCount > 0;
}

extern "C" void menu_overlay_draw(VkCommandBuffer cb) {
    uint64_t t0 = plat_now_ns();
    ImGui_ImplVulkan_RenderDrawData(ImGui::GetDrawData(), cb);
    g_cost_ns += plat_now_ns() - t0;
    if (++g_cost_frames == 600) {
        rt_log("menu: %.3f ms CPU per open frame (layout and recording, mean of 600)", g_cost_ns / 600 / 1e6);
        g_cost_ns = g_cost_frames = 0;
    }
}
