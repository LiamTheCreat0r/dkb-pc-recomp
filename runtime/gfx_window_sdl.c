// The SDL3 back end of the window (gfx_wsys.h), for hosts without Win32: the window on a thread of its own that also
// runs SDL's event loop, F11 fullscreen (borderless, the desktop's mode), the settings DKB_WINDOW_SIZE and
// DKB_FULLSCREEN, the display's refresh rate, focus, the Vulkan surface or (macOS, DKB_GPU=metal) the Metal view and
// its CAMetalLayer. The swapchain or drawable and the present are the back end's (vk_present.c, mtl_present.m). Keyboard and mouse events go to input_sdl.c and to the menu (ui/menu_sdl.cpp).
//
// SDL wants its video calls on the thread that initialised video, so this thread does them all: the others hand it
// work through run_on_window (a user event and a wait) or post a user event. Video is initialised before the window
// exists: the Vulkan instance asks for SDL's surface extensions first (gfx_window_vk_extensions), the window comes with
// gfx_window_start (wsys_open).
//
// DKB_WINDOW_SIZE is in pixels. SDL_GetWindowPixelDensity converts between pixels and the units SDL_SetWindowSize
// and mouse positions use. input_sdl.c and the menu convert mouse positions back through gfx_window_sdl_density.
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#if defined(__APPLE__)
#include <pthread.h>   // pthread_main_np: SDL's video calls belong on the process's main thread
#endif

#include <SDL3/SDL.h>
#include <SDL3/SDL_vulkan.h>
#ifdef __APPLE__
#include <SDL3/SDL_metal.h>
#endif

#include "cfg.h"
#include "gfx.h"
#include "gfx_wsys.h"
#include "input.h"
#include "input_sdl.h"
#include "ui/menu.h"
#include "vk.h"
#include "platform/platform.h"

static SDL_Window *g_win;
static uint32_t g_ev_base;               // SDL_RegisterEvents: the user events below
enum { EV_RUN, EV_SETTINGS, EV_CLOSE, EV_TOGGLE_FULLSCREEN, EV_STEP_ASIDE, EV_COUNT };
static PlatEvent g_video_ready = {.m = PLAT_MUTEX_INIT, .c = PLAT_COND_INIT, .manual = 1};   // SDL video is up
static int g_video_ok;
static PlatOnce g_thread_once = PLAT_ONCE_INIT;
static uint32_t g_window_tid;            // the window thread, which runs the video calls
static volatile int32_t g_density_milli = 1000;   // pixels per window unit, x1000

// DKB_HEADLESS=1: no window and no event loop: the renderer draws to offscreen images (frame capture, scripted
// runs). SDL's video driver is not started: there is no window to show and no event loop to run.
static int headless_on(void) { return cfg_get("DKB_HEADLESS") != NULL; }

// ---- work on the window thread
typedef struct {
    void (*fn)(void *arg);
    void *arg;
    PlatEvent done;
} RunReq;

static void run_on_window(void (*fn)(void *arg), void *arg) {
    if (plat_thread_id() == g_window_tid) {
        fn(arg);
        return;
    }
    RunReq r = {fn, arg};
    plat_event_init(&r.done, 1, 0);
    SDL_Event e = {.user = {.type = g_ev_base + EV_RUN, .data1 = &r}};
    if (!SDL_PushEvent(&e)) rt_fatal("gfx: cannot reach the window thread (%s)", SDL_GetError());
    plat_event_wait(&r.done);
}

static void post(int ev) {
    SDL_Event e = {.user = {.type = g_ev_base + (uint32_t)ev}};
    SDL_PushEvent(&e);
}

double gfx_window_sdl_density(void) { return __atomic_load_n(&g_density_milli, __ATOMIC_RELAXED) / 1000.0; }

SDL_Window *gfx_window_sdl(void) { return g_win; }

// ---- settings: size and fullscreen
static char g_applied_size[32];
static int g_applied_mode;

static void note_applied(void) {
    snprintf(g_applied_size, sizeof g_applied_size, "%s", cfg_value("DKB_WINDOW_SIZE"));
    g_applied_mode = gfx_cfg_window_mode();
}

static int is_fullscreen(void) { return (SDL_GetWindowFlags(g_win) & SDL_WINDOW_FULLSCREEN) != 0; }

// The display scale as a DPI, 96 at 100% (the menu's text size floor); 96 before the window exists.
unsigned gfx_window_dpi(void) {
    float scale = g_win ? SDL_GetWindowDisplayScale(g_win) : 0;
    return scale > 0 ? (unsigned)(scale * 96 + 0.5f) : 96;
}

// The window's size in its units for w x h pixels.
static void set_pixel_size(int w, int h) {
    float density = SDL_GetWindowPixelDensity(g_win);
    if (!(density > 0)) density = 1;
    SDL_SetWindowSize(g_win, (int)(w / density + 0.5f), (int)(h / density + 0.5f));
}

// Window mode 0 windowed, 1 borderless (the desktop's mode, over the display), 2 fullscreen (the display's current
// size at its highest refresh rate; a null mode is the desktop's).
static int last_fs = 1;   // the full-screen mode F11 returns to: the last one chosen anywhere

static void set_mode(int mode) {
    if (mode) last_fs = mode;
    input_cursor_suspend(1);
    if (mode == 0) {
        if (is_fullscreen()) SDL_SetWindowFullscreen(g_win, false);
    } else {
        const SDL_DisplayMode *best = NULL;
        int n = 0;
        SDL_DisplayID d = SDL_GetDisplayForWindow(g_win);
        SDL_DisplayMode **modes = mode == 2 ? SDL_GetFullscreenDisplayModes(d, &n) : NULL;
        const SDL_DisplayMode *cur = modes ? SDL_GetDesktopDisplayMode(d) : NULL;
        for (int i = 0; cur && i < n; i++)
            if (modes[i]->w == cur->w && modes[i]->h == cur->h && (!best || modes[i]->refresh_rate > best->refresh_rate))
                best = modes[i];
        static int warned;
        if (mode == 2 && !best && !warned) {
            warned = 1;
            rt_log("gfx: no matching display mode for fullscreen; using borderless");
        }
        SDL_SetWindowFullscreenMode(g_win, best);
        if (!is_fullscreen()) SDL_SetWindowFullscreen(g_win, true);
        SDL_free(modes);
    }
    SDL_SyncWindow(g_win);
    input_cursor_suspend(0);
}

// Window thread: the window takes the size and mode of the settings when they changed. A window resized by hand keeps
// its size when another setting changes.
static void apply_settings(void) {
    int size_changed = strcmp(cfg_value("DKB_WINDOW_SIZE"), g_applied_size) != 0, mode = gfx_cfg_window_mode();
    int mode_changed = mode != g_applied_mode;
    note_applied();
    if (size_changed) {
        int w, h;
        gfx_cfg_window_size(&w, &h);
        if (is_fullscreen()) SDL_SetWindowFullscreen(g_win, false);
        set_pixel_size(w, h);
    }
    if (size_changed || mode_changed) set_mode(mode);
}

void gfx_window_apply_settings(void) {
    if (g_win) post(EV_SETTINGS);
}

void gfx_window_toggle_fullscreen(void) {
    if (g_win) post(EV_TOGGLE_FULLSCREEN);
}

void gfx_window_step_aside(void) {
    if (g_win) post(EV_STEP_ASIDE);
}

void gfx_window_request_close(void) {
    if (g_win) post(EV_CLOSE);
}

// ---- the display's refresh rate and size
static void refresh_rate_update(void) {
    const SDL_DisplayMode *m = SDL_GetCurrentDisplayMode(SDL_GetDisplayForWindow(g_win));
    double hz = 0;
    if (m && m->refresh_rate_denominator) hz = (double)m->refresh_rate_numerator / m->refresh_rate_denominator;
    else if (m) hz = m->refresh_rate;
    gfx_window_set_refresh(hz);
}

int gfx_window_monitor_size(int *w, int *h) {
    if (!g_win) return 0;
    const SDL_DisplayMode *m = SDL_GetCurrentDisplayMode(SDL_GetDisplayForWindow(g_win));
    if (!m) return 0;
    *w = (int)(m->w * m->pixel_density + 0.5f);
    *h = (int)(m->h * m->pixel_density + 0.5f);
    return 1;
}

static void density_update(void) {
    float d = SDL_GetWindowPixelDensity(g_win);
    __atomic_store_n(&g_density_milli, (int32_t)((d > 0 ? d : 1) * 1000 + 0.5f), __ATOMIC_RELAXED);
}


static void toggle_window_mode(void) {
    // the real window decides, so a mode forced by the environment cannot stick F11
    int cur = is_fullscreen() ? (g_applied_mode ? g_applied_mode : 1) : 0, mode = cur ? 0 : last_fs;
    set_mode(mode);
    // the menu shows these; the next start keeps them
    cfg_set("DKB_WINDOW_MODE", mode == 2 ? "fullscreen" : mode == 1 ? "borderless" : "windowed");
    cfg_set("DKB_FULLSCREEN", mode ? "1" : "0");
    cfg_save();
    note_applied();
}

// ---- the window thread
static void handle(const SDL_Event *e) {
    if (e->type == g_ev_base + EV_RUN) {
        RunReq *r = e->user.data1;
        r->fn(r->arg);
        plat_event_set(&r->done);
        return;
    }
    if (e->type == g_ev_base + EV_SETTINGS) {
        if (g_win) apply_settings();
        return;
    }
    if (e->type == g_ev_base + EV_TOGGLE_FULLSCREEN) {
        if (g_win) toggle_window_mode();
        return;
    }
    if (e->type == g_ev_base + EV_STEP_ASIDE) {
        if (g_win && is_fullscreen()) SDL_MinimizeWindow(g_win);
        return;
    }
    if (e->type == g_ev_base + EV_CLOSE) gfx_window_closed();
    if (!g_win) return;
    input_sdl_event(e);
    menu_sdl_event(e);
    switch (e->type) {
    case SDL_EVENT_KEY_DOWN:
        if (e->key.scancode == SDL_SCANCODE_F9 && !e->key.repeat) gfx_backend()->dump_request();   // DKB_DUMP=key
        if (e->key.scancode == SDL_SCANCODE_F11 && !e->key.repeat) {
            toggle_window_mode();
        }
        break;
    case SDL_EVENT_WINDOW_PIXEL_SIZE_CHANGED:
    case SDL_EVENT_WINDOW_RESIZED:
    case SDL_EVENT_WINDOW_RESTORED:
        density_update();
        gfx_window_mark_dirty();
        break;
    case SDL_EVENT_WINDOW_DISPLAY_CHANGED:
    case SDL_EVENT_WINDOW_DISPLAY_SCALE_CHANGED:
    case SDL_EVENT_DISPLAY_CURRENT_MODE_CHANGED:
        density_update();
        refresh_rate_update();
        gfx_window_mark_dirty();
        break;
    case SDL_EVENT_WINDOW_FOCUS_GAINED:
    case SDL_EVENT_WINDOW_FOCUS_LOST:
        gfx_window_focus_changed(e->type == SDL_EVENT_WINDOW_FOCUS_GAINED);
        break;
    case SDL_EVENT_QUIT:
    case SDL_EVENT_WINDOW_CLOSE_REQUESTED:
        gfx_window_closed();
        break;
    }
}

// SDL video, on the thread that also runs the event loop below. Sets g_video_ready either way.
static void video_init(void) {
    g_window_tid = plat_thread_id();
    if (headless_on()) {   // no SDL video: the other threads only need the ready signal
        plat_event_set(&g_video_ready);
        return;
    }
    SDL_SetHint(SDL_HINT_APP_ID, "dkb-recomp");   // Wayland's app id: the desktop file and the taskbar match it
    SDL_SetHint(SDL_HINT_VIDEO_ALLOW_SCREENSAVER, "0");
    g_video_ok = SDL_Init(SDL_INIT_VIDEO);
    if (!g_video_ok) rt_log("gfx: SDL video init failed (%s)", SDL_GetError());
    // SDL's Vulkan queries need its Vulkan loader, which a window would load at creation: the instance and the device
    // are made before the window. A Metal window needs no loader.
    else if (gfx_backend()->window_api != GFX_WINDOW_METAL && !SDL_Vulkan_LoadLibrary(NULL)) {
        rt_log("gfx: SDL cannot load Vulkan (%s)", SDL_GetError());
        g_video_ok = 0;
    } else {
        g_ev_base = SDL_RegisterEvents(EV_COUNT);
        rt_log("gfx: SDL %d.%d.%d, video driver %s", SDL_VERSIONNUM_MAJOR(SDL_GetVersion()),
               SDL_VERSIONNUM_MINOR(SDL_GetVersion()), SDL_VERSIONNUM_MICRO(SDL_GetVersion()), SDL_GetCurrentVideoDriver());
    }
    plat_event_set(&g_video_ready);
}

// The event loop of the window thread. A window close request does not end it: the guest is told (gfx_window_closed)
// and the process ends from whichever thread reaches the end of the game.
static void window_loop(void) {
    if (!g_video_ok) return;
    for (;;) {
        SDL_Event e;
        if (SDL_WaitEventTimeout(&e, 100)) handle(&e);
        else input_sdl_idle();   // a cursor change requested from another thread meanwhile
    }
}

#if !defined(__APPLE__)
static void window_main(void *arg) {
    (void)arg;
    video_init();
    window_loop();
}
#endif

#ifdef __APPLE__
// macOS runs AppKit, and with it SDL's video, on the process's main thread only; SDL's Cocoa driver fails to start on
// any other. So the main thread initialises video and runs the event loop, and the game runs on a thread of its own
// (boot.c rt_boot). This is called on the main thread and does not return while the process lives.
void gfx_window_main_thread(void) {
    video_init();
    if (!headless_on()) window_loop();
    // No video (a headless run with DKB_GPU=null, or a session without a display): the game thread ends the process.
    for (;;) plat_sleep_ms(1000);
}

static int on_main_thread(void) { return pthread_main_np() != 0; }
#endif

static void video_start(void *arg) {
    (void)arg;
#ifdef __APPLE__
    // A probe runs on the main thread and initialises video itself, without an event loop (it drives events through
    // wsys_probe_*). The game thread has no such right and waits for gfx_window_main_thread.
    if (on_main_thread()) {
        video_init();
        return;
    }
    plat_event_wait(&g_video_ready);
#else
    if (!plat_thread_spawn(window_main, NULL, "window", 0)) rt_fatal("gfx: cannot start the window thread");
    plat_event_wait(&g_video_ready);
#endif
}

static int video_up(void) {
    plat_once(&g_thread_once, video_start, NULL);
    return g_video_ok;
}

int gfx_window_vk_extensions(const char **out, int max) {
    if (!video_up()) return 0;
    Uint32 n = 0;
    const char *const *ext = SDL_Vulkan_GetInstanceExtensions(&n);
    if (!ext) {
        rt_log("gfx: SDL_Vulkan_GetInstanceExtensions failed (%s)", SDL_GetError());
        return 0;
    }
    int k = 0;
    for (Uint32 i = 0; i < n && k < max; i++) out[k++] = ext[i];
    return k;
}

int gfx_window_vk_presentable(VkInstance inst, VkPhysicalDevice pd, uint32_t family) {
    if (headless_on()) return 1;   // no surface to present to: any graphics+compute family will do
    return video_up() && SDL_Vulkan_GetPresentationSupport(inst, pd, family);
}

// ---- gfx_wsys.h
static int open_ok;

static void open_window(void *arg) {
    (void)arg;
    int w, h;
    gfx_cfg_window_size(&w, &h);
    SDL_WindowFlags api = gfx_backend()->window_api == GFX_WINDOW_METAL ? SDL_WINDOW_METAL : SDL_WINDOW_VULKAN;
    g_win = SDL_CreateWindow("DKB Recomp", w, h, api | SDL_WINDOW_RESIZABLE | SDL_WINDOW_HIGH_PIXEL_DENSITY);
    if (!g_win) {
        rt_log("gfx: SDL_CreateWindow failed (%s)", SDL_GetError());
        return;
    }
    set_pixel_size(w, h);   // w x h were window units; the setting is in pixels
    density_update();
    note_applied();
    refresh_rate_update();
    if (cfg_get("DKB_BACKGROUND_WINDOW")) rt_log("gfx: DKB_BACKGROUND_WINDOW has no effect with SDL windows");
    if (gfx_cfg_fullscreen()) set_mode(gfx_cfg_window_mode());
    SDL_SyncWindow(g_win);
    input_sdl_window(g_win);
    open_ok = 1;
}

int wsys_open(void) {
    if (headless_on()) {
        open_ok = 1;   // no window: the renderer draws offscreen
        return 1;
    }
    if (!video_up()) return 0;
    if (!g_win) run_on_window(open_window, NULL);
    return open_ok;
}

typedef struct { VkInstance inst; VkSurfaceKHR surface; } SurfaceReq;

static void make_surface(void *arg) {
    SurfaceReq *r = arg;
    if (!SDL_Vulkan_CreateSurface(g_win, r->inst, NULL, &r->surface)) {
        rt_log("gfx: SDL_Vulkan_CreateSurface failed (%s)", SDL_GetError());
        r->surface = VK_NULL_HANDLE;
    }
}

VkSurfaceKHR wsys_surface(VkInstance inst) {
    if (headless_on()) return VK_NULL_HANDLE;
    SurfaceReq r = {inst, VK_NULL_HANDLE};
    run_on_window(make_surface, &r);
    return r.surface;
}

#ifdef __APPLE__
// The Metal back end's layer (mtl_present.m): SDL makes a view over the window's content with a CAMetalLayer behind it.
// Both calls are Cocoa calls, so they run on the window thread.
static SDL_MetalView g_metal_view;

static void make_metal_view(void *arg) {
    void **layer = arg;
    if (!g_metal_view) g_metal_view = SDL_Metal_CreateView(g_win);
    if (!g_metal_view) rt_log("gfx: SDL_Metal_CreateView failed (%s)", SDL_GetError());
    *layer = g_metal_view ? SDL_Metal_GetLayer(g_metal_view) : NULL;
}

void *wsys_metal_layer(void) {
    void *layer = NULL;
    if (g_win) run_on_window(make_metal_view, &layer);
    return layer;
}

static void drop_metal_view(void *arg) {
    (void)arg;
    if (g_metal_view) SDL_Metal_DestroyView(g_metal_view);
    g_metal_view = NULL;
}

void wsys_metal_release(void) {
    if (g_win) run_on_window(drop_metal_view, NULL);
}

void wsys_on_window(void (*fn)(void *arg), void *arg) { run_on_window(fn, arg); }
#endif

typedef struct { int w, h; } ClientSize;

static void query_client_size(void *arg) {
    ClientSize *s = arg;
    SDL_GetWindowSizeInPixels(g_win, &s->w, &s->h);
}

void wsys_client_size(int *w, int *h) {
    if (headless_on()) {
        gfx_cfg_window_size(w, h);   // the offscreen picture's size: the window setting's
        return;
    }
    *w = *h = 0;
    if (!g_win) return;
#ifdef __APPLE__
    // SDL's Cocoa window calls belong on the thread that initialises video (the process's main thread here), and the
    // present path runs on the game thread: ask the window thread, which is that one.
    ClientSize s = {0, 0};
    run_on_window(query_client_size, &s);
    *w = s.w, *h = s.h;
#else
    SDL_GetWindowSizeInPixels(g_win, w, h);
#endif
}

static void query_minimized(void *arg) { *(int *)arg = (SDL_GetWindowFlags(g_win) & (SDL_WINDOW_MINIMIZED | SDL_WINDOW_HIDDEN)) != 0; }

int wsys_minimized(void) {
    if (!g_win) return 0;
#ifdef __APPLE__
    int min = 0;
    run_on_window(query_minimized, &min);
    return min;
#else
    return (SDL_GetWindowFlags(g_win) & (SDL_WINDOW_MINIMIZED | SDL_WINDOW_HIDDEN)) != 0;
#endif
}

static void resize_window(void *arg) {
    const int *wh = arg;
    set_pixel_size(wh[0], wh[1]);
    SDL_SyncWindow(g_win);
}

void wsys_resize(int w, int h) {
    if (!g_win) return;   // a headless run has no window to resize
    int wh[2] = {w, h};
    run_on_window(resize_window, wh);
}

// ---- --probe-window: synthetic events through the event handler, on the window thread
static void probe_event(void *arg) { handle(arg); }

void wsys_probe_focus(int in) {
    SDL_Event e = {.window = {.type = in ? SDL_EVENT_WINDOW_FOCUS_GAINED : SDL_EVENT_WINDOW_FOCUS_LOST,
                              .windowID = SDL_GetWindowID(g_win)}};
    run_on_window(probe_event, &e);
}

void wsys_probe_escape(void) {
    SDL_Event e = {.key = {.type = SDL_EVENT_KEY_DOWN, .scancode = SDL_SCANCODE_ESCAPE, .key = SDLK_ESCAPE, .down = true,
                           .windowID = SDL_GetWindowID(g_win)}};
    run_on_window(probe_event, &e);
    e.key.type = SDL_EVENT_KEY_UP, e.key.down = false;
    run_on_window(probe_event, &e);
}

// SDL reports no activation by a title bar click: only the client click exists.
int wsys_probe_click(int where) {
    if (where == 2) return 0;
    SDL_Event e = {.button = {.type = SDL_EVENT_MOUSE_BUTTON_DOWN, .button = SDL_BUTTON_LEFT, .down = true,
                              .windowID = SDL_GetWindowID(g_win)}};
    run_on_window(probe_event, &e);
    e.button.type = SDL_EVENT_MOUSE_BUTTON_UP, e.button.down = false;
    run_on_window(probe_event, &e);
    return 1;
}
