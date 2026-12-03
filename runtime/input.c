// Host input for nn::hid (runtime/ov_input.c): an SDL3 gamepad (no SDL window needed), the keyboard and the mouse,
// merged into Switch npad button bits and stick axes. Button order follows libnx HidNpadButton (ISC). The key and pad
// bindings are the tables in input_map.c (dkb.ini overrides them). The keyboard and the mouse come from the window
// system's back end (input_wsys.h: input_win.c with Win32, input_sdl.c with SDL), which also owns the cursor capture.
// Keys and their map: docs/controls.md.
// The gamepad also rumbles (input_rumble) and, when it has a gyro and an accelerometer, feeds the six-axis sensor from a
// thread of its own (input_motion_start). Every SDL call on the gamepad is made under `lock`.
#include <math.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdlib.h>
#include <stdio.h>
#include <string.h>
#include <SDL3/SDL.h>

#include "cfg.h"
#include "host.h"
#include "input.h"
#include "input_libusb.h"
#include "input_map.h"
#include "input_script.h"
#include "input_wsys.h"
#include "nvn_api.h"
#include "ui/menu.h"
#include "vk.h"
#include "platform/platform.h"
#include "scenario_save.h"
#include "switch_rumble.h"
#include "switch2.h"
#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include "third_party/renhdrum/renhdrum_recomp_bridge.h"
#endif

enum { STICK_MAX = 32767, STICK_DIR = 16384, TRIGGER_ON = 16384, RESCAN_MS = 1000 };

static PlatMutex lock = PLAT_MUTEX_INIT;
static int state;                    // 0 not started, 1 running, -1 disabled or SDL failed
static int hidapi_libusb_on = 1;     // whether SDL_HINT_HIDAPI_LIBUSB was left enabled for the session
static int hidapi_libusb_logged;     // log the session's libusb decision once
static int hd_sent, hd_failed;   // under lock: HD packets went out; a disconnect followed them (#363)
static SDL_Gamepad *pad;
static volatile int32_t hd_loaded;   // renhdrum.dll loaded and its version accepted (RenHDrum, Windows only)
static volatile int32_t hd_enabled = -1;   // last input_hd_set_enabled value, -1 before the first call
static uint64_t next_scan;
static unsigned pad_device_seen;
static InputHoldGate pad_fullscreen_gate;
static int pad_fullscreen_pending;   // taken under lock; fullscreen request is posted after unlocking
static int pad_dropped;              // the open gamepad's inputs count for nothing at the moment (pad_background = 0)
static int pad_bg_latch, pad2_bg_latch;   // input_background_gate's state for player 1's and player 2's gamepads
static void start(void);
static int pad_switch;               // the open gamepad is a Switch Pro Controller or Joy-Con (HD rumble packets)
static int pad_rumble;               // the open gamepad has rumble motors
static volatile int32_t pad_labels[4];  // ... and the labels of its south, east, west, north buttons (PAD_LABEL_*), any thread
static int pad_east_a;               // ... and labels its east face button A (Nintendo layout under DKB_PAD_LAYOUT=auto)
static int pad_layout = -1;          // PAD_LAYOUT_* in effect for the open gamepad, -1 to pick again; live (cfg_version)
static unsigned pad_layout_seen;
static volatile int32_t pad_layout_shown = -1;   // pad_layout for the menu (any thread), -1 without a gamepad
static SDL_JoystickID sensor_pad;    // the gamepad whose sensors the motion thread set up, 0 none
static int sensor_ok;                // ... and it has both sensors, enabled
static int motion_thread;            // 0 not started, 1 running, -1 off (DKB_MOTION=0, no SDL)
static char calib_pad_name[128];     // the controller the gyro bias belongs to; empty when there is none
// Steam Input (from TotK Recomp's input.c, patch by St5sz2Jk, upstream issue #1282; ours is #551): a game Steam starts
// gets SDL_GAMECONTROLLER_IGNORE_DEVICES, the vendor/product pairs of the controllers Steam reads itself, and sees
// Steam's virtual gamepad in their place. That pad has no motion sensors, so a Steam Controller, a Steam Deck or a
// DualSense under Steam Input gives no gyro. steam_reveal keeps the list here and clears the hint: buttons and sticks
// still come from the virtual pad (gamepad_ids leaves the listed devices out while another gamepad is there, so
// Steam's remapping holds and nothing is read twice), and only the sensors come from the real controller (motion_source).
enum { STEAM_HIDDEN_MAX = 64 };
static uint16_t steam_hidden[STEAM_HIDDEN_MAX][2];   // vendor, product
static int steam_hidden_n;
static SDL_Gamepad *motion_extra;    // the hidden controller opened for its sensors only, NULL none
static uint64_t next_motion_scan;

// SDL buttons of the gamepad inputs (input_map.h PAD_*), by position; PAD_ZL and PAD_ZR are the triggers (axes).
static const SDL_GamepadButton pad_sdl[PAD_COUNT] = {
    [PAD_SOUTH] = SDL_GAMEPAD_BUTTON_SOUTH, [PAD_EAST] = SDL_GAMEPAD_BUTTON_EAST, [PAD_WEST] = SDL_GAMEPAD_BUTTON_WEST,
    [PAD_NORTH] = SDL_GAMEPAD_BUTTON_NORTH, [PAD_LSTICK] = SDL_GAMEPAD_BUTTON_LEFT_STICK,
    [PAD_RSTICK] = SDL_GAMEPAD_BUTTON_RIGHT_STICK, [PAD_L] = SDL_GAMEPAD_BUTTON_LEFT_SHOULDER,
    [PAD_R] = SDL_GAMEPAD_BUTTON_RIGHT_SHOULDER, [PAD_START] = SDL_GAMEPAD_BUTTON_START, [PAD_BACK] = SDL_GAMEPAD_BUTTON_BACK,
    [PAD_DPAD_LEFT] = SDL_GAMEPAD_BUTTON_DPAD_LEFT, [PAD_DPAD_UP] = SDL_GAMEPAD_BUTTON_DPAD_UP,
    [PAD_DPAD_RIGHT] = SDL_GAMEPAD_BUTTON_DPAD_RIGHT, [PAD_DPAD_DOWN] = SDL_GAMEPAD_BUTTON_DPAD_DOWN,
    [PAD_LPADDLE1] = SDL_GAMEPAD_BUTTON_LEFT_PADDLE1, [PAD_RPADDLE1] = SDL_GAMEPAD_BUTTON_RIGHT_PADDLE1,
    [PAD_LPADDLE2] = SDL_GAMEPAD_BUTTON_LEFT_PADDLE2, [PAD_RPADDLE2] = SDL_GAMEPAD_BUTTON_RIGHT_PADDLE2,
    [PAD_TOUCHPAD] = SDL_GAMEPAD_BUTTON_TOUCHPAD,   // the DualSense and DualShock 4 touchpad click (#291)
};

// DKB_INPUT_SCRIPT=<file>: lines "<frame> <button> [hold]" or "<frame> LSTICK|RSTICK <x> <y> [hold]", ORed into the real input.
// <frame> and its hold are 60 Hz ticks of game time since the first present (frame_step_ticks: presents at 60 fps), so
// the title menus get the presses at the same game time at any frame limit. A line "@<ms> ..." is timed instead: <ms>
// and its hold are milliseconds of the world clock (frame_step_world_us, game time since the loaded save's first
// frame), so it lands at the same game time at any frame rate and load length. A timed event shorter than a frame is
// applied once. In a script with timed lines (a recording) the untimed ones belong before the world clock: they stop
// when it starts, as the load ends at another tick in each run. A line "[<time>] wait world|file <name> [timeout_ms]"
// holds the lines after it until the condition holds (or the timeout runs out), then shifts their clocks so they read
// <time> there. Parser and scheduler: input_script.c.
static ScriptEv *script_ev;
static int script_n, script_state;   // 0 not loaded, 1 loaded
static int script_mixed;             // the script has timed lines: its untimed ones end where the world clock starts
static int script_done;              // the summary line is out: no event can land any more
static int wait_armed = -1;          // the wait line being waited for, -1 none
// "wait file": the name each file open is matched against (NULL while no such wait is armed), and whether one matched.
// input_file_opened runs on the game's file-open thread, wait_met and script_apply on the input thread: the pointer is
// published with release and read with acquire.
static const char *wait_file;
static volatile int32_t wait_file_hit;

static void rec_note_open(const char *path);

void input_file_opened(const char *path) {
    rec_note_open(path);
    const char *want = __atomic_load_n(&wait_file, __ATOMIC_ACQUIRE);
    if (want && path && strstr(path, want)) plat_xchg32(&wait_file_hit, 1);
}

// Whether wait line i's condition holds now. The first call for a line arms it: a file opened before does not count
// (the hit is cleared before the name is published, so only an open that sees the name can set it).
static int wait_met(const ScriptEv *e, int i, int64_t w) {
    if (wait_armed != i) {
        wait_armed = i;
        plat_xchg32(&wait_file_hit, 0);
        __atomic_store_n(&wait_file, e->wait == SCRIPT_WAIT_FILE ? e->arg : NULL, __ATOMIC_RELEASE);
    }
    return e->wait == SCRIPT_WAIT_WORLD ? w >= 0 : e->wait == SCRIPT_WAIT_FILE && wait_file_hit;
}

static void script_load(void) {
    script_state = 1;
    const char *path = cfg_get("DKB_INPUT_SCRIPT");
    if (!path || !*path) return;
    FILE *f = fopen(path, "r");
    if (!f) { rt_log("input: cannot open DKB_INPUT_SCRIPT %s", path); return; }
    char line[256];
    int cap = 0, ln = 0;
    while (fgets(line, sizeof line, f)) {
        ln++;
        ScriptEv e;
        char err[64];
        int r = script_parse_line(line, &e, err, sizeof err);
        if (r < 0) rt_log("input: script line %d: %s", ln, err);
        if (r <= 0) continue;
        if (script_n == cap) {
            cap = cap ? cap * 2 : 32;
            script_ev = realloc(script_ev, (size_t)cap * sizeof *script_ev);
            if (!script_ev) { script_n = 0; fclose(f); return; }
        }
        script_ev[script_n++] = e;
        script_mixed |= e.timed && !e.wait;
    }
    fclose(f);
    script_link(script_ev, script_n);
    rt_log("input: script %s, %d events", path, script_n);
}

// DKB_LIVE_INPUT=<file> (test harness): the first line of the file, read again every 6th call, lists the buttons held right now
// (names as in DKB_INPUT_SCRIPT, whitespace or comma separated; "LSTICK:x:y" and "RSTICK:x:y" set a stick). The file can be
// rewritten while the game runs, so a person or a script can drive it step by step. DKB_LIVE_INPUT2 does the same for
// player 2 (input_poll2), and while it is set player 2 counts as connected. Returns 0 when the variable is not set.
typedef struct { const char *env, *path; unsigned calls; uint64_t bits; int32_t ls[2], rs[2]; } LiveInput;
static int live_read(LiveInput *L, uint64_t *b, int32_t sl[2], int32_t sr[2]) {
    if (L->path == (const char *)-1) L->path = getenv(L->env);
    if (!L->path) return 0;
    if (L->calls++ % 6 == 0) {
        L->bits = 0, L->ls[0] = L->ls[1] = L->rs[0] = L->rs[1] = 0;
        FILE *f = fopen(L->path, "r");
        if (f) {
            char line[256];
            if (fgets(line, sizeof line, f)) {
                for (char *s = line, *tok; (tok = strtok(s, " ,\r\n\t")); s = NULL) {
                    int x, y;
                    if (sscanf(tok, "LSTICK:%d:%d", &x, &y) == 2) { L->ls[0] = x, L->ls[1] = y; continue; }
                    if (sscanf(tok, "RSTICK:%d:%d", &x, &y) == 2) { L->rs[0] = x, L->rs[1] = y; continue; }
                    for (size_t i = 0; i < sizeof script_buttons / sizeof *script_buttons; i++)
                        if (!strcmp(tok, script_buttons[i].name)) L->bits |= 1ull << script_buttons[i].bit;
                }
            }
            fclose(f);
        }
    }
    *b |= L->bits;
    if (L->ls[0] || L->ls[1]) sl[0] = L->ls[0], sl[1] = L->ls[1];
    if (L->rs[0] || L->rs[1]) sr[0] = L->rs[0], sr[1] = L->rs[1];
    return 1;
}
static LiveInput live1 = {"DKB_LIVE_INPUT", (const char *)-1}, live2 = {"DKB_LIVE_INPUT2", (const char *)-1};
static void live_apply(uint64_t *b, int32_t sl[2], int32_t sr[2]) { live_read(&live1, b, sl, sr); }

static void script_apply(uint64_t *b, int32_t sl[2], int32_t sr[2]) {
    live_apply(b, sl, sr);
    if (!script_state) script_load();
    if (!script_n) return;
    uint64_t fr = __atomic_load_n(&gfx_counters.frames, __ATOMIC_RELAXED), tick = frame_step_ticks();
    int64_t w = frame_step_world_us();
    for (int i = 0; i < script_n; i++) {
        ScriptEv *e = &script_ev[i];
        uint64_t t = tick;
        int64_t sw = w;
        if (!script_clock(script_ev, i, &t, &sw)) continue;
        if (e->wait) {
            int r = e->logged ? 0 : script_wait(script_ev, i, tick, w, wait_met(e, i, w));
            if (!r) continue;
            __atomic_store_n(&wait_file, NULL, __ATOMIC_RELEASE);
            // In ms on its clock; the difference is the shift the lines after it get (later in this run: positive).
            double unit = e->timed ? 1e-3 : 1000.0 / 60, at = e->at * unit, got = e->landed * unit;
            if (e->timed && !e->off_w && !e->landed)   // held before the world clock: nothing to shift by
                rt_log("input: script frame %llu: %s %s before the world clock (asked %.1f ms)", (unsigned long long)fr,
                       e->text, r == 1 ? "held" : "timed out", at);
            else
                rt_log("input: script frame %llu: %s %s at %.1f ms (asked %.1f): the lines after it move by %+.1f ms",
                       (unsigned long long)fr, e->text, r == 1 ? "held" : "timed out", got, at, got - at);
            continue;
        }
        int due = script_due(e, t, sw, script_mixed);
        if (!due) continue;
        // The landing log: the clock reading against the time asked, so two replays can be compared line by line.
        if (due == 2 && e->timed)
            rt_log("input: script frame %llu at %.1f ms (asked %.1f): %s", (unsigned long long)fr, sw / 1000.0,
                   e->at / 1000.0, e->text);
        else if (due == 2)
            rt_log("input: script frame %llu tick %llu (asked %llu): %s", (unsigned long long)fr, (unsigned long long)t,
                   (unsigned long long)e->at, e->text);
        if (e->stick) { int32_t *s = e->stick == 1 ? sl : sr; s[0] = e->x; s[1] = e->y; }
        else *b |= 1ull << e->bit;
    }
    if (script_done) return;
    ScriptSummary s = script_summary(script_ev, script_n, tick, w, script_mixed);
    if (s.pending) return;
    script_done = 1;
    rt_log("input: script done at frame %llu: %d of %d events landed, latest %llu ticks and %.1f ms after the time asked",
           (unsigned long long)fr, s.landed, s.total, (unsigned long long)s.max_late_ticks, s.max_late_ms);
    if (s.waits) rt_log("input: script waits: %d, %d of them timed out", s.waits, s.timeouts);
}

// Exit path (boot.c): the run ended before every event landed, so the done line never came. Logs once.
void input_script_report(void) {
    if (script_state != 1 || !script_n || script_done) return;
    script_done = 1;
    uint64_t fr = __atomic_load_n(&gfx_counters.frames, __ATOMIC_RELAXED);
    ScriptSummary s = script_summary(script_ev, script_n, frame_step_ticks(), frame_step_world_us(), script_mixed);
    rt_log("input: script ended at frame %llu: %d of %d events landed, %d pending", (unsigned long long)fr, s.landed,
           s.total, s.pending);
    if (s.waits) rt_log("input: script waits: %d, %d of them timed out", s.waits, s.timeouts);
}

// DKB_INPUT_RECORD=<file>: writes the merged input as DKB_INPUT_SCRIPT lines, one per button press and per stick
// segment, so a played session replays as a script. A stick segment ends when an axis moves by more than REC_STICK_STEP.
// An event that begins on the world clock is written timed ("@<ms>", hold in ms), one before it in ticks
// (frame_step_ticks). When the world clock starts, held buttons and sticks are cut there and go on as timed events.
// It also writes "wait file" lines at the screen changes (rec_note_open) and, beside dkb.exe, a scenarios/<stamp>/ folder
// with the script and the starting save (runtime/scenario_save.c).
enum { REC_STICK_STEP = 2048 };
static FILE *rec;
static int rec_state;                // 0 not opened, 1 recording, -1 off
static uint64_t rec_down[16];        // tick + 1 at which each button went down, 0 while up
static int64_t rec_down_w[16];       // the world clock then, -1 before it started
static uint64_t rec_stick_from[2];   // tick + 1 at which the current non-zero stick segment began
static int64_t rec_stick_w[2];
static int32_t rec_stick[2][2];
static char rec_path[1024];          // the recording file, copied into the scenario folder at exit
static int64_t rec_last_w = -1;     // the world clock at the previous apply

// "wait file" lines: a RomFS open that marks a screen (script_screen_stream) is queued by the file-open thread with the
// clocks of that moment and written by rec_apply once no button or stick is held, so a wait never lands inside the
// line of a press that began before it. At most one wait per file per second; a full queue drops the open.
typedef struct { char name[64]; int64_t w; uint64_t tick; } RecWait;
static PlatMutex rec_wait_lock = PLAT_MUTEX_INIT;
static RecWait rec_queue[16], rec_last[32];   // waiting to be written; the last one written per file name
static int rec_queued, rec_last_next;

// A moment on one scale for comparing two opens: the world clock in us, or the ticks before it started.
static int64_t rec_us(int64_t w, uint64_t tick) { return w >= 0 ? w : (int64_t)(tick * 1000000 / 60); }

static void rec_note_open(const char *path) {
    char name[64];
    if (__atomic_load_n(&rec_state, __ATOMIC_RELAXED) != 1 || !path || !script_screen_stream(path, name, sizeof name)) return;
    int64_t w = frame_step_world_us();
    uint64_t tick = frame_step_ticks();
    int64_t us = rec_us(w, tick);
    plat_mutex_lock(&rec_wait_lock);
    RecWait *last = NULL;
    for (int i = 0; i < 32 && !last; i++)
        if (!strcmp(rec_last[i].name, name)) last = &rec_last[i];
    if (!last || us - rec_us(last->w, last->tick) >= 1000000) {
        if (!last) last = &rec_last[rec_last_next++ % 32];
        *last = (RecWait){.w = w, .tick = tick};
        snprintf(last->name, sizeof last->name, "%s", name);
        if (rec_queued < 16) rec_queue[rec_queued++] = *last;
    }
    plat_mutex_unlock(&rec_wait_lock);
}

// Writes the queued waits ("@<ms> wait file <name>" on the world clock, "<tick> wait file <name>" before it). 1 if any.
static int rec_write_waits(void) {
    plat_mutex_lock(&rec_wait_lock);
    int n = rec_queued;
    for (int i = 0; i < n; i++) {
        const RecWait *q = &rec_queue[i];
        if (q->w >= 0) fprintf(rec, "@%.1f wait file %s\n", q->w / 1000.0, q->name);
        else fprintf(rec, "%llu wait file %s\n", (unsigned long long)q->tick, q->name);
    }
    rec_queued = 0;
    plat_mutex_unlock(&rec_wait_lock);
    return n > 0;
}

// "<tick> <what> <hold>" or "@<ms> <what> <hold ms>": from tick from and world clock from_w to now.
static void rec_line(uint64_t from, int64_t from_w, uint64_t fr, int64_t w, const char *what) {
    if (from_w >= 0 && w >= from_w)
        fprintf(rec, "@%.1f %s %.1f\n", from_w / 1000.0, what, (w > from_w ? w - from_w : 1000) / 1000.0);
    else
        fprintf(rec, "%llu %s %llu\n", (unsigned long long)from, what, (unsigned long long)(fr > from ? fr - from : 1));
}

static void rec_close_stick(int s, uint64_t fr, int64_t w) {
    if (!rec_stick_from[s]) return;
    char what[48];
    snprintf(what, sizeof what, "%s %d %d", s ? "RSTICK" : "LSTICK", rec_stick[s][0], rec_stick[s][1]);
    rec_line(rec_stick_from[s] - 1, rec_stick_w[s], fr, w, what);
    rec_stick_from[s] = 0;
}

static void rec_flush_all(void) {
    if (rec_state != 1) return;
    uint64_t fr = frame_step_ticks() + 1;
    int64_t w = frame_step_world_us();
    for (int i = 0; i < 16; i++)
        if (rec_down[i]) { rec_line(rec_down[i] - 1, rec_down_w[i], fr, w, script_buttons[i].name); rec_down[i] = 0; }
    rec_close_stick(0, fr, w);
    rec_close_stick(1, fr, w);
    rec_state = -1;
    fclose(rec);
    scenario_end(rec_path, (unsigned)(fr / 60));
}

static void rec_apply(uint64_t b, const int32_t sl[2], const int32_t sr[2]) {
    if (!rec_state) {
        const char *path = cfg_get("DKB_INPUT_RECORD");   // no default: not recording when unset
        rec = path && *path ? fopen(path, "w") : NULL;
        rec_state = rec ? 1 : -1;
        if (path && *path && !rec) rt_log("input: cannot open DKB_INPUT_RECORD %s", path);
        if (rec) { fprintf(rec, "# Recorded input (DKB_INPUT_RECORD); frame = 60 Hz ticks of game time, @ms = world clock.\n"); atexit(rec_flush_all);
                   snprintf(rec_path, sizeof rec_path, "%s", path);
                   scenario_begin();
                   rt_log("input: recording to %s", path); }
    }
    if (rec_state != 1) return;
    uint64_t fr = frame_step_ticks();
    int64_t w = frame_step_world_us();
    int wrote = 0;
    if (w >= 0 && rec_last_w < 0) {   // the world clock starts: what is held goes on as timed events from @0
        for (int i = 0; i < 16; i++)
            if (rec_down[i]) {
                rec_line(rec_down[i] - 1, -1, fr, -1, script_buttons[i].name);
                rec_down[i] = fr + 1, rec_down_w[i] = w;
                wrote = 1;
            }
        for (int s = 0; s < 2; s++)
            if (rec_stick_from[s]) {
                rec_close_stick(s, fr, -1);
                rec_stick_from[s] = fr + 1, rec_stick_w[s] = w;
                wrote = 1;
            }
    }
    rec_last_w = w;
    for (int i = 0; i < 16; i++) {
        int bit = script_buttons[i].bit, down = (b >> bit & 1) != 0;
        if (down && !rec_down[i]) rec_down[i] = fr + 1, rec_down_w[i] = w;
        else if (!down && rec_down[i]) {
            rec_line(rec_down[i] - 1, rec_down_w[i], fr, w, script_buttons[i].name);
            rec_down[i] = 0;
            wrote = 1;
        }
    }
    const int32_t *st[2] = {sl, sr};
    for (int s = 0; s < 2; s++) {
        int moved = abs(st[s][0] - rec_stick[s][0]) > REC_STICK_STEP || abs(st[s][1] - rec_stick[s][1]) > REC_STICK_STEP ||
                    ((st[s][0] || st[s][1]) != (rec_stick[s][0] || rec_stick[s][1]));
        if (!moved) continue;
        if (rec_stick_from[s]) { rec_close_stick(s, fr, w); wrote = 1; }
        rec_stick[s][0] = st[s][0]; rec_stick[s][1] = st[s][1];
        if (st[s][0] || st[s][1]) rec_stick_from[s] = fr + 1, rec_stick_w[s] = w;
    }
    int held = rec_stick_from[0] || rec_stick_from[1];
    for (int i = 0; i < 16; i++) held |= rec_down[i] != 0;
    if (!held && rec_write_waits()) wrote = 1;
    if (wrote) fflush(rec);
}

static float mouse_sens = -1;              // DKB_MOUSE_SENS, 0 = mouse camera off; live (cfg_version)
static unsigned mouse_sens_seen;
static uint64_t mouse_direct_frame = ~0ull;  // most recent manual camera update, under lock

static float mouse_sens_get(void) {
    unsigned ver = cfg_version();
    if (mouse_sens >= 0 && ver == mouse_sens_seen) return mouse_sens;
    mouse_sens_seen = ver;
    double v = cfg_double("DKB_MOUSE_SENS");
    mouse_sens = (float)(v < 0 ? 0 : v > 10 ? 10 : v);
    return mouse_sens;
}

// Under lock. Input continues polling when the camera patch is off, so it can enable the
// callbacks again without a restart. The callbacks also check this before consuming motion.
static int mouse_direct_mode(void) {
    static int patch = -2, on = -1;
    static unsigned seen;
    // Patch-set indices are fixed for this executable, including a missing set (-1).
    if (patch == -2) patch = rt_patch_set("mousecamera");
    unsigned ver = cfg_version();
    if (on < 0 || seen != ver) {
        on = cfg_bool("DKB_MOUSE_CAMERA");
        seen = ver;
        rt_patch_switch(patch, on);
        if (!on) mouse_direct_frame = ~0ull;
    }
    return on;
}

// The mouse camera as a right-stick sample, held for the whole presented frame. Under `lock`.
static void mouse_camera(int32_t out[2]) {
    static uint64_t frame = ~0ull, t0;
    static int32_t held[2];
    static int resume;
    uint64_t now = plat_now_ns();
    int32_t dx, dy;
    uint64_t current_frame = __atomic_load_n(&gfx_counters.frames, __ATOMIC_RELAXED);
    if (mouse_direct_frame != ~0ull && current_frame - mouse_direct_frame <= 2 && ikb_captured()) {
        // The native orbit consumes raw motion itself. Do not also turn it into stick input.
        held[0] = held[1] = 0;
        frame = ~0ull;
        resume = 1;
        out[0] = out[1] = 0;
        return;
    }
    if (!ikb_captured()) {
        ikb_mouse_take(&dx, &dy);
        held[0] = held[1] = 0;
        frame = ~0ull;
        resume = 0;
    } else if (resume) {
        // Counts left by the direct camera can span several frames. Drop that first batch
        // and start a fresh interval instead of converting it with the 4 ms minimum dt.
        ikb_mouse_take(&dx, &dy);
        held[0] = held[1] = 0;
        frame = current_frame;
        t0 = now;
        resume = 0;
    } else {
        uint64_t fr = __atomic_load_n(&gfx_counters.frames, __ATOMIC_RELAXED);
        double age = frame == ~0ull ? 0 : (double)(now - t0) / 1e9;
        if (fr != frame) {
            double dt = age < 0.004 ? 0.004 : age > 0.1 ? 0.1 : age;
            ikb_mouse_take(&dx, &dy);
            input_mouse_stick(dx, dy, dt, mouse_sens_get(), held);
            frame = fr;
            t0 = now;
        } else if (age > 0.1) {
            held[0] = held[1] = 0;   // frames stopped: do not hold a deflection
        }
    }
    out[0] = held[0];
    out[1] = held[1];
}

static float stick_dead = -1;              // DKB_STICK_DEADZONE as a fraction of full deflection; live (cfg_version)
static unsigned stick_dead_seen;

static float stick_dead_get(void) {
    unsigned ver = cfg_version();
    if (stick_dead >= 0 && ver == stick_dead_seen) return stick_dead;
    stick_dead_seen = ver;
    double v = cfg_double("DKB_STICK_DEADZONE");
    stick_dead = (float)(v < 0 ? 0 : v > 50 ? 50 : v) / 100.f;
    return stick_dead;
}

// One gamepad stick through the dead zone; SDL's Y grows downwards, the Switch's upwards.
static void stick(SDL_GamepadAxis ax, SDL_GamepadAxis ay, float dead, int32_t out[2]) {
    input_pad_stick(SDL_GetGamepadAxis(pad, ax), -(int32_t)SDL_GetGamepadAxis(pad, ay), dead, out);
}

// Before SDL_Init: keep the controllers Steam hid (steam_hidden) and let SDL open them. The list is
// "0xVVVV/0xPPPP,..." (SDL's own format). With motion off (DKB_MOTION=0 at start) Steam's list stays in force.
static void steam_reveal(void) {
    const char *e = getenv("SDL_GAMECONTROLLER_IGNORE_DEVICES");
    if (!e || !*e || !cfg_bool("DKB_MOTION")) return;
    for (const char *s = e; *s && steam_hidden_n < STEAM_HIDDEN_MAX;) {
        unsigned v, p;
        int used = 0;
        if (sscanf(s, " %x/%x%n", &v, &p, &used) == 2 && used > 0) {
            steam_hidden[steam_hidden_n][0] = (uint16_t)v;
            steam_hidden[steam_hidden_n][1] = (uint16_t)p;
            steam_hidden_n++;
            s += used;
        }
        const char *c = strchr(s, ',');
        if (!c) break;
        s = c + 1;
    }
    if (!steam_hidden_n) return;
    // The environment outranks a hint of normal priority, so this one overrides it
    SDL_SetHintWithPriority(SDL_HINT_GAMECONTROLLER_IGNORE_DEVICES, "", SDL_HINT_OVERRIDE);
    rt_log("input: Steam Input hides %d controller type(s); buttons stay on Steam's virtual gamepad, motion is read "
           "from the controller itself", steam_hidden_n);
}

// The ids the device itself reports. SDL_GetGamepadVendorForID and ...ProductForID give a Steam virtual pad the ids of
// the controller behind it, which would make it look like a controller Steam hid; the GUID keeps the device's own.
static void raw_ids(SDL_JoystickID id, uint16_t *v, uint16_t *p) {
    SDL_GetJoystickGUIDInfo(SDL_GetGamepadGUIDForID(id), v, p, NULL, NULL);
}

static int steam_hidden_id(SDL_JoystickID id) {
    uint16_t v, p;
    raw_ids(id, &v, &p);
    for (int i = 0; i < steam_hidden_n; i++)
        if (steam_hidden[i][0] == v && steam_hidden[i][1] == p) return 1;
    return 0;
}

// Steam's virtual gamepad: Valve's vendor id with product 0x11ff in the device's own ids (raw_ids; SDL's
// SDL_IsJoystickSteamVirtualGamepad is not public)
static int steam_virtual(SDL_Gamepad *g) {
    uint16_t v, p;
    raw_ids(SDL_GetGamepadID(g), &v, &p);
    return v == 0x28de && p == 0x11ff;
}

// SDL_GetGamepads without the controllers Steam hid, unless nothing else is there (Steam's virtual pad can come up
// after the game starts): those are read for motion only (motion_source).
static SDL_JoystickID *gamepad_ids(int *n) {
    SDL_JoystickID *ids = SDL_GetGamepads(n);
    if (!ids || !steam_hidden_n) return ids;
    int kept = 0;
    for (int i = 0; i < *n; i++) kept += !steam_hidden_id(ids[i]);
    if (!kept) return ids;
    int w = 0;
    for (int i = 0; i < *n; i++)
        if (!steam_hidden_id(ids[i])) ids[w++] = ids[i];
    *n = w;
    return ids;
}

// Stable across sessions for devices with serial numbers. Without a serial, identical devices
// use their enumeration ordinal (SDL instance IDs themselves are only valid for this session).
static uint64_t device_hash(const char *s) {
    uint64_t h = UINT64_C(14695981039346656037);
    for (; s && *s; s++) { h ^= (unsigned char)*s; h *= UINT64_C(1099511628211); }
    return h;
}

// Retain identities and fallback ordinals for connected instance IDs. Opening an idle
// controller can perform slow USB handshakes, so polling must not reopen a known device.
// Failed opens are retained too, until that instance disappears from the device list.
typedef struct { InputPadDevice device; int open_failed; } CachedPadDevice;
static CachedPadDevice *device_cache;
static int device_cache_count;

// Under input lock. Only newly seen devices need a temporary reference to read their serial.
static int devices_locked(InputPadDevice **devices) {
    *devices = NULL;
    int n = 0;
    SDL_JoystickID *ids = gamepad_ids(&n);
    if (!n) {
        free(device_cache); device_cache = NULL; device_cache_count = 0;
        SDL_free(ids);
        return 0;
    }
    InputPadDevice *out = n > 0 ? calloc((size_t)n, sizeof *out) : NULL;
    if (!out) { SDL_free(ids); return 0; }
    CachedPadDevice *cache = calloc((size_t)n, sizeof *cache);
    for (int i = 0; i < n; i++) {
        const char *name = SDL_GetGamepadNameForID(ids[i]);
        char guid[33], base[80];
        SDL_GUIDToString(SDL_GetGamepadGUIDForID(ids[i]), guid, sizeof guid);
        snprintf(base, sizeof base, "%s:%016llx", guid, (unsigned long long)device_hash(name));
        out[i].id = ids[i];
        for (int j = 0; j < device_cache_count; j++)
            if (device_cache[j].device.id == ids[i] &&
                !strncmp(device_cache[j].device.key, base, strlen(base))) {
                snprintf(out[i].key, sizeof out[i].key, "%s", device_cache[j].device.key);
                if (cache) cache[i].open_failed = device_cache[j].open_failed;
                break;
            }
        if (out[i].key[0]) continue;
        SDL_Gamepad *ref = SDL_OpenGamepad(ids[i]);
        const char *serial = ref ? SDL_GetGamepadSerial(ref) : NULL;
        if (cache) cache[i].open_failed = ref == NULL;
        if (serial && *serial)
            snprintf(out[i].key, sizeof out[i].key, "%s:s%016llx", base, (unsigned long long)device_hash(serial));
        else
            snprintf(out[i].key, sizeof out[i].key, "%s:n0", base);
        if (ref) SDL_CloseGamepad(ref);
    }
    for (int i = 0; i < n; i++) {
        char *suffix = strrchr(out[i].key, ':');
        int ordinal = suffix && suffix[1] == 'n' ? atoi(suffix + 2) : 0;
        if (suffix && suffix[1] == 'n' && !ordinal) {
            char candidate[128];
            int used;
            do {
                ++ordinal;
                snprintf(candidate, sizeof candidate, "%.*s:n%d", (int)(suffix - out[i].key), out[i].key, ordinal);
                used = 0;
                for (int j = 0; j < n; j++) if (!strcmp(candidate, out[j].key)) used = 1;
            } while (used);
            snprintf(out[i].key, sizeof out[i].key, "%s", candidate);
        }
        const char *name = SDL_GetGamepadNameForID(ids[i]);
        if (ordinal)
            snprintf(out[i].name, sizeof out[i].name, "%s (#%d, ID %u)", name ? name : "Unknown controller", ordinal, ids[i]);
        else snprintf(out[i].name, sizeof out[i].name, "%s (ID %u)", name ? name : "Unknown controller", ids[i]);
    }
    if (cache) {
        for (int i = 0; i < n; i++) cache[i].device = out[i];
        free(device_cache);
        device_cache = cache;
        device_cache_count = n;
    }
    SDL_free(ids);
    *devices = out;
    return n;
}

// Under input lock. Selection must not bypass a failed identity open on every scan.
static SDL_Gamepad *open_pad_locked(uint32_t id) {
    CachedPadDevice *cached = NULL;
    for (int i = 0; i < device_cache_count; i++)
        if (device_cache[i].device.id == id) { cached = &device_cache[i]; break; }
    if (cached && cached->open_failed) return NULL;
    SDL_Gamepad *opened = SDL_OpenGamepad(id);
    if (cached && !opened) cached->open_failed = 1;
    return opened;
}

static SDL_Gamepad *open_next_pad_locked(const InputPadDevice *devices, int count, uint32_t tried,
                                         uint32_t excluded) {
    for (int i = 0; i < count; i++) {
        uint32_t id = devices[i].id;
        if (id == tried || id == excluded) continue;
        SDL_Gamepad *next = open_pad_locked(id);
        if (next) return next;
    }
    return NULL;
}

// Keep a working Player 1. If it is temporarily occupying the saved Player 2 device, try every spare.
static SDL_Gamepad *open_pad1_locked(const InputPadDevice *devices, int count, uint32_t wanted,
                                    uint32_t current, uint32_t reserved) {
    SDL_Gamepad *next = wanted ? open_pad_locked(wanted) : NULL;
    if (next || (current && current != reserved)) return next;
    next = open_next_pad_locked(devices, count, wanted, reserved);
    if (!next && !current && reserved) next = open_pad_locked(reserved);
    return next;
}

int input_pad_devices(InputPadDevice **devices) {
    plat_mutex_lock(&lock);
    if (!state) start();
    *devices = NULL;
    int n = state == 1 ? devices_locked(devices) : 0;
    plat_mutex_unlock(&lock);
    return n;
}

static InputPadSelection pad_selection;
// Under lock: player 1's gamepad has given input since it was opened (scan_pads clears it). In co-op, a player 2
// gamepad that plays while this is 0 takes player 1 over (a paired pad lying idle, or streaming's virtual pad).
static int pad1_used;

void input_pad_selection_changed(void) {
    plat_mutex_lock(&lock);
    pad_selection.force = 1;
    next_scan = 0;
    plat_mutex_unlock(&lock);
}

int input_pad_automatic(void) {
    plat_mutex_lock(&lock);
    int automatic = pad_selection.automatic;
    plat_mutex_unlock(&lock);
    return automatic;
}

#ifdef _WIN32
// Host services the RenHDrum bridge calls (renhdrum_recomp_bridge.c).
void hos_log(const char *fmt, ...) {
    char buf[1024];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(buf, sizeof buf, fmt, ap);
    va_end(ap);
    rt_log("%s", buf);
}
int64_t hos_now_ns(void) { return (int64_t)plat_now_ns(); }
int hos_sdl_init(uint32_t subsystems) { return SDL_InitSubSystem(subsystems) ? 1 : 0; }

static int hd_is_loaded(void) { return plat_cas32(&hd_loaded, 0, 0); }
static void hd_attach(SDL_Gamepad *p) {
    // The bridge can claim virtual Pro Controller 2 devices. Our virtual Bluetooth pads
    // already have an HD rumble transport, even before switch2_owns registers their IDs.
    if (hd_is_loaded() && !SDL_IsJoystickVirtual(SDL_GetGamepadID(p))) rh_attach(p);
}
static void hd_detach(SDL_Gamepad *p) { if (hd_is_loaded()) rh_detach(p); }
// Under lock: RenHDrum plays this pad's vibration (a DualSense, Switch Pro Controller or Xbox pad it claimed), so none of
// the paths below may drive it as well.
static int pad_hd_claimed(void) {
    if (!hd_is_loaded() || !pad || !rh_is_active(pad)) return 0;
    // rh_is_active is 1 for a wired DualSense even while its speaker stream is closed, and rh_vibration plays only
    // once the pad is claimed. Only `pad` is ever passed to rh_attach, so any claimed slot is this pad's.
    for (int i = 0; i < 8; i++) if (rh_pad_claimed(i)) return 1;
    return 0;
}
#else
static void hd_attach(SDL_Gamepad *p) { (void)p; }
static void hd_detach(SDL_Gamepad *p) { (void)p; }
static int pad_hd_claimed(void) { return 0; }
#endif

static SDL_Gamepad *pad2;
static int pad2_east_a;
static uint64_t pad2_next_scan;
static unsigned pad2_config_seen;

// Under lock. Stop any remaining player 2 vibration before this gamepad changes roles.
static void pad2_release(void) {
    if (!pad2) return;
    SDL_RumbleGamepad(pad2, 0, 0, 0);
    SDL_CloseGamepad(pad2);
    pad2 = NULL;
    pad2_next_scan = 0;
    rt_log("input: player 2 gamepad released");
}

// Polling owns the connection history; UI enumeration only reads device identities. Arrivals take over,
// disconnections fall back, and an explicit preference applies at startup or when changed by the user.
static void scan_pads(void) {
    pad_device_seen = cfg_version();
    const int coop = cfg_bool("DKB_COOP");
    const char *preferred = cfg_value(coop ? "DKB_COOP_PAD_DEVICE" : "DKB_PAD_DEVICE");
    InputPadDevice *devices;
    int n = devices_locked(&devices);
    uint32_t current = pad && SDL_GamepadConnected(pad) ? SDL_GetGamepadID(pad) : 0;
    if (!n && current) { free(devices); return; }   // do not interpret a failed snapshot as a topology change
    pad_selection.keep = coop;
    uint32_t wanted = input_pad_choose(&pad_selection, devices, n, preferred,
                                      coop ? cfg_value("DKB_PAD2_DEVICE") : "auto", current);
    if (current && current == wanted) { free(devices); return; }
    SDL_Gamepad *next = open_pad1_locked(devices, n, wanted, current, pad_selection.reserved);
    if (!next && current) {   // a failed arrival must not discard a still-working controller
        pad_selection.automatic = 1;
        free(devices);
        return;
    }
    if (next && SDL_GetGamepadID(next) != wanted) pad_selection.automatic = 1;
    free(devices);
    if (pad != next) pad2_next_scan = 0;
    // Release the old player 2 slot before the same SDL handle can carry player 1 input or rumble.
    if (pad2 && (!next || SDL_GetGamepadID(pad2) == SDL_GetGamepadID(next))) pad2_release();
    if (pad) {
        SDL_RumbleGamepad(pad, 0, 0, 0);
        SDL_RumbleGamepadTriggers(pad, 0, 0, 0);
        hd_detach(pad);
        SDL_CloseGamepad(pad); pad = NULL; sensor_pad = 0; sensor_ok = 0;
        pad_rumble = pad_switch = 0;
        motion_restart(motion_global());
        // Its gyro bias and an attempt collecting from it go with it; the next pad gets its own in pad_bias_select.
        motion_bias_reset(motion_global());
        calib_pad_name[0] = 0;
        plat_xchg32(&pad_layout_shown, -1);
        for (int i = 0; i < 4; i++) plat_xchg32(&pad_labels[i], PAD_LABEL_NONE);
        rt_log(current ? "input: gamepad released for selection change" : "input: gamepad disconnected");
        // Some Switch-mode clone pads (a Machenike G5 Pro over Bluetooth, #363) drop the link at their first HD
        // packets: after a disconnect that follows HD packets, the rest of the session uses the two-motor path.
        if (!current && hd_sent && !hd_failed) {
            hd_failed = 1;
            rt_log("input: HD rumble off for this session after a disconnect (rumble_hd = off keeps it off)");
        }
    }
    pad = next;
    pad1_used = 0;
    if (!pad) return;
    hd_attach(pad);
    pad_rumble = SDL_GetBooleanProperty(SDL_GetGamepadProperties(pad), SDL_PROP_GAMEPAD_CAP_RUMBLE_BOOLEAN, false);
    SDL_GamepadType gt = SDL_GetGamepadType(pad);
    // SDL types the Switch 2 controllers (Nintendo, 0x2066 to 0x2073; over USB SDL_hidapi_switch2.c, over Bluetooth
    // switch2.c's virtual gamepad) as their Switch 1 counterparts, but neither takes a Switch 1 HD packet: SDL's
    // Switch 2 driver refuses SDL_SendGamepadEffect, so with rumble_hd = auto such a pad would get no rumble at all.
    // Over USB they take the two-motor path (SDL plays it as the controller's own HD rumble at fixed frequencies).
    uint16_t vid = SDL_GetGamepadVendor(pad), pid = SDL_GetGamepadProduct(pad);
    int switch2 = vid == 0x057E && pid >= 0x2066 && pid <= 0x2073;
    pad_switch = !switch2 && (gt == SDL_GAMEPAD_TYPE_NINTENDO_SWITCH_PRO || gt == SDL_GAMEPAD_TYPE_NINTENDO_SWITCH_JOYCON_LEFT ||
                              gt == SDL_GAMEPAD_TYPE_NINTENDO_SWITCH_JOYCON_RIGHT || gt == SDL_GAMEPAD_TYPE_NINTENDO_SWITCH_JOYCON_PAIR);
    pad_east_a = SDL_GetGamepadButtonLabel(pad, SDL_GAMEPAD_BUTTON_EAST) == SDL_GAMEPAD_BUTTON_LABEL_A;
    for (int i = 0; i < 4; i++) {
        SDL_GamepadButtonLabel lb = SDL_GetGamepadButtonLabel(pad, pad_sdl[PAD_SOUTH + i]);
        plat_xchg32(&pad_labels[i], lb == SDL_GAMEPAD_BUTTON_LABEL_A          ? PAD_LABEL_A
                                            : lb == SDL_GAMEPAD_BUTTON_LABEL_B        ? PAD_LABEL_B
                                            : lb == SDL_GAMEPAD_BUTTON_LABEL_X        ? PAD_LABEL_X
                                            : lb == SDL_GAMEPAD_BUTTON_LABEL_Y        ? PAD_LABEL_Y
                                            : lb == SDL_GAMEPAD_BUTTON_LABEL_CROSS    ? PAD_LABEL_CROSS
                                            : lb == SDL_GAMEPAD_BUTTON_LABEL_CIRCLE   ? PAD_LABEL_CIRCLE
                                            : lb == SDL_GAMEPAD_BUTTON_LABEL_SQUARE   ? PAD_LABEL_SQUARE
                                            : lb == SDL_GAMEPAD_BUTTON_LABEL_TRIANGLE ? PAD_LABEL_TRIANGLE
                                                                                      : PAD_LABEL_NONE);
    }
    pad_layout = -1;
    int motion = SDL_GamepadHasSensor(pad, SDL_SENSOR_GYRO) && SDL_GamepadHasSensor(pad, SDL_SENSOR_ACCEL);
    uint16_t rv, rp;
    raw_ids(SDL_GetGamepadID(pad), &rv, &rp);
    rt_log("input: gamepad \"%s\" %04x:%04x%s (%s, %s, east button %s)", SDL_GetGamepadName(pad), rv, rp,
           steam_virtual(pad) ? " Steam Input" : "", pad_rumble ? "rumble" : "no rumble",
           motion ? "gyro and accelerometer" : "no motion sensors", pad_east_a ? "labelled A" : "not labelled A");
    if (switch2 && !hidapi_libusb_on && !SDL_IsJoystickVirtual(SDL_GetGamepadID(pad)))
        rt_log("input: Switch 2 controller %04x:%04x connected over USB while SDL libusb is off; "
               "plug it in before starting the game or set pad_libusb = on (F1 > Controls)", vid, pid);
}

// Under lock: the layout of the open gamepad, picked again when a setting or the gamepad changed; logs each change.
static int pad_layout_get(void) {
    unsigned ver = cfg_version();
    if (pad_layout >= 0 && ver == pad_layout_seen) return pad_layout;
    pad_layout_seen = ver;
    int was = pad_layout;
    const char *set = cfg_value("DKB_PAD_LAYOUT");
    pad_layout = input_pad_layout_pick(set, pad_east_a);
    if (pad_layout != was)
        rt_log("input: gamepad layout %s (pad_layout = %s)", pad_layout == PAD_LAYOUT_XBOX ? "xbox" : "nintendo", set);
    plat_xchg32(&pad_layout_shown, pad_layout);
    return pad_layout;
}

// The DKB_BIND_* values last applied, one per line; the tables are built again when one changes (the menu's remapping rows write
// them while the game runs). Under lock.
static unsigned binds_seen = ~0u;
static char binds_applied[4096];

static void binds_refresh(void) {
    unsigned v = cfg_version();
    if (v == binds_seen) return;
    binds_seen = v;
    char now[sizeof binds_applied];
    size_t len = 0;
    for (int a = 0; a < ACTION_COUNT; a++) {
        char var[32];
        snprintf(var, sizeof var, "DKB_BIND_%s", input_action_name(a));
        const char *s = cfg_get(var);
        len += (size_t)snprintf(now + len, len < sizeof now ? sizeof now - len : 0, "%s\n", s ? s : "");
    }
    if (!strcmp(now, binds_applied)) return;
    memcpy(binds_applied, now, sizeof now);
    input_map_configure();
}

// DKB_TEST_PAD=<lx>,<ly>,<rx>,<ry> (test runs): an SDL virtual gamepad whose sticks rest at these raw SDL axis values
// (-32768..32767, down is +y), attached before the first scan so it is the gamepad the game reads: drift and full
// deflection go through the same mapping and dead zone as a real pad.
static void test_pad_attach(void) {
    static SDL_Joystick *joy;   // kept open: a virtual joystick's axes are set through an open handle
    const char *e = cfg_get("DKB_TEST_PAD");
    int v[4];
    if (!e || !*e) return;
    if (sscanf(e, "%d,%d,%d,%d", &v[0], &v[1], &v[2], &v[3]) != 4) {
        rt_log("input: DKB_TEST_PAD=%s is not <lx>,<ly>,<rx>,<ry>; no test gamepad", e);
        return;
    }
    SDL_VirtualJoystickDesc d;
    SDL_INIT_INTERFACE(&d);
    d.type = SDL_JOYSTICK_TYPE_GAMEPAD;
    d.naxes = SDL_GAMEPAD_AXIS_COUNT;
    d.nbuttons = SDL_GAMEPAD_BUTTON_COUNT;
    d.name = "TotK test gamepad";
    SDL_JoystickID id = SDL_AttachVirtualJoystick(&d);
    joy = id ? SDL_OpenJoystick(id) : NULL;
    if (!joy) {
        rt_log("input: test gamepad not attached (%s)", SDL_GetError());
        return;
    }
    static const SDL_GamepadAxis axes[4] = {SDL_GAMEPAD_AXIS_LEFTX, SDL_GAMEPAD_AXIS_LEFTY, SDL_GAMEPAD_AXIS_RIGHTX,
                                            SDL_GAMEPAD_AXIS_RIGHTY};
    for (int i = 0; i < 4; i++)
        SDL_SetJoystickVirtualAxis(joy, axes[i], (Sint16)(v[i] < -32768 ? -32768 : v[i] > 32767 ? 32767 : v[i]));
    rt_log("input: test gamepad attached, sticks at %d,%d %d,%d", v[0], v[1], v[2], v[3]);
}

#ifdef _WIN32
// Query Windows' PnP device tree for currently connected USB devices without opening any device or sending any
// DeviceIoControl (unlike libusb_get_device_list, which can deadlock on XInput controllers such as the 8BitDo Pro 2,
// #627). cfgmgr32.dll is loaded at run time so the executable gains no extra import library.
static int win_usb_needs_libusb(uint16_t *vid, uint16_t *pid) {
    typedef unsigned long (WINAPI *SizeFn)(unsigned long *, const wchar_t *, unsigned long);
    typedef unsigned long (WINAPI *ListFn)(const wchar_t *, wchar_t *, unsigned long, unsigned long);
    enum { CR_OK = 0, CR_BUF_SMALL = 0x1A, FILTER_ENUM = 0x00000001, FILTER_PRESENT = 0x00000100 };
    _Static_assert(sizeof(wchar_t) == sizeof(uint16_t), "Windows wchar_t is 16-bit");
    HMODULE mod = LoadLibraryA("cfgmgr32.dll");
    if (!mod) return 0;
    SizeFn get_size = (SizeFn)(void *)GetProcAddress(mod, "CM_Get_Device_ID_List_SizeW");
    ListFn get_list = (ListFn)(void *)GetProcAddress(mod, "CM_Get_Device_ID_ListW");
    int found = 0;
    if (get_size && get_list) {
        unsigned long flags = FILTER_ENUM | FILTER_PRESENT;
        for (int tries = 0; tries < 4; tries++) {
            unsigned long len = 0;
            if (get_size(&len, L"USB", flags) != CR_OK || len < 2) break;
            wchar_t *buf = calloc((size_t)len + 2, sizeof *buf);
            if (!buf) break;
            unsigned long r = get_list(L"USB", buf, len, flags);
            if (r == CR_OK) {
                found = input_libusb_scan_id_list_u16((const uint16_t *)buf, vid, pid);
                free(buf);
                break;
            }
            free(buf);
            if (r != CR_BUF_SMALL) break;
        }
    }
    FreeLibrary(mod);
    return found;
}
#endif

// Before SDL_Init(SDL_INIT_GAMEPAD): decide whether SDL's HIDAPI layer may load libusb-1.0.dll (#627).
// SDL's LIBUSB_hid_enumerate calls libusb_get_device_list across every USB device before applying its whitelist,
// which can hang on Windows with XInput controllers such as the 8BitDo Pro 2. On Windows, auto enables libusb only
// when a controller that needs it (Switch 2 USB or Nintendo GameCube adapter) is already connected at start.
static void hidapi_libusb_configure(void) {
    const char *env = getenv("SDL_HIDAPI_LIBUSB");
    if (env && *env) {
        hidapi_libusb_on = SDL_GetHintBoolean(SDL_HINT_HIDAPI_LIBUSB, true) ? 1 : 0;
        if (!hidapi_libusb_logged) {
            hidapi_libusb_logged = 1;
            rt_log("input: SDL libusb %s (SDL_HIDAPI_LIBUSB=%s)", hidapi_libusb_on ? "on" : "off", env);
        }
        return;
    }
    const char *set = cfg_value("DKB_PAD_LIBUSB");
    uint16_t vid = 0, pid = 0;
    int has_usb = 0;
#ifdef _WIN32
    int is_win = 1;
    if (strcmp(set, "off") && strcmp(set, "0") && strcmp(set, "on") && strcmp(set, "1"))
        has_usb = win_usb_needs_libusb(&vid, &pid);
#else
    int is_win = 0;
#endif
    hidapi_libusb_on = input_libusb_decide(set, has_usb, is_win);
    SDL_SetHint(SDL_HINT_HIDAPI_LIBUSB, hidapi_libusb_on ? "1" : "0");
    if (!hidapi_libusb_logged) {
        hidapi_libusb_logged = 1;
        if (is_win && has_usb && hidapi_libusb_on)
            rt_log("input: SDL libusb on for USB device %04x:%04x (pad_libusb = %s)", vid, pid, set);
        else if (is_win && !hidapi_libusb_on && strcmp(set, "off") && strcmp(set, "0"))
            rt_log("input: SDL libusb off (no Switch 2 controller or GameCube adapter on USB at start; pad_libusb = %s)", set);
        else
            rt_log("input: SDL libusb %s (pad_libusb = %s)", hidapi_libusb_on ? "on" : "off", set);
    }
}

static void start(void) {
    binds_refresh();
    const char *e = cfg_get("DKB_INPUT");
    if (e && !strcmp(e, "none")) { state = -1; rt_log("input: disabled (DKB_INPUT=none)"); return; }
    steam_reveal();
    hidapi_libusb_configure();
    if (!SDL_Init(SDL_INIT_GAMEPAD)) { state = -1; rt_log("input: SDL gamepad init failed (%s), keyboard only", SDL_GetError()); }
    else state = 1;
#ifdef _WIN32
    if (state == 1) {   // before the first scan, so the pad found there is attached
        if (!strcmp(cfg_value("DKB_RENHDRUM"), "off")) rt_log("input: RenHDrum off (renhdrum = off)");
        else {
            rh_set_switch_gen(rt_game_version ? 1 : 2);   // Switch 2 mode for Bananza
            plat_xchg32(&hd_loaded, rh_load());
            int en = plat_cas32(&hd_enabled, -1, -1);
            if (hd_is_loaded() && en >= 0) rh_set_enabled(en);   // a setting applied before the library loaded
            rt_log(hd_is_loaded() ? "input: RenHDrum loaded (%s)" : "input: RenHDrum not used (%s)", rh_status_line());
        }
    }
#endif
    if (state == 1) test_pad_attach();
    if (state == 1) switch2_start();   // Switch 2 controllers over Bluetooth, as virtual gamepads (DKB_SWITCH2)
    if (state == 1) {
        scan_pads();
        if (!pad) rt_log("input: no gamepad (keyboard only until one is connected)");
    }
    if (state == -1) state = 2;   // keyboard only
}

static void stick_bits(uint64_t *b, int32_t x, int32_t y, int first) {
    if (x < -STICK_DIR) *b |= 1ull << (first + 0);
    if (y > STICK_DIR) *b |= 1ull << (first + 1);
    if (x > STICK_DIR) *b |= 1ull << (first + 2);
    if (y < -STICK_DIR) *b |= 1ull << (first + 3);
}

static void pick(int32_t *x, int32_t *y, int32_t kx, int32_t ky) {
    int64_t a = (int64_t)*x * *x + (int64_t)*y * *y, b = (int64_t)kx * kx + (int64_t)ky * ky;
    if (b > a) { *x = kx; *y = ky; }
}

// pad_background = 0 (DKB_PAD_BACKGROUND, live): the gamepads count only while the game window is in front, as the
// keyboard always does (ikb_foreground). With 1, the default, they also play while another window is in front.
static int pad_in_background(void) {
    return !cfg_bool("DKB_PAD_BACKGROUND") && !ikb_foreground();
}

static int pad_any_held(const uint8_t pd[PAD_COUNT]) {
    for (int p = PAD_SOUTH; p < PAD_COUNT; p++)
        if (pd[p]) return 1;
    return 0;
}

// Under lock, state 1: the open gamepad's inputs by position (pd[PAD_*] != 0 held); 0 without a connected gamepad.
// While pad_background = 0 drops them (pad_dropped), pd stays all zero and the result is still 1: the pad is connected.
static int pad_physical(uint8_t pd[PAD_COUNT]) {
    if (pad_device_seen != cfg_version() || plat_now_ns() / 1000000u >= next_scan) { next_scan = plat_now_ns() / 1000000u + RESCAN_MS; scan_pads(); }
    SDL_UpdateGamepads();
    pad_dropped = 0;
    if (!pad || !SDL_GamepadConnected(pad)) {
        uint64_t empty = 0;
        input_hold_gate(&pad_fullscreen_gate, 0, plat_now_ns(), &empty);
        pad_fullscreen_pending = 0;
        return 0;
    }
    for (int p = PAD_SOUTH; p < PAD_ZL; p++) pd[p] = SDL_GetGamepadButton(pad, pad_sdl[p]);
    pd[PAD_ZL] = SDL_GetGamepadAxis(pad, SDL_GAMEPAD_AXIS_LEFT_TRIGGER) > TRIGGER_ON;
    pd[PAD_ZR] = SDL_GetGamepadAxis(pad, SDL_GAMEPAD_AXIS_RIGHT_TRIGGER) > TRIGGER_ON;
    for (int p = PAD_ZR + 1; p < PAD_COUNT; p++) pd[p] = SDL_GetGamepadButton(pad, pad_sdl[p]);   // false without paddles
    // The guide button counts as held too: the press that opened the Xbox Game Bar must not open the menu on return.
    int held = pad_any_held(pd) || SDL_GetGamepadButton(pad, SDL_GAMEPAD_BUTTON_GUIDE);
    if (input_background_gate(&pad_bg_latch, pad_in_background(), held)) {
        memset(pd, 0, PAD_COUNT);
        uint64_t empty = 0;
        input_hold_gate(&pad_fullscreen_gate, 0, plat_now_ns(), &empty);
        pad_fullscreen_pending = 0;
        pad_dropped = 1;
        return 1;
    }
    SDL_JoystickID id = SDL_GetGamepadID(pad);
    if (pad_fullscreen_gate.device != id) pad_fullscreen_pending = 0;
    uint64_t shortcut = (pd[PAD_START] ? 1ull << B_PLUS : 0) | (pd[PAD_BACK] ? 1ull << B_MINUS : 0);
    if (cfg_bool("DKB_PAD_SHORTCUTS") && cfg_bool("DKB_PAD_FULLSCREEN_HOLD"))
        pad_fullscreen_pending |= input_hold_gate(&pad_fullscreen_gate, id, plat_now_ns(), &shortcut);
    else {
        pad_fullscreen_gate = (InputHoldGate){0};
        pad_fullscreen_pending = 0;
    }
    // Consume physical buttons before remapping: the fixed shortcut neither depends on
    // the player's bindings nor swallows another controller's or the keyboard's inputs.
    if (!(shortcut & (1ull << B_PLUS))) pd[PAD_START] = 0;
    if (!(shortcut & (1ull << B_MINUS))) pd[PAD_BACK] = 0;
    return 1;
}

static int pad_fullscreen_take(void) {
    int toggle = pad_fullscreen_pending;
    pad_fullscreen_pending = 0;
    return toggle;
}

// Under lock, state 1: the open gamepad's buttons (Switch bits after DKB_PAD_LAYOUT and the DKB_BIND_* lines) and
// sticks; 0 without a connected gamepad.
static int pad_read(uint64_t *b, int32_t sl[2], int32_t sr[2]) {
    uint8_t pd[PAD_COUNT] = {0};
    if (!pad_physical(pd)) return 0;
    if (pad_dropped) return 1;   // connected, nothing held, sticks centred
    *b |= input_map_pad_buttons(pd, pad_layout_get());
    float dead = stick_dead_get();
    stick(SDL_GAMEPAD_AXIS_LEFTX, SDL_GAMEPAD_AXIS_LEFTY, dead, sl);
    stick(SDL_GAMEPAD_AXIS_RIGHTX, SDL_GAMEPAD_AXIS_RIGHTY, dead, sr);
    if (pad_any_held(pd) || abs(sl[0]) > STICK_DIR || abs(sl[1]) > STICK_DIR || abs(sr[0]) > STICK_DIR ||
        abs(sr[1]) > STICK_DIR)
        pad1_used = 1;
    return 1;
}

static void poll_merged(uint64_t *buttons, int32_t *lx, int32_t *ly, int32_t *rx, int32_t *ry) {
    uint64_t b = 0;
    int32_t sl[2] = {0, 0}, sr[2] = {0, 0};
    static int guide_held;
    int guide_toggle = 0;
    plat_mutex_lock(&lock);
    mouse_direct_mode();
    if (!state) start();
    if (state > 0) {
        binds_refresh();
        if (state == 1) {
            pad_read(&b, sl, sr);
            // The guide button (Xbox, PS) opens or closes the menu on its press edge and is no game input (TotK Recomp #826).
            int g = cfg_bool("DKB_PAD_SHORTCUTS") && !pad_dropped && pad && SDL_GamepadConnected(pad) && SDL_GetGamepadButton(pad, SDL_GAMEPAD_BUTTON_GUIDE);
            guide_toggle = g && !guide_held;
            guide_held = g;
        }
        if (ikb_foreground()) {
            uint8_t down[KEY_COUNT] = {0};
            // Mouse buttons count only while the cursor is captured, and a button already held when the capture began
            // (the click that refocused the window) is ignored until it is released.
            static int was_captured;
            static uint8_t mouse_ignore[KEY_COUNT];
            int cap = ikb_captured();
            for (int k = 1; k < KEY_COUNT; k++) {
                down[k] = ikb_down(k);
                if (k < KEY_MOUSE_L || k > KEY_MOUSE_X2) continue;
                if (cap && !was_captured) mouse_ignore[k] = down[k];
                if (!down[k]) mouse_ignore[k] = 0;
                if (!cap || mouse_ignore[k]) down[k] = 0;
            }
            was_captured = cap;
            b |= input_map_buttons(down);
            int32_t k[2];
            input_map_stick(down, 0, k);
            pick(&sl[0], &sl[1], k[0], k[1]);
            input_map_stick(down, 1, k);
            pick(&sr[0], &sr[1], k[0], k[1]);
            mouse_camera(k);
            pick(&sr[0], &sr[1], k[0], k[1]);
        }
    }
    script_apply(&b, sl, sr);
    rec_apply(b, sl, sr);
    int fullscreen = pad_fullscreen_take();
    static int combo_held;
    int32_t st[4] = {sl[0], sl[1], sr[0], sr[1]};
    // Keep the original merged Minus+Plus settings shortcut unless fullscreen is opted in.
    int toggle = 0;
    int shortcuts = cfg_bool("DKB_PAD_SHORTCUTS");   // 0: the controller has no shortcuts, every button goes to the game
    if (shortcuts && !cfg_bool("DKB_PAD_FULLSCREEN_HOLD"))
        toggle = input_menu_gate(&combo_held, menu_is_open(), &b, st);
    else {
        combo_held = 0;
        if (menu_is_open()) { b = 0; st[0] = st[1] = st[2] = st[3] = 0; }
    }
    static int overlay_held;   // L3+R3 step the performance overlay (F10)
    int overlay = shortcuts ? input_overlay_gate(&overlay_held, &b) : 0;
    sl[0] = st[0], sl[1] = st[1], sr[0] = st[2], sr[1] = st[3];
    plat_mutex_unlock(&lock);
    if (fullscreen) gfx_window_toggle_fullscreen();
    if (toggle || guide_toggle) menu_toggle();
    if (overlay) menu_perf_cycle();
    stick_bits(&b, sl[0], sl[1], B_SL_LEFT);
    stick_bits(&b, sr[0], sr[1], B_SR_LEFT);
    *buttons = b; *lx = sl[0]; *ly = sl[1]; *rx = sr[0]; *ry = sr[1];
}

// Text entry (swkbd_*.c): while it is open the game reads no input, as behind the keyboard applet; after it closes
// the game reads none until every button and stick direction is released, so the press that closed it stays there.
// g_block: 0 off, 1 text entry open, 2 closed, waiting for the release. The cursor is released while it is open.
static volatile int32_t g_block;
static volatile int32_t g_menu;   // the in-game menu, the same way (input_menu)

int input_mouse_direct(float degrees[2]) {
    plat_mutex_lock(&lock);
    if (!mouse_direct_mode()) {
        degrees[0] = degrees[1] = 0;
        plat_mutex_unlock(&lock);
        return 0;   // leave raw motion for the original mouse-to-stick path
    }
    uint64_t frame = __atomic_load_n(&gfx_counters.frames, __ATOMIC_RELAXED);
    // A slow frame must retain mouse distance. Only leaving the manual camera drops pending motion.
    int continuous = mouse_direct_frame != ~0ull && frame - mouse_direct_frame <= 2;
    int32_t dx, dy;
    ikb_mouse_take(&dx, &dy);
    mouse_direct_frame = frame;
    const char *in = cfg_get("DKB_INPUT");
    int enabled = ikb_captured() && ikb_foreground() && !g_block && !g_menu &&
                  !(in && !strcmp(in, "none"));
    // Degrees per raw count at sensitivity 1; the setting scales mouse distance linearly.
    float scale = mouse_sens_get() * 0.064f;
    // Discard motion accumulated while a scripted camera or a menu owned the view.
    degrees[0] = enabled && continuous ? dx * scale : 0;
    degrees[1] = enabled && continuous ? dy * scale : 0;
    plat_mutex_unlock(&lock);
    return enabled && scale > 0;
}

int input_mouse_direct_recent(void) {
    plat_mutex_lock(&lock);
    uint64_t frame = __atomic_load_n(&gfx_counters.frames, __ATOMIC_RELAXED);
    int recent = mouse_direct_frame != ~0ull && frame - mouse_direct_frame <= 2;
    plat_mutex_unlock(&lock);
    return recent;
}

int input_cursor_allowed(void) {
    const char *in = cfg_get("DKB_INPUT");
    return g_block != 1 && g_menu != 1 && mouse_sens_get() > 0 && !(in && !strcmp(in, "none"));
}

void input_block(int on) {
    plat_xchg32(&g_block, on ? 1 : 2);
    ikb_cursor_update();
}

// The in-game menu (ui/menu.cpp) blocks the game's input the same way: g_menu 0 closed, 1 open, 2 closed, waiting for
// the release. The cursor is released while it is open, for the menu's mouse.
void input_menu(int open) {
    plat_xchg32(&g_menu, open ? 1 : 2);
    if (!open) ikb_menu_closed();   // the capture before Esc comes back
    ikb_cursor_update();
}

// 1 while flag (g_block, g_menu) blocks the game's input; state 2 ends at the first poll with nothing held.
static int blocked(volatile int32_t *flag, uint64_t buttons) {
    int32_t k = *flag;
    return k && !(k == 2 && !buttons && plat_cas32(flag, 0, 2) == 2);
}

void input_poll(uint64_t *buttons, int32_t *lx, int32_t *ly, int32_t *rx, int32_t *ry) {
    poll_merged(buttons, lx, ly, rx, ry);
    int text = blocked(&g_block, *buttons), menu = blocked(&g_menu, *buttons);
    if (!text && !menu) return;
    *buttons = 0; *lx = *ly = *rx = *ry = 0;
}

void input_poll_ui(uint64_t *buttons, int32_t *lx, int32_t *ly, int32_t *rx, int32_t *ry) {
    poll_merged(buttons, lx, ly, rx, ry);
}

int input_pad_read(uint64_t *buttons, int32_t *lx, int32_t *ly) {
    uint64_t b = 0;
    int32_t sl[2] = {0, 0}, sr[2] = {0, 0};
    plat_mutex_lock(&lock);
    if (!state) start();
    if (state > 0) binds_refresh();
    int ok = state == 1 && pad_read(&b, sl, sr);
    int toggle = pad_fullscreen_take();
    plat_mutex_unlock(&lock);
    if (toggle) gfx_window_toggle_fullscreen();
    *buttons = b;
    *lx = sl[0];
    *ly = sl[1];
    return ok;
}

// Player 2 uses a saved controller or the first eligible SDL gamepad in Auto. Player 1 always has priority. Under lock.
static void pad2_scan(void) {
    SDL_JoystickID p1 = pad && SDL_GamepadConnected(pad) ? SDL_GetGamepadID(pad) : 0;
    SDL_JoystickID current = pad2 && SDL_GamepadConnected(pad2) ? SDL_GetGamepadID(pad2) : 0;
    if (!p1 || !current || current == p1) {
        pad2_release();
        current = 0;
    }
    if (!p1) return;
    unsigned version = cfg_version();
    uint64_t now = plat_now_ns() / 1000000u;
    if (pad2_config_seen == version && pad2_next_scan && (current || now < pad2_next_scan)) return;
    pad2_config_seen = version;
    InputPadDevice *devices;
    int n = devices_locked(&devices);
    const char *preferred = cfg_value("DKB_PAD2_DEVICE");
    uint32_t want = input_pad2_choose(devices, n, p1, current, preferred);
    if (want != current) {
        pad2_release();
        if (want) pad2 = open_pad_locked(want);
        if (!pad2 && !strcmp(preferred, "auto"))
            pad2 = open_next_pad_locked(devices, n, want, p1);
    }
    free(devices);
    pad2_next_scan = now + RESCAN_MS;
    if (want == current || !pad2) return;
    pad2_east_a = SDL_GetGamepadButtonLabel(pad2, SDL_GAMEPAD_BUTTON_EAST) == SDL_GAMEPAD_BUTTON_LABEL_A;
    rt_log("input: player 2 gamepad \"%s\" (ID %u; player 1 is ID %u, its rumble goes to it, motion follows player 1)",
           SDL_GetGamepadName(pad2), (unsigned)SDL_GetGamepadID(pad2), (unsigned)p1);
}

int input_poll2(uint64_t *buttons, int32_t *lx, int32_t *ly, int32_t *rx, int32_t *ry) {
    uint64_t b = 0;
    int32_t sl[2] = {0, 0}, sr[2] = {0, 0};
    int on = 0;
    plat_mutex_lock(&lock);
    if (!state) start();
    if (state == 1 && !cfg_bool("DKB_COOP")) pad2_release();
    if (state == 1 && cfg_bool("DKB_COOP")) {
        pad2_scan();
        if (pad2) {
            on = 1;
            uint8_t pd[PAD_COUNT] = {0};
            for (int p = PAD_SOUTH; p < PAD_ZL; p++) pd[p] = SDL_GetGamepadButton(pad2, pad_sdl[p]);
            pd[PAD_ZL] = SDL_GetGamepadAxis(pad2, SDL_GAMEPAD_AXIS_LEFT_TRIGGER) > TRIGGER_ON;
            pd[PAD_ZR] = SDL_GetGamepadAxis(pad2, SDL_GAMEPAD_AXIS_RIGHT_TRIGGER) > TRIGGER_ON;
            for (int p = PAD_ZR + 1; p < PAD_COUNT; p++) pd[p] = SDL_GetGamepadButton(pad2, pad_sdl[p]);
            if (!input_background_gate(&pad2_bg_latch, pad_in_background(), pad_any_held(pd))) {
                b = input_map_pad_buttons(pd, input_pad_layout_pick(cfg_value("DKB_PAD_LAYOUT"), pad2_east_a));
                float dead = stick_dead_get();
                input_pad_stick(SDL_GetGamepadAxis(pad2, SDL_GAMEPAD_AXIS_LEFTX), -(int32_t)SDL_GetGamepadAxis(pad2, SDL_GAMEPAD_AXIS_LEFTY), dead, sl);
                input_pad_stick(SDL_GetGamepadAxis(pad2, SDL_GAMEPAD_AXIS_RIGHTX), -(int32_t)SDL_GetGamepadAxis(pad2, SDL_GAMEPAD_AXIS_RIGHTY), dead, sr);
                // Player 2 plays while player 1's gamepad never has: hand player 1 over at the next scan_pads
                // (pad_physical). Marking pad1_used keeps a failed open from asking again on every poll.
                if (!pad1_used && pad && SDL_GamepadConnected(pad) &&
                    (b || abs(sl[0]) > STICK_DIR || abs(sl[1]) > STICK_DIR || abs(sr[0]) > STICK_DIR || abs(sr[1]) > STICK_DIR)) {
                    pad1_used = 1;
                    pad_selection.takeover = SDL_GetGamepadID(pad2);
                    next_scan = 0;
                    rt_log("input: \"%s\" takes over player 1: player 1's gamepad \"%s\" has had no input since it was opened",
                           SDL_GetGamepadName(pad2), SDL_GetGamepadName(pad));
                }
            }
        }
    }
    if (cfg_bool("DKB_COOP")) on |= live_read(&live2, &b, sl, sr);
    plat_mutex_unlock(&lock);
    if (g_block || g_menu) b = 0, sl[0] = sl[1] = sr[0] = sr[1] = 0;   // a text entry or the menu holds both players
    stick_bits(&b, sl[0], sl[1], B_SL_LEFT);
    stick_bits(&b, sr[0], sr[1], B_SR_LEFT);
    *buttons = b; *lx = sl[0]; *ly = sl[1]; *rx = sr[0]; *ry = sr[1];
    return on;
}

uint16_t rumble_motor(float a, float curve, float strength) {
    if (!(a > 0) || !(strength > 0)) return 0;
    float v = powf(a > 1 ? 1 : a, curve) * strength * 65535.0f + 0.5f;
    return v >= 65535.0f ? 65535 : (uint16_t)v;
}

int input_pad_layout(void) {
    return (int)plat_cas32(&pad_layout_shown, 0, 0);
}

int input_sony_pad_present(void) {
    const char *e = cfg_get("DKB_INPUT");
    if (e && !strcmp(e, "none")) return 0;
    // pad_libusb is decided here too, before this first SDL_Init: SDL reads its libusb hint only when HIDAPI starts
    // (SDL_hid_init), and on Linux the subsystem stays up for start(). One decision for both calls means start() never
    // depends on the quit below taking HIDAPI back down.
    hidapi_libusb_configure();
    // SDL_Init counts its callers, so start() initialising the subsystem again later is harmless.
    if (!SDL_Init(SDL_INIT_GAMEPAD)) {
        rt_log("input: PlayStation prompts: SDL gamepad init failed (%s)", SDL_GetError());
        return 0;
    }
    // A pad is not always listed right after SDL_Init: a DualSense on Bluetooth showed up only at the input thread's
    // first scan, so the prompts stayed Switch. Poll for up to PAD_WAIT_MS until one is listed (a start without a pad
    // waits that long once).
    enum { PAD_WAIT_MS = 800, PAD_POLL_MS = 20 };
    int n = 0, sony = 0, waited = 0;
    char seen[160] = "";
    for (;;) {
        SDL_UpdateGamepads();
        SDL_JoystickID *ids = SDL_GetGamepads(&n);
        for (int i = 0; ids && i < n && !sony; i++) {
            SDL_GamepadType t = SDL_GetGamepadTypeForID(ids[i]);
            sony = t == SDL_GAMEPAD_TYPE_PS3 || t == SDL_GAMEPAD_TYPE_PS4 || t == SDL_GAMEPAD_TYPE_PS5;
            const char *name = SDL_GetGamepadNameForID(ids[i]);
            snprintf(seen, sizeof seen, "%s", name ? name : "?");
        }
        SDL_free(ids);
        if (n > 0 || waited >= PAD_WAIT_MS) break;
        plat_sleep_ms(PAD_POLL_MS);
        waited += PAD_POLL_MS;
    }
    if (sony) rt_log("input: PlayStation pad at start: \"%s\" (after %d ms)", seen, waited);
    else if (n) rt_log("input: no PlayStation pad at start (\"%s\"): Switch prompts", seen);
    else rt_log("input: no gamepad listed within %d ms of start: Switch prompts", waited);
    // The probe runs on whichever thread opens the RomFS first. On Windows and macOS SDL ties its device notification
    // (a message window, a run loop) to the thread that initialised the subsystem: release it so start() initialises
    // it again on the input thread.
    // On Linux keep it. There SDL has one udev monitor for all its subsystems, and the window thread polls it from its
    // event pump (SDL_PumpEvents, SDL_UDEV_Poll in SDL's core/linux/SDL_udev.c). Gamepads hold the only reference, so
    // this quit frees the monitor while that poll may be reading it: an input device added at that moment (a
    // controller, or the touchscreen a streaming host such as Sunshine adds when a client connects) crashed the game
    // in libSDL3 about a second after start. start() initialising the subsystem again only counts up.
#ifndef __linux__
    SDL_QuitSubSystem(SDL_INIT_GAMEPAD);
#endif
    return sony;
}

int input_pad_label(int pad_id) {
    if (pad_id < PAD_SOUTH || pad_id > PAD_NORTH) return PAD_LABEL_NONE;
    return (int)plat_cas32(&pad_labels[pad_id - PAD_SOUTH], 0, 0);
}

void input_map_snapshot(InputMap *m) {
    plat_mutex_lock(&lock);
    if (!state) start();
    if (state > 0) binds_refresh();
    *m = input_map;
    plat_mutex_unlock(&lock);
}

int input_capture(int reset, int *id) {
    static uint8_t prev_k[KEY_COUNT], prev_p[PAD_COUNT];
    static int prev_esc;
    uint8_t k[KEY_COUNT] = {0}, p[PAD_COUNT] = {0};
    int fg = ikb_foreground();
    for (int i = 1; i < KEY_COUNT; i++) k[i] = fg && ikb_down(i);
    int esc = fg && ikb_escape();
    plat_mutex_lock(&lock);
    if (!state) start();
    if (state == 1) pad_physical(p);
    int toggle = pad_fullscreen_take();
    plat_mutex_unlock(&lock);
    if (toggle) gfx_window_toggle_fullscreen();
    int got = INPUT_CAPTURE_NONE;
    if (!reset) {
        if (esc && !prev_esc) got = INPUT_CAPTURE_CANCEL;
        for (int i = 1; i < KEY_COUNT && !got; i++)
            if (k[i] && !prev_k[i]) got = INPUT_CAPTURE_KEY, *id = i;
        for (int i = 1; i < PAD_COUNT && !got; i++)
            if (p[i] && !prev_p[i]) got = INPUT_CAPTURE_PAD, *id = i;
    }
    memcpy(prev_k, k, sizeof k);
    memcpy(prev_p, p, sizeof p);
    prev_esc = esc;
    return got;
}

int input_rumble_triggers_enabled(void) {
    return cfg_bool("DKB_RUMBLE_TRIGGERS");
}

// Under lock: the open pad is a Switch 2 controller over Bluetooth (switch2.c's virtual gamepad), which takes the game's
// vibration as HD samples through input_rumble_stream and nothing from the two paths below. Checked on each call: the
// controller registers its gamepad only once it is attached, after SDL may already have listed it.
static int pad_s2(void) {
    return state == 1 && pad && switch2_owns(SDL_GetGamepadID(pad));
}

int input_hd_vibration(int side, float al, float fl, float ah, float fh) {
#ifdef _WIN32
    return hd_is_loaded() ? rh_vibration(side, al, fl, ah, fh) : 0;
#else
    (void)side; (void)al; (void)fl; (void)ah; (void)fh;
    return 0;
#endif
}

void input_hd_permit(int on) {
#ifdef _WIN32
    if (hd_is_loaded()) rh_permit(on);
#else
    (void)on;
#endif
}

void input_hd_set_enabled(int on) {
#ifdef _WIN32
    plat_xchg32(&hd_enabled, on);
    if (hd_is_loaded()) rh_set_enabled(on);
#else
    (void)on;
#endif
}

void input_shutdown(void) {
    rec_flush_all();   // plat_exit runs no atexit handler: close the recording and write its scenario folder here
#ifdef _WIN32
    if (!hd_is_loaded()) return;
    plat_mutex_lock(&lock);   // not the crash path: it may stop pads the input thread is using
    rh_shutdown();
    plat_xchg32(&hd_loaded, 0);
    plat_mutex_unlock(&lock);
#endif
}

int input_rumble_stream(const float v[2][4]) {
    int ok = 0;
    plat_mutex_lock(&lock);
    if (pad_s2()) ok = switch2_rumble_hd(SDL_GetGamepadID(pad), v);
    plat_mutex_unlock(&lock);
    return ok;
}

// Under lock: the open pad takes HD packets (a Switch pad, DKB_RUMBLE_HD not off).
static int pad_hd(void) {
    return state == 1 && pad && pad_switch && !hd_failed && strcmp(cfg_value("DKB_RUMBLE_HD"), "off") != 0 && !pad_s2() && !pad_hd_claimed();
}

int input_rumble_hd(const float v[2][4], uint32_t ms) {
    int ok = 0;
    plat_mutex_lock(&lock);
    if (pad_hd()) {
        // SDL's driver stamps the packet counter itself; the packet has no subcommand byte.
        uint8_t pkt[10];
        const float zero[2][4] = { { 0, 160, 0, 320 }, { 0, 160, 0, 320 } };
        switch_rumble_packet(ms ? v : zero, pkt);
        ok = SDL_SendGamepadEffect(pad, pkt, sizeof pkt);
        if (ok && ms) hd_sent = 1;
    }
    plat_mutex_unlock(&lock);
    return ok;
}

int input_rumble(uint16_t low, uint16_t high, uint32_t ms) {
    int ok = 0;
    static int triggers = -1;
    static unsigned seen;
    if (triggers < 0 || seen != cfg_version()) seen = cfg_version(), triggers = input_rumble_triggers_enabled();
    plat_mutex_lock(&lock);
    if (state == 1 && pad && pad_rumble && !pad_hd() && !pad_s2() && !pad_hd_claimed()) {
        ok = SDL_RumbleGamepad(pad, low, high, ms);
        if (triggers) SDL_RumbleGamepadTriggers(pad, high, high, ms);   // unsupported pads return false: ignored
    }
    plat_mutex_unlock(&lock);
    return ok;
}

int input_rumble2(uint16_t low, uint16_t high, uint32_t ms) {
    int ok = 0;
    plat_mutex_lock(&lock);
    if (state == 1 && cfg_bool("DKB_COOP") && pad2 && pad && SDL_GamepadConnected(pad) &&
        SDL_GetBooleanProperty(SDL_GetGamepadProperties(pad2), SDL_PROP_GAMEPAD_CAP_RUMBLE_BOOLEAN, false))
        ok = SDL_RumbleGamepad(pad2, low, high, ms);
    plat_mutex_unlock(&lock);
    return ok;
}

// SDL gamepad sensor axes (SDL_sensor.h, a gamepad held in front of you): x to the right, y up out of the face (lying
// flat face up, +y points at the ceiling), z toward the player (out of the bottom edge). The accelerometer reads the
// push against gravity in m/s^2 (lying flat: y = +9.81); the gyro reads rad/s, counter-clockwise positive (right hand).
// Switch six-axis axes (nn::hid, as MacNativeGames' GCMotion feed and its Pro Controller HID path use them): x to the
// right, y toward the top edge (away from the player), z out of the face; acceleration as gravity reads (lying flat:
// z = -1 G). So Switch x = SDL x, Switch y = -SDL z, Switch z = SDL y: a rotation (right-handed to right-handed), so the
// gyro keeps its sense, while the acceleration is also negated (push -> gravity) and scaled to G.
void input_motion_axes(const float a[3], const float g[3], double acc[3], double gyro[3]) {
    acc[0] = -a[0] / SDL_STANDARD_GRAVITY;
    acc[1] = a[2] / SDL_STANDARD_GRAVITY;
    acc[2] = -a[1] / SDL_STANDARD_GRAVITY;
    gyro[0] = g[0];
    gyro[1] = -g[2];
    gyro[2] = g[1];
}

static int has_motion(SDL_Gamepad *g) {
    return SDL_GamepadHasSensor(g, SDL_SENSOR_GYRO) && SDL_GamepadHasSensor(g, SDL_SENSOR_ACCEL);
}

// The gyro bias's pad identity and selection below come from TotK Recomp's input.c at 889da4e (pull request #1197 and
// its follow-up 0efa904, MIT).
// Copy a controller name into cap bytes without splitting a UTF-8 sequence: a name cut mid-character would show as
// garbage in the menu and be written to dkb.ini the same way.
static void copy_name(char *dst, size_t cap, const char *src) {
    if (!src) src = "";
    size_t n = strlen(src);
    if (n >= cap) {
        n = cap - 1;
        while (n > 0 && ((unsigned char)src[n] & 0xC0) == 0x80) n--;   // back off to the start of the character
    }
    memcpy(dst, src, n);
    dst[n] = 0;
}

// Under lock: the identity of src (motion_source) for the saved bias. Its name, plus a hash of SDL's serial when the pad
// reports one (Switch and PlayStation pads report their Bluetooth address), so two controllers of one model keep their
// own bias; the hash keeps the address out of dkb.ini and the log, which players post with bug reports.
static void pad_identity(SDL_Gamepad *src, char *dst, size_t cap) {
    const char *name = SDL_GetGamepadName(src), *serial = SDL_GetGamepadSerial(src);
    char id[160];
    if (serial && *serial) {
        uint32_t h = 2166136261u;   // FNV-1a
        for (const char *c = serial; *c; c++) h = (h ^ (uint8_t)*c) * 16777619u;
        snprintf(id, sizeof id, "%s #%08x", name ? name : "", h);
    } else snprintf(id, sizeof id, "%s", name ? name : "");
    // Steam's virtual pad takes the name of the controller behind it but sends Steam's corrected motion: its bias is
    // its own (pad_bias_select would otherwise load the raw controller's). A controller read past Steam Input sends
    // what Steam set it to: on the Steam Controller that is motion the controller already corrected, so the bias of the
    // same controller read with Steam closed does not apply either.
    if (steam_virtual(src)) strncat(id, " (Steam Input)", sizeof id - strlen(id) - 1);
    else if (steam_hidden_n && steam_hidden_id(SDL_GetGamepadID(src)))
        strncat(id, " (under Steam)", sizeof id - strlen(id) - 1);
    copy_name(dst, cap, id);
}

// Under lock, for each gamepad the sensor code sees (a first one, one connected after another went away, or another
// one chosen as Controller Device): the previous controller's bias and any attempt still collecting from it are
// dropped, then the bias saved in dkb.ini is taken when gyro_bias_pad names this controller. It is taken with
// gyro_calibration off too: the switch only decides whether motion_feed subtracts it, so turning the switch on mid-run
// applies the saved bias.
static void pad_bias_select(SDL_Gamepad *src) {
    char id[128];
    pad_identity(src, id, sizeof id);
    motion_bias_reset(motion_global());
    calib_pad_name[0] = 0;
    const char *saved = cfg_get("DKB_GYRO_BIAS_PAD");
    if (saved && !strcmp(saved, id)) {
        motion_bias_load(motion_global());
        copy_name(calib_pad_name, sizeof calib_pad_name, SDL_GetGamepadName(src));
        rt_log("input: gyro bias loaded from dkb.ini for %s", calib_pad_name);
    }
}

// Under lock: the gamepad the sensors are read from, NULL without one. The open pad when it has a gyro and an
// accelerometer, or when Steam hid nothing. Otherwise (Steam's virtual pad, which has neither) the first controller
// Steam hid that has both, looked for once a RESCAN_MS; one without them is not opened again until it reconnects.
static SDL_Gamepad *motion_source(void) {
    static SDL_JoystickID rejected[8];
    if (motion_extra && !SDL_GamepadConnected(motion_extra)) {
        rt_log("input: \"%s\" (motion only) disconnected", SDL_GetGamepadName(motion_extra));
        SDL_CloseGamepad(motion_extra);
        motion_extra = NULL;
    }
    int pad_on = pad && SDL_GamepadConnected(pad);
    // Newer Steam clients give the virtual pad motion too, but already corrected by Steam (and gated by the layout's
    // gyro settings). Under Steam Input the real controller's raw sensors come first; the virtual pad's are the fallback.
    if (pad_on && has_motion(pad) && !(steam_hidden_n && steam_virtual(pad))) {
        if (motion_extra) { SDL_CloseGamepad(motion_extra); motion_extra = NULL; }
        return pad;
    }
    if (!motion_extra && steam_hidden_n && plat_now_ns() / 1000000u >= next_motion_scan) {
        next_motion_scan = plat_now_ns() / 1000000u + RESCAN_MS;
        int n = 0;
        SDL_JoystickID *ids = SDL_GetGamepads(&n), skip = pad_on ? SDL_GetGamepadID(pad) : 0;
        for (int i = 0; ids && i < n && !motion_extra; i++) {
            int seen = 0;
            for (int r = 0; r < 8; r++) seen |= rejected[r] == ids[i];
            if (ids[i] == skip || seen || !steam_hidden_id(ids[i])) continue;
            SDL_Gamepad *g = SDL_OpenGamepad(ids[i]);
            if (g && has_motion(g)) {
                motion_extra = g;
                rt_log("input: motion from \"%s\" (%04x:%04x), the controller behind Steam Input's virtual gamepad",
                       SDL_GetGamepadName(g), SDL_GetGamepadVendor(g), SDL_GetGamepadProduct(g));
            } else {
                if (g) SDL_CloseGamepad(g);
                memmove(rejected + 1, rejected, sizeof rejected - sizeof rejected[0]);
                rejected[0] = ids[i];
            }
        }
        SDL_free(ids);
    }
    return motion_extra ? motion_extra : pad_on ? pad : NULL;
}

// Under lock: (re)enable the sensors when the motion source changed; 1 if it has both and they are on.
static int sensors_ready(SDL_Gamepad *src) {
    SDL_JoystickID id = SDL_GetGamepadID(src);
    if (id == sensor_pad) return sensor_ok;
    sensor_pad = id;
    pad_bias_select(src);
    // Nothing drains the SDL event queue: no event per sample (the data still updates, SDL_SendJoystickSensor)
    SDL_SetEventEnabled(SDL_EVENT_GAMEPAD_SENSOR_UPDATE, false);
    sensor_ok = has_motion(src) &&
                SDL_SetGamepadSensorEnabled(src, SDL_SENSOR_GYRO, true) &&
                SDL_SetGamepadSensorEnabled(src, SDL_SENSOR_ACCEL, true);
    if (sensor_ok) {
        rt_log("input: motion sensors on (gyro %.0f Hz, accelerometer %.0f Hz)",
               (double)SDL_GetGamepadSensorDataRate(src, SDL_SENSOR_GYRO),
               (double)SDL_GetGamepadSensorDataRate(src, SDL_SENSOR_ACCEL));
        motion_restart(motion_global());   // another source: its own orientation, from its first reading
    } else if (has_motion(src))   // the SDL error, not "no sensors", when enabling them failed
        rt_log("input: \"%s\" has a gyro and an accelerometer but SDL could not turn them on (%s): the six-axis sensor "
               "reads a controller at rest", SDL_GetGamepadName(src), SDL_GetError());
    else rt_log("input: \"%s\" has no gyro and accelerometer: the six-axis sensor reads a controller at rest",
                SDL_GetGamepadName(src));
    return sensor_ok;
}

int input_motion_enabled(void) {
    static int on = -1;
    static unsigned seen;
    unsigned v = cfg_version();
    if (on < 0 || v != seen) {
        seen = v;
        on = cfg_bool("DKB_MOTION");
    }
    return on;
}

// 250 Hz: the gamepads update (reports read, rumble expiry) and the newest gyro and accelerometer sample goes into the
// fusion. Without a gamepad with sensors, with motion off (DKB_MOTION=0, live), or while pad_background = 0 drops the
// gamepad, nothing is fed and the six-axis sensor reads at rest.
static void motion_main(void *arg) {
    (void)arg;
    for (;;) {
        plat_wait_ns(4000000);
        float a[3], g[3];
        int have = 0;
        plat_mutex_lock(&lock);
        SDL_Gamepad *src = motion_source();
        if (src) {
            SDL_UpdateGamepads();
            have = !pad_dropped && sensors_ready(src) && SDL_GetGamepadSensorData(src, SDL_SENSOR_ACCEL, a, 3) &&
                   SDL_GetGamepadSensorData(src, SDL_SENSOR_GYRO, g, 3);
        }
        plat_mutex_unlock(&lock);
        if (!have || !input_motion_enabled()) continue;
        double acc[3], gyro[3];
        input_motion_axes(a, g, acc, gyro);
        motion_feed(motion_global(), acc, gyro, kern_now_ns());
    }
}

// Under lock: the sensor thread, once; -1 when SDL is not running.
static void motion_thread_start(void) {
    if (!state) start();
    if (motion_thread) return;
    if (!input_motion_enabled()) rt_log("input: motion off (DKB_MOTION=0); it can be turned on while the game runs");
    if (state != 1) motion_thread = -1;
    else {
        if (!plat_thread_spawn(motion_main, NULL, "motion", 0)) rt_fatal("input: cannot start the motion thread");
        motion_thread = 1;
    }
}

void input_motion_start(void) {
    plat_mutex_lock(&lock);
    motion_thread_start();
    plat_mutex_unlock(&lock);
}

void input_motion_calibrate(void) {
    plat_mutex_lock(&lock);
    // The menu can run before the game starts the six-axis sensor (the title screen): the thread starts here then.
    if (input_gyro_calibration_enabled() && input_motion_enabled()) motion_thread_start();
    const char *why = NULL;
    SDL_Gamepad *src = motion_thread == 1 ? motion_source() : NULL;
    if (!input_gyro_calibration_enabled()) why = "gyro_calibration is off";
    else if (!input_motion_enabled()) why = "motion is off (DKB_MOTION=0)";
    else if (motion_thread != 1) why = "no SDL gamepad support";
    else if (!src) why = "no gamepad";
    else if (pad_dropped) why = "the gamepad is ignored while the game window is in the background (pad_background = 0)";
    // sensors_ready here, not at the sensor thread's next look at a new pad: that look selects the pad's bias and
    // would cancel the attempt that starts below.
    else if (!sensors_ready(src)) why = "the gamepad has no gyro and accelerometer";
    if (why) rt_log("input: calibrate gyro ignored: %s", why);
    else {
        char id[128];
        pad_identity(src, id, sizeof id);
        copy_name(calib_pad_name, sizeof calib_pad_name, SDL_GetGamepadName(src));
        motion_calibrate_start(motion_global(), id, kern_now_ns());
        rt_log("input: gyro calibration started on %s", calib_pad_name);
    }
    plat_mutex_unlock(&lock);
}

int input_gyro_calibration_enabled(void) { return motion_calibration_enabled(); }

int input_motion_calib_state(char *pad, size_t cap) {
    plat_mutex_lock(&lock);
    int st = motion_thread == 1 ? motion_calib_poll(motion_global(), kern_now_ns()) : MOTION_CALIB_NONE;
    if (pad && cap) snprintf(pad, cap, "%s", calib_pad_name);
    plat_mutex_unlock(&lock);
    return st;
}

int input_pad_info(InputPadInfo *info) {
    memset(info, 0, sizeof *info);
    plat_mutex_lock(&lock);
    int connected = pad && SDL_GamepadConnected(pad);
    if (connected) {
        info->id = SDL_GetGamepadID(pad);
        info->type = SDL_GetGamepadType(pad);
        const char *name = SDL_GetGamepadName(pad);
        snprintf(info->name, sizeof info->name, "%s", name ? name : "Controller");
    }
    plat_mutex_unlock(&lock);
    return connected;
}
