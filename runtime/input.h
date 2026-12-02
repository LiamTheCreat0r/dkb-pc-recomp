// Host input sampling (runtime/input.c, with input_win.c or input_sdl.c): SDL3 gamepad and the keyboard as one Switch npad.
#pragma once
#include <stddef.h>
#include <stdint.h>

// Bits of libnx HidNpadButton (A=0 B=1 X=2 Y=3 StickL=4 StickR=5 L=6 R=7 ZL=8 ZR=9 Plus=10 Minus=11 Left=12 Up=13 Right=14
// Down=15) and the stick directions (StickLLeft..Down 16-19, StickRLeft..Down 20-23, derived from the sticks).
// Sticks are -32767..32767, up is +y. DKB_INPUT=none reports no input. Callable from any thread.
void input_poll(uint64_t *buttons, int32_t *lx, int32_t *ly, int32_t *rx, int32_t *ry);
// The same for host UI (the text entry): never blocked. input_block(1) while a text entry is open: input_poll then
// reports nothing; input_block(0) when it closes: nothing until all buttons and stick directions are released.
// Player 2 (coop = 1): a second gamepad (or DKB_LIVE_INPUT2), the same bits and axes as input_poll; nothing while the
// text entry or the menu is open. Returns 1 while player 2 is connected. Callable from any thread.
int input_poll2(uint64_t *buttons, int32_t *lx, int32_t *ly, int32_t *rx, int32_t *ry);
void input_poll_ui(uint64_t *buttons, int32_t *lx, int32_t *ly, int32_t *rx, int32_t *ry);
void input_block(int on);
// The in-game menu (ui/menu.h): input_menu(1) when it opens (input_poll reports nothing, the cursor is released), (0) when
// it closes (nothing until every button and stick direction is released). Independent of input_block.
void input_menu(int open);
// romfs.c fs_trace: the game opened path (RomFS or a host file); a scripted "wait file" line matches it. Any thread.
void input_file_opened(const char *path);
// Exit: if DKB_INPUT_SCRIPT was loaded and events are still pending, logs "input: script ended ..." once. Safe without a script.
void input_script_report(void);
// Physical Start/Back hold (input_map.c, window-system free). buttons contains B_PLUS/B_MINUS from the selected pad
// before remapping, not keyboard input. Consumes those bits once both overlap, until both are released. Returns 1
// after 500 ms continuously together, once per hold. A newly selected device already holding both must release first.
typedef struct {
    uint64_t since_ns;
    uint32_t device;
    int timing, consumed, fired;
} InputHoldGate;
int input_hold_gate(InputHoldGate *gate, uint32_t device, uint64_t now_ns, uint64_t *buttons);
// Default mapped Plus+Minus chord: toggle once until both are released; an open menu leaves neutral game input.
int input_menu_gate(int *held, int menu_open, uint64_t *buttons, int32_t sticks[4]);
int input_overlay_gate(int *held, uint64_t *buttons);   // L3+R3: 1 in the poll both go down
// pad_background = 0: 1 while a gamepad's inputs must be dropped. background: the setting is off and the game window
// is not in front; held: any of the pad's buttons or triggers is down. *latch (0 at start) keeps dropping after the
// window returns until nothing is held.
int input_background_gate(int *latch, int background, int held);
// The gamepad alone, for the menu: Switch button bits and the left stick (up +y). 0 without a connected gamepad.
int input_pad_read(uint64_t *buttons, int32_t *lx, int32_t *ly);
// Device snapshots are allocated with malloc; caller frees *devices. Calls are input-lock protected.
// key persists GUID/name/serial identity, or an ordinal when the device has no serial number.
typedef struct { uint32_t id; char key[128], name[256]; } InputPadDevice;
int input_pad_devices(InputPadDevice **devices);
// Window-system-free hot-swap policy (input_map.c). ids is owned by the state; free it when discarding a test state.
// Only input polling advances this history. Menu enumeration must not consume arrival notifications.
typedef struct {
    uint32_t *ids, pending;
    uint32_t takeover;   // Player 2's controller asked to become Player 1; input_pad_choose consumes the request
    uint32_t reserved;   // connected manual Player 2 controller when another pad may serve Player 1
    int count, initialized, automatic, force;
    int keep, keep_seen;   // co-op retains Player 1 and tracks mode changes separately from controller arrivals
    char preferred[128];
} InputPadSelection;
uint32_t input_pad_choose(InputPadSelection *s, const InputPadDevice *devices, int count,
                          const char *preferred, const char *player2, uint32_t current);
// In Auto, retain the current eligible Player 2 controller or use the first available. A manual choice only uses
// its matching controller key. Player 1 always has priority; 0 means Player 2 is unassigned.
uint32_t input_pad2_choose(const InputPadDevice *devices, int count, uint32_t player1, uint32_t current2,
                           const char *preferred);
// The menu calls this after an explicit choice, including reselecting the saved preference after an auto takeover.
void input_pad_selection_changed(void);
int input_pad_automatic(void);   // read-only UI status: automatic takeover/fallback is currently in effect
// Read-only UI metadata for the actual selected handle. Does not initialize, rescan, switch or poll input.
// type is SDL_GamepadType; 0/disconnected returns an empty snapshot. No SDL dependency in this public header.
typedef struct { uint32_t id; int type; char name[256]; } InputPadInfo;
int input_pad_info(InputPadInfo *info);

// The gamepad layout in effect (PAD_LAYOUT_*, input_map.h; DKB_PAD_LAYOUT, live); -1 without a gamepad. Any thread.
int input_pad_layout(void);
// romfs.c overlay_init, at start: 1 when a PlayStation pad (DualShock 3 or 4, DualSense) is connected, for the
// PlayStation button prompts (pad_prompts = auto). Starts SDL's gamepad subsystem if input has not yet; 0 with
// DKB_INPUT=none or when SDL cannot start.
int input_sony_pad_present(void);
// The label on a face button of the open gamepad (input_map.h PAD_SOUTH..PAD_NORTH, as SDL reports it); PAD_LABEL_NONE for another
// button, an unknown label or no gamepad. Any thread.
enum { PAD_LABEL_NONE, PAD_LABEL_A, PAD_LABEL_B, PAD_LABEL_X, PAD_LABEL_Y, PAD_LABEL_CROSS, PAD_LABEL_CIRCLE,
       PAD_LABEL_SQUARE, PAD_LABEL_TRIANGLE };
int input_pad_label(int pad);
// The menu's remapping rows (Controls tab). input_map_snapshot copies the tables in effect (after any changed DKB_BIND_* line).
// input_capture polls the keys, the mouse buttons and the gamepad for a press: reset 1 takes what is held now as the
// start (a held key counts once released and pressed again) and returns NONE; then it returns KEY or PAD with *id the
// key or pad id (input_map.h) pressed since the last call, or CANCEL for Esc. Keys count only while the game window is in front.
enum { INPUT_CAPTURE_NONE, INPUT_CAPTURE_KEY, INPUT_CAPTURE_PAD, INPUT_CAPTURE_CANCEL };
struct InputMap;   // input_map.h (not included here: swkbd_win.c has button names of its own)
void input_map_snapshot(struct InputMap *m);
int input_capture(int reset, int *id);
// The character on a punctuation key (KEY_MINUS..KEY_GRAVE) in the keyboard layout in use, 0 for another key.
uint32_t input_key_char(int key);
// F8, the flight recorder's key (no KEY_ id), held while the game window is in front.
int input_flight_key(void);

// Mouse camera and cursor (input_win.c, Win32 window thread). The window procedure calls input_window_msg first for raw
// mouse input, cursor hiding and confinement; it returns 1 with *res set when the message is handled. input_cursor_suspend(1)
// releases the cursor around an F11 window change, (0) captures it again once the client area has its new size.
void input_cursor_suspend(int on);
int input_cursor_released(void);   // Esc or a non-client activation released the cursor (probe)

// Manual Bananza orbit: consume raw motion once per camera update as degrees, under the input lock.
// Returns 0 while uncaptured or blocked. Other camera modes retain the mouse-to-stick fallback.
int input_mouse_direct(float degrees[2]);
// Whether the direct camera sampled in the last two presented frames; expires activity when it stops updating.
int input_mouse_direct_recent(void);

// Rumble: SDL_RumbleGamepad on the open gamepad, low (heavy, left) and high (light, right) motor 0..65535 for ms
// milliseconds. 1 if a gamepad with rumble took it. Callable from any thread.
int input_rumble(uint16_t low, uint16_t high, uint32_t ms);
// HD rumble for a Switch Pro Controller or Joy-Con (DKB_RUMBLE_HD=auto): v[side][] = amplitude and frequency in Hz of the
// low band, then of the high band, sent as one SDL_SendGamepadEffect packet; ms == 0 sends neutral. While it applies,
// input_rumble leaves that pad alone. 1 if the pad took it; any other pad returns 0. Callable from any thread.
// Player 2's gamepad (pad2): the two-motor path, values already scaled by the caller (no HD packets, no triggers).
// 1 if it took it; 0 without a player 2 gamepad. Callable from any thread.
int input_rumble2(uint16_t low, uint16_t high, uint32_t ms);
int input_rumble_hd(const float v[2][4], uint32_t ms);
// Every vibration value the game sets, both sides as for input_rumble_hd (curve and strength applied to the
// amplitudes, silent sides neutral), for a pad that plays them as they come: a Switch 2 controller over Bluetooth
// (switch2.h, DKB_SWITCH2), whose packets carry three 5 ms samples of both bands. While one is open, input_rumble and
// input_rumble_hd leave it alone. 1 if the open pad took it. Callable from any thread.
int input_rumble_stream(const float v[2][4]);
// Motor value for a normalised amplitude: pow(a, curve) * strength, saturated to 0..65535. Pure.
uint16_t rumble_motor(float a, float curve, float strength);
// DKB_RUMBLE_TRIGGERS=1: input_rumble also drives the impulse triggers (Xbox) with the high motor's value.
int input_rumble_triggers_enabled(void);
// RenHDrum (third_party/renhdrum, Windows, renhdrum.dll beside the exe; DKB_RENHDRUM=off never loads it): the game's raw
// vibration value of player 1's side 0 (left) or 1 (right), the permit switch and the master rumble switch go to it for
// the pads it claims, and input_rumble, input_rumble_hd and input_rumble_stream then leave those pads alone. All no-ops
// (0) when it is not loaded. Callable from any thread.
int input_hd_vibration(int side, float al, float fl, float ah, float fh);
void input_hd_permit(int on);
void input_hd_set_enabled(int on);
// Stops RenHDrum's worker threads and zeroes its motors. Call before plat_exit on every normal exit path, not from the
// crash handler. Idempotent.
void input_shutdown(void);

// Motion (DKB_MOTION=0 turns it off, live). input_motion_start starts the sensor thread once: every 4 ms it reads the
// gamepad's gyro and accelerometer (when it has them) and feeds motion_global(). Callable from any thread.
void input_motion_start(void);
// DKB_MOTION is not "0" (a live setting: read again when cfg_version changes). Off: the sensor reads at rest.
int input_motion_enabled(void);
// The Controls tab's Calibrate gyro row: start a bias measurement on the open gamepad (starts the sensor thread when
// the game has not yet). Callable from any thread.
void input_motion_calibrate(void);
// What the Calibrate gyro row shows (MOTION_CALIB_*): NONE no bias for this controller, COLLECTING, DONE a bias in
// effect (measured in this run or loaded from dkb.ini), FAILED the last attempt got no samples and no bias is in
// effect, MOVED the last attempt was rejected because the controller moved. pad receives the name of the controller the
// bias belongs to (empty when none), copied so the caller does not read a buffer another thread may be rewriting.
enum { MOTION_CALIB_NONE, MOTION_CALIB_COLLECTING, MOTION_CALIB_DONE, MOTION_CALIB_FAILED, MOTION_CALIB_MOVED };
int input_motion_calib_state(char *pad, size_t cap);
// The bias's own switch (gyro_calibration, live). Off: no collection, the fusion takes the raw gyro, and the row's
// state reads as before any calibration while the saved keys stay in dkb.ini.
int input_gyro_calibration_enabled(void);
// The fusion's own read of the same switch (motion_fusion.c); input.c reaches it for the row's state.
int motion_calibration_enabled(void);
// The drift tracker's switch (gyro_auto_bias, live): the drift left after calibration, learned while the controller
// lies still, is subtracted too.
int motion_auto_bias_enabled(void);
// SDL sensor values (accelerometer m/s^2, gyro rad/s, SDL gamepad axes) to the Switch controller frame motion_feed
// takes (acceleration in G as gravity reads, rotation rad/s). The mapping is documented in input_win.c.
void input_motion_axes(const float sdl_acc[3], const float sdl_gyro[3], double acc_g[3], double gyro[3]);

// motion_fusion.c: nn::hid::SixAxisSensorState and the sensor fusion that produces it.
typedef struct {
    int64_t delta_ns, sampling;
    float acc[3], gyro[3], angle[3], dir[9];   // G, revolutions/s, revolutions, controller axes in the reference frame
    uint32_t attributes, reserved;             // bit 0 connected
} MotionState;
_Static_assert(sizeof(MotionState) == 0x60, "SixAxisSensorState ABI");
typedef struct MotionFusion MotionFusion;
MotionFusion *motion_new(void);
MotionFusion *motion_global(void);   // the gamepad's, fed by input_win.c
void motion_feed(MotionFusion *m, const double acc_g[3], const double gyro_rad_s[3], uint64_t now_ns);
int motion_read(MotionFusion *m, MotionState *out, int max, uint64_t now_ns);   // newest first; 0 = none in 200 ms
void motion_restart(MotionFusion *m);   // angle and direction start over at the next sample
// Start a bias measurement at now_ns: samples while the controller rests, then the bias or a rejection (MOTION_CALIB_*).
// pad is the controller's identity, written to dkb.ini with the bias.
void motion_calibrate_start(MotionFusion *m, const char *pad, uint64_t now_ns);
int motion_calib_poll(MotionFusion *m, uint64_t now_ns);   // MOTION_CALIB_*; ends an attempt whose samples stopped
void motion_bias_load(MotionFusion *m);    // take the bias from dkb.ini (DKB_GYRO_BIAS_*)
void motion_bias_reset(MotionFusion *m);   // no bias and no attempt (another controller)
