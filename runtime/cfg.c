// dkb.ini: file-backed defaults for the DKB_* environment variables (docs/controls.md, dkb.ini.example).
// Format: "key = value" lines, '#' or ';' at the start of a line begins a comment, [sections] only group. A key is a
// variable name without "DKB_" (an optional DKB_ prefix is accepted), case-insensitive. A value is the rest of the
// line, trimmed, optionally in double quotes; an empty value counts as unset. The environment wins over the file.
//
// Live settings: cfg_set changes a value in memory (readers see the new pointer; the old string is kept, so a pointer
// cfg_get handed out stays valid) and cfg_save writes only the changed keys back, keeping the rest of the file.
// Readers take no lock: an entry is complete before n_entries counts it, and value pointers are swapped atomically.
#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "cfg.h"
#include "host.h"
#include "platform/platform.h"

#ifdef _WIN32
#define ENV_LIST _environ
#else
extern char **environ;
#define ENV_LIST environ
#endif

#define PREFIX "DKB_"
#define PREFIX_LEN 4
#define CFG_MAX_KEYS 512

typedef struct { char *key, *value; int dirty, removed; } CfgEntry;   // key upper-case, without the prefix; value NULL after cfg_reset

static CfgEntry entries[CFG_MAX_KEYS];
static int n_entries;
static unsigned version;
static PlatMutex set_lock = PLAT_MUTEX_INIT;   // cfg_set, cfg_reset, cfg_save
static int save_ok = 1;                         // the last cfg_save_to wrote (or had nothing to write)

// Every name the runtime reads (and the patch sets in generated/), without the prefix. A file key outside this list is
// logged as unknown. A new variable goes here too, or its ini key logs a harmless "unknown key" line.
static const char *const known[] = {
    "AB", "AMIIBO", "AMIIBO_DIR", "AMIIBO_FOLDER", "ANTILAG", "AP_FAULT", "AP_SAFE", "APP_POOL", "ASPECT", "ASPECT_PATCH", "ASSUME_FOCUS", "ASTC", "ASTC_BC", "ASTC_BC1", "ASTC_TIME", "ASYNC_PREEMPT", "AUDIO", "AUDIO_CHANNELS", "AUDIO_DUMP", "AUDIO_OFF", "AUDIO_PREFILL_MS", "AUDIO_SRC",
    "BACKGROUND_WINDOW", "BIND_A", "BIND_B", "BIND_DOWN", "BIND_L", "BIND_LCLICK", "BIND_LEFT", "BIND_LSTICK_DOWN", "BIND_LSTICK_LEFT",
    "BIND_LSTICK_RIGHT", "BIND_LSTICK_UP", "BIND_MINUS",
    "BIND_PLUS", "BIND_R", "BIND_RCLICK", "BIND_RIGHT", "BIND_RSTICK_DOWN", "BIND_RSTICK_LEFT", "BIND_RSTICK_RIGHT", "BIND_RSTICK_UP",
    "BIND_SKIP", "BIND_STATS", "BIND_UP", "BIND_X", "BIND_Y",
    "BIND_ZL", "BIND_ZR", "BLOCK_VIEWS_3D", "CLOTH_REALTIME", "CMD_REC_FAST", "CMD_TRACK_FAST", "COLOR_BRIGHTNESS", "COLOR_CONTRAST", "COLOR_GAMMA", "COLOR_PRESET", "COLOR_SATURATION", "COPY_SHARDS", "CORE_DIAG", "CORE_WAITS", "CRIT", "CRUMB_BIND", "CRIT_OUT", "CRT_FILTER", "CUBEMAP_RATE", "CRT_LINES", "DEBUG_MENU", "DESC_C0_SERIAL", "DESC_KEEP", "DESC_SAMP_GEN", "DESC_STAGE_ORIGIN", "DESC_TD_HASH", "DESC_TEMPLATE", "DEVICE_PROFILE", "DLSS_MODE", "PRESET", "DLSS_PRESET", "DLSS_WARM_FULL", "DRAW_FAST", "DRAW_MERGE", "DRAW_PROFILE", "DUMP", "DUMP_BUF", "DUMP_DIR", "DUMP_LOG", "DYN_KEEP", "DYN_UBO",
    "EXEFS", "EXPERIMENTAL_GEOMETRY", "FEEDBACK", "FIXED_STEP", "FIX_C0", "FIX_INDIRECT_RESET", "FIX_LQ_FOLD", "FIX_SCREEN_UV", "FIX_VS_FAULT", "FIX_ZERO", "FLIGHT", "FLIGHT_AT", "FLIGHT_DIR", "FLIGHT_FRAMES", "FLIGHT_SPIKE_MS",
    "FLIGHT_THUMBS", "CONSOLE", "COOP", "COOP_PAD_DEVICE", "FMZ", "FMZ_SEL", "FOV", "FOV_PATCH", "FPS60", "FPS_LIMIT", "FRAME_GEN", "FRAME_GEN_BY", "FREEZE_IDLE", "FRZ_LAZY", "FRZ_WHOLE", "FSR3_SHADING_CHANGE", "FSR3_SHARPNESS", "FSR4_LDR", "FSR_DIR", "FREE_CORES", "FULLSCREEN", "GPL", "GPL_DRAW_BUILD", "GPU", "GPU_CHECKPOINTS", "GPU_HANG_S",
    "GPU_INDEX", "GPU_NAME", "GS_STORAGE_WRITEBACK", "GYRO_AUTO_BIAS", "GYRO_BIAS_PAD", "GYRO_BIAS_X", "GYRO_BIAS_Y", "GYRO_BIAS_Z", "GYRO_CALIBRATION", "HDR", "HDR_GAME_NITS", "HDR_NATIVE", "HDR_PEAK_NITS", "HDR_SHOULDER", "HDR_TRACE", "HDR_UI_NITS", "HEADLESS", "HEAP_LAZY", "HIGHFPS_FIX", "HOLD_TAKEBACK", "HOSTFN_FAST", "HOST_PROPS_CACHE", "INPUT", "INPUT_RECORD", "INPUT_SCRIPT", "LANG", "LAZY_CHUNK_KB", "LIB_PREBUILD",
    "LIB_PREBUILD_KEEP", "LIB_PREBUILD_THREADS", "LIST_RESTART", "LOCALE", "LOCK_HOLDS", "LOD_BIAS", "LOD_GUARD", "LOOKAHEAD", "MEMORY", "MEM_AVAIL_RESERVE_MB", "MEM_COMMIT_RESERVE_MB", "MEM_FAST", "MEM_REPORT", "MEM_TRIM", "MENU_HINT", "MENU_LANG", "MENU_THEME", "MENU_TEST", "MODS_DISABLED", "MODS_ORDER",
    "MENU_TEST_DIR", "MENU_TEST_SET", "MERGE_STATS", "MINIMAL_LAYOUT", "MIRROR_BUDGET", "MIRROR_DIFF", "MIRROR_GAP", "MIRROR_OWN", "MIRROR_PRESNAP", "MIRROR_STAGED", "MOTION", "MOUSE_CAMERA", "MOUSE_SENS", "MOVIE_HOST", "MOVIE_PACE", "MUTEX_SPIN", "MVK_UPSCALE_BLIT", "NAN_GUARD", "NATIVE_GS", "NX2_READ_NOWAIT",
    "NVN2_MODE_TRACE", "NVN2_MODE_TRACE_START_MS", "NVN2_MODE_TRACE_DURATION_MS", "OBJMV", "OBJMV_PROGS", "OBJMV_READ", "ONE_PER_CORE", "OPERATION_MODE", "OUTPUT_RES", "PAD_BACKGROUND", "PAD_DEVICE", "PAD2_DEVICE", "PAD_FULLSCREEN_HOLD", "PAD_LAYOUT", "PAD_LIBUSB", "PAD_SHORTCUTS", "PAD_PROMPTS", "PAR_COLLECT_WALK", "PAR_DEFER", "PAR_DEFER_DEPTH", "PAR_INDIRECT", "PASS_GPU", "PATCH_OUTPUT", "PATCH_SCENE", "PCACHE_GATE", "PERF_OVERLAY", "PERF_SLOW_GPU_MS", "PERF_SLOW_MS", "PIPELINE_CACHE", "PIPE_MEMO", "PIPE_PREBUILD", "PIPE_SKIP", "PIPE_SYNC", "PIPE_WAIT", "POOL_FINI_WAIT", "POOL_IMPORT_LOG", "POOL_LAZY",
    "PRESENT_HOLD", "PREWARM_XLATE", "PROBE_MOVIE", "PROBE_MOVIE_SHOT", "PROFILE", "PROFILE_CHAINS", "PROFILE_DIR", "PROFILE_FRAMES",
    "PROFILE_MAIN", "PROFILE_RENDER", "PROFILE_REPLAY", "PROFILE_SLOW", "PROFILE_VQ", "PUSH_SKIP", "PUSH_STAGE", "RDOC", "RDOC_DIR", "RDOC_DLL", "REACTIVE_MASK", "REALTIME", "REALTIME_MAX_FPS", "REC_BEGIN", "REC_END", "REC_SUBMIT", "REEXEC",
    "RENDER_SCALE", "RENHDRUM", "SCENE_RES", "SCHED_HANDOFF", "REPLAY_ASYNC", "REPLAY_HELPERS", "REPLAY_PAR", "REPLAY_THREADS", "CALL_REF", "RESET_BATCH", "RESET_CPU_LIST", "RESET_FAST",
    "REPLAY_CHECK", "RESOLVE_CHECK", "ROMFS", "ROMFS_DIR", "ROMFS_INDEX", "ROMFS_MMAP", "ROMFS_MODS", "ROMFS_PATCHES",
    "ROMFS_PROOF_DIR", "ROMFS_VERIFY", "RUMBLE", "RUMBLE_CURVE", "RUMBLE_HD", "RUMBLE_STRENGTH", "RUMBLE_TRIGGERS", "SHADER_CACHE",
    "SHADER_LOAD_QUEUE", "SHADER_MEMO", "SHADOW", "SHADOW_CMP", "SHADOW_RATE", "SHADOW_RESYNC", "SHARED_FONTS", "SHARPNESS", "SHOTS", "SHOT_ASYNC", "SHOTS_DIR", "SHOTS_FULL", "SKIP_CS", "SKIP_FS", "SKIP_VS", "SMAA", "SMAA_BYPASS", "SPARSE_MIRROR_COPY", "SPEED_PROBE", "STALL_DUMP", "SPIN", "SPIN_HANDOFF_US", "SPLASH", "SPLASH_SHOTS", "SPLASH_TEST", "SPLASH_WATCH", "SPLIT_DRAWS", "SPLIT_US", "STAGED_BLK_CHECK", "STAGED_FETCH_TEST", "STAGED_INJECT", "STAGED_READ_PROBE", "STAGED_WB", "STAMP_BATCH", "STICK_DEADZONE", "SVC_SLOW", "SWITCH2", "SWKBD_ANSWER",
    "SWKBD_TEST", "TEST_PAD", "TEST_PREPARE_SHADERS", "TEX_ALIAS", "TEX_CHECK_SHARE", "TEX_FRAME_EPOCH", "TEX_HASH", "TEX_MEMO", "TEX_REPEAT", "TEX_UMA_HOST", "CS_BARRIER", "TEX_VRAM_PRESSURE", "TIMER_1MS", "TOOLS_VERSION", "TOUCH_MAP", "REC_BATCH", "TRACE", "UBO_SNAPSHOT", "UPSCALER", "USNAP_DROP_LOCAL", "USNAP_FAST", "USNAP_LIST", "USNAP_LIST_CHECK", "USNAP_OPT", "VK_DYN_A2C", "VK_DYN_VERTEX", "VK_NO_FLOAT64",
    "VK_PRESENT", "VK_RECORDER", "VK_SSBO_ALIGN", "VK_SUBGROUP", "VK_SUBGROUP_PIN", "VK_VALIDATION", "VOLUME", "VULKAN_DRIVER", "VRAM_HEADROOM", "VRAM_LIMIT", "VS_OUTS",
    "ULTRAWIDE", "HUD_POSITION", "WB_AHEAD", "WB_ASYNC", "WB_EARLY", "WB_EXACT", "WB_FENCE_LIMIT", "WB_LAZY", "WB_SAME", "WARM_THREADS", "WB_UNLOCKED", "WINDOW_FILTER", "WINDOW_MODE", "WINDOW_SIZE", "WW_SLOW_MS", "XLATE", "XLATE_ID", "XLATE_PROCS", "ZSTD_CHECK", "ZSTD_NATIVE",
};

// The dkb.ini section a key cfg_set may write goes to when the file lacks it (dkb.ini.example's sections).
static const struct { const char *key, *section; } sections[] = {
    {"FPS_LIMIT", "frame rate"}, {"FPS60", "frame rate"},
    {"REALTIME", "frame rate"}, {"CLOTH_REALTIME", "frame rate"}, {"ANTILAG", "frame rate"}, {"HIGHFPS_FIX", "frame rate"},
    {"FULLSCREEN", "display"}, {"CONSOLE", "display"}, {"WINDOW_MODE", "display"}, {"WINDOW_SIZE", "display"}, {"PERF_OVERLAY", "display"}, {"VK_PRESENT", "display"}, {"HEADLESS", "display"},
    {"GPU_INDEX", "display"}, {"VULKAN_DRIVER", "display"}, {"OUTPUT_RES", "display"}, {"RENDER_SCALE", "display"}, {"UPSCALER", "display"}, {"REACTIVE_MASK", "display"}, {"FSR3_SHADING_CHANGE", "display"}, {"FSR3_SHARPNESS", "display"}, {"WINDOW_FILTER", "display"}, {"DLSS_MODE", "display"}, {"PRESET", "display"}, {"DLSS_PRESET", "display"}, {"FSR_DIR", "display"}, {"FSR4_LDR", "display"}, {"SCENE_RES", "display"},
    {"ULTRAWIDE", "display"}, {"HUD_POSITION", "display"},
    {"LOD_BIAS", "display"}, {"OBJMV", "display"},
    {"SHARPNESS", "display"}, {"SMAA", "display"}, {"CRT_FILTER", "display"}, {"CRT_LINES", "display"}, {"FRAME_GEN", "display"}, {"FRAME_GEN_BY", "display"}, {"ASPECT", "display"}, {"FOV", "display"}, {"COLOR_PRESET", "display"},
    {"COLOR_BRIGHTNESS", "display"}, {"COLOR_CONTRAST", "display"}, {"COLOR_SATURATION", "display"},
    {"COLOR_GAMMA", "display"}, {"HDR", "display"}, {"HDR_PEAK_NITS", "display"}, {"HDR_GAME_NITS", "display"},
    {"HDR_UI_NITS", "display"}, {"HDR_NATIVE", "display"},
    {"DEVICE_PROFILE", "display"}, {"ASSUME_FOCUS", "display"}, {"SPLASH", "display"},
    {"MODS_ORDER", "files"}, {"MODS_DISABLED", "files"}, {"AMIIBO", "files"}, {"AMIIBO_DIR", "files"}, {"AMIIBO_FOLDER", "files"},
    {"MENU_THEME", "menu"}, {"MENU_HINT", "menu"}, {"DEBUG_MENU", "menu"}, {"MENU_LANG", "language"}, {"LANG", "language"}, {"OPERATION_MODE", "language"},
    {"VOLUME", "audio"}, {"AUDIO_CHANNELS", "audio"},
    {"MOTION", "input"}, {"GYRO_CALIBRATION", "input"}, {"GYRO_AUTO_BIAS", "input"}, {"GYRO_BIAS_X", "input"},
    {"GYRO_BIAS_Y", "input"}, {"GYRO_BIAS_Z", "input"}, {"GYRO_BIAS_PAD", "input"}, {"RUMBLE_STRENGTH", "input"}, {"RUMBLE_CURVE", "input"}, {"RUMBLE_TRIGGERS", "input"}, {"RUMBLE_HD", "input"}, {"RENHDRUM", "input"}, {"SWITCH2", "input"}, {"COOP", "input"}, {"COOP_PAD_DEVICE", "input"},
    {"PAD_BACKGROUND", "input"}, {"PAD_DEVICE", "input"}, {"PAD2_DEVICE", "input"}, {"PAD_FULLSCREEN_HOLD", "input"}, {"PAD_SHORTCUTS", "input"}, {"PAD_LAYOUT", "input"}, {"PAD_LIBUSB", "input"}, {"PAD_PROMPTS", "input"}, {"STICK_DEADZONE", "input"}, {"MOUSE_CAMERA", "input"}, {"MOUSE_SENS", "input"}, {"INPUT_RECORD", "input"},
    {"BIND_A", "input"}, {"BIND_B", "input"}, {"BIND_X", "input"}, {"BIND_Y", "input"}, {"BIND_LCLICK", "input"},
    {"BIND_RCLICK", "input"}, {"BIND_L", "input"}, {"BIND_R", "input"}, {"BIND_ZL", "input"}, {"BIND_ZR", "input"},
    {"BIND_PLUS", "input"}, {"BIND_MINUS", "input"}, {"BIND_LEFT", "input"}, {"BIND_UP", "input"},
    {"BIND_RIGHT", "input"}, {"BIND_DOWN", "input"}, {"BIND_LSTICK_LEFT", "input"}, {"BIND_LSTICK_UP", "input"},
    {"BIND_LSTICK_RIGHT", "input"}, {"BIND_LSTICK_DOWN", "input"}, {"BIND_RSTICK_LEFT", "input"},
    {"BIND_RSTICK_UP", "input"}, {"BIND_RSTICK_RIGHT", "input"}, {"BIND_RSTICK_DOWN", "input"},
    {"ASYNC_PREEMPT", "performance"}, {"REPLAY_ASYNC", "performance"}, {"REPLAY_THREADS", "performance"}, {"CALL_REF", "performance"}, {"RESET_CPU_LIST", "performance"}, {"FREE_CORES", "performance"},
    {"TIMER_1MS", "performance"}, {"PIPE_WAIT", "performance"}, {"PIPE_SKIP", "performance"},
    {"LIB_PREBUILD", "performance"}, {"LIB_PREBUILD_THREADS", "performance"}, {"PIPE_PREBUILD", "performance"},
    {"PREWARM_XLATE", "performance"}, {"GPL", "performance"}, {"ASTC", "performance"}, {"MEMORY", "performance"}, {"MIRROR_BUDGET", "performance"}, {"MIRROR_DIFF", "performance"}, {"WB_LAZY", "performance"}, {"FRZ_LAZY", "performance"},
    {"EXPERIMENTAL_GEOMETRY", "performance"}, {"NATIVE_GS", "performance"},
    {"REC_BATCH", "performance"},
    {"TEX_ALIAS", "performance"}, {"TEX_VRAM_PRESSURE", "performance"}, {"ASTC_BC", "performance"}, {"ASTC_BC1", "performance"}, {"LOD_GUARD", "performance"}, {"FIX_C0", "performance"}, {"FIX_INDIRECT_RESET", "performance"}, {"FIX_VS_FAULT", "performance"}, {"FIX_LQ_FOLD", "performance"}, {"FIX_ZERO", "performance"}, {"FIX_SCREEN_UV", "performance"}, {"LIST_RESTART", "performance"},
    {"BIND_SKIP", "performance"}, {"SHADER_MEMO", "performance"}, {"PIPE_MEMO", "performance"}, {"TEX_MEMO", "performance"}, {"DESC_KEEP", "performance"}, {"LOOKAHEAD", "performance"}, {"DESC_TEMPLATE", "performance"},
    {"DESC_C0_SERIAL", "performance"}, {"DESC_SAMP_GEN", "performance"}, {"DESC_TD_HASH", "performance"}, {"DESC_STAGE_ORIGIN", "performance"}, {"DYN_KEEP", "performance"}, {"DRAW_FAST", "performance"}, {"HOLD_TAKEBACK", "performance"}, {"TEX_REPEAT", "performance"}, {"CS_BARRIER", "performance"},
    {"TEX_HASH", "performance"}, {"ZSTD_NATIVE", "performance"}, {"ZSTD_CHECK", "performance"}, {"MVK_UPSCALE_BLIT", "performance"}, {"SHADOW_RATE", "performance"}, {"TEX_FRAME_EPOCH", "performance"}, {"TEX_UMA_HOST", "performance"}, {"SMAA_BYPASS", "performance"}, {"CUBEMAP_RATE", "performance"},
    {"PUSH_SKIP", "performance"}, {"SPLIT_DRAWS", "performance"}, {"SPLIT_US", "performance"}, {"VK_VALIDATION", "performance"},
    {"VK_DYN_VERTEX", "performance"}, {"VK_DYN_A2C", "performance"}, {"VK_SUBGROUP_PIN", "performance"},
    {"TRACE", "diagnostics"}, {"MEM_REPORT", "diagnostics"}, {"HEAP_LAZY", "diagnostics"}, {"FLIGHT", "diagnostics"}, {"FLIGHT_SPIKE_MS", "diagnostics"},
    {"WB_FENCE_LIMIT", "diagnostics"}, {"WB_EXACT", "diagnostics"}, {"NX2_READ_NOWAIT", "diagnostics"}, {"WB_AHEAD", "diagnostics"},
    {"NVN2_MODE_TRACE", "diagnostics"}, {"STALL_DUMP", "diagnostics"}, {"HDR_TRACE", "diagnostics"}, {"HDR_SHOULDER", "diagnostics"},
    {"NVN2_MODE_TRACE_START_MS", "diagnostics"}, {"NVN2_MODE_TRACE_DURATION_MS", "diagnostics"},
};

// The settings the menu shows: the value in effect when the key is unset, and what the key accepts. The only place a
// default lives: consumers read cfg_value / cfg_int / cfg_double / cfg_bool. A row with an empty default has no fixed
// value (it depends on the machine); its consumer reads cfg_get and keeps an "unset" branch.
#define LIVE 1
#define RESTART 0
static const CfgMeta metas[] = {
    // Screen
    {"FULLSCREEN", "0", "0|1", LIVE}, {"CONSOLE", "1", "0|1", RESTART}, {"WINDOW_MODE", "windowed", "windowed|borderless|fullscreen", LIVE},
    {"WINDOW_SIZE", "1920x1080", NULL, LIVE},
    // nn::nfp (ov_nfp.c): the tag file at the reader, the folder the menu lists tags from and the subfolder it shows
    {"AMIIBO", "", NULL, LIVE}, {"AMIIBO_DIR", "", NULL, LIVE}, {"AMIIBO_FOLDER", "", NULL, LIVE},
    {"VK_PRESENT", "mailbox", "mailbox|fifo|immediate", LIVE}, {"HEADLESS", "", NULL, RESTART}, {"GPU_INDEX", "", NULL, RESTART},
    // The path of a Vulkan ICD JSON file ("~" expands) to use instead of the system's drivers; empty: the system's.
    // vk_driver_env.c sets VK_DRIVER_FILES from it before the loader runs.
    {"VULKAN_DRIVER", "", NULL, RESTART},
    {"PERF_OVERLAY", "off", "off|fps|full|breakdown|counter", LIVE},
    {"SPLASH", "1", "0|1|2|3", RESTART},   // vk_splash.c: the start-up screen from the window's opening to the game's first picture; 1 the canyon at sunrise, 2 the cavern, 3 the dawn over the jungle
    {"OUTPUT_RES", "1920x1080", NULL, RESTART}, {"RENDER_SCALE", "game", "game|50|59|67|75|77|100|125|150|200", RESTART},
    {"SCENE_RES", "auto", "auto|full", RESTART},   // Bananza only (dkb_wide.c)
    // UPSCALER fsr and bilinear both mean the game's own upscaler (bilinear is the older spelling of the plain linear
    // window filter, kept as an alias: window_filter.h wf_resolve); dlss, fsr3 and fsr4 replace it. WINDOW_FILTER is
    // how the finished picture is scaled to the window, with every upscaler (vk_present.c, vk_fsr.c); the menu shows
    // the two settings as the Upscaling method and Window scaling filter rows (ui/menu.cpp rows_render_options).
    {"UPSCALER", "fsr", "fsr|bilinear|dlss|fsr3|fsr4", LIVE}, {"DLSS_PRESET", "auto", "auto|k|m", LIVE},   // vk_dlss.c preset_for
    // Bananza: the 3D scene ratio of the temporal upscalers by name, when scene_res is auto (dkb_wide.c dkb_scene_ratio)
    {"DLSS_MODE", "auto", "auto|dlaa|quality|balanced|performance|ultra_performance", RESTART},
    // A defaults table by level, below the environment and dkb.ini (cfg.c PRESETS); custom changes nothing
    {"PRESET", "custom", "custom|recommended|1|2|3|4|5|lowspec", RESTART},
    {"FSR4_LDR", "0", "0|1", RESTART},   // vk_fsr4.c: diagnosis, the colour is taken as perceptual up to 1
    // vk_reactive.c: the reactive mask for FSR 3.1 (#580); view shows it in place of the picture, ab turns it on in
    // the B blocks of DKB_AB only
    {"REACTIVE_MASK", "off", "off|on|view|ab", LIVE},
    {"FSR3_SHADING_CHANGE", "100", "0..100", LIVE},   // vk_fsr3.c evaluate: FSR 3.1's shading_change_scale in percent
    {"FSR3_SHARPNESS", "0", "0..100", LIVE},   // vk_fsr3.c vk_fsr3_record: RCAS on FSR 3.1's picture, 0 = off
    {"WINDOW_FILTER", "fsr1", "fsr1|linear|catmull_rom|lanczos", LIVE},
    {"LOD_BIAS", "off", "off|auto|amd", RESTART},
    // vk_objmv.c: the objects' own motion in the temporal upscalers' motion vectors, rigid meshes, terrain and
    // skinned characters (#580); 1 the store alone, 2 the vectors, 3 also shown in place of the picture, 4 the
    // consistency test, ab 2 with the pass in the B blocks of DKB_AB only; read at the first submission
    {"OBJMV", "0", "0|1|2|3|4|ab", RESTART},
    {"SHARPNESS", "80", "0..100", LIVE}, {"SMAA", "off", "off|low|medium|high", LIVE},
    // vk_crt.c: a CRT look on the finished SDR picture (Hookshot's filters); lines: the virtual raster's
    {"CRT_FILTER", "off", "off|lottes_grille|lottes_tv|hyllian|zfast", LIVE}, {"CRT_LINES", "240", "240|480|720", LIVE},
    {"FRAME_GEN", "off", "off|auto|2x|3x|4x|5x|6x|7x|8x", LIVE},   // vk_framegen.c, experimental
    {"FRAME_GEN_BY", "builtin", "builtin|fsr3|dlss", LIVE},   // 2x, opt-in: AMD FSR 3.1 (vk_fsr3fi.c), NVIDIA DLSS-G (vk_dlssg.cpp)
    {"ASPECT", "fit", "fit|stretch", LIVE}, {"FOV", "100", "70..140", LIVE},
    {"ULTRAWIDE", "0", "0|1", RESTART},
    {"HUD_POSITION", "edges", "edges|centered", RESTART},
    // colour adjustment (vk_color.c); the preset is the menu's, the four values are what the present uses
    {"COLOR_PRESET", "default", "default|vivid|clarity|custom", LIVE}, {"COLOR_BRIGHTNESS", "0", "-30..30", LIVE},
    {"COLOR_CONTRAST", "100", "70..150", LIVE}, {"COLOR_SATURATION", "100", "50..200", LIVE},
    {"COLOR_GAMMA", "1", "0.8..1.2", LIVE},
    // HDR output (vk_hdr.c, experimental): the swapchain format is chosen at start; the nits apply at once
    {"HDR", "0", "0|1", RESTART}, {"HDR_PEAK_NITS", "1000", "400..10000", LIVE}, {"HDR_GAME_NITS", "203", "80..500", LIVE},
    {"HDR_UI_NITS", "203", "80..500", LIVE},
    // Native HDR (ov_gfx.c, docs/hdr-native-plan.md) and its diagnostics: the call trace, and the switch of
    // the highlight rewrite (spirv_hdr_shoulder.c; 0 keeps the game's curve, about 1.36x paper white). Read at start.
    {"HDR_NATIVE", "0", "0|1", RESTART}, {"HDR_TRACE", "0", "0|1", RESTART},
    {"HDR_SHOULDER", "1", "0|1", RESTART},
    {"DEVICE_PROFILE", "auto", "auto|desktop|deck|ally|legiongo|claw", RESTART},
    // Game
    {"FPS_LIMIT", "60", "30|40|45|60|90|120|144|display|unlimited", LIVE}, {"FPS60", "1", "0|1", LIVE},
    {"REALTIME", "1", "0|1", RESTART}, {"CLOTH_REALTIME", "1", "0|1", RESTART},
    {"ANTILAG", "0", "0|1", LIVE},   // vk_antilag.c: AMD Anti-Lag 2, where the device has VK_AMD_anti_lag
    {"HIGHFPS_FIX", "1", "0|1", RESTART},
    {"LANG", "", "ja|en-US|fr|de|it|es|zh-CN|ko|nl|pt|ru|zh-TW|en-GB|fr-CA|es-419|zh-Hans|zh-Hant|pt-BR|pl|th", RESTART},
    {"OPERATION_MODE", "docked", "docked|handheld", RESTART},
    {"ASSUME_FOCUS", "1", "0|1", LIVE},   // read on every focus change (ov_system.c)
    // Sound, Controls, Menu
    {"VOLUME", "100", "0..100", LIVE}, {"AUDIO_CHANNELS", "auto", "auto|stereo|5.1", RESTART},
    {"MOTION", "1", "0|1", LIVE}, {"GYRO_CALIBRATION", "1", "0|1", LIVE}, {"GYRO_AUTO_BIAS", "0", "0|1", LIVE},
    // Written by the Calibrate gyro row (motion_fusion.c save_bias), not by hand; read by input.c pad_bias_select when a
    // controller connects and gyro_bias_pad names it.
    {"GYRO_BIAS_X", "", NULL, RESTART}, {"GYRO_BIAS_Y", "", NULL, RESTART}, {"GYRO_BIAS_Z", "", NULL, RESTART},
    {"GYRO_BIAS_PAD", "", NULL, RESTART},
    {"RUMBLE_STRENGTH", "130", "0..300", LIVE}, {"RUMBLE_CURVE", "0.6", "0.2..1.5", LIVE},
    {"RUMBLE_TRIGGERS", "0", "0|1", LIVE}, {"RUMBLE_HD", "off", "auto|off", LIVE}, {"RENHDRUM", "off", "auto|off", RESTART},
    {"PAD_LAYOUT", "auto", "auto|nintendo|xbox|xbox_prompts", LIVE},
    {"SWITCH2", "0", "0|1|2", RESTART},   // switch2.c: Switch 2 controllers over Bluetooth LE; 2 also logs each advertising device
    // input.c: SDL's HIDAPI libusb backend (needed on Windows for USB Switch 2 controllers and GameCube adapters, #496;
    // auto skips loading libusb-1.0.dll when none is present at start to avoid libusb enumeration hangs on XInput pads, #627)
    {"PAD_LIBUSB", "auto", "auto|on|off", RESTART},
    {"COOP_PAD_DEVICE", "auto", NULL, LIVE},
    {"COOP", "1", "0|1", LIVE},   // ov_input.c: a second gamepad is player 2 (npad No.2, Pauline)
    // input.c pad_in_background: 0 drops the gamepads while another window is in front, as the keyboard always is
    {"PAD_BACKGROUND", "1", "0|1", LIVE},
    {"PAD_DEVICE", "auto", NULL, LIVE}, {"PAD2_DEVICE", "auto", NULL, LIVE}, {"PAD_FULLSCREEN_HOLD", "0", "0|1", LIVE}, {"PAD_SHORTCUTS", "1", "0|1", LIVE}, {"PAD_PROMPTS", "auto", "auto|switch|nintendo|xbox|playstation|keyboard", RESTART},
    {"STICK_DEADZONE", "8", "0..50", LIVE}, {"MOUSE_CAMERA", "0", "0|1", LIVE}, {"MOUSE_SENS", "1", "0..10", LIVE},
    {"MENU_LANG", "", "en|ru|zh-Hans", LIVE}, {"MENU_THEME", "dk", "dk|classic", LIVE},
    {"MENU_HINT", "1", "0|1", LIVE},   // ui/menu.cpp menu_overlay_frame: the start-up hint about the settings menu
    // Advanced: scheduling
    {"ASYNC_PREEMPT", "1", "0|1|2", RESTART}, {"REPLAY_ASYNC", "0", "0|1", RESTART},
    {"REPLAY_THREADS", "", "0..16", RESTART},     // sliced passes (vk_exec.c par_threads): 0 off, else the recording threads; unset: 6 from 12 logical processors, 4 from 6, 3 from 4, on AMD only discrete GPUs on the proprietary driver or RADV (vk_caps.amd_slices), else 0
    {"CALL_REF", "1", "0|1", RESTART},   // CallCommands of a recording without deferred records records an OP_CALL (nvn_api_cmd.c inline_recording)
    {"RESET_CPU_LIST", "1", "0|1|2", RESTART},   // indirect-reset pointer lists read from guest memory (vk_exec_draw.c vk_exec_reset_indirect)
    {"FREE_CORES", "0", "0|1", RESTART}, {"TIMER_1MS", "1", "0|1", RESTART}, {"REC_BATCH", "0", "0..64", RESTART},
    // shaders and pipelines
    {"PIPE_WAIT", "default", "default|draw", RESTART}, {"PIPE_SKIP", "fullscreen", "strict|any|fullscreen", RESTART},
    {"LIB_PREBUILD", "1", "0|1", RESTART}, {"LIB_PREBUILD_THREADS", "", "1..64", RESTART},
    {"PIPE_PREBUILD", "1", "0|1", RESTART}, {"PREWARM_XLATE", "", "1..64", RESTART}, {"GPL", "", "0|1", RESTART},
    // textures and memory
    {"ASTC", "auto", "auto|gpu|native|cpu", RESTART}, {"MEMORY", "auto", "auto|import|mirror|verify", RESTART},
    {"MIRROR_BUDGET", "", NULL, RESTART},   // unset allows mirrors to use the normal device budget
    {"MIRROR_DIFF", "", "0|1|ab", RESTART},   // vk_memory.c: differential mirror write-back and staged upload merge; unset is on only on NVIDIA
    {"WB_LAZY", "0", "0|1", RESTART},   // vk_memory.c, the lazy write-back; Linux
    {"FRZ_LAZY", "1", "0|1", RESTART},   // memory.c: freeze idle 2 MiB regions containing lazy-heap reserved holes as FRZ_HOLES
    {"TEX_ALIAS", "1", "0|1", RESTART}, {"TEX_HASH", "1", "0|1", RESTART}, {"TEX_VRAM_PRESSURE", "90", "0..100", RESTART}, {"ASTC_BC", "0", "0|1", RESTART}, {"ASTC_BC1", "1", "0|1", RESTART}, {"ZSTD_NATIVE", "1", "0|1", RESTART}, {"ZSTD_CHECK", "0", "0|1", RESTART},
    // render fixes
    {"EXPERIMENTAL_GEOMETRY", "0", "0|1", RESTART}, {"NATIVE_GS", "1", "0|1", RESTART},
    {"MVK_UPSCALE_BLIT", "1", "0|1", RESTART},   // on by default on MoltenVK only; 1 also on other GPUs (a blit in place of the game's upscaler)
    {"CUBEMAP_RATE", "0", "0..60", RESTART},   // vk_exec.c resolve_rt: the same for the 128x128 cubemap face passes
    {"SMAA_BYPASS", "0", "0|1", RESTART},   // vk_exec_draw.c smaa_bypass_draw: the game's SMAA passes become a copy
    {"TEX_UMA_HOST", "0", "0..2", RESTART},   // vk_texture.c create_tex: on an integrated GPU, textures may use the host heap
    {"TEX_FRAME_EPOCH", "0", "0|1", RESTART},   // vk_texture.c vk_texture_by_id_locked: check an uploaded texture once per frame
    {"SHADOW_RATE", "0", "0..60", RESTART},   // vk_exec.c resolve_rt: render square depth-only passes one frame in N (0 or 1 every frame)
    {"LOD_GUARD", "1", "0|1", RESTART}, {"FIX_C0", "1", "0|1", RESTART}, {"FIX_INDIRECT_RESET", "1", "0|1", RESTART}, {"FIX_VS_FAULT", "1", "0|1|all", RESTART}, {"FIX_LQ_FOLD", "1", "0|1|all", RESTART}, {"FIX_ZERO", "1", "0|1", RESTART}, {"FIX_SCREEN_UV", "1", "0|1", RESTART}, {"LIST_RESTART", "1", "0|1", RESTART},
    {"BIND_SKIP", "1", "0|1", RESTART}, {"SHADER_MEMO", "1", "0|1", RESTART}, {"PIPE_MEMO", "1", "0|1", RESTART}, {"TEX_MEMO", "1", "0|1", RESTART},
    {"DESC_KEEP", "1", "0|1|ab", RESTART}, {"LOOKAHEAD", "1", "0|1|ab", RESTART}, {"DESC_TEMPLATE", "1", "0|1", RESTART},
    {"DESC_C0_SERIAL", "1", "0|1|ab", RESTART}, {"DESC_SAMP_GEN", "1", "0|1|ab", RESTART}, {"DESC_TD_HASH", "1", "0|1|ab", RESTART},
    {"TEX_REPEAT", "1", "0|1|ab", RESTART},
    {"CS_BARRIER", "0", "0|1|ab|game", RESTART},
    {"DESC_STAGE_ORIGIN", "1", "0|1|ab", RESTART}, {"DYN_KEEP", "1", "0|1|ab", RESTART},
    {"DRAW_FAST", "1", "0|1|ab", RESTART},
    {"PUSH_SKIP", "1", "0|1", RESTART}, {"SPLIT_DRAWS", "64", "0..1000", RESTART},
    {"SPLIT_US", "1000", "0..20000", RESTART},
    // Vulkan
    {"VK_VALIDATION", "0", "0|1", RESTART}, {"VK_DYN_VERTEX", "", "0|1", RESTART},
    {"VK_DYN_A2C", "", "0|1", RESTART}, {"VK_SUBGROUP_PIN", "1", "0|1", RESTART},
    // diagnostics
    {"TRACE", "", NULL, RESTART}, {"MEM_REPORT", "0", "0..1000000", RESTART}, {"STALL_DUMP", "5", "0..3600", RESTART}, {"HEAP_LAZY", "1", "0|1", RESTART}, {"FLIGHT", "0", "0|1", RESTART}, {"FLIGHT_SPIKE_MS", "100", "0..60000", RESTART},
    {"WB_FENCE_LIMIT", "65536", "0..1073741824", RESTART}, {"WB_EXACT", "1", "0|1", RESTART},
    {"NX2_READ_NOWAIT", "0", "0|1|ab", RESTART}, {"WB_AHEAD", "0", "0|1|ab", RESTART},
    {"NVN2_MODE_TRACE", "0", "0|1", RESTART},
    {"NVN2_MODE_TRACE_START_MS", "0", "0..600000", RESTART},
    {"NVN2_MODE_TRACE_DURATION_MS", "0", "0..600000", RESTART},
    {"INPUT_RECORD", "", NULL, RESTART},
    {"DEBUG_MENU", "0", "0|1", LIVE},   // ui/menu.cpp: the Debug tab of the settings menu, for testers a developer asked
    {"MODS_ORDER", "", NULL, RESTART}, {"MODS_DISABLED", "", NULL, RESTART},   // romfs.c romfs_mods_scan: mod folder names, comma-separated
};

static int is_known(const char *key) {
    for (size_t i = 0; i < sizeof known / sizeof *known; i++)
        if (!strcmp(known[i], key)) return 1;
    return 0;
}

static void clear(void) {
    for (int i = 0; i < n_entries; i++) free(entries[i].key), free(entries[i].value);
    n_entries = 0;
}

static char *trim(char *s) {
    while (*s == ' ' || *s == '\t') s++;
    char *e = s + strlen(s);
    while (e > s && (e[-1] == ' ' || e[-1] == '\t' || e[-1] == '\r')) *--e = 0;
    return s;
}

// The upper-case key without the prefix (an optional DKB_ as in the environment), in place.
static char *norm_key(char *key) {
    for (char *p = key; *p; p++) *p = (char)toupper((unsigned char)*p);
    return !strncmp(key, PREFIX, PREFIX_LEN) ? key + PREFIX_LEN : key;
}

// A value of a key with named choices ("fsr|bilinear|dlss"): written in another case it becomes the choice in place
// ("DLSS" -> "dlss", which consumers compare exactly); a word that is none of them gets a log line, since a consumer
// that compares names falls back without a word (upscaler = dlss with a typo would run FSR and log nothing).
static void check_choice(const char *key, char *value, int line) {
    const CfgMeta *m = cfg_meta(key);
    if (!m || !m->values || strstr(m->values, "..") || !strpbrk(m->values, "abcdefghijklmnopqrstuvwxyz")) return;
    size_t vl = strlen(value);
    for (const char *c = m->values; *c;) {
        size_t n = strcspn(c, "|");
        if (n == vl && !strncasecmp(c, value, n)) {
            memcpy(value, c, n);
            return;
        }
        c += n + (c[n] == '|');
    }
    char *end;
    (void)strtod(value, &end);
    if (end != value && !*end) return;   // a number: some keys take one besides their names (scene_res = 1.5)
    rt_log("cfg: settings file line %d: %s = '%s' is not one of %s", line, key, value, m->values);
}

static void add(char *key, char *value, int line) {
    key = norm_key(key);
    size_t vl = strlen(value);
    if (vl >= 2 && value[0] == '"' && value[vl - 1] == '"') value[vl - 1] = 0, value++;
    if (!*key) return;
    if (!is_known(key)) rt_log("cfg: dkb.ini line %d: unknown key '%s'", line, key);
    if (!*value) return;   // "key =" leaves the setting at its default
    check_choice(key, value, line);
    for (int i = 0; i < n_entries; i++)
        if (!strcmp(entries[i].key, key)) {   // a repeated key: the later line wins
            free(entries[i].value);
            entries[i].value = strdup(value);
            return;
        }
    if (n_entries == CFG_MAX_KEYS) return;
    entries[n_entries++] = (CfgEntry){strdup(key), strdup(value), 0, 0};
}

int cfg_load(const char *path) {
    clear();
    uint64_t size = 0;
    uint8_t *data = plat_file_read(path, &size);
    if (!data) return 0;
    char *p = (char *)data;
    if (size >= 3 && !memcmp(p, "\xEF\xBB\xBF", 3)) p += 3;   // editors add a BOM
    for (int line = 1; *p; line++) {
        char *eol = strchr(p, '\n');
        if (eol) *eol = 0;
        char *s = trim(p);
        char *eq = strchr(s, '=');
        if (*s && *s != '#' && *s != ';' && *s != '[') {
            if (!eq) rt_log("cfg: dkb.ini line %d: no '=' in '%s'", line, s);
            else {
                *eq = 0;
                add(trim(s), trim(eq + 1), line);
            }
        }
        if (!eol) break;
        p = eol + 1;
    }
    free(data);
    return 1;
}

// ---- device profiles: defaults for a known handheld, below the environment and dkb.ini and above the table, so any
// key the player sets wins and resetting a key in the menu returns to the profile's value. DKB_DEVICE_PROFILE = auto
// (default: the machine the firmware names), desktop (none), deck, ally, legiongo or claw.
//
// Detection: the four DMI strings (Linux /sys/class/dmi/id, Windows the BIOS key; plat_firmware_ids), matched against
// the board and product IDs of ShadowBlip InputPlumber (rootfs/usr/share/inputplumber/devices, 50-*.yaml; only the IDs
// are used), cfg_profile_match. The Steam Deck is also taken from SteamDeck=1, which Steam sets on it.
//
// The Steam Deck (LCD Jupiter, OLED Galileo; 1280x800, 16:10, 4 Zen 2 cores, RDNA 2 with 8 CUs sharing 16 GB): the game
// at the screen's 1280x800 with its own 5/6 scene (the aspect patch gives the camera its 16:10, resolution.c, and the
// romfs-patches-1280x800 overlay the HUD's); fullscreen and vsync, as gamescope composes Game Mode; 40 fps, which
// divides 40 Hz (and 120 Hz on the OLED).
// The Windows handhelds follow it. Output sizes are the ones setup has HUD overlays for (tools/dkb_wide_layout.py):
// 16:9 screens (ROG Ally family 1920x1080, MSI Claw A1M and Claw 7 AI+ 1920x1080) take a plain 1920x1080 and need none;
// the 16:10 Legion Go (2560x1600) takes the Deck's 1280x800. The Claw 8 AI+ (1920x1200) is 16:10 but shares the claw
// profile, so it letterboxes the 16:9 output until testers show it needs its own. FPS_LIMIT: 40 everywhere, which divides
// the 120 Hz panels (Ally, Claw, Legion Go S); on the Legion Go's 144 Hz it does not, but 48 is not a choice of the
// menu's frame rate row (menu.cpp row_fps_limit), so it waits for testers' numbers. All of these are starting points to replace with testers' numbers
// (docs/tester-guide.md).
typedef struct { const char *name; struct { const char *key, *value; } kv[6]; } DeviceProfile;
static const DeviceProfile PROFILES[] = {
    {"desktop", {{0}}},   // index 0: none
    {"deck", {{"FULLSCREEN", "1"}, {"WINDOW_SIZE", "1280x800"}, {"OUTPUT_RES", "1280x800"}, {"RENDER_SCALE", "game"},
              {"VK_PRESENT", "fifo"}, {"FPS_LIMIT", "40"}}},
    {"ally", {{"FULLSCREEN", "1"}, {"WINDOW_SIZE", "1920x1080"}, {"OUTPUT_RES", "1920x1080"}, {"RENDER_SCALE", "game"},
              {"VK_PRESENT", "fifo"}, {"FPS_LIMIT", "40"}}},
    {"legiongo", {{"FULLSCREEN", "1"}, {"WINDOW_SIZE", "1280x800"}, {"OUTPUT_RES", "1280x800"}, {"RENDER_SCALE", "game"},
                  {"VK_PRESENT", "fifo"}, {"FPS_LIMIT", "40"}}},
    {"claw", {{"FULLSCREEN", "1"}, {"WINDOW_SIZE", "1920x1080"}, {"OUTPUT_RES", "1920x1080"}, {"RENDER_SCALE", "game"},
              {"VK_PRESENT", "fifo"}, {"FPS_LIMIT", "40"}}},
};
#define N_PROFILES ((int)(sizeof PROFILES / sizeof *PROFILES))
static int profile = -1;   // index into PROFILES; -1 until profile_of

static int in_list(const char *s, const char *const *list) {
    for (; *list; list++)
        if (!strcmp(s, *list)) return 1;
    return 0;
}

// The profile index (1..) for the firmware strings, 0 when none is a known handheld.
int cfg_profile_match(const char *sys_vendor, const char *product, const char *board_vendor, const char *board) {
    static const char *const ally[] = {"RC71L", "RC72LA", "RC73XA", "RC73YA", "RC74XA", NULL};   // Ally, Ally X, the 2025 Xbox Allys
    static const char *const legion[] = {"83E1", "83N0", "83N1", "83L3", "83N6", "83Q2", "83Q3", NULL};   // Go, Go 2, Go S
    static const char *const claw[] = {"MS-1T41", "MS-1T42", "MS-1T52", NULL};   // A1M, 7 AI+, 8 AI+
    if ((!strcmp(sys_vendor, "Valve") || !strcmp(board_vendor, "Valve")) &&
        (!strcmp(product, "Jupiter") || !strcmp(product, "Galileo")))
        return 1;
    if ((!strcmp(sys_vendor, "ASUSTeK COMPUTER INC.") || !strcmp(sys_vendor, "ASUS")) && in_list(board, ally)) return 2;
    if (!strcmp(sys_vendor, "LENOVO") && in_list(product, legion)) return 3;
    if (!strcmp(board_vendor, "Micro-Star International Co., Ltd.") && in_list(board, claw)) return 4;
    return 0;
}

static const char *raw_get(const char *name);

static int profile_of(void) {
    int p = __atomic_load_n(&profile, __ATOMIC_ACQUIRE);
    if (p >= 0) return p;
    const char *set = raw_get(PREFIX "DEVICE_PROFILE");
    p = -1;
    if (set && *set && strcmp(set, "auto")) {
        p = 0;
        for (int i = 1; i < N_PROFILES; i++)
            if (!strcmp(set, PROFILES[i].name)) p = i;
        rt_log("cfg: device profile %s (DKB_DEVICE_PROFILE=%s)", PROFILES[p].name, set);
    } else {
        const char *env = getenv("SteamDeck");
        char id[4][64] = {{0}};
        if (env && !strcmp(env, "1")) p = 1;
        else {
            plat_firmware_ids(id[0], id[1], id[2], id[3]);
            p = cfg_profile_match(id[0], id[1], id[2], id[3]);
        }
        if (p) {   // the vendor and the string that carry the match: product for the Deck and Legion, board for the others
            const char *vendor = p == 4 ? id[2] : id[0][0] ? id[0] : id[2], *what = p == 1 || p == 3 ? id[1] : id[3];
            if (*vendor || *what) rt_log("cfg: device profile %s (%s %s)", PROFILES[p].name, vendor, what);
            else rt_log("cfg: device profile %s (SteamDeck=1)", PROFILES[p].name);
        } else
            rt_log("cfg: device profile desktop (no known handheld in the firmware strings: %s | %s | %s | %s)", id[0], id[1], id[2], id[3]);
    }
    __atomic_store_n(&profile, p, __ATOMIC_RELEASE);
    return p;
}

const char *cfg_device_profile(void) { return PROFILES[profile_of()].name; }

// The GPU probe lives in vk_device.c (vk.h); this weak stand-in answers "no GPU" in builds that link cfg.c alone (the
// tests) or without the Vulkan back end.
int vk_hw_probe(unsigned *vram_mib, int *integrated, int *nvidia) __attribute__((weak));
int vk_hw_probe(unsigned *vram_mib, int *integrated, int *nvidia) {
    *vram_mib = 0, *integrated = 0, *nvidia = 0;
    return 0;
}

// vk_driver_env.c: sets VK_DRIVER_FILES from vulkan_driver (Linux); the probe below has to see the renderer's driver list.
int vk_driver_env_apply(void) __attribute__((weak));
int vk_driver_env_apply(void) { return 0; }

// ---- performance presets: a defaults table per level, layered like the device profile (below the environment and
// dkb.ini, above the built-in table), so every key the player sets wins. preset = custom (the default) changes
// nothing; 1..5 is Minimum, Low, Medium, High, Ultra; recommended picks the level the machine fits (cfg_preset_score).
// A NULL cell leaves the key at the built-in default. On Bananza OUTPUT_RES is the game's virtual display (built-in
// 2880x1620); the game draws its 3D smaller and upscales it unless SCENE_RES = full (level 4: DLAA with DLSS). No
// frame limit here: below or above 60 it needs the experimental real-time step (frame_rate.c frame_limit_live).
// "dlss|fsr3" is DLSS in the Windows build on an NVIDIA GPU with nvngx_dlss.dll next to dkb.exe, FSR 3.1
// otherwise (cfg_preset_resolve). Not applied under a device profile, which has its own table.
static const struct { const char *key, *level[5]; } PRESETS[] = {
    {"OUTPUT_RES", {"1280x720", "1920x1080", NULL, "2560x1440", "3840x2160"}},
    {"SCENE_RES", {"auto", "auto", "auto", "full", "auto"}},
    {"UPSCALER", {"fsr", "fsr", "dlss|fsr3", "dlss|fsr3", "dlss|fsr3"}},
    {"ASTC_BC", {"1", "1", "0", "0", "0"}},
    {"FRAME_GEN", {"off", "off", "off", "off", "auto"}},
};
// preset = lowspec (from evolis-game's low-spec fork, whose v1.1.0 dkb.ini these values are; not a menu row): a table of
// its own for an integrated GPU or a weak PC, below the environment and dkb.ini like the levels. It leaves the
// resolution, upscaler and frame rate alone. Every line is a setting of docs/dkb-lowend.md, "Low-spec options".
#define PRESET_LOWSPEC 6
static const struct { const char *key, *value; } LOWSPEC[] = {
    {"ASTC", "gpu"}, {"ASTC_BC", "1"}, {"TEX_UMA_HOST", "1"}, {"TEX_VRAM_PRESSURE", "72"}, {"VRAM_HEADROOM", "0"},
    {"SHADOW_RATE", "8"}, {"CUBEMAP_RATE", "6"}, {"REPLAY_THREADS", "2"},
};
static int preset = -1;   // 0 none, 1..5, PRESET_LOWSPEC; -1 until cfg_preset_resolve
static int preset_nvidia;

// The level a machine fits: the lowest of what its video memory (MiB), memory (MiB) and logical processors allow, an
// integrated GPU at 2 at most. The cut-offs sit a little under the round sizes, as cards report slightly less than
// their nominal memory (a "12 GB" card shows 11.9 GiB). parts (optional) gets the three single levels.
int cfg_preset_score(unsigned vram_mib, unsigned ram_mib, unsigned cpus, int integrated, int parts[3]) {
    int v = vram_mib < 4900 ? 1 : vram_mib < 6900 ? 2 : vram_mib < 9900 ? 3 : vram_mib < 11800 ? 4 : 5;
    int r = ram_mib < 11000 ? 1 : ram_mib < 23000 ? 4 : 5;
    int c = cpus <= 4 ? 2 : cpus < 8 ? 3 : cpus < 12 ? 4 : 5;
    if (parts) parts[0] = v, parts[1] = r, parts[2] = c;
    int l = v < r ? v : r;
    if (c < l) l = c;
    return integrated && l > 2 ? 2 : l;
}

void cfg_preset_resolve(void) {
    const char *set = raw_get(PREFIX "PRESET");
    int p = set && set[0] >= '1' && set[0] <= '5' && !set[1] ? set[0] - '0' : 0;
    int recommended = set && !strcasecmp(set, "recommended");
    if (set && !strcasecmp(set, "lowspec")) p = PRESET_LOWSPEC;
    if (profile_of()) p = 0, recommended = 0;
    unsigned vram = 0;
    int integrated = 0, nvidia = 0, ok = 0;
    int probe = recommended || (p >= 3 && p <= 5);
    if (probe) vk_driver_env_apply();
    if (probe) ok = vk_hw_probe(&vram, &integrated, &nvidia);   // the Vulkan device is not up yet here
    preset_nvidia = CFG_HAS_DLSS && nvidia;
    if (preset_nvidia) {   // DLSS only with its model next to dkb.exe, where vk_dlss.c init looks for it
        char path[1024] = "";
        char *cut = plat_exe_path(path, sizeof path - 16) ? strrchr(path, '\\') : NULL;
        if (!cut) cut = strrchr(path, '/');
        FILE *f = NULL;
        if (cut) strcpy(cut + 1, "nvngx_dlss.dll"), f = fopen(path, "rb");
        if (f) fclose(f);
        else preset_nvidia = 0;
    }
    if (recommended) {
        float used, total, proc;
        plat_mem_info(&used, &total, &proc);
        int parts[3];
        p = cfg_preset_score(ok ? vram : 0, total > 0 ? (unsigned)total : 0, plat_cpu_usable(), integrated, parts);
        rt_log("[host] preset: recommended -> %d (VRAM %.1f GiB -> %d, RAM %.0f GiB -> %d, %u logical -> %d%s)", p,
               vram / 1024.0, parts[0], total / 1024.0, parts[1], plat_cpu_usable(), parts[2],
               integrated ? ", integrated GPU caps at 2" : ok ? "" : ", no Vulkan GPU found");
    } else if (p) {
        if (p == PRESET_LOWSPEC) rt_log("[host] preset: lowspec");
        else rt_log("[host] preset: %d", p);
    }
    __atomic_store_n(&preset, p, __ATOMIC_RELEASE);
}

static const char *preset_value(const char *key) {
    int p = __atomic_load_n(&preset, __ATOMIC_ACQUIRE);
    if (p <= 0) return NULL;
    if (p == PRESET_LOWSPEC) {
        for (size_t i = 0; i < sizeof LOWSPEC / sizeof *LOWSPEC; i++)
            if (!strcasecmp(LOWSPEC[i].key, key)) return LOWSPEC[i].value;
        return NULL;
    }
    for (size_t i = 0; i < sizeof PRESETS / sizeof *PRESETS; i++) {
        if (strcasecmp(PRESETS[i].key, key)) continue;
        const char *v = PRESETS[i].level[p - 1];
        return v && !strcmp(v, "dlss|fsr3") ? (preset_nvidia ? "dlss" : "fsr3") : v;
    }
    return NULL;
}

static const char *env_of(const char *name) { return getenv(name); }

static const char *raw_get(const char *name) {
    const char *e = env_of(name);
    if (e || strncmp(name, PREFIX, PREFIX_LEN)) return e;
    int n = __atomic_load_n(&n_entries, __ATOMIC_ACQUIRE);
    for (int i = 0; i < n; i++)
        if (!strcasecmp(entries[i].key, name + PREFIX_LEN)) return __atomic_load_n(&entries[i].value, __ATOMIC_ACQUIRE);
    return NULL;
}

const char *cfg_get(const char *name) {
    const char *v = raw_get(name);
    if (v || strncmp(name, PREFIX, PREFIX_LEN)) return v;
    if (!profile_of()) return preset_value(name + PREFIX_LEN);
    const DeviceProfile *dp = &PROFILES[profile_of()];
    for (int i = 0; i < 6 && dp->kv[i].key; i++)
        if (!strcasecmp(dp->kv[i].key, name + PREFIX_LEN)) return dp->kv[i].value;
    return NULL;
}

// Whether name's value comes from the player (the environment or dkb.ini), not a profile or the table.
int cfg_is_set(const char *name) { return raw_get(name) != NULL; }

unsigned cfg_version(void) { return __atomic_load_n(&version, __ATOMIC_ACQUIRE); }

int cfg_from_env(const char *name) { return env_of(name) != NULL; }

int cfg_set_arg(const char *arg) {
    const char *eq = strchr(arg, '=');
    char buf[64], var[80];
    if (!eq || eq == arg || (size_t)(eq - arg) >= sizeof buf) return 0;
    memcpy(buf, arg, (size_t)(eq - arg));
    buf[eq - arg] = 0;
    const char *key = norm_key(buf);
    if (!*key) return 0;
    // A full variable name (DKB_FIX_LIST_CAP: the patch sets are read from their own variable) is set as given.
    if (key != buf) return plat_setenv(buf, eq + 1);
    if (!is_known(key)) return 0;
    snprintf(var, sizeof var, "%s%s", PREFIX, key);
    return plat_setenv(var, eq + 1);
}

void cfg_set(const char *name, const char *value) {
    if (strncmp(name, PREFIX, PREFIX_LEN) || !value) return;
    char key[64];
    snprintf(key, sizeof key, "%s", name + PREFIX_LEN);
    for (char *p = key; *p; p++) *p = (char)toupper((unsigned char)*p);
    plat_mutex_lock(&set_lock);
    int i = 0, n = n_entries;
    while (i < n && strcmp(entries[i].key, key)) i++;
    if (i < n) {
        if (!entries[i].value || strcmp(entries[i].value, value)) {
            __atomic_store_n(&entries[i].value, strdup(value), __ATOMIC_RELEASE);   // the old string stays for readers
            entries[i].dirty = 1;
        }
        entries[i].removed = 0;   // a value set after cfg_reset replaces the line instead of deleting it
    } else if (n < CFG_MAX_KEYS) {
        entries[n] = (CfgEntry){strdup(key), strdup(value), 1, 0};
        __atomic_store_n(&n_entries, n + 1, __ATOMIC_RELEASE);
    }
    __atomic_add_fetch(&version, 1, __ATOMIC_RELEASE);
    plat_mutex_unlock(&set_lock);
}

int cfg_reset(const char *const *keys, int n) {
    int done = 0;
    plat_mutex_lock(&set_lock);
    for (int k = 0; k < n; k++) {
        char key[64], var[80];
        snprintf(key, sizeof key, "%s", keys[k]);
        const char *name = norm_key(key);
        snprintf(var, sizeof var, PREFIX "%s", name);
        if (env_of(var)) continue;   // the environment wins; the file line stays
        int i = 0;
        while (i < n_entries && strcmp(entries[i].key, name)) i++;
        if (i == n_entries) {   // no value in memory ("key =" in the file): the line still has to go
            if (i == CFG_MAX_KEYS) continue;
            entries[i] = (CfgEntry){strdup(name), NULL, 0, 1};
            __atomic_store_n(&n_entries, i + 1, __ATOMIC_RELEASE);
        } else if (entries[i].value) {
            __atomic_store_n(&entries[i].value, NULL, __ATOMIC_RELEASE);   // the old string stays for readers
            entries[i].dirty = 0;
            entries[i].removed = 1;   // cfg_save_to deletes the key's lines
            done++;
        } else {
            entries[i].removed = 1;
        }
    }
    if (done) __atomic_add_fetch(&version, 1, __ATOMIC_RELEASE);
    plat_mutex_unlock(&set_lock);
    return done;
}

int cfg_last_save_ok(void) { return __atomic_load_n(&save_ok, __ATOMIC_ACQUIRE); }

void cfg_each_active(void (*cb)(const char *key, const char *value, int from_env, void *ctx), void *ctx) {
    int n = __atomic_load_n(&n_entries, __ATOMIC_ACQUIRE);
    for (int i = 0; i < n; i++) {
        const char *v = __atomic_load_n(&entries[i].value, __ATOMIC_ACQUIRE);
        if (v) cb(entries[i].key, v, 0, ctx);
    }
    for (size_t i = 0; i < sizeof known / sizeof *known; i++) {
        char var[80];
        snprintf(var, sizeof var, PREFIX "%s", known[i]);
        const char *e = env_of(var);
        if (e) cb(known[i], e, 1, ctx);
    }
}

const CfgMeta *cfg_meta_at(int i) {
    if (i < 0 || (size_t)i >= sizeof metas / sizeof *metas) return NULL;
    // Bananza's virtual display is 2880x1620; keep its stock resolution when
    // no setting is present, including the menu's default marker and Reset.
    static const CfgMeta dkb_output = {"OUTPUT_RES", "2880x1620", NULL, RESTART};
    if (!rt_game_version && !strcmp(metas[i].key, "OUTPUT_RES")) return &dkb_output;
    // Bananza timing is experimental; TotK retains its established default.
    static const CfgMeta dkb_realtime = {"REALTIME", "0", "0|1", RESTART};
    if (!rt_game_version && !strcmp(metas[i].key, "REALTIME")) return &dkb_realtime;
    return &metas[i];
}

const CfgMeta *cfg_meta(const char *key) {
    char k[64];
    snprintf(k, sizeof k, "%s", key);
    const char *name = norm_key(k);
    for (size_t i = 0; i < sizeof metas / sizeof *metas; i++)
        if (!strcmp(metas[i].key, name)) return cfg_meta_at((int)i);
    return NULL;
}

const char *cfg_value(const char *name) {
    const char *e = cfg_get(name);
    if (e && *e) return e;
    const CfgMeta *m = cfg_meta(name);
    if (!m) rt_fatal("cfg: %s has no row in the settings table", name);
    return m->def;
}

// The row's default as a number, for a set value that does not parse.
static double default_number(const char *name) {
    return strtod(cfg_meta(name)->def, NULL);
}

double cfg_double(const char *name) {
    const char *v = cfg_value(name);
    char *end;
    double d = strtod(v, &end);
    return end == v || *end || d != d ? default_number(name) : d;
}

int cfg_int(const char *name) {
    const char *v = cfg_value(name);
    char *end;
    long l = strtol(v, &end, 10);
    return end == v || *end ? (int)default_number(name) : (int)l;
}

int cfg_bool(const char *name) { return strcmp(cfg_value(name), "0") != 0; }

// ---- cfg_save: the file as lines, each with its line ending
typedef struct { const char *s; size_t n; } Line;   // n includes the '\n' (and '\r') when present

static int line_count(const char *p, size_t size) {
    int n = 0;
    for (size_t i = 0; i < size; i++) n += p[i] == '\n';
    return n + 1;
}

// The line's text without its ending, BOM and surrounding blanks, into out.
static void line_text(const Line *l, int first, char *out, size_t cap) {
    size_t n = l->n;
    const char *s = l->s;
    if (first && n >= 3 && !memcmp(s, "\xEF\xBB\xBF", 3)) s += 3, n -= 3;
    while (n && (s[n - 1] == '\n' || s[n - 1] == '\r')) n--;
    if (n >= cap) n = cap - 1;
    memcpy(out, s, n);
    out[n] = 0;
    char *t = trim(out);
    memmove(out, t, strlen(t) + 1);
}

// The key of a "key = value" line (comment = 0) or of a commented "# key = value" line (comment = 1), normalised,
// into key; 0 when the line is not one.
static int line_key(const char *text, int comment, char *key, size_t cap) {
    if (comment) {
        if (*text != '#' && *text != ';') return 0;
        text++;
        while (*text == ' ' || *text == '\t') text++;
    }
    if (!*text || *text == '#' || *text == ';' || *text == '[') return 0;
    const char *eq = strchr(text, '=');
    if (!eq) return 0;
    size_t n = (size_t)(eq - text);
    while (n && (text[n - 1] == ' ' || text[n - 1] == '\t')) n--;
    if (!n || n >= cap) return 0;
    for (size_t i = 0; i < n; i++)
        if (!isalnum((unsigned char)text[i]) && text[i] != '_') return 0;
    char tmp[128];
    memcpy(tmp, text, n);
    tmp[n] = 0;
    snprintf(key, cap, "%s", norm_key(tmp));
    return 1;
}

// The section name of a "[name]" line, lower-case, into out; 0 when the line is not one.
static int line_section(const char *text, char *out, size_t cap) {
    if (*text != '[') return 0;
    const char *e = strchr(text, ']');
    if (!e) return 0;
    char tmp[128];
    size_t n = (size_t)(e - text - 1);
    if (n >= sizeof tmp) n = sizeof tmp - 1;
    memcpy(tmp, text + 1, n);
    tmp[n] = 0;
    snprintf(out, cap, "%s", trim(tmp));
    for (char *p = out; *p; p++) *p = (char)tolower((unsigned char)*p);
    return 1;
}

typedef struct { char *buf; size_t n, cap; } Out;
static void put(Out *o, const char *s, size_t n) {
    if (o->n + n + 1 > o->cap) {
        o->cap = (o->n + n + 1) * 2;
        o->buf = realloc(o->buf, o->cap);
        if (!o->buf) rt_fatal("cfg: out of memory writing dkb.ini");
    }
    memcpy(o->buf + o->n, s, n);
    o->n += n;
}
static void puts_(Out *o, const char *s) { put(o, s, strlen(s)); }

static const char *section_of(const char *key) {
    for (size_t i = 0; i < sizeof sections / sizeof *sections; i++)
        if (!strcmp(sections[i].key, key)) return sections[i].section;
    return NULL;
}

// "key = value" + eol for entry e (key lower-case)
static void put_entry(Out *o, const CfgEntry *e, const char *eol) {
    char k[64];
    snprintf(k, sizeof k, "%s", e->key);
    for (char *p = k; *p; p++) *p = (char)tolower((unsigned char)*p);
    puts_(o, k);
    puts_(o, " = ");
    puts_(o, e->value);
    puts_(o, eol);
}

int cfg_save_to(const char *path) {
    plat_mutex_lock(&set_lock);
    int n = n_entries, any = 0;
    for (int i = 0; i < n; i++) any |= entries[i].dirty | entries[i].removed;
    if (!any) {
        __atomic_store_n(&save_ok, 1, __ATOMIC_RELEASE);
        plat_mutex_unlock(&set_lock);
        return 1;
    }
    uint64_t size = 0;
    uint8_t *data = plat_file_read(path, &size);
    if (!data && plat_file_exists(path) && plat_file_size(path) != 0) {
        // the file is there but unreadable (locked, transient error): rebuilding it from nothing would lose its lines
        rt_log("cfg: cannot read %s, nothing written", path);
        __atomic_store_n(&save_ok, 0, __ATOMIC_RELEASE);
        plat_mutex_unlock(&set_lock);
        return 0;
    }
    const char *text = data ? (const char *)data : "";
    int nl = data ? line_count(text, size) : 0;
    Line *lines = calloc((size_t)nl + 1, sizeof *lines);
    // after[i]: entries to write after line i (-1 = none); replace[i]: the entry whose value line i now carries
    int *replace = malloc(sizeof(int) * ((size_t)nl + 1)), *after_key = malloc(sizeof(int) * (size_t)(n + 1));
    char *drop = calloc((size_t)nl + 1, 1);   // lines of a reset key
    if (!lines || !replace || !after_key || !drop) rt_fatal("cfg: out of memory writing dkb.ini");
    for (int i = 0, at = 0; i < nl; i++) {
        size_t start = (size_t)at;
        while ((uint64_t)at < size && text[at] != '\n') at++;
        if ((uint64_t)at < size) at++;
        lines[i] = (Line){text + start, (size_t)at - start};
        replace[i] = -1;
    }
    if (nl && !lines[nl - 1].n) nl--;   // the text ended with a newline: no last empty line
    const char *eol = data && strstr(text, "\r\n") ? "\r\n" : "\n";
    char t[1024], k[128], sec[128];
    for (int e = 0; e < n; e++) {
        after_key[e] = -2;   // -2 clean, -1 append in a new section at the end, >= 0 insert after that line
        if (entries[e].removed)
            for (int i = 0; i < nl; i++) {
                line_text(&lines[i], i == 0, t, sizeof t);
                if (line_key(t, 0, k, sizeof k) && !strcmp(k, entries[e].key)) drop[i] = 1;
            }
        if (!entries[e].dirty) continue;
        int last = -1;
        for (int i = 0; i < nl; i++) {
            line_text(&lines[i], i == 0, t, sizeof t);
            if (line_key(t, 0, k, sizeof k) && !strcmp(k, entries[e].key)) last = i;
        }
        if (last >= 0) {
            replace[last] = e;
            continue;
        }
        const char *want = section_of(entries[e].key);
        int in = 0, example = -1, tail = -1;
        for (int i = 0; i < nl && want; i++) {
            line_text(&lines[i], i == 0, t, sizeof t);
            if (line_section(t, sec, sizeof sec)) {
                in = !strcmp(sec, want);
                if (in) tail = i;
                continue;
            }
            if (!in) continue;
            if (*t) tail = i;
            if (line_key(t, 1, k, sizeof k) && !strcmp(k, entries[e].key)) example = i;
        }
        after_key[e] = example >= 0 ? example : tail;
    }
    Out o = {0};
    for (int i = 0; i < nl; i++) {
        if (drop[i]) {
            // the line leaves the file; keys inserted after it still need a line ending before them
        } else if (replace[i] >= 0) {
            // keep the line's indentation and key spelling, put the new value after " = "
            const char *s = lines[i].s;
            size_t len = lines[i].n;
            if (i == 0 && len >= 3 && !memcmp(s, "\xEF\xBB\xBF", 3)) put(&o, s, 3), s += 3, len -= 3;
            const char *eq = memchr(s, '=', len);
            size_t kn = (size_t)(eq - s);
            while (kn && (s[kn - 1] == ' ' || s[kn - 1] == '\t')) kn--;
            put(&o, s, kn);
            puts_(&o, " = ");
            puts_(&o, entries[replace[i]].value);
            int had_eol = len && s[len - 1] == '\n';
            if (had_eol) puts_(&o, eol);
        } else {
            put(&o, lines[i].s, lines[i].n);
        }
        for (int e = 0; e < n; e++)
            if (after_key[e] == i) {
                if (o.n && o.buf[o.n - 1] != '\n') puts_(&o, eol);
                put_entry(&o, &entries[e], eol);
            }
    }
    // keys whose section the file lacks: one new section each, at the end
    for (int e = 0; e < n; e++) {
        if (after_key[e] != -1) continue;
        const char *want = section_of(entries[e].key);
        if (o.n && o.buf[o.n - 1] != '\n') puts_(&o, eol);
        if (want) {
            if (o.n) puts_(&o, eol);
            puts_(&o, "[");
            puts_(&o, want);
            puts_(&o, "]");
            puts_(&o, eol);
        }
        put_entry(&o, &entries[e], eol);
        // the following keys of the same new section go right after this one
        for (int f = e + 1; f < n && want; f++)
            if (after_key[f] == -1 && section_of(entries[f].key) && !strcmp(section_of(entries[f].key), want)) {
                put_entry(&o, &entries[f], eol);
                after_key[f] = -3;
            }
    }
    int ok = plat_file_write_atomic(path, o.buf ? o.buf : "", o.n);
    if (ok)
        for (int e = 0; e < n; e++) entries[e].dirty = entries[e].removed = 0;
    else
        rt_log("cfg: cannot write %s", path);
    __atomic_store_n(&save_ok, ok ? 1 : 0, __ATOMIC_RELEASE);
    free(o.buf);
    free(drop);
    free(after_key);
    free(replace);
    free(lines);
    free(data);
    plat_mutex_unlock(&set_lock);
    return ok;
}

static char ini_path[1024];

static int find_ini(void) {
    if (ini_path[0]) return 1;
    char path[1024];
    if (!plat_exe_path(path, sizeof path)) return 0;
    char *cut = plat_last_sep(path);
    if (!cut) cut = strrchr(path, '/');
    if (!cut || cut + 10 >= path + sizeof path) return 0;
    // dkb.ini; an older totk.ini is read only while no dkb.ini exists.
    strcpy(cut + 1, "dkb.ini");
    snprintf(ini_path, sizeof ini_path, "%s", path);
    if (!plat_file_exists(ini_path)) {
        // No dkb.ini yet: an existing totk.ini is copied to it, so the settings carry over and every later write
        // (which only touches the changed lines) lands in dkb.ini with the rest of the file intact.
        strcpy(cut + 1, "totk.ini");
        uint64_t size = 0;
        uint8_t *old = plat_file_exists(path) ? plat_file_read(path, &size) : NULL;
        if (old) {
            if (!plat_file_write_atomic(ini_path, old, size)) {
                // The copy failed: keep using totk.ini, so the old settings still load and later saves update it.
                rt_log("cfg: cannot copy %s to dkb.ini, keeping totk.ini", path);
                snprintf(ini_path, sizeof ini_path, "%s", path);
            }
        }
        free(old);
    }
    return 1;
}

int cfg_save(void) {
    if (find_ini()) return cfg_save_to(ini_path);
    __atomic_store_n(&save_ok, 0, __ATOMIC_RELEASE);
    return 0;
}

static void load_ini(void) {
    if (!find_ini()) return;
    if (!cfg_load(ini_path)) {
        rt_log("cfg: no settings file at %s", ini_path);
        return;
    }
    rt_log("cfg: read %s: %d keys", ini_path, n_entries);
    for (int i = 0; i < n_entries; i++) {
        char var[128];
        snprintf(var, sizeof var, PREFIX "%s", entries[i].key);
        if (env_of(var)) rt_log("cfg: %s is set in the environment and overrides the settings file", var);
    }
}

// The project's variables used to start with TOTK_; they are not read any more. Names only, no values.
static void log_legacy_env(void) {
    char names[256] = "";
    int n = 0;
    for (char **e = ENV_LIST; e && *e; e++) {
        if (strncmp(*e, "TOTK_", 5)) continue;
        const char *eq = strchr(*e, '=');
        size_t len = eq ? (size_t)(eq - *e) : strlen(*e), have = strlen(names);
        if (n++ < 8 && have + len + 3 < sizeof names) snprintf(names + have, sizeof names - have, "%s%.*s", have ? ", " : "", (int)len, *e);
    }
    if (n) rt_log("cfg: %d TOTK_ environment variable(s) ignored since the rename, use DKB_ instead: %s%s", n, names, n > 8 ? ", ..." : "");
}

void cfg_init(void) {
    log_legacy_env();
    load_ini();
    cfg_preset_resolve();
    if (profile_of())
        rt_log("cfg: the %s profile supplies defaults for the keys the settings file does not set (DKB_DEVICE_PROFILE=desktop "
               "turns it off)", cfg_device_profile());
}
