// Settings: the DKB_* environment variables, with dkb.ini next to dkb.exe behind them.
#pragma once

// getenv for a setting: the environment variable when set, else the dkb.ini key (the name without "DKB_", any
// case), else the device profile's default (cfg.c: the Steam Deck), else NULL. Same string semantics as getenv; the pointer stays valid for the process (a value cfg_set replaces
// is kept). A name without the DKB_ prefix goes to getenv unchanged. Safe from any thread once cfg_init has returned.
const char *cfg_get(const char *name);

// Reads dkb.ini once, from mem_init after the address space is claimed and before any setting is read. Logs the file, its key count, unknown keys and environment overrides.
void cfg_init(void);

// Replaces the loaded keys with those of the file at path (tests). 1 when the file was read, 0 when missing.
// Not thread-safe: nothing else may call cfg_get meanwhile.
int cfg_load(const char *path);

// Live settings (the in-game menu). cfg_set stores value as the dkb.ini value of name (DKB_ prefixed), marks it for
// cfg_save and bumps cfg_version. cfg_get returns it unless the environment sets name. Any thread.
void cfg_set(const char *name, const char *value);
// The command line's --set KEY=VALUE (#402): a known key as in dkb.ini, or a full DKB_ variable name, takes
// VALUE for this run only, as its environment variable would; the settings file is not written. 1 on success.
int cfg_set_arg(const char *arg);
// Bumped by every cfg_set. A consumer that keeps a parsed value compares this with the number it last saw (one atomic
// load) and parses again when it changed.
unsigned cfg_version(void);
// 1 when the environment sets name: cfg_set cannot change what cfg_get returns (the menu greys the setting out).
int cfg_from_env(const char *name);
// 1 when the player set name (the environment or dkb.ini), 0 when cfg_get gives a device profile's default or NULL.
int cfg_is_set(const char *name);
// The device profile in use: "desktop", "deck", "ally", "legiongo" or "claw" (DKB_DEVICE_PROFILE, else what the machine is).
// Any name but "desktop" is a handheld profile.
const char *cfg_device_profile(void);
// The handheld profile (1 deck, 2 ally, 3 legiongo, 4 claw; 0 none) that firmware strings name: system vendor and product,
// board vendor and board name, "" where unknown. Pure, for tests.
int cfg_profile_match(const char *sys_vendor, const char *product, const char *board_vendor, const char *board);
// vk_dlss.c loads NGX in Windows builds. Presets and menu choices can offer DLSS in those builds.
#ifdef _WIN32
#define CFG_HAS_DLSS 1
#else
#define CFG_HAS_DLSS 0
#endif
// The performance preset (DKB_PRESET: custom, recommended or 1..5) as a defaults table below the environment and
// dkb.ini. cfg_init resolves it (recommended probes the GPU, the memory and the processors); the probe calls it after
// loading its own file. cfg_preset_score is the level a machine fits; parts (optional) gets the VRAM, RAM and CPU levels.
void cfg_preset_resolve(void);
int cfg_preset_score(unsigned vram_mib, unsigned ram_mib, unsigned cpus, int integrated, int parts[3]);
// Writes the keys cfg_set changed since the last save into dkb.ini next to dkb.exe (cfg_save_to: the file at path).
// Only those lines change: the last line of a changed key gets the new value, a missing key goes under its section
// (after the commented example line of the key when the section has one; the section is added at the end of the file
// when missing), comments and every other line stay byte for byte. 1 on success or with nothing to write.
int cfg_save(void);
int cfg_save_to(const char *path);

// Reset (the menu's "Reset all settings to defaults"). Removes the active line of each key (names without DKB_, any
// case) from dkb.ini at the next cfg_save and its value from memory, so the consumer's own default applies again; the
// commented example lines stay. Keys the environment sets are skipped. Bumps cfg_version. Returns how many it reset.
int cfg_reset(const char *const *keys, int n);
// 0 when the last cfg_save / cfg_save_to failed to write (the values stay set in memory, the next save tries again).
int cfg_last_save_ok(void);
// Every setting with a value, for a bug report ("Copy system info"): the dkb.ini and cfg_set keys (name without
// DKB_, upper case; from_env 0), then the known DKB_ variables the environment sets (from_env 1).
void cfg_each_active(void (*cb)(const char *key, const char *value, int from_env, void *ctx), void *ctx);

// What the menu knows about a setting. key: without DKB_, upper case. def: what the consumer uses when the key is
// unset ("" = no fixed default, the consumer picks per machine). values: "0|1", "mailbox|fifo|immediate", a range
// "0..300", or NULL for free text. live: applies at once; the others are read at start.
typedef struct { const char *key, *def, *values; int live; } CfgMeta;
// The row of key (prefix and case ignored); NULL for a key the menu does not show.
const CfgMeta *cfg_meta(const char *key);
// The i-th row (0-based, table order); NULL past the last.
const CfgMeta *cfg_meta_at(int i);

// The setting's value for consumers: the environment or dkb.ini value, else the CfgMeta default. name has the DKB_
// prefix, like cfg_get; a name without a row is a bug (rt_fatal). A row with an empty default has no fixed value: its
// consumer reads cfg_get and keeps its own "unset" branch. An empty value counts as unset.
const char *cfg_value(const char *name);
// cfg_value parsed. A set value that does not parse (int: whole string; double: strtod) gives the default's number.
// cfg_bool: "0" is false, anything else true.
int cfg_int(const char *name);
double cfg_double(const char *name);
int cfg_bool(const char *name);
