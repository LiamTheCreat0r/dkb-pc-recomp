// A recording as a scenario (scenario_save.h). The save copy is the player's own; no game file is written.
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "cfg.h"
#include "host.h"
#include "platform/platform.h"
#include "scenario_save.h"

static char folder[PLAT_PATH_MAX], stamp[32];

typedef struct { const char *src, *dst; } Copy;

static void copy_tree(const char *src, const char *dst);

static int copy_entry(const char *name, int kind, uint64_t size, void *ctx) {
    const Copy *c = ctx;
    char s[PLAT_PATH_MAX], d[PLAT_PATH_MAX];
    if (snprintf(s, sizeof s, "%s/%s", c->src, name) >= (int)sizeof s || snprintf(d, sizeof d, "%s/%s", c->dst, name) >= (int)sizeof d)
        return 1;
    if (kind == PLAT_FS_DIR) copy_tree(s, d);
    else if (kind == PLAT_FS_FILE) {
        uint64_t got = 0;
        uint8_t *b = size ? plat_file_read(s, &got) : NULL;   // an empty file has nothing to read
        if (!plat_file_write(d, b, b ? got : 0)) rt_log("scenario: cannot copy %s", s);
        free(b);
    }
    return 1;
}

static void copy_tree(const char *src, const char *dst) {
    plat_file_mkdir_p(dst);
    Copy c = {src, dst};
    plat_fs_list(src, copy_entry, &c);
}

void scenario_begin(void) {
    char exe[PLAT_PATH_MAX], from[PLAT_PATH_MAX], to[PLAT_PATH_MAX];
    if (!plat_exe_path(exe, sizeof exe)) return;
    char *cut = plat_last_sep(exe), *f = strrchr(exe, '/');
    if (f > cut) cut = f;
    if (!cut) return;
    *cut = 0;
    time_t now = time(NULL);
    struct tm *t = localtime(&now);
    snprintf(stamp, sizeof stamp, "00000000-000000");
    if (t) strftime(stamp, sizeof stamp, "%Y%m%d-%H%M%S", t);
    snprintf(folder, sizeof folder, "%s/scenarios/%s", exe, stamp);
    plat_file_mkdir_p(folder);
    const char *profile = rt_config()->profile;
    snprintf(from, sizeof from, "%s/account.uid", profile);
    snprintf(to, sizeof to, "%s/account.uid", folder);
    uint64_t got = 0;
    uint8_t *b = plat_file_read(from, &got);
    if (b) plat_file_write(to, b, got);
    free(b);
    snprintf(from, sizeof from, "%s/save", profile);
    snprintf(to, sizeof to, "%s/save", folder);
    if (plat_dir_exists(from)) copy_tree(from, to);
    rt_log("scenario: saving the recording as %s", folder);
}

// The default checks of tests/scenarios/tutorial-cave.toml without its stage-specific ones (max_black, the frame dump).
void scenario_end(const char *input_path, unsigned seconds) {
    if (!*folder) return;
    char p[PLAT_PATH_MAX], text[1600];
    uint64_t got = 0;
    uint8_t *b = plat_file_read(input_path, &got);
    snprintf(p, sizeof p, "%s/input.txt", folder);
    if (b) plat_file_write(p, b, got);
    free(b);
    char date[32] = "";
    time_t now = time(NULL);
    struct tm *t = localtime(&now);
    if (t) strftime(date, sizeof date, "%Y-%m-%d %H:%M", t);
    snprintf(text, sizeof text,
             "# Recorded by DKB_INPUT_RECORD; README.txt says how to run it.\n"
             "description = \"recorded %s\"\nsave = \"%s\"\ninput = \"input.txt\"\nseconds = %u\n\n"
             "[checks]\nmin_fps = 50\nhitch_ms = 100\nskip_world = 5\nperf = \"SLOW\"\nhud_band = 0.15\n"
             "min_hud_bright = 0.005\n", date, stamp, seconds + 5);
    snprintf(p, sizeof p, "%s/scenario.toml", folder);
    plat_file_write(p, text, strlen(text));
    snprintf(text, sizeof text,
             "A recorded play session: the input (input.txt) and the save the game started from (account.uid and save/,\n"
             "your own save data; no game files are in this folder).\n\n"
             "To replay it with the repository's tools/scenario.py, which takes the save from this folder:\n"
             "  python tools/scenario.py path/to/this/folder --build build/dkb100\n"
             "Or by name: copy account.uid and save/ to build/saves/%s/, scenario.toml to tests/scenarios/%s.toml and\n"
             "input.txt to a place its \"input\" line names, relative to the repository's root.\n\n"
             "To report a bug with it, attach this folder zipped to the issue.\n", stamp, stamp);
    snprintf(p, sizeof p, "%s/README.txt", folder);
    plat_file_write(p, text, strlen(text));
    rt_log("scenario: wrote %s", folder);
}
