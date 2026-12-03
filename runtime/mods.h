// The mod manager's scan (runtime/mods.c): the folders under the mods root, their RomFS files in priority order, and
// which file of each path wins. romfs.c loads the winners (romfs_mods_scan); the menu's Mods tab lists them. See docs/mods.md.
#pragma once
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct { char *rel, *full; uint64_t size; int winner; } ModFile;   // rel: the RomFS path, full: the file on disk

typedef struct {
    char folder[256], name[128], author[128], version[64], description[320];
    char root[2048];             // the folder the RomFS files are read from ("" for the loose mod: the mods root itself)
    const char *layout;          // "romfs/", "atmosphere", "root" or "loose"
    int enabled, loose;
    int has_exefs;               // code patches (exefs/): applied by the setup, not at run time
    size_t exefs_files;
    size_t files, replace, add;  // every file of the mod, and how many replace a RomFS file or add one
    size_t overridden;           // files an enabled higher mod wins (0 for a disabled mod)
    ModFile *file;
    size_t nfile;
} Mod;

typedef struct { Mod *mod; size_t n; } ModList;   // mod[0] has the highest priority; the loose mod is last

typedef struct {
    int (*is_romfs_dir)(const char *name, void *ctx);   // name is a top-level directory of the RomFS
    int (*is_known)(const char *rel, void *ctx);        // rel is a file of the RomFS (the path matched as romfs.c does)
    void *ctx;
} ModsHooks;

// Scans root. order and disabled: comma-separated folder names (dkb.ini mods_order, mods_disabled; either may be NULL).
// log: write the per-mod lines and the first 16 conflicts to the log. Returns 0 when root cannot be listed.
int mods_scan(const char *root, const char *order, const char *disabled, const ModsHooks *hooks, int log, ModList *out);
void mods_free(ModList *l);

// romfs.c: the scan of the mods root against the RomFS index with the current dkb.ini order and enabled state (fs_init
// first); 0 when mods are off ("0") or the root cannot be listed. romfs_mods_dir: the root's path, 0 when mods are off.
int romfs_mods_scan(ModList *out, int log);
int romfs_mods_dir(char *out, size_t cap);

#ifdef __cplusplus
}
#endif
