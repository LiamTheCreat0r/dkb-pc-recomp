// The mod manager's scan (runtime/mods.c mods_scan) on synthetic mod folders and a tiny fake RomFS: the four layouts,
// the loose mod, mod.toml, order and disabled lists, per-path winners and the counts.
#include <assert.h>
#include <dirent.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

#include "mods.h"
#include "platform/platform.h"

#ifdef _WIN32
#include <direct.h>
#define MKDIR(p) _mkdir(p)
#else
#define MKDIR(p) mkdir(p, 0755)
#endif

void rt_log(const char *f, ...) { (void)f; }
int plat_fs_list(const char *dir, int (*cb)(const char *, int, uint64_t, void *), void *ctx) {
    DIR *d = opendir(dir);
    if (!d) return PLAT_FS_NOT_FOUND;
    for (struct dirent *e; (e = readdir(d));) {
        if (!strcmp(e->d_name, ".") || !strcmp(e->d_name, "..")) continue;
        char p[2200];
        struct stat st;
        snprintf(p, sizeof p, "%s/%s", dir, e->d_name);
        if (stat(p, &st)) continue;
        if (!cb(e->d_name, S_ISDIR(st.st_mode) ? PLAT_FS_DIR : PLAT_FS_FILE, (uint64_t)st.st_size, ctx)) break;
    }
    closedir(d);
    return PLAT_FS_OK;
}

static void put(const char *root, const char *rel, const char *text) {
    char p[1024];
    snprintf(p, sizeof p, "%s/%s", root, rel);
    for (char *s = p + strlen(root) + 1; *s; s++)
        if (*s == '/') {
            *s = 0;
            MKDIR(p);
            *s = '/';
        }
    FILE *f = fopen(p, "wb");
    assert(f);
    fputs(text, f);
    fclose(f);
}

static int is_dir(const char *n, void *c) { (void)c; return !strcmp(n, "model") || !strcmp(n, "sound"); }
static int is_known(const char *r, void *c) {
    (void)c;
    return !strcmp(r, "model/a.bin") || !strcmp(r, "model/b.bin") || !strcmp(r, "sound/s.bin");
}

static const Mod *find(const ModList *l, const char *folder) {
    for (size_t i = 0; i < l->n; i++)
        if (!strcmp(l->mod[i].folder, folder)) return &l->mod[i];
    assert(!"mod missing");
    return NULL;
}
static int winners(const Mod *m) {
    int n = 0;
    for (size_t i = 0; i < m->nfile; i++) n += m->file[i].winner;
    return n;
}

int main(void) {
    const char *root = "mods_test_root";
    MKDIR(root);
    put(root, "model/a.bin", "loose");
    put(root, "readme.txt", "loose too");
    put(root, "Alpha/romfs/model/a.bin", "a");
    put(root, "Alpha/romfs/model/b.bin", "a");
    put(root, "Alpha/exefs/main.ips", "p");
    put(root, "Beta/atmosphere/contents/0100ABCD/romfs/sound/s.bin", "b");
    put(root, "Beta/atmosphere/contents/0100ABCD/romfs/model/B.bin", "b");   // another case of Alpha's path
    put(root, "Gamma/model/g.bin", "g");
    put(root, "Gamma/mod.toml", "# c\nname = \"Gamma Pack\"\nauthor = 'Me'\nversion=1.2\nother = 3\n[x]\ndescription = \"d\"\n");
    put(root, "Delta/romfs/model/d.bin", "d");
    put(root, "Zeta/contents/0100ABCD/romfs/sound/z.bin", "z");

    ModsHooks h = {is_dir, is_known, NULL};
    ModList l;
    assert(mods_scan(root, "beta, Alpha", "delta", &h, 0, &l));
    assert(l.n == 6);
    // order: listed first (any case), the rest alphabetical, loose last
    const char *seq[] = {"Beta", "Alpha", "Delta", "Gamma", "Zeta", ""};
    for (size_t i = 0; i < l.n; i++) assert(!strcmp(l.mod[i].folder, seq[i]));
    assert(l.mod[l.n - 1].loose && !strcmp(l.mod[l.n - 1].layout, "loose"));

    const Mod *a = find(&l, "Alpha"), *b = find(&l, "Beta"), *g = find(&l, "Gamma"), *d = find(&l, "Delta"),
              *z = find(&l, "Zeta"), *lo = find(&l, "");
    assert(!strcmp(a->layout, "romfs/") && a->has_exefs && a->exefs_files == 1 && a->files == 2);
    assert(!strcmp(b->layout, "atmosphere") && !b->has_exefs && b->files == 2 && b->replace == 1 && b->add == 1);
    assert(!strcmp(g->layout, "root") && !strcmp(g->name, "Gamma Pack") && !strcmp(g->author, "Me") &&
           !strcmp(g->version, "1.2") && !strcmp(g->description, "d") && g->files == 1 && g->add == 1);
    assert(!strcmp(z->layout, "atmosphere") && z->files == 1 && z->add == 1);
    assert(!d->enabled && d->files == 1 && d->overridden == 0 && winners(d) == 0);
    assert(!strcmp(a->name, "Alpha") && a->enabled && b->enabled);
    assert(lo->files == 2 && lo->replace == 1 && lo->add == 1);   // model/a.bin and readme.txt
    // Beta is above Alpha: its B.bin takes model/b.bin (the path matches in any case); Alpha keeps a.bin from the loose mod
    assert(a->overridden == 1 && b->overridden == 0 && lo->overridden == 1);
    assert(winners(a) == 1 && winners(b) == 2 && winners(lo) == 1);
    mods_free(&l);

    // no order: alphabetical; Alpha is above Beta now
    assert(mods_scan(root, NULL, "Delta,Zeta", &h, 0, &l));
    assert(!strcmp(l.mod[0].folder, "Alpha") && !strcmp(l.mod[1].folder, "Beta"));
    a = find(&l, "Alpha"), b = find(&l, "Beta");
    assert(a->overridden == 0 && b->overridden == 1 && winners(a) == 2 && winners(b) == 1);
    assert(!find(&l, "Zeta")->enabled);
    mods_free(&l);

    assert(!mods_scan("mods_test_missing", NULL, NULL, &h, 0, &l));
    puts("mods_test: ok");
    return 0;
}
