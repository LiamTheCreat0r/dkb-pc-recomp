// The mod manager's scan: see mods.h and docs/mods.md.
#include "mods.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>

#include "mods_scan.h"

#define MAX_DIRS 512
#define NAME_CAP 256

typedef char Name[NAME_CAP];

// ---- listing
typedef struct { Name *dirs; int ndir, max; Name *files; int nfile; } Listing;

static int list_entry(const char *name, int kind, uint64_t size, void *ctx) {
    (void)size;
    Listing *l = ctx;
    if (strlen(name) >= NAME_CAP || name[0] == '.') return 1;
    if (kind == PLAT_FS_DIR && l->ndir < l->max) strcpy(l->dirs[l->ndir++], name);
    else if (kind == PLAT_FS_FILE && l->files && l->nfile < l->max) strcpy(l->files[l->nfile++], name);
    return 1;
}

static int name_cmp(const void *a, const void *b) { return strcasecmp(a, b); }

// The directories (and with files non-NULL the plain files) directly in dir, sorted. Returns 0 when dir cannot be listed.
static int list_dir(const char *dir, Name *dirs, int *ndir, int max, Name *files, int *nfile) {
    Listing l = {dirs, 0, max, files, 0};
    if (plat_fs_list(dir, list_entry, &l) != PLAT_FS_OK) return 0;
    qsort(dirs, (size_t)l.ndir, sizeof(Name), name_cmp);
    *ndir = l.ndir;
    if (files) qsort(files, (size_t)l.nfile, sizeof(Name), name_cmp), *nfile = l.nfile;
    return 1;
}

// <base>/<want> when base has a directory of that name in any case; out gets its path.
static int child_dir(const char *base, const char *want, char *out, size_t cap) {
    static Name dirs[MAX_DIRS];   // ponytail: not thread-safe; the scan runs on the start-up or the menu thread only
    int n;
    if (!list_dir(base, dirs, &n, MAX_DIRS, NULL, NULL)) return 0;
    for (int i = 0; i < n; i++)
        if (!strcasecmp(dirs[i], want)) return snprintf(out, cap, "%s/%s", base, dirs[i]) < (int)cap;
    return 0;
}

static int count_exefs(const char *name, int kind, uint64_t size, void *ctx) {
    (void)name; (void)size;
    if (kind == PLAT_FS_FILE) ++*(size_t *)ctx;
    return 1;
}

// ---- mod.toml: key = "value" lines, nothing else
static void toml_value(char *dst, size_t cap, const char *v) {
    while (*v == ' ' || *v == '\t') v++;
    char q = *v == '"' || *v == '\'' ? *v++ : 0;
    size_t n = strlen(v);
    while (n && (v[n - 1] == '\r' || v[n - 1] == '\n' || v[n - 1] == ' ' || v[n - 1] == '\t')) n--;
    if (q) {
        const char *e = memchr(v, q, n);
        if (e) n = (size_t)(e - v);
    }
    if (n >= cap) n = cap - 1;
    memcpy(dst, v, n);
    dst[n] = 0;
}

static void read_toml(Mod *m, const char *dir) {
    char path[2100], line[1024];
    snprintf(path, sizeof path, "%s/mod.toml", dir);
    FILE *f = fopen(path, "rb");
    if (!f) return;
    while (fgets(line, sizeof line, f)) {
        char *s = line;
        if (!memcmp(s, "\xEF\xBB\xBF", 3)) s += 3;
        while (*s == ' ' || *s == '\t') s++;
        char *eq = strchr(s, '=');
        if (!eq || *s == '#' || *s == '[') continue;
        size_t k = (size_t)(eq - s);
        while (k && (s[k - 1] == ' ' || s[k - 1] == '\t')) k--;
        s[k] = 0;
        if (!strcmp(s, "name")) toml_value(m->name, sizeof m->name, eq + 1);
        else if (!strcmp(s, "author")) toml_value(m->author, sizeof m->author, eq + 1);
        else if (!strcmp(s, "version")) toml_value(m->version, sizeof m->version, eq + 1);
        else if (!strcmp(s, "description")) toml_value(m->description, sizeof m->description, eq + 1);
    }
    fclose(f);
}

// ---- one mod's files
typedef struct { Mod *m; const char *prefix; int root_layout; } Collect;

static int collect_file(const char *rel, const char *full, uint64_t size, void *ctx) {
    Collect *c = ctx;
    char path[1100];
    if (snprintf(path, sizeof path, "%s%s", c->prefix, rel) >= (int)sizeof path) return 1;
    if (c->root_layout && (!strcasecmp(path, "mod.toml") || !strncasecmp(path, "exefs/", 6)))
        return 1;   // the root layout's own files
    Mod *m = c->m;
    if (!(m->nfile & 63)) {
        m->file = realloc(m->file, (m->nfile + 64) * sizeof *m->file);
        if (!m->file) abort();
    }
    m->file[m->nfile++] = (ModFile){strdup(path), strdup(full), size, 0};
    return 1;
}

// Finds the mod's RomFS root and exefs by the layouts of docs/mods.md, first match wins.
static void find_layout(Mod *m, const char *dir, char *exefs, size_t cap) {
    char p[2100];
    exefs[0] = 0;
    if (child_dir(dir, "romfs", p, sizeof p)) {
        m->layout = "romfs/";
        snprintf(m->root, sizeof m->root, "%s", p);
        child_dir(dir, "exefs", exefs, cap);
        return;
    }
    static const char *const bases[] = {"atmosphere/contents", "contents"};
    for (int b = 0; b < 2; b++) {
        char base[2100];
        if (b == 0) {
            char a[2100];
            if (!child_dir(dir, "atmosphere", a, sizeof a) || !child_dir(a, "contents", base, sizeof base)) continue;
        } else if (!child_dir(dir, bases[b], base, sizeof base)) {
            continue;
        }
        static Name titles[MAX_DIRS];
        int n;
        if (!list_dir(base, titles, &n, MAX_DIRS, NULL, NULL)) continue;
        for (int i = 0; i < n; i++) {
            char t[2100];
            snprintf(t, sizeof t, "%s/%s", base, titles[i]);
            int has_romfs = child_dir(t, "romfs", p, sizeof p);
            char e[2100];
            int has_exefs = child_dir(t, "exefs", e, sizeof e);
            if (!has_romfs && !has_exefs) continue;
            m->layout = "atmosphere";
            if (has_romfs) snprintf(m->root, sizeof m->root, "%s", p);
            if (has_exefs) snprintf(exefs, cap, "%s", e);
            return;
        }
    }
    m->layout = "root";
    snprintf(m->root, sizeof m->root, "%s", dir);
    child_dir(dir, "exefs", exefs, cap);
}

// ---- the list
static int csv_has(const char *list, const char *name) {
    size_t n = strlen(name);
    for (const char *s = list; s && *s;) {
        while (*s == ',' || *s == ' ') s++;
        const char *e = s;
        while (*e && *e != ',') e++;
        const char *t = e;
        while (t > s && t[-1] == ' ') t--;
        if ((size_t)(t - s) == n && !strncasecmp(s, name, n)) return 1;
        s = e;
    }
    return 0;
}

typedef struct { char *key; size_t mod, file; } Slot;

static int slot_cmp(const void *a, const void *b) {
    const Slot *x = a, *y = b;
    int c = strcmp(x->key, y->key);
    return c ? c : x->mod < y->mod ? -1 : x->mod > y->mod;
}

static void add_mod(ModList *l, const char *folder, const char *root, int loose) {
    l->mod = realloc(l->mod, (l->n + 1) * sizeof *l->mod);
    if (!l->mod) abort();
    Mod *m = &l->mod[l->n++];
    memset(m, 0, sizeof *m);
    snprintf(m->folder, sizeof m->folder, "%s", folder);
    snprintf(m->name, sizeof m->name, "%s", loose ? "Loose files" : folder);
    m->loose = loose;
    m->layout = loose ? "loose" : "root";
    if (loose) snprintf(m->root, sizeof m->root, "%s", root);
}

int mods_scan(const char *root, const char *order, const char *disabled, const ModsHooks *h, int log, ModList *out) {
    static Name dirs[MAX_DIRS], files[MAX_DIRS];
    int ndir, nfile;
    memset(out, 0, sizeof *out);
    if (!list_dir(root, dirs, &ndir, MAX_DIRS, files, &nfile)) return 0;

    // the mod folders: those in mods_order first, then the rest alphabetically; the loose mod last
    ModList l = {0};
    char loose_dirs[MAX_DIRS];   // 1: a RomFS top-level directory, part of the loose mod
    int placed[MAX_DIRS] = {0};
    for (int i = 0; i < ndir; i++) loose_dirs[i] = (char)(h->is_romfs_dir && h->is_romfs_dir(dirs[i], h->ctx));
    for (const char *s = order; s && *s;) {
        while (*s == ',' || *s == ' ') s++;
        const char *e = s;
        while (*e && *e != ',') e++;
        const char *t = e;
        while (t > s && t[-1] == ' ') t--;
        for (int i = 0; i < ndir; i++)
            if (!placed[i] && !loose_dirs[i] && strlen(dirs[i]) == (size_t)(t - s) && !strncasecmp(dirs[i], s, (size_t)(t - s))) {
                placed[i] = 1;
                add_mod(&l, dirs[i], "", 0);
            }
        s = e;
    }
    for (int i = 0; i < ndir; i++)
        if (!placed[i] && !loose_dirs[i]) add_mod(&l, dirs[i], "", 0);
    int any_loose = nfile > 0;
    for (int i = 0; i < ndir; i++) any_loose |= loose_dirs[i];
    if (any_loose) add_mod(&l, "", root, 1);

    for (size_t k = 0; k < l.n; k++) {
        Mod *m = &l.mod[k];
        m->enabled = m->loose || !csv_has(disabled, m->folder);   // the loose mod has no folder name to list: always on
        Collect c = {m, "", 0};
        if (m->loose) {
            for (int i = 0; i < nfile; i++) {
                char full[2200];
                snprintf(full, sizeof full, "%s/%s", root, files[i]);
                collect_file(files[i], full, 0, &c);   // the size is read when the file is opened
            }
            for (int i = 0; i < ndir; i++) {
                if (!loose_dirs[i]) continue;
                char sub[2200], prefix[300];
                snprintf(sub, sizeof sub, "%s/%s", root, dirs[i]);
                snprintf(prefix, sizeof prefix, "%s/", dirs[i]);
                c.prefix = prefix;
                mods_walk(sub, collect_file, &c);
            }
        } else {
            char dir[2100], exefs[2100];
            snprintf(dir, sizeof dir, "%s/%s", root, m->folder);
            find_layout(m, dir, exefs, sizeof exefs);
            read_toml(m, dir);
            if (exefs[0]) {
                m->has_exefs = 1;
                plat_fs_list(exefs, count_exefs, &m->exefs_files);
            }
            c.root_layout = !strcmp(m->layout, "root");
            if (m->root[0]) mods_walk(m->root, collect_file, &c);
        }
        m->files = m->nfile;
        for (size_t i = 0; i < m->nfile; i++) {
            if (h->is_known && h->is_known(m->file[i].rel, h->ctx)) m->replace++;
            else m->add++;
        }
    }

    // per path, the enabled mod of the highest priority wins
    size_t total = 0, ns = 0, nconf = 0;
    for (size_t k = 0; k < l.n; k++)
        if (l.mod[k].enabled) total += l.mod[k].nfile;
    Slot *slots = malloc((total ? total : 1) * sizeof *slots);
    if (!slots) abort();
    for (size_t k = 0; k < l.n; k++) {
        if (!l.mod[k].enabled) continue;
        for (size_t i = 0; i < l.mod[k].nfile; i++) {
            char *key = strdup(l.mod[k].file[i].rel);
            if (!key) abort();
            for (char *p = key; *p; p++)
                if (*p >= 'A' && *p <= 'Z') *p += 'a' - 'A';
            slots[ns++] = (Slot){key, k, i};
        }
    }
    qsort(slots, ns, sizeof *slots, slot_cmp);
    for (size_t i = 0; i < ns;) {
        Slot *w = &slots[i];
        l.mod[w->mod].file[w->file].winner = 1;
        size_t j = i + 1;
        for (; j < ns && !strcmp(slots[j].key, w->key); j++) {
            if (slots[j].mod == w->mod) continue;   // the same mod listing a path twice in other case
            l.mod[slots[j].mod].overridden++;
            if (log && nconf++ < 16)
                rt_log("RomFS mods: conflict %s: %s over %s", l.mod[w->mod].file[w->file].rel, l.mod[w->mod].name,
                       l.mod[slots[j].mod].name);
        }
        i = j;
    }
    for (size_t i = 0; i < ns; i++) free(slots[i].key);
    free(slots);

    if (log)
        for (size_t k = 0; k < l.n; k++) {
            Mod *m = &l.mod[k];
            if (m->has_exefs) rt_log("mods: %s has code patches (exefs); setup applies them", m->folder);
            if (!m->enabled) rt_log("RomFS mods: %s (%s): disabled", m->name, m->folder);
            else rt_log("RomFS mods: %s (%s): %zu files (%zu replace, %zu add), %zu overridden by higher mods", m->name,
                        m->folder, m->files, m->replace, m->add, m->overridden);
        }
    *out = l;
    return 1;
}

void mods_free(ModList *l) {
    for (size_t k = 0; k < l->n; k++) {
        for (size_t i = 0; i < l->mod[k].nfile; i++) free(l->mod[k].file[i].rel), free(l->mod[k].file[i].full);
        free(l->mod[k].file);
    }
    free(l->mod);
    memset(l, 0, sizeof *l);
}
