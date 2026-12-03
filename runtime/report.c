// The bug report zip (report.h): one file a player attaches to an issue. Stored entries only, so no compression library.
// Nothing from profile/ (saves), no screenshots, no shader dumps: only text the developers read.
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "cfg.h"
#include "host.h"
#include "platform/platform.h"
#include "report.h"
#include "sysinfo.h"

#define FILE_CAP (32u << 20)   // each file's last 32 MiB
#define MAX_ITEMS 40

uint32_t crc32_update(uint32_t crc, const uint8_t *p, size_t n) {
    static uint32_t table[256];
    if (!table[1])
        for (uint32_t i = 0; i < 256; i++) {
            uint32_t c = i;
            for (int k = 0; k < 8; k++) c = c & 1 ? 0xEDB88320u ^ (c >> 1) : c >> 1;
            table[i] = c;
        }
    for (size_t i = 0; i < n; i++) crc = table[(crc ^ p[i]) & 0xFF] ^ (crc >> 8);
    return crc;
}

static void le16(uint8_t *p, uint32_t v) { p[0] = (uint8_t)v; p[1] = (uint8_t)(v >> 8); }
static void le32(uint8_t *p, uint32_t v) { le16(p, v & 0xFFFF); le16(p + 2, v >> 16); }

// Replaces every occurrence of from in buf[0..n) by "~", in place; the new length.
static size_t replace_home(uint8_t *buf, size_t n, const char *from) {
    size_t k = strlen(from), o = 0;
    for (size_t i = 0; i < n;) {
        if (i + k <= n && !memcmp(buf + i, from, k)) { buf[o++] = '~'; i += k; }
        else buf[o++] = buf[i++];
    }
    return o;
}

static size_t redact(uint8_t *buf, size_t n, const char *home) {
    size_t k = home ? strlen(home) : 0;
    if (k < 3) return n;   // "/" or "" would eat the whole text
    char alt[PLAT_PATH_MAX];
    if (k >= sizeof alt) return n;
    for (size_t i = 0; i <= k; i++) alt[i] = home[i] == '\\' ? '/' : home[i] == '/' ? '\\' : home[i];
    n = replace_home(buf, n, home);
    return replace_home(buf, n, alt);
}

// The file's last FILE_CAP bytes in a malloc'd buffer; NULL when it cannot be read. The platform calls take UTF-8 paths.
static uint8_t *read_tail(const char *path, size_t *n) {
    PlatFile *f = plat_file_open(path);
    if (!f) return NULL;
    PlatFileId id;
    uint8_t *buf = NULL;
    if (plat_file_id(f, &id)) {
        uint64_t from = id.size > FILE_CAP ? id.size - FILE_CAP : 0, left = id.size - from;
        buf = malloc((size_t)left + 1);
        size_t got = 0;
        while (buf && got < left) {
            int64_t r = plat_file_pread(f, buf + got, (uint32_t)(left - got < (1u << 24) ? left - got : (1u << 24)), from + got);
            if (r <= 0) break;
            got += (size_t)r;
        }
        if (buf && got) *n = got;   // a log that grew or shrank meanwhile still gives what was read
        else { free(buf); buf = NULL; }
    }
    plat_file_close(f);
    return buf;
}

typedef struct { char name[96]; uint32_t crc, size, off; } Entry;

int report_zip(const char *zip_path, const char *home, const ReportItem *items, int n, uint64_t *bytes) {
    PlatAppend *f = plat_append_open(zip_path);   // no close call: the handle lives to exit, one per saved report
    if (!f) return -1;
    time_t now = time(NULL);
    struct tm *t = localtime(&now);
    uint32_t dtime = t ? (uint32_t)(t->tm_hour << 11 | t->tm_min << 5 | t->tm_sec / 2) : 0;
    uint32_t ddate = t && t->tm_year >= 80 ? (uint32_t)((t->tm_year - 80) << 9 | (t->tm_mon + 1) << 5 | t->tm_mday) : 0x21;
    Entry *ent = calloc((size_t)(n > 0 ? n : 1), sizeof *ent);
    int ne = 0, bad = !ent;
    uint64_t at = 0;
    for (int i = 0; i < n && !bad; i++) {
        size_t len = 0;
        uint8_t *buf;
        if (items[i].text) {
            len = strlen(items[i].text);
            buf = malloc(len + 1);
            if (buf) memcpy(buf, items[i].text, len);
        } else buf = read_tail(items[i].path, &len);
        if (!buf) continue;
        len = redact(buf, len, home);
        Entry *e = &ent[ne];
        snprintf(e->name, sizeof e->name, "%s", items[i].name);
        e->crc = crc32_update(~0u, buf, len) ^ ~0u;
        e->size = (uint32_t)len;
        e->off = (uint32_t)at;
        size_t nl = strlen(e->name);
        uint8_t h[30] = {0x50, 0x4b, 0x03, 0x04, 20};
        le32(h + 14, e->crc); le32(h + 18, e->size); le32(h + 22, e->size);
        le16(h + 10, dtime); le16(h + 12, ddate); le16(h + 26, (uint32_t)nl);
        bad = !plat_append_write(f, h, 30) || !plat_append_write(f, e->name, nl) || (len && !plat_append_write(f, buf, len));
        at += 30 + nl + len;
        free(buf);
        ne++;
    }
    uint64_t cd = at;
    for (int i = 0; i < ne && !bad; i++) {
        Entry *e = &ent[i];
        size_t nl = strlen(e->name);
        uint8_t h[46] = {0x50, 0x4b, 0x01, 0x02, 20, 0, 20};
        le16(h + 12, dtime); le16(h + 14, ddate); le32(h + 16, e->crc); le32(h + 20, e->size); le32(h + 24, e->size);
        le16(h + 28, (uint32_t)nl); le32(h + 42, e->off);
        bad = !plat_append_write(f, h, 46) || !plat_append_write(f, e->name, nl);
        at += 46 + nl;
    }
    uint8_t end[22] = {0x50, 0x4b, 0x05, 0x06};
    le16(end + 8, (uint32_t)ne); le16(end + 10, (uint32_t)ne); le32(end + 12, (uint32_t)(at - cd)); le32(end + 16, (uint32_t)cd);
    bad = bad || !plat_append_write(f, end, 22);
    free(ent);
    if (bad) return -1;
    if (bytes) *bytes = at + 22;
    return ne;
}

typedef struct { char name[MAX_ITEMS][64]; int n; } Names;

// dkb.log, dkb.1.log, ...: the current log and the rotated ones.
static int log_name(const char *name, int kind, uint64_t size, void *ctx) {
    Names *l = ctx;
    size_t k = strlen(name);
    (void)size;
    if (kind == PLAT_FS_FILE && !strncmp(name, "dkb", 3) && k > 7 && k < 64 && !strcmp(name + k - 4, ".log") && l->n < MAX_ITEMS - 4)
        strcpy(l->name[l->n++], name);
    return 1;
}

static const char *base_name(const char *path) {
    const char *s = plat_last_sep(path), *f = strrchr(path, '/');
    if (f > s) s = f;
    return s ? s + 1 : path;
}

int report_save(char *out_path, size_t cap) {
    char exe[PLAT_PATH_MAX], dir[PLAT_PATH_MAX], zip[PLAT_PATH_MAX], logs[PLAT_PATH_MAX], home[PLAT_PATH_MAX];
    static char sys[16384];
    if (!plat_exe_path(exe, sizeof exe)) { rt_log("report: cannot find dkb.exe's folder"); return 0; }
    char *cut = plat_last_sep(exe), *f = strrchr(exe, '/');
    if (f > cut) cut = f;
    if (!cut) { rt_log("report: cannot find dkb.exe's folder"); return 0; }
    *cut = 0;
    snprintf(dir, sizeof dir, "%s/reports", exe);
    plat_file_mkdir_p(dir);
    time_t now = time(NULL);
    struct tm *t = localtime(&now);
    char stamp[32] = "00000000-000000";
    if (t) strftime(stamp, sizeof stamp, "%Y%m%d-%H%M%S", t);
    snprintf(zip, sizeof zip, "%s/dkb-report-%s.zip", dir, stamp);

    ReportItem items[MAX_ITEMS];
    char paths[MAX_ITEMS][PLAT_PATH_MAX];
    char entry[MAX_ITEMS][80];
    int n = 0;
    sysinfo_text(sys, sizeof sys);
    items[n++] = (ReportItem){"system.txt", NULL, sys};
    static Names names;
    names.n = 0;
    if (sysinfo_log_folder(logs, sizeof logs)) plat_fs_list(logs, log_name, &names);
    for (int i = 0; i < names.n; i++) {
        snprintf(paths[n], sizeof paths[n], "%s/%s", logs, names.name[i]);
        snprintf(entry[n], sizeof entry[n], "logs/%s", names.name[i]);
        items[n] = (ReportItem){entry[n], paths[n], NULL};
        n++;
    }
    snprintf(paths[n], sizeof paths[n], "%s/dkb.ini", exe);
    if (plat_file_exists(paths[n])) { items[n] = (ReportItem){"dkb.ini", paths[n], NULL}; n++; }
    const char *rec = cfg_get("DKB_INPUT_RECORD");
    if (rec && *rec && plat_file_exists(rec)) {
        snprintf(entry[n], sizeof entry[n], "%s", base_name(rec));
        items[n] = (ReportItem){entry[n], rec, NULL};
        n++;
    }
#ifdef _WIN32
    const char *home_var = "USERPROFILE";
#else
    const char *home_var = "HOME";
#endif
    if (!plat_getenv(home_var, home, sizeof home)) home[0] = 0;

    uint64_t bytes = 0;
    int k = report_zip(zip, home, items, n, &bytes);
    if (k < 0) { rt_log("report: cannot write %s", zip); return 0; }
    rt_log("report: saved %s (%d files, %llu bytes)", zip, k, (unsigned long long)bytes);
    snprintf(out_path, cap, "%s", zip);
    return 1;
}
