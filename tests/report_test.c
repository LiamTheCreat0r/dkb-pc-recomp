// The bug report zip writer (runtime/report.c report_zip): a fake log with the home folder in it goes through, and the
// zip is read back the way a zip tool does, through the central directory.
#include <assert.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "report.h"

// What report_save would pull in; this test only calls report_zip.
#include "platform/platform.h"
int sysinfo_text(char *b, size_t n) { (void)b; (void)n; return 0; }
int sysinfo_log_folder(char *o, size_t n) { (void)o; (void)n; return 0; }
const char *cfg_get(const char *n) { (void)n; return NULL; }
void rt_log(const char *f, ...) { (void)f; }
int plat_exe_path(char *o, size_t n) { (void)o; (void)n; return 0; }
void plat_file_mkdir_p(const char *p) { (void)p; }
// The platform's file calls on stdio, as the test's stand-in.
struct PlatAppend { FILE *f; };
struct PlatFile { FILE *f; };
PlatAppend *plat_append_open(const char *p) { FILE *f = fopen(p, "wb"); PlatAppend *a = f ? malloc(sizeof *a) : NULL; if (a) a->f = f; return a; }
int plat_append_write(PlatAppend *a, const void *d, size_t n) { return fwrite(d, 1, n, a->f) == n && !fflush(a->f); }
PlatFile *plat_file_open(const char *p) { FILE *f = fopen(p, "rb"); PlatFile *a = f ? malloc(sizeof *a) : NULL; if (a) a->f = f; return a; }
int plat_file_id(PlatFile *f, PlatFileId *o) { memset(o, 0, sizeof *o); fseek(f->f, 0, SEEK_END); o->size = (uint64_t)ftell(f->f); return 1; }
int64_t plat_file_pread(PlatFile *f, void *b, uint32_t n, uint64_t off) { fseek(f->f, (long)off, SEEK_SET); return (int64_t)fread(b, 1, n, f->f); }
void plat_file_close(PlatFile *f) { fclose(f->f); free(f); }
int plat_file_exists(const char *p) { (void)p; return 0; }
size_t plat_getenv(const char *n, char *o, size_t c) { (void)n; (void)o; (void)c; return 0; }
int plat_fs_list(const char *d, int (*cb)(const char *, int, uint64_t, void *), void *c) { (void)d; (void)cb; (void)c; return 0; }

static unsigned rd16(const uint8_t *p) { return p[0] | p[1] << 8; }
static uint32_t rd32(const uint8_t *p) { return rd16(p) | (uint32_t)rd16(p + 2) << 16; }

int main(void) {
#define BS "\x5c"   // a backslash, as Windows paths have it
    const char *home = "C:" BS "Users" BS "Someone";
    const char *log = "[host] log: C:" BS "Users" BS "Someone" BS "dkb" BS "dkb.log\n[host] again C:/Users/Someone/x\n";
    FILE *f = fopen("report_test_log.txt", "wb");
    assert(f);
    fputs(log, f);
    fclose(f);
    ReportItem items[] = {{"system.txt", NULL, "OS: test\nuser C:" BS "Users" BS "Someone\n"},
                          {"logs/dkb.log", "report_test_log.txt", NULL},
                          {"missing.txt", "report_test_missing.txt", NULL}};
    uint64_t bytes = 0;
    assert(report_zip("report_test.zip", home, items, 3, &bytes) == 2);

    f = fopen("report_test.zip", "rb");
    assert(f);
    static uint8_t z[1 << 16];
    size_t n = fread(z, 1, sizeof z, f);
    fclose(f);
    assert(n == bytes && n > 22 && rd32(z + n - 22) == 0x06054b50);
    unsigned cnt = rd16(z + n - 22 + 10);
    assert(cnt == 2);
    const uint8_t *c = z + rd32(z + n - 22 + 16);
    int seen = 0;
    for (unsigned i = 0; i < cnt; i++) {
        assert(rd32(c) == 0x02014b50 && rd16(c + 10) == 0);   // stored
        uint32_t crc = rd32(c + 16), size = rd32(c + 20), off = rd32(c + 42);
        unsigned nl = rd16(c + 28);
        char name[64] = "";
        memcpy(name, c + 46, nl);
        const uint8_t *l = z + off;
        assert(rd32(l) == 0x04034b50 && rd32(l + 14) == crc && rd32(l + 22) == size && rd16(l + 26) == nl);
        const uint8_t *data = l + 30 + nl;
        assert((crc32_update(~0u, data, size) ^ ~0u) == crc);
        char text[512] = "";
        memcpy(text, data, size);
        assert(!strstr(text, "Someone") && strstr(text, "~"));
        if (!strcmp(name, "system.txt")) { assert(!strcmp(text, "OS: test\nuser ~\n")); seen |= 1; }
        if (!strcmp(name, "logs/dkb.log")) { assert(strstr(text, "log: ~" BS "dkb" BS "dkb.log") && strstr(text, "again ~/x")); seen |= 2; }
        c += 46 + nl;
    }
    assert(seen == 3);
    remove("report_test.zip");
    remove("report_test_log.txt");
    puts("report_test: ok");
    return 0;
}
