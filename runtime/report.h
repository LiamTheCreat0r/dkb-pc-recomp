// The bug report zip of the menu's "Save bug report" (runtime/report.c).
#pragma once
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// reports/dkb-report-YYYYMMDD-HHMMSS.zip beside dkb.exe: system info, the logs, dkb.ini and the input recording, with
// the user's home folder replaced by "~". 1 on success with the path in out_path, else 0 (the reason is in the log).
int report_save(char *out_path, size_t cap);

// The zip writer under it, split out for tests/report_test.c. An item is text, or the last 32 MiB of the file at path
// when text is NULL (a missing file is skipped). Every item has its home folder (both slash directions) replaced by
// "~". Stored entries, no compression. Returns the entries written, -1 when the zip cannot be written; *bytes gets the
// zip's size (may be NULL).
typedef struct { const char *name, *path, *text; } ReportItem;
int report_zip(const char *zip_path, const char *home, const ReportItem *items, int n, uint64_t *bytes);

// CRC-32 (zip, PNG): start with ~0u and xor the result with ~0u.
uint32_t crc32_update(uint32_t crc, const uint8_t *p, size_t n);

#ifdef __cplusplus
}
#endif
