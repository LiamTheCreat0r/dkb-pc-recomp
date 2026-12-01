// Pure selection and Windows PnP USB-ID matching for SDL's HIDAPI libusb backend (runtime/input.c, #627).
// Kept free of SDL and Win32 headers so tests can exercise the parser and decision table on any host.
#ifndef INPUT_LIBUSB_H
#define INPUT_LIBUSB_H

#include <stddef.h>
#include <stdint.h>
#include <string.h>

// USB devices for which SDL 3.4's HIDAPI layer requires libusb on Windows (SDL src/hidapi/SDL_hidapi.c
// SDL_libusb_required): Nintendo's GameCube controller adapter and the Switch 2 controllers over USB.
static inline int input_libusb_needs_vid_pid(uint16_t vid, uint16_t pid) {
    if (vid != 0x057E) return 0;
    return pid == 0x0337 || pid == 0x2066 || pid == 0x2067 || pid == 0x2069 || pid == 0x2073;
}

static inline int input_libusb_hex_digit(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
}

static inline char input_libusb_upper(char c) {
    return c >= 'a' && c <= 'z' ? (char)(c - ('a' - 'A')) : c;
}

static inline int input_libusb_delim(char c) {
    return c == '\0' || c == '&' || c == '\\';
}

// Parse four hex digits after a four-character tag ("VID_" or "PID_") bounded by '&', '\\' or end of string.
static inline int input_libusb_find_hex4(const char *s, const char tag[4], uint16_t *out) {
    for (const char *p = s; *p; p++) {
        if (p != s && !input_libusb_delim(p[-1])) continue;
        if (input_libusb_upper(p[0]) != tag[0] || input_libusb_upper(p[1]) != tag[1] ||
            input_libusb_upper(p[2]) != tag[2] || p[3] != tag[3])
            continue;
        uint16_t v = 0;
        int ok = 1;
        for (int i = 0; i < 4; i++) {
            int d = input_libusb_hex_digit(p[4 + i]);
            if (d < 0) { ok = 0; break; }
            v = (uint16_t)((v << 4) | (unsigned)d);
        }
        if (ok && input_libusb_delim(p[8])) {
            *out = v;
            return 1;
        }
    }
    return 0;
}

// Extract VID and PID from a Windows PnP USB device instance ID (e.g. "USB\\VID_057E&PID_2073\\..." or
// "USB\\VID_057E&PID_2073&MI_01\\..."). Returns 1 on a valid USB\\ VID/PID pair, 0 otherwise.
static inline int input_libusb_parse_usb_id(const char *id, uint16_t *vid, uint16_t *pid) {
    if (!id) return 0;
    if (input_libusb_upper(id[0]) != 'U' || input_libusb_upper(id[1]) != 'S' ||
        input_libusb_upper(id[2]) != 'B' || id[3] != '\\')
        return 0;
    uint16_t v = 0, p = 0;
    if (!input_libusb_find_hex4(id + 4, "VID_", &v) || !input_libusb_find_hex4(id + 4, "PID_", &p)) return 0;
    if (vid) *vid = v;
    if (pid) *pid = p;
    return 1;
}

// Scan a double-NUL-terminated UTF-16 device-ID list (CM_Get_Device_ID_ListW) for any USB device that needs libusb.
static inline int input_libusb_scan_id_list_u16(const uint16_t *multi_sz, uint16_t *vid, uint16_t *pid) {
    if (!multi_sz) return 0;
    const uint16_t *p = multi_sz;
    while (*p) {
        char ascii[96];
        size_t n = 0;
        while (*p) {
            uint16_t ch = *p++;
            if (n + 1 < sizeof ascii) ascii[n++] = ch < 128 ? (char)ch : '?';
        }
        ascii[n] = '\0';
        uint16_t v = 0, pr = 0;
        if (input_libusb_parse_usb_id(ascii, &v, &pr) && input_libusb_needs_vid_pid(v, pr)) {
            if (vid) *vid = v;
            if (pid) *pid = pr;
            return 1;
        }
        p++;   // skip the entry's NUL terminator; a second NUL ends the list
    }
    return 0;
}

// Whether SDL_HINT_HIDAPI_LIBUSB should be enabled for this session.
// Setting values: "off"/"0" never loads libusb, "on"/"1" always enables it, and "auto" (default) enables it on Windows
// only when a libusb-required USB device is already connected at start (and stays on on other OSes).
static inline int input_libusb_decide(const char *setting, int has_usb_device, int is_windows) {
    if (setting) {
        if (!strcmp(setting, "off") || !strcmp(setting, "0")) return 0;
        if (!strcmp(setting, "on") || !strcmp(setting, "1")) return 1;
    }
    return is_windows ? (has_usb_device != 0) : 1;
}

#endif
