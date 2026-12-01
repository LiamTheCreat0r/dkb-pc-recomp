// Unit tests for SDL HIDAPI libusb selection and Windows PnP USB-ID matching (runtime/input_libusb.h, #627).
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "input_libusb.h"

static int fail(int line, const char *expr) {
    fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, line, expr);
    return 1;
}

#define CHECK(expr) do { if (!(expr)) return fail(__LINE__, #expr); } while (0)

static size_t append_u16(uint16_t *dst, size_t pos, const char *s) {
    while (*s) dst[pos++] = (unsigned char)*s++;
    dst[pos++] = 0;
    return pos;
}

int main(void) {
    // SDL 3.4.18 SDL_libusb_required[] matches
    CHECK(input_libusb_needs_vid_pid(0x057E, 0x0337));   // Nintendo GameCube adapter
    CHECK(input_libusb_needs_vid_pid(0x057E, 0x2066));   // Switch 2 Joy-Con Right
    CHECK(input_libusb_needs_vid_pid(0x057E, 0x2067));   // Switch 2 Joy-Con Left
    CHECK(input_libusb_needs_vid_pid(0x057E, 0x2069));   // Switch 2 Pro Controller
    CHECK(input_libusb_needs_vid_pid(0x057E, 0x2073));   // Switch 2 GameCube Controller

    // Devices that do NOT need libusb
    CHECK(!input_libusb_needs_vid_pid(0x057E, 0x2009));  // Switch 1 Pro Controller
    CHECK(!input_libusb_needs_vid_pid(0x057E, 0x2006));  // Switch 1 Joy-Con L
    CHECK(!input_libusb_needs_vid_pid(0x057E, 0x2068));  // virtual Joy-Con 2 pair
    CHECK(!input_libusb_needs_vid_pid(0x2DC8, 0x6003));  // 8BitDo Pro 2 D-input
    CHECK(!input_libusb_needs_vid_pid(0x2DC8, 0x3106));  // 8BitDo Pro 2 XInput
    CHECK(!input_libusb_needs_vid_pid(0x045E, 0x028E));  // Xbox 360
    CHECK(!input_libusb_needs_vid_pid(0x054C, 0x0CE6));  // DualSense
    CHECK(!input_libusb_needs_vid_pid(0x1234, 0x2073));  // wrong vendor

    // USB instance ID parsing
    uint16_t vid = 0, pid = 0;
    CHECK(input_libusb_parse_usb_id("USB\\VID_057E&PID_2073\\123456", &vid, &pid));
    CHECK(vid == 0x057E && pid == 0x2073);

    CHECK(input_libusb_parse_usb_id("USB\\VID_057E&PID_2069&MI_01\\8&1234abcd&0&0001", &vid, &pid));
    CHECK(vid == 0x057E && pid == 0x2069);

    CHECK(input_libusb_parse_usb_id("usb\\vid_057e&pid_0337\\abc", &vid, &pid));
    CHECK(vid == 0x057E && pid == 0x0337);

    CHECK(input_libusb_parse_usb_id("USB\\PID_2066&VID_057E\\rev", &vid, &pid));
    CHECK(vid == 0x057E && pid == 0x2066);

    CHECK(input_libusb_parse_usb_id("USB\\VID_2DC8&PID_3106\\0", &vid, &pid));
    CHECK(vid == 0x2DC8 && pid == 0x3106);

    // Reject non-USB enumerators and malformed IDs
    CHECK(!input_libusb_parse_usb_id(NULL, &vid, &pid));
    CHECK(!input_libusb_parse_usb_id("", &vid, &pid));
    CHECK(!input_libusb_parse_usb_id("USB\\", &vid, &pid));
    CHECK(!input_libusb_parse_usb_id("USB\\ROOT_HUB30\\5&239a9e6d&0&0", &vid, &pid));
    CHECK(!input_libusb_parse_usb_id("HID\\VID_057E&PID_2073\\123456", &vid, &pid));
    CHECK(!input_libusb_parse_usb_id("BTHENUM\\VID_057E&PID_2069\\123456", &vid, &pid));
    CHECK(!input_libusb_parse_usb_id("USB\\VID_057E1&PID_2073\\1", &vid, &pid));
    CHECK(!input_libusb_parse_usb_id("USB\\VID_057E&PID_207\\1", &vid, &pid));
    CHECK(!input_libusb_parse_usb_id("USB\\VID_057G&PID_2073\\1", &vid, &pid));
    CHECK(!input_libusb_parse_usb_id("USB\\XVID_057E&PID_2073\\1", &vid, &pid));
    CHECK(!input_libusb_parse_usb_id("USB\\VID_", &vid, &pid));

    // Double-NUL UTF-16 device ID list scanning
    uint16_t empty[2] = {0, 0};
    CHECK(!input_libusb_scan_id_list_u16(NULL, &vid, &pid));
    CHECK(!input_libusb_scan_id_list_u16(empty, &vid, &pid));

    uint16_t list[512];
    size_t pos = 0;
    pos = append_u16(list, pos, "USB\\ROOT_HUB30\\5&239a9e6d&0&0");
    pos = append_u16(list, pos, "USB\\VID_2DC8&PID_3106&MI_00\\8&111&0&0000");
    pos = append_u16(list, pos, "USB\\VID_045E&PID_028E\\9&222&0&1");
    list[pos++] = 0;   // end of list
    // Put a Switch 2 ID *after* the double-NUL to confirm scanning stops cleanly at double-NUL.
    pos = append_u16(list, pos, "USB\\VID_057E&PID_2073\\AFTER_END");
    list[pos++] = 0;
    CHECK(!input_libusb_scan_id_list_u16(list, &vid, &pid));

    pos = 0;
    pos = append_u16(list, pos, "USB\\ROOT_HUB30\\5&239a9e6d&0&0");
    pos = append_u16(list, pos, "USB\\VID_2DC8&PID_3106\\0");
    pos = append_u16(list, pos, "USB\\VID_057E&PID_2073&MI_01\\8&999&0&0001");
    list[pos++] = 0;
    vid = 0; pid = 0;
    CHECK(input_libusb_scan_id_list_u16(list, &vid, &pid));
    CHECK(vid == 0x057E && pid == 0x2073);

    // Decision table (setting, has_usb_device, is_windows)
    CHECK(input_libusb_decide("auto", 0, 1) == 0);
    CHECK(input_libusb_decide("auto", 1, 1) == 1);
    CHECK(input_libusb_decide("on",   0, 1) == 1);
    CHECK(input_libusb_decide("1",    0, 1) == 1);
    CHECK(input_libusb_decide("off",  1, 1) == 0);
    CHECK(input_libusb_decide("0",    1, 1) == 0);
    CHECK(input_libusb_decide(NULL,   0, 1) == 0);
    CHECK(input_libusb_decide(NULL,   1, 1) == 1);

    CHECK(input_libusb_decide("auto", 0, 0) == 1);
    CHECK(input_libusb_decide("auto", 1, 0) == 1);
    CHECK(input_libusb_decide("on",   0, 0) == 1);
    CHECK(input_libusb_decide("off",  1, 0) == 0);
    CHECK(input_libusb_decide("0",    1, 0) == 0);

    printf("input_libusb_test: ok\n");
    return 0;
}
