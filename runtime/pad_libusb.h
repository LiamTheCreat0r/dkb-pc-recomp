// pad_libusb (DKB_PAD_LIBUSB): whether SDL may use libusb on Windows. The release's SDL3.dll loads libusb-1.0.dll for
// Switch 2 controllers on USB (#496), and that path hangs SDL's controller enumeration with some other USB pads
// (an 8BitDo Pro 2 in XInput mode, #627). input.c sets SDL_HINT_HIDAPI_LIBUSB from this decision before SDL_Init.
#pragma once
#include <string.h>

// 1: leave SDL's default (libusb used), 0: turn it off. "auto" (and anything unknown) uses libusb only when a
// Nintendo USB device is connected at that moment (pad_libusb_nintendo_present, pad_libusb_win.c).
static inline int pad_libusb_wanted(const char *setting, int nintendo_present) {
    if (setting && !strcmp(setting, "on")) return 1;
    if (setting && !strcmp(setting, "off")) return 0;
    return nintendo_present != 0;
}

#ifdef _WIN32
int pad_libusb_nintendo_present(void);   // a USB device with Nintendo's vendor ID 057E is connected
#endif
