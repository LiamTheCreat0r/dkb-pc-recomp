// Is a Nintendo USB device (vendor ID 057E) connected? SetupAPI lists the present USB devices with their hardware IDs
// ("USB\VID_057E&PID_2073" and the like). Used by pad_libusb = auto (pad_libusb.h).
#include <windows.h>
#include <setupapi.h>
#include <wchar.h>

#include "pad_libusb.h"

int pad_libusb_nintendo_present(void) {
    HDEVINFO set = SetupDiGetClassDevsW(NULL, L"USB", NULL, DIGCF_PRESENT | DIGCF_ALLCLASSES);
    if (set == INVALID_HANDLE_VALUE) return 0;
    int found = 0;
    SP_DEVINFO_DATA dev = {.cbSize = sizeof dev};
    for (DWORD i = 0; !found && SetupDiEnumDeviceInfo(set, i, &dev); i++) {
        wchar_t ids[1024] = {0};   // REG_MULTI_SZ: every hardware ID, each ending in a NUL
        if (!SetupDiGetDeviceRegistryPropertyW(set, &dev, SPDRP_HARDWAREID, NULL, (PBYTE)ids, sizeof ids - sizeof(wchar_t), NULL))
            continue;
        for (const wchar_t *s = ids; *s && !found; s += wcslen(s) + 1)
            for (const wchar_t *p = s; *p && !found; p++) found = !_wcsnicmp(p, L"VID_057E", 8);
    }
    SetupDiDestroyDeviceInfoList(set);
    return found;
}
