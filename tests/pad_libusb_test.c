// pad_libusb_wanted (runtime/pad_libusb.h): the pad_libusb setting and the Nintendo-present probe decide SDL's libusb use.
#include <assert.h>
#include <stddef.h>
#include "pad_libusb.h"

int main(void) {
    assert(pad_libusb_wanted("on", 0) == 1 && pad_libusb_wanted("on", 1) == 1);
    assert(pad_libusb_wanted("off", 0) == 0 && pad_libusb_wanted("off", 1) == 0);
    assert(pad_libusb_wanted("auto", 1) == 1 && pad_libusb_wanted("auto", 0) == 0);
    assert(pad_libusb_wanted(NULL, 1) == 1 && pad_libusb_wanted("junk", 0) == 0);
    return 0;
}
