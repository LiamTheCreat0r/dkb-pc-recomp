// cfg_profile_match (runtime/cfg.c) on the firmware strings of every known handheld, near misses and empty strings.
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "cfg.h"

static int fails;
#define T(want, sv, pn, bv, bn) \
    do { int got = cfg_profile_match(sv, pn, bv, bn); if (got != (want)) { printf("FAIL line %d: %d, want %d\n", __LINE__, got, (want)); fails++; } } while (0)

int main(void) {
    const char *asus = "ASUSTeK COMPUTER INC.", *msi = "Micro-Star International Co., Ltd.";
    T(1, "Valve", "Jupiter", "Valve", "Jupiter");
    T(1, "Valve", "Galileo", "Valve", "Galileo");
    T(0, "Valve", "Other", "Valve", "Other");
    const char *ally[] = {"RC71L", "RC72LA", "RC73XA", "RC73YA"};
    for (int i = 0; i < 4; i++) T(2, asus, "ROG Ally", asus, ally[i]);
    T(2, "ASUS", "ROG Xbox Ally X", "ASUS", "RC74XA");
    T(0, asus, "ROG Zephyrus", asus, "GA403UU");
    T(0, asus, "x", asus, "RC70");
    const char *lenovo[] = {"83E1", "83N0", "83N1", "83L3", "83N6", "83Q2", "83Q3"};
    for (int i = 0; i < 7; i++) T(3, "LENOVO", lenovo[i], "LENOVO", "SDK0T76463 WIN");
    T(0, "LENOVO", "83E2", "LENOVO", "");
    T(0, "Dell Inc.", "83E1", "Dell Inc.", "");
    const char *claw[] = {"MS-1T41", "MS-1T42", "MS-1T52"};
    for (int i = 0; i < 3; i++) T(4, msi, "Claw", msi, claw[i]);
    T(0, msi, "Claw", msi, "MS-7E06");
    T(0, "", "", "", "");
    // The profile named by DKB_DEVICE_PROFILE supplies its table through cfg_get (the profile is read once per process).
    const char *name = getenv("PROFILE_CHECK");
    if (name) {
        const char *k[] = {"DKB_OUTPUT_RES", "DKB_FPS_LIMIT", "DKB_WINDOW_SIZE"};
        printf("%s:", cfg_device_profile());
        for (int i = 0; i < 3; i++) printf(" %s=%s", k[i], cfg_get(k[i]));
        puts("");
    }
    if (!fails) puts("PASS: cfg_profile_match");
    return fails != 0;
}
