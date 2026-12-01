// The host text catalog (runtime/ui_text.c) in the three menu languages, linked with the real ui_text.c and nothing
// else of the runtime. cfg_value, cfg_version, plat_ui_language and ov_language are the stubs below: the menu language
// comes from the fake DKB_MENU_LANG, as the in-game menu's choice would set it. No game files, window or device.
//
// Checked: the texture detail row's third choice (UI_MENU_LOD_BIAS_AMD, the amd value of DKB_LOD_BIAS) has its own
// non-empty label in en, ru and zh-Hans, menu_text gives that label once DKB_MENU_LANG names the language, and each
// language's row description (UI_MENU_LOD_BIAS_DESC) names the choice by the same label, so the player can match the
// two. Then the whole catalog: every id has English text, the fallback of every other language (ui_text_in). The
// stronger rule of runtime/ov_probe.c probe_menu_text, every menu id in Russian and Chinese too, is left out: about
// thirty menu ids (the amiibo tab, the controller shortcuts) have no Russian text yet.
#include <stdio.h>
#include <string.h>

#include "cfg.h"
#include "ov.h"
#include "platform/platform.h"
#include "ui_text.h"

static const char *menu_lang = "";   // the fake DKB_MENU_LANG
static unsigned version;              // bumped with every change of it, as cfg_set bumps cfg_version

const char *cfg_value(const char *name) { return !strcmp(name, "DKB_MENU_LANG") ? menu_lang : ""; }
unsigned cfg_version(void) { return version; }
const char *plat_ui_language(void) { return "en-US"; }
const char *ov_language(void) { return "en-US"; }

static unsigned checks, failures;

#define CHECK(c, ...) do { checks++; if (!(c)) { \
    failures++; fprintf(stderr, "line %d: %s: ", __LINE__, #c); fprintf(stderr, __VA_ARGS__); fputc('\n', stderr); \
} } while (0)

static const char *const menu_langs[] = {"en", "ru", "zh-Hans"};

int main(void) {
    for (size_t i = 0; i < sizeof menu_langs / sizeof *menu_langs; i++) {
        const char *lang = menu_langs[i];
        // its own text, not the English fallback of an empty entry
        CHECK(ui_text_defined(lang, UI_MENU_LOD_BIAS_AMD), "%s has no label for the amd choice", lang);
        const char *label = ui_text_in(lang, UI_MENU_LOD_BIAS_AMD);
        CHECK(*label, "%s: the amd label is empty", lang);
        // what the row shows (option_rows.cpp opt_choice reads its names through menu_text)
        menu_lang = lang;
        version++;
        CHECK(menu_text(UI_MENU_LOD_BIAS_AMD) == label, "%s: menu_text gives \"%s\", not \"%s\"", lang,
              menu_text(UI_MENU_LOD_BIAS_AMD), label);
        const char *desc = ui_text_in(lang, UI_MENU_LOD_BIAS_DESC);
        CHECK(*label && strstr(desc, label), "%s: the description does not name \"%s\"", lang, label);
    }
    // a translation, not a copy of the English label
    CHECK(strcmp(ui_text_in("ru", UI_MENU_LOD_BIAS_AMD), ui_text_in("en", UI_MENU_LOD_BIAS_AMD)) &&
          strcmp(ui_text_in("zh-Hans", UI_MENU_LOD_BIAS_AMD), ui_text_in("en", UI_MENU_LOD_BIAS_AMD)),
          "the ru or zh-Hans amd label is the English one");

    for (int id = 0; id < UI_TEXT_COUNT; id++)
        CHECK(ui_text_defined("en", (UiTextId)id), "id %d has no English text", id);

    if (failures) {
        fprintf(stderr, "%u of %u checks failed\n", failures, checks);
        return 1;
    }
    printf("ui_text_langs_test: %u checks passed\n", checks);
    return 0;
}
