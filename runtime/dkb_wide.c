// Bananza's virtual display and camera defaults are game state, separate from
// Vulkan's presentation rectangle. The generated dkbwide sites read this page.
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "cfg.h"
#include "dispatch.h"
#include "host.h"

static unsigned wide_output[2] = {2880, 1620};
static int wide_enabled;
static int tall_ui;   // Vert+ is on: the UI keeps a centred 16:9 area and wants the taller overlay
static int image_full;   // dkb_wide_scene switched render3d on: 3.2.0's 3D image is the display size

// The game's render-target pool is a fixed 200 MiB sized for 2880x1620 (main+0x458adc in
// f_7000458a88). Grow it with the output pixel count, rounded up to 2 MiB, never below the
// default. The highest accepted output (7680x4320) needs 1424 MiB (about 1.39 GiB), which fits uint32_t.
static uint32_t dkb_wide_pool_bytes(unsigned w, unsigned h) {
    const uint64_t base = 0xc800000, align = 2u << 20;
    uint64_t bytes = (base * w * h + 2880ull * 1620 - 1) / (2880ull * 1620);
    bytes = (bytes + align - 1) / align * align;
    return (uint32_t)(bytes > base ? bytes : base);
}

// The size of the image the game's upscaler writes: the virtual display, or two thirds of it where update 3.2.0's render
// parameters scale the 3D image (the render3d set exists and dkb_wide_scene left it off: scene_res auto). Issue #152
// and the Hilltop Layer give 2560x1440 -> 1706x960 and 3840x2160 -> 2560x1440 with scene_res auto, 3840x2160 with
// scene_res set (vk_dlss.c vk_dlss_warm makes its feature for it).
void dkb_wide_upscale_output(unsigned out[2]) {
    memcpy(out, wide_output, sizeof wide_output);
    if (rt_patch_set("render3d") >= 0 && !image_full) out[0] = out[0] * 2 / 3, out[1] = out[1] * 2 / 3;
}

int dkb_wide_output(unsigned out[2]) {
    if (out) memcpy(out, wide_output, sizeof wide_output);
    return wide_enabled;
}

// A romfs-patches-<w>x<h> overlay fits this display: wider than 16:9, or taller with Vert+ (its background panes
// fill the bands above and below the 16:9 area).
int dkb_ui_overlay(void) { return wide_enabled || tall_ui; }

float dkb_dlss_mode_ratio(const char *mode) {
    static const struct { const char *name; float ratio; } modes[] = {
        {"dlaa", 1.0f}, {"quality", 1.5f}, {"balanced", 1.724f}, {"performance", 2.0f}, {"ultra_performance", 3.0f}};
    for (size_t i = 0; i < sizeof modes / sizeof *modes; i++)
        if (!strcmp(mode, modes[i].name)) return modes[i].ratio;
    return 0;
}

// DKB_SCENE_RES: "auto" leaves the game's dynamic resolution alone. "full" (ratio 1.0) or a ratio from 1.0 to 4.0
// draws the 3D scene at the virtual display divided by that ratio: the patched store in the controller at main
// 3c12b4 (patches-dkb100.txt, set dkbscene) loads the ratio from page +0x118. Under emulation the game's own
// control settles at 1.5, so the pool the game sizes for that 3D size (page +0x110) grows by (1.5 / ratio)^2.
// Returns the ratio in effect, 0 for auto. Needs the dkbwide pool word, so it runs after that set is configured.
static float dkb_scene_ratio(void) {
    const char *value = cfg_value("DKB_SCENE_RES");
    float ratio = 0;
    char tail;
    // dlss_mode names a ratio for the temporal upscalers, and applies only while scene_res is auto
    const char *up = cfg_value("DKB_UPSCALER");
    if (!strcmp(value, "auto") && (!strcmp(up, "dlss") || !strcmp(up, "fsr3") || !strcmp(up, "fsr4")) &&
        (ratio = dkb_dlss_mode_ratio(cfg_value("DKB_DLSS_MODE"))) != 0) {
        static int logged;
        if (!logged++) rt_log("Bananza resolution: dlss_mode = %s sets the 3D scene ratio %.3f (scene_res is auto)",
                              cfg_value("DKB_DLSS_MODE"), ratio);
        return ratio;
    }
    if (!strcmp(value, "full")) ratio = 1.0f;
    else if (sscanf(value, "%f%c", &ratio, &tail) != 1 || ratio < 1.0f || ratio > 4.0f) ratio = 0;
    return ratio;
}

// The render-target pool is carved from the GSys heap, 518144 KiB (506 MiB) in
// System/HeapSize/Product.Nin_Ounce_NVN2.HeapDef.byml.zs. A pool GSys cannot hold leaves the game with a null
// allocation, and it crashes before it shows anything (access violation reading 0xa0 in main+0x128d40 on 3.2.0): at a
// 3840x2160 output, pools of 474 MiB ran and 514 MiB crashed, and a 5760x3240 output on auto (800 MiB) the same.
// So GSys grows by what the pool adds to the stock 200 MiB (dkb_wide_heap_extra_kib; resolution.c rewrites the table,
// memory.c adds the amount to the application pool, so no other heap shrinks). When the table cannot be rewritten
// (a RomFS without it, a format resolution.c does not know), scene_res keeps the pool within the 474 MiB that ran.
#define DKB_POOL_BASE 0xc800000u
#define DKB_SCENE_POOL_MAX (474u << 20)

// The pool scene_res asks for at that ratio: the game sizes it for its own ratio, 1.5, so it grows by (1.5 / ratio)^2,
// rounded up to 2 MiB.
static uint32_t dkb_scene_pool(uint32_t pool, float ratio) {
    float grow = (1.5f / ratio) * (1.5f / ratio);
    if (grow <= 1.0f) return pool;
    const uint64_t align = 2u << 20;
    uint64_t bytes = (uint64_t)((double)pool * grow + 0.999);
    bytes = (bytes + align - 1) / align * align;
    return (uint32_t)(bytes < 0x80000000u ? bytes : 0x80000000u);   // 2 GiB at most (7680x4320 at ratio 1.0 would ask 3.1)
}

// DKB_OUTPUT_RES as dkb_wide_init accepts it; 0 for any other value (dkb_wide_init says why). Shapes from 16:10 to
// 16:9 need no setting (Vert+, vert_plus); wider than 16:9 needs ultrawide = 1.
static int dkb_output_size(unsigned *width, unsigned *height) {
    int allow_wide = cfg_bool("DKB_ULTRAWIDE");
    char tail;
    return sscanf(cfg_value("DKB_OUTPUT_RES"), "%ux%u%c", width, height, &tail) == 2 && *width >= 640 &&
           *width <= 7680 && *height >= 360 && *height <= 4320 && !(*width % 2) && !(*height % 2) &&
           *width * 10 >= *height * 16 && (allow_wide || *width * 9 <= *height * 16);
}

// Vert+ for a display taller than 16:9 and the field of view (recomp/patches-dkb*.txt, set dkbtall: a BL to patch page
// +0x270 after the fmul that turns the camera's vertical field of view into radians, s10, in its projection update and
// reset). The dkbwide setter gives the camera aspect x (aspect / 16:9) (page +0x10c, under 1 here), which alone would
// keep the vertical view and narrow the horizontal one. Dividing tan(fovy / 2) by the same factor keeps the horizontal
// view of 16:9 and shows more above and below. DKB_FOV then multiplies tan(fovy / 2) by its factor (page +0x128, set by
// dkb_wide_fov), so both angles widen together. Everything the projection derives (sine, cosine, tangent, frustum) is
// computed from s10 after the call.
static void vert_plus(Cpu *c) {
    float fovy, factor, fov;
    uint32_t bits = (uint32_t)c->v[10];
    memcpy(&fovy, &bits, 4);
    memcpy(&factor, (uint8_t *)rt_patch_page() + 0x10c, 4);
    memcpy(&fov, (uint8_t *)rt_patch_page() + 0x128, 4);
    if (!(fovy > 0 && fovy < 3.1f)) return;
    float t = tanf(0.5f * fovy);
    if (tall_ui && factor > 0 && factor < 1) t /= factor;
    if (fov >= 0.5f && fov <= 2.0f) t *= fov;
    fovy = 2.0f * atanf(t);
    memcpy(&bits, &fovy, 4);
    c->v[10] = bits;   // a scalar write clears the rest of the vector register, as the fmul does
}

// DKB_FOV for Bananza (resolution.c res_fov_live): pct of the game's own view, 70 to 140. The dkbtall sites run while
// a taller display or a field of view other than 100 needs them. Returns 0 when the build has no such set.
int dkb_wide_fov(int pct) {
    int set = rt_patch_set("dkbtall");
    if (set < 0) return 0;
    uint8_t *page = rt_patch_page();
    float k = pct / 100.0f;
    memcpy(page + 0x128, &k, 4);   // before the switch: a site that sees it on reads k
    rt_patch_switch(set, tall_ui || pct != 100);
    return 1;
}

// What the render-target pool adds to the stock 200 MiB at the configured output and scene_res, in KiB: GSys grows by
// it (resolution.c). Read once memory.c has read the settings, before dkb_wide_init, from the same settings.
static int heap_extra_done;   // file scope so tests/dkb_wide_test.c can reset the memo
static uint64_t heap_extra;
uint64_t dkb_wide_heap_extra_kib(void) {
    if (heap_extra_done) return heap_extra;
    heap_extra_done = 1;
    unsigned width, height;
    if (rt_patch_set("dkbwide") < 0 || !dkb_output_size(&width, &height)) return heap_extra = 0;
    uint32_t pool = dkb_wide_pool_bytes(width, height);
    float ratio = dkb_scene_ratio();
    if (ratio && rt_patch_set("dkbscene") >= 0) pool = dkb_scene_pool(pool, ratio);
    return heap_extra = pool > DKB_POOL_BASE ? (uint64_t)(pool - DKB_POOL_BASE) >> 10 : 0;
}

static float scene_ratio_now;   // the ratio dkb_wide_scene wrote, 0 for auto

static void dkb_wide_scene(uint8_t *page, float ratio) {
    int set = rt_patch_set("dkbscene");
    if (set < 0) {
        rt_log("Bananza resolution: this build or game version has no 3D scene patch; scene_res has no effect");
        return;
    }
    uint32_t pool;
    memcpy(&pool, page + 0x110, 4);
    if (!res_heapdef_grown()) {
        // GSys keeps its stock size: the pool grows by (1.5 / ratio)^2, so the smallest ratio that keeps it within the
        // cap is 1.5 * sqrt(pool / cap), and not past 1.5, where it does not grow.
        float floor_ratio = (float)(1.5 * sqrt((double)pool / DKB_SCENE_POOL_MAX));
        if (floor_ratio > 1.5f) floor_ratio = 1.5f;
        if (ratio < floor_ratio) {
            rt_log("Bananza resolution: the GSys heap keeps its stock size, so scene_res ratio %.3f (a %u MiB render-target "
                   "pool) is raised to %.3f",
                   ratio, dkb_scene_pool(pool, ratio) >> 20, floor_ratio);
            ratio = floor_ratio;
        }
    }
    uint32_t grown = dkb_scene_pool(pool, ratio);
    // The 2 MiB rounding can pass the cap by a step; the cap only limits growth, never the pool the output itself needs.
    if (!res_heapdef_grown() && grown > pool && grown > DKB_SCENE_POOL_MAX)
        grown = pool > DKB_SCENE_POOL_MAX ? pool : DKB_SCENE_POOL_MAX;
    if (grown != pool) {
        pool = grown;
        memcpy(page + 0x110, &pool, 4);
    }
    memcpy(page + 0x118, &ratio, 4);
    scene_ratio_now = ratio;
    rt_patch_switch(set, 1);
    // Update 3.2.0 makes each display's 3D image a scale from its render parameters times the display size, 2/3, read
    // at main+79024/79028 (patches-dkb458752.txt, set render3d); the controller's ratio divides that image, so the
    // scene is display x scale / ratio. With the controller alone, scene_res = full at a 2880x1620 display drew the
    // scene at 1920x1080 (the upscaler no longer ran, and the image was stretched). The render3d sites read a scale of
    // 1.0 from page +0x120/+0x124, which makes the scene display / ratio, as on 1.0.0, and its sizes those 1.0.0 has
    // at that ratio, which the pool above is grown for.
    int scale_set = rt_patch_set("render3d");
    if (scale_set >= 0) {
        const float one = 1.0f;
        memcpy(page + 0x120, &one, 4);
        memcpy(page + 0x124, &one, 4);
        rt_patch_switch(scale_set, 1);
        image_full = 1;
    }
    rt_log("Bananza resolution: 3D scene ratio %.3f (scene drawn at 1/%.3f of the virtual display%s, render-target pool %u MiB)",
           ratio, ratio, scale_set >= 0 ? ", the 3.2.0 image scale at 1.0" : "", pool >> 20);
}

// Native anti-aliasing (recomp/patches-dkb458752.txt, set dkbnative; docs/dkb-testing.md). With the 3D drawn at the
// output size (a scene ratio of 1.0 in effect) the game skips its upscale step's dispatch, so a temporal upscaler (FSR
// 3.1, FSR 4, DLSS) has nothing to replace. The set makes the game run that dispatch at full size too, from the 3D to
// an image of the same size, and the upscaler takes it as anti-aliasing alone (FSR 4 Native AA, DLAA). The Upscaler
// setting is live, so the choice is checked again whenever the settings change (frame_step_present).
static int native_set = -2, native_on;
static unsigned native_seen;

// The wrapper the upscale step f_7000325a80 calls to issue the dispatch (main f_7000325f30, 3.2.0): the return address
// the dispatch records, 0x7000325fc4, lies inside it. Guest code has the same addresses in every run (layout.py).
#define NATIVE_AA_ISSUER_LO 0x7000325f30ull
#define NATIVE_AA_ISSUER_HI 0x7000325fe0ull

int dkb_native_aa(void) { return __atomic_load_n(&native_on, __ATOMIC_RELAXED); }

// Whether a same-size dispatch issued from the guest address caller is the game's upscale step run at full size by the
// set: only while the set is on, and only from the wrapper above, so no other same-size pass of the same shape (a
// post-process compute pass) is taken for the upscaler (vk_exec_draw.c game_upscaler).
int dkb_native_aa_issued_by(uint64_t caller) {
    return dkb_native_aa() && caller >= NATIVE_AA_ISSUER_LO && caller < NATIVE_AA_ISSUER_HI;
}

void dkb_native_aa_live(void) {
    unsigned v = cfg_version();
    if (native_set != -2 && v == native_seen) return;
    native_seen = v;
    if (native_set == -2) native_set = rt_patch_set("dkbnative");
    if (native_set < 0) return;
    const char *up = cfg_value("DKB_UPSCALER");
    int want = scene_ratio_now > 0 && scene_ratio_now < 1.0005f &&
               (!strcmp(up, "fsr4") || !strcmp(up, "fsr3") || !strcmp(up, "dlss"));
    if (want == native_on) return;
    __atomic_store_n(&native_on, want, __ATOMIC_RELAXED);
    rt_patch_switch(native_set, want);
    rt_log("Bananza resolution: native anti-aliasing %s (%s with the 3D at the output size: the game's upscale step "
           "runs at full size for it)", want ? "on" : "off", up);
}

void dkb_wide_init(void) {
    wide_enabled = 0, tall_ui = 0;
    scene_ratio_now = 0, image_full = 0;
    native_set = -2, native_on = 0;   // the set is off at start (the generated default) and chosen below
    wide_output[0] = 2880;
    wide_output[1] = 1620;
    int scene_set = rt_patch_set("dkbscene"), scale_set = rt_patch_set("render3d"), tall_set = rt_patch_set("dkbtall");
    if (tall_set >= 0) {   // on only for a display taller than 16:9 (below) or a field of view other than 100
        rt_patch_switch(tall_set, 0);
        rt_register_host((uint64_t)(uintptr_t)rt_patch_page() + 0x270, vert_plus);
    }
    if (scene_set >= 0) rt_patch_switch(scene_set, 0);   // on only once dkb_wide_scene has written the ratio
    if (scale_set >= 0) rt_patch_switch(scale_set, 0);   // and the 3.2.0 image scale
    int set = rt_patch_set("dkbwide");
    if (set < 0) {
        // The output resolution, ultrawide and frame-rate settings all work through code patches (recomp/patches-dkb100.txt
        // for 1.0.0, recomp/patches-dkb458752.txt for update 3.2.0). A build generated without them has no such set: say
        // so, so a setting that has no effect is not a mystery (#131).
        rt_log("Bananza resolution: this build has no resolution patch; output stays 2880x1620 and the "
               "resolution, ultrawide and real-time settings have no effect");
        if (dkb_scene_ratio()) rt_log("Bananza resolution: scene_res has no effect either");
        return;
    }
    rt_patch_switch(set, 0);
    float scene = dkb_scene_ratio();
    unsigned width = 0, height = 0;
    if (!dkb_output_size(&width, &height)) {
        rt_patch_switch(set, 0);
        // Sizes narrower than 16:10 (4:3, 5:4) never pass, ultrawide or not: say so instead of hinting at 16:9 (#403).
        rt_log("Bananza resolution: output_res %s is not supported: use even sizes from 640x360 to 7680x4320, from 16:10 "
               "to 16:9, or wider than 16:9 with ultrawide = 1 (narrower than 16:10 is not supported; aspect = fit "
               "letterboxes the picture); using stock 2880x1620", cfg_value("DKB_OUTPUT_RES"));
        if (scene) rt_log("Bananza resolution: scene_res needs a valid output resolution and is not applied");
        return;
    }
    uint8_t *page = rt_patch_page();
    float aspect = (float)width / height;
    float factor = aspect / (16.0f / 9.0f);
    memcpy(page + 0x100, &width, 4);
    memcpy(page + 0x104, &height, 4);
    // The framework sets its handheld frame separately from the virtual display that sizes the window texture.
    // Fit its native 16:9 frame inside that texture so its viewport and window crop can both be drawn in full.
    uint32_t handheld[2] = {1920, 1080};
    if (width < 1920 || height < 1080) {
        if (width * 9 <= height * 16) {
            handheld[0] = width;
            handheld[1] = (width * 9 / 16) & ~1u;
        } else {
            handheld[0] = (height * 16 / 9) & ~1u;
            handheld[1] = height;
        }
    }
    memcpy(page + 0x130, handheld, sizeof handheld);
    memcpy(page + 0x108, &aspect, 4);
    memcpy(page + 0x10c, &factor, 4);
    uint32_t pool = dkb_wide_pool_bytes(width, height);
    memcpy(page + 0x110, &pool, 4);
    // The UI projection divisors (the dkbwide UI sites): x by the factor on a wider display, y by its inverse on a
    // taller one, so the 1920x1080 canvas keeps square pixels and stays whole in a centred 16:9 area.
    float hud_x = factor > 1 ? factor : 1.0f, hud_y = factor < 1 ? 1.0f / factor : 1.0f;
    memcpy(page + 0x114, &hud_x, 4);
    memcpy(page + 0x11c, &hud_y, 4);
    int tall = factor < 1;
    if (tall && tall_set >= 0) {
        rt_patch_switch(tall_set, 1);
        tall_ui = 1;
    } else if (tall) {
        rt_log("Bananza resolution: this build has no Vert+ patch; a display taller than 16:9 keeps the vertical view "
               "and shows less at the sides");
    }
    wide_output[0] = width;
    wide_output[1] = height;
    wide_enabled = width * 9 > height * 16;
    rt_patch_switch(set, 1);
    rt_log("Bananza resolution: virtual display %ux%u, camera aspect %.6f, ultrawide %s%s",
           width, height, aspect, wide_enabled ? "on" : "off", tall && tall_set >= 0 ? ", Vert+ (HUD in a centred 16:9 area)" : "");
    // RomFS setup runs once and picks the UI overlay from the output set above, so it follows that and precedes the scene:
    // romfs.c serves the grown HeapDef from here on (res_heapdef_served), which dkb_wide_scene asks about.
    if (dkb_wide_heap_extra_kib()) fs_init();
    if (scene) dkb_wide_scene(page, scene);
    dkb_native_aa_live();
}
