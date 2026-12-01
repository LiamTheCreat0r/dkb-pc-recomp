// Exercise the real NVN present, pacer and timing patch page with a synthetic clock and a recording display.
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

#include "cfg.h"
#include "nvn_api.h"
#include "platform/platform.h"

void nvnp_nvnQueuePresentTexture(Cpu *c);
const int rt_game_version = TEST_TITLE;
const int rt_layout_count = 0;
const RtLayoutEntry rt_layout[1] = {{0}};
uint64_t rt_guest_start_ns;
unsigned rt_trace;
static uint64_t now, display_ns;
static double reported_wall, reported_game;
static unsigned revision, failures;
static int realtime = 1;
static const char *limit = "unlimited", *ceiling, *fixed;
static _Alignas(8) uint8_t page[4096];
static NVNtexture image;
static win_t window = {.magic = NVN_WIN_MAGIC, .ntex = 2, .interval = 1, .tex = {&image, &image}};

const char *cfg_get(const char *key) {
    if (!strcmp(key, "DKB_FPS_LIMIT")) return limit;
    if (!strcmp(key, "DKB_REALTIME_MAX_FPS")) return ceiling;
    if (!strcmp(key, "DKB_FIXED_STEP")) return fixed;
    return NULL;
}
unsigned cfg_version(void) { return revision; }
const char *cfg_value(const char *key) { return "mailbox"; }
int rt_patch_set(const char *name) { return !strcmp(name, "realtime") ? 1 : 0; }
int rt_patch_enabled(int set) { return set && realtime; }
void rt_patch_disable(int set) {}
void rt_patch_switch(int set, int on) {}
void *rt_patch_page(void) { return page; }
void rt_register_host(uint64_t addr, GuestFn fn) {}
void dkb_native_aa_live(void) {}
double gfx_window_refresh_hz(void) { return 240.0; }
uint64_t kern_now_ns(void) { return now; }
uint64_t plat_now_ns(void) { return now; }
int kern_core_away(void) { return 0; }
void kern_core_back(int *away) {}
void nvn_called(uint8_t *seen, const char *name) {}
void movie_tick(Cpu *c) {}
void rt_frame_presented(const tex_t *tex, uint64_t n) {}
void rt_log(const char *fmt, ...) {
    if (strncmp(fmt, "fps: ", 5)) return;
    char line[256];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(line, sizeof line, fmt, ap);
    va_end(ap);
    sscanf(line, "fps: %*u frames in %lf s (%*f fps), %lf s game", &reported_wall, &reported_game);
}
void rt_fatal(const char *fmt, ...) { abort(); }
void plat_mutex_lock(PlatMutex *mutex) {}
void plat_mutex_unlock(PlatMutex *mutex) {}
int plat_mem_read(uint64_t addr, void *out, size_t n) { return 0; }
static void display(const tex_t *tex, const int crop[4], uint64_t slot) { display_ns = slot; }
const GfxBackend *gfx_backend(void) {
    static const GfxBackend backend = {.present = display};
    return &backend;
}

#define CHECK(c) do { if (!(c)) { if (failures++ < 5) fprintf(stderr, "line %d: %s\n", __LINE__, #c); } } while (0)

static float guest_float(unsigned offset) {
    float value;
    memcpy(&value, page + offset, sizeof value);
    return value;
}
static unsigned guest_rate(void) {
    uint32_t rate;
    memcpy(&rate, page + 12, sizeof rate);
    return rate;
}
static void present(uint64_t at) {
    Cpu cpu = {0};
    now = at;
    cpu.x[1] = (uintptr_t)&window;
    nvnp_nvnQueuePresentTexture(&cpu);
}

static void jitter(uint64_t overrun) {
    uint64_t period = frame_step_cap_ns(), start = display_ns;
    double elapsed = 0;
    float shortest = 1.0f;
    unsigned fastest = 0;
    CHECK(period == 8333333);
    for (unsigned i = 1; i <= 11011; i++) {
        // Ready late once per 11 frames, otherwise 1 ms early. The next frame catches up.
        uint64_t scheduled = start + i * period;
        uint64_t late = i % 11 == 6 ? overrun : 0;
        present(late ? scheduled + late : scheduled - 1000000);
        CHECK(display_ns == scheduled + late && window.avail[0] == display_ns + period);
        CHECK(guest_float(4) >= 1.0f / 120 && guest_float(8) >= 0.5f && guest_rate() <= 120);
        if (i > 11) elapsed += guest_float(4);
        if (guest_float(4) < shortest) shortest = guest_float(4);
        if (guest_rate() > fastest) fastest = guest_rate();
        if (i == 600) {   // the 120-frame performance window starts on time and ends 3 ms late
            CHECK(fabs(reported_wall - (1.0 + overrun * 1e-9)) <= 0.0005);
            CHECK(fabs(reported_game - 1.0) < 0.0001);
        }
    }
    double wall = (display_ns - start - 11 * period) * 1e-9;
    printf("11000 presents: minimum %.9f s, peak controller %u FPS, game %.6f s, wall %.6f s\n",
           shortest, fastest, elapsed, wall);
    CHECK(fabs(elapsed - wall) < 0.0001);
    // A loading gap clears the advance left by the last short average.
    present(display_ns + 300000000);
    present(display_ns + 40000000);
    CHECK(fabs(guest_float(4) - 0.040) < 1e-7 && guest_rate() == 25);
}

static void resets(void) {
    // The first frame overruns its 30 Hz target. A further 245 ms makes the phase jump by over 250 ms.
    present(display_ns + 60000000);
    present(display_ns + 245000000);
    double average = (0.060 + 1.0 / 15) / 2;
    CHECK(fabs(guest_float(4) - average) < 1e-7);
    present(display_ns + 251000000);   // the actual display gap now crosses the reset threshold
    CHECK(fabs(guest_float(4) - average) < 1e-7);
    present(display_ns + 40000000);
    CHECK(fabs(guest_float(4) - 0.040) < 1e-7);
    present(display_ns + 100000000);   // phase rebases to the display time
    float before = guest_float(4);
    window.pace = 0;                   // first slot of a new window, with no full slot since the previous one
    present(display_ns + 500000);
    CHECK(guest_float(4) == before);
}

static void slow_frames(uint64_t first, uint64_t second) {
    double game = 0;
    uint64_t start = 0;
    for (int i = 0; i < 1040; i++) {
        if (i == 40) start = display_ns;
        present(display_ns + (i % 2 == 0 ? first : second));
        if (i >= 40) game += guest_float(4);
    }
    double wall = (display_ns - start) * 1e-9;
    printf("1000 presents: game %.6f s, wall %.6f s\n", game, wall);
    CHECK(fabs(game - wall) < 0.0001);
}

int main(int argc, char **argv) {
    if (argc != 2) return 2;
    const char *mode = argv[1];
    if (!strcmp(mode, "off") || !strcmp(mode, "live")) ceiling = "0";
    if (!strcmp(mode, "startup") || !strcmp(mode, "fixed")) ceiling = "30";
    if (!strcmp(mode, "fixed")) fixed = "1";
    if (!strcmp(mode, "original")) realtime = 0;
    if (!strcmp(mode, "slow") || !strcmp(mode, "resets")) limit = "30";
    if (!strcmp(mode, "jitter") || !strcmp(mode, "subms")) rt_trace = RT_TRACE_PERF;
    frame_step_init();
    present(1000000000);
    if (!strcmp(mode, "jitter") || !strcmp(mode, "subms")) {
        jitter(!strcmp(mode, "jitter") ? 3000000 : 7800000);
    } else if (!strcmp(mode, "slow")) {
        slow_frames(60000000, 60000000);
    } else if (!strcmp(mode, "alternating")) {
        slow_frames(15000000, 65000000);
    } else if (!strcmp(mode, "resets")) {
        resets();
    } else if (!strcmp(mode, "original")) {
        present(display_ns + 1000000);
        CHECK(display_ns == 1016666666 && guest_rate() == 0 && guest_float(4) == 0);
    } else if (!strcmp(mode, "startup") || !strcmp(mode, "fixed")) {
        CHECK(guest_rate() == (fixed ? 60u : 30u));
        present(display_ns + 400000000);   // no valid interval yet
        CHECK(guest_float(4) == (fixed ? 1.0f / 60 : 1.0f / 30));
    } else {
        // Both the opt-out and TotK follow actual display times, including a pacer's catch-up.
        limit = "240";
        revision++;
        uint64_t period = frame_step_cap_ns(), start = display_ns;
        CHECK(period == 4166667);
        for (int i = 1; i <= 12; i++) {
            uint64_t scheduled = start + i * period;
            present(scheduled + (i == 6 ? 1500000 : 0));
            if (i == 11) CHECK(fabs(guest_float(4) - (period - 300000) * 1e-9) < 1e-8);
        }
        if (!strcmp(mode, "live")) {
            ceiling = "120";
            revision++;
            present(display_ns + 400000000);   // a loading gap retains the last published step
            CHECK(guest_float(4) == 1.0f / 120 && guest_rate() == 120);
            ceiling = "30";
            revision++;
            present(display_ns + 33333333);
            CHECK(guest_float(4) == 1.0f / 30 && guest_rate() == 30);
            ceiling = "0";
            revision++;
            for (int i = 0; i < 6; i++) present(display_ns + period);
            CHECK(guest_rate() == 240);
        }
    }
    printf("%s: %u failures\n", mode, failures);
    return failures != 0;
}
