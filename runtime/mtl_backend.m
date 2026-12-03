// The Metal back end's GfxBackend table (DKB_GPU=metal, macOS 26 and later on Apple silicon): pools (mtl_memory.m),
// textures and samplers (mtl_texture.m), the replay of submissions (mtl_exec.m) and the window and present
// (mtl_present.m). MoltenVK (DKB_GPU=vulkan) stays the default on macOS.
//
// Asynchronous replay (DKB_REPLAY_ASYNC, on by default here; 0 replays on the submitting thread): the game's
// submissions, presents and texture releases are queued for a replay thread ("mtl replay"), which runs them in queue
// order, as the Vulkan back end's queue does (vk_backend.c, "Asynchronous replay"). The game's render thread then goes
// on with its next frame while the replay records this one: the replay took about 14 ms of it a frame in the first
// area. Each submission's fence value is reserved at enqueue (mtl_exec_fence_reserve), so it is signalled by the
// submission it was handed out for, and covers both the replay and the GPU. The game runs at most one frame ahead:
// queueing present N waits until the replay thread handled present N-1. The calls that read or free what queued work
// may use (pool finalize and mapping, texel reads and writes, finish, the exit) wait for the queue first.
#include "gfx.h"   // DKB_METAL4
#if DKB_METAL4    // the macOS 26 SDK's Metal 4; an older SDK builds this file empty

#import <Foundation/Foundation.h>

#include <stdlib.h>
#include <string.h>

#include "cfg.h"
#include "gfx.h"
#include "host.h"
#include "mtl.h"
#include "mtl_int.h"
#include "nvn_api.h"   // gfx_counters
#include "platform/platform.h"

// ---- the replay queue
enum { RI_SUBMIT, RI_PRESENT, RI_RELEASE };
typedef struct {
    int kind, n, has_crop, crop[4];
    uint64_t value, submit_no, ticks, frame;
    uint64_t *h;
    const tex_t *tex;   // RI_RELEASE: a copy the item owns
} Item;
#define RQ_CAP 1024     // a frame queues a few submissions and a present, and up to a few hundred releases

static PlatMutex rl = PLAT_MUTEX_INIT;
static PlatCond rcv = PLAT_COND_INIT;   // item queued, item done
static Item rq[RQ_CAP];
static int rq_head, rq_n, r_started;
static uint64_t r_queued, r_done, r_presents_queued, r_presents_done, r_submit_done;

// DKB_REPLAY_ASYNC, read and logged once: the first caller decides under plat_once, so threads that ask together all
// see the same answer and the log line is written once.
static int replay_on;
static void replay_async_read(void *arg) {
    (void)arg;
    const char *e = cfg_get("DKB_REPLAY_ASYNC");
    replay_on = !e || !*e || strcmp(e, "0") != 0;
    rt_log("mtl: replay %s (DKB_REPLAY_ASYNC=%d)",
           replay_on ? "on its own thread, at most one frame behind the game" : "on the submitting thread", replay_on);
}

static int mtl_replay_async(void) {
    static PlatOnce once = PLAT_ONCE_INIT;
    plat_once(&once, replay_async_read, NULL);
    return replay_on;
}

static uint64_t mtl_replayed_submits(void) {
    plat_mutex_lock(&rl);
    uint64_t v = r_submit_done;
    plat_mutex_unlock(&rl);
    return v;
}

static void present_now(const tex_t *t, const int crop[4], uint64_t frame) {
    mtl_exec_frame_log(frame, t);
    mtl_present_queue(t, crop);
}

static void replay_main(void *arg) {
    (void)arg;
    perf_replay_thread();
    plat_mutex_lock(&rl);
    for (;;) {
        while (!rq_n) plat_cond_wait(&rcv, &rl);
        Item it = rq[rq_head];
        rq_head = (rq_head + 1) % RQ_CAP;
        rq_n--;
        plat_cond_broadcast(&rcv);
        plat_mutex_unlock(&rl);
        if (it.kind == RI_SUBMIT) {
            uint64_t f = mtl_exec_submit(it.h, it.n, it.ticks);
            if (f != it.value)
                rt_fatal("mtl: replayed submission signalled %llu, queued as %llu", (unsigned long long)f,
                         (unsigned long long)it.value);
            free(it.h);
        } else if (it.kind == RI_RELEASE) {
            mtl_texture_release(it.tex);
            free((void *)it.tex);
        } else {
            present_now(it.tex, it.has_crop ? it.crop : NULL, it.frame);
        }
        plat_mutex_lock(&rl);
        if (it.kind == RI_SUBMIT) r_submit_done = it.submit_no;
        else if (it.kind == RI_PRESENT) r_presents_done++;
        r_done++;
        plat_cond_broadcast(&rcv);
    }
}

// Waits until until(a) holds. A guest thread waiting for the replay gives its virtual core up, as around any blocking
// host wait; rl is held on entry and on return, not while the core is taken back.
static void wait_unlocked(int (*until)(uint64_t), uint64_t a) {
    if (until(a)) return;
    plat_mutex_unlock(&rl);
    int away = kern_core_away();
    plat_mutex_lock(&rl);
    while (!until(a)) plat_cond_wait(&rcv, &rl);
    if (away) {
        plat_mutex_unlock(&rl);
        kern_core_back(&away);
        plat_mutex_lock(&rl);
    }
}

static int room(uint64_t a) { (void)a; return rq_n < RQ_CAP; }
static int done_upto(uint64_t upto) { return r_done >= upto; }
static int presents_done(uint64_t a) { (void)a; return r_presents_done >= r_presents_queued; }

static uint64_t enqueue(Item *it) {
    plat_mutex_lock(&rl);
    if (!r_started) {
        if (!plat_thread_spawn(replay_main, NULL, "mtl replay", 0)) rt_fatal("mtl: cannot start the replay thread");
        r_started = 1;
    }
    wait_unlocked(room, 0);
    it->value = it->kind == RI_SUBMIT ? mtl_exec_fence_reserve() : 0;   // reserved under rl: values follow queue order
    rq[(rq_head + rq_n) % RQ_CAP] = *it;
    rq_n++, r_queued++;
    plat_cond_broadcast(&rcv);
    plat_mutex_unlock(&rl);
    return it->value;
}

// Returns once every item queued before the call is done (back-end entries on guest threads only). Waiting for an
// empty queue instead could starve: the game queues a submission and a present every frame (vk_backend.c replay_drain).
static void drain(void) {
    if (!mtl_replay_async()) return;
    plat_mutex_lock(&rl);
    uint64_t upto = r_queued;
    if (r_done < upto) {
        uint64_t p0 = perf_begin();
        wait_unlocked(done_upto, upto);
        perf_end(PERF_DRAIN, p0);
    }
    plat_mutex_unlock(&rl);
}

static uint64_t mtl_submit(const uint64_t *handles, int n, uint64_t submitted_ticks) {
    if (!mtl_replay_async()) return mtl_exec_submit(handles, n, submitted_ticks);
    Item it = {.kind = RI_SUBMIT, .n = n, .submit_no = nvn_submit_count(), .ticks = submitted_ticks};
    if (n > 0) {
        it.h = malloc(sizeof *it.h * (size_t)n);
        if (!it.h) rt_fatal("mtl: out of memory (replay queue)");
        memcpy(it.h, handles, sizeof *it.h * (size_t)n);
    }
    return enqueue(&it);
}

static void mtl_release(const tex_t *t) {
    if (!mtl_replay_async()) {
        mtl_texture_release(t);
        return;
    }
    if (!t || !t->mem) return;
    tex_t *copy = malloc(sizeof *copy);   // the game may reuse the object's memory before the replay reaches it
    if (!copy) rt_fatal("mtl: out of memory (replay queue)");
    *copy = *t;
    Item it = {.kind = RI_RELEASE, .tex = copy};
    enqueue(&it);
}

static void mtl_pool_fini_q(pool_t *p) { drain(); mtl_pool_fini(p); }
static int mtl_pool_map_q(pool_t *v, int n, const void *requests) { drain(); return mtl_pool_map_virtual(v, n, requests); }
static void mtl_finish(void) { drain(); mtl_exec_finish(); }
static void mtl_exit_wait_q(void) { drain(); mtl_exit_wait(); }

// ---- guest side: pools (mtl_memory.m), textures and samplers (mtl_texture.m), the replay (mtl_exec.m)
static void mtl_program_release(const prog_t *p) { (void)p; }   // pipelines name shaders, not programs
static void mtl_read_texels(const tex_t *t, const view_t *v, const NVNcopyRegion *r, uint8_t *dst, uint64_t row,
                            uint64_t img) {
    drain();   // the queued submissions' writes to it are recorded (and marked) first
    MtlTex *e;
    if (mtl_texture_gpu_written(t, &e) && mtl_exec_read_texture(e, v, v != NULL, r, dst, row, img)) return;
    mtl_exec_finish();   // what was submitted before is in the storage
    mtl_texels(t, v, r, dst, row, img, 1);
}
static void mtl_write_texels(const tex_t *t, const view_t *v, const NVNcopyRegion *r, const uint8_t *src, uint64_t row,
                             uint64_t img) {
    drain();   // queued work that reads the texture's old contents is recorded before they change
    mtl_texels(t, v, r, (uint8_t *)src, row, img, 0);
}
static void mtl_guest_read(uint64_t addr, uint64_t size) { (void)addr, (void)size; }   // unified memory: buffers are current
static void mtl_cpu_synced(uint64_t fence) { (void)fence; }
static int mtl_fence_wait(uint64_t value, uint64_t timeout_ns) { return mtl_exec_fence_wait(value, timeout_ns); }

// The game's present: counted and timed as the Vulkan back end's synchronous path does (vk_backend.c vk_be_present),
// then handed to the present thread. at_ns is not held: Bananza's present goes out at once (vk_backend.c
// present_hold), and the drawable waits for the display's refresh anyway.
static void mtl_present(const tex_t *t, const int crop[4], uint64_t at_ns) {
    (void)at_ns;
    uint64_t frame = __atomic_add_fetch(&gfx_counters.frames, 1, __ATOMIC_RELAXED);
    perf_present(frame);
    if (!mtl_replay_async()) {
        present_now(t, crop, frame);
        return;
    }
    plat_mutex_lock(&rl);   // frame bound: the replay handled the previous present before this one is queued
    if (!presents_done(0)) {
        uint64_t p0 = perf_begin();
        wait_unlocked(presents_done, 0);
        perf_end(PERF_DRAIN, p0);
    }
    r_presents_queued++;
    plat_mutex_unlock(&rl);
    Item it = {.kind = RI_PRESENT, .tex = t, .frame = frame, .has_crop = crop != NULL};
    if (crop) memcpy(it.crop, crop, sizeof it.crop);
    enqueue(&it);
}

// ---- host side
static int mtl_hdr10(void) { return 0; }   // the layer is BGRA8 sRGB for now
// The start-up screen (vk_splash.c) is the Vulkan present's: on Metal the window stays empty until the game's first
// picture, as with the null back end.
static void mtl_splash(int when) { (void)when; }



static void mtl_thumbs_enable(int n) { (void)n; }
static int mtl_thumbs_read(uint64_t frame, uint8_t *rgba) { (void)frame, (void)rgba; return 0; }

static void mtl_dump_request(void) { rt_log("mtl: no frame dump on the Metal back end yet"); }

const GfxBackend gfx_metal_backend = {
    .name = "metal",
    .window_api = GFX_WINDOW_METAL,
    .pool_init = mtl_pool_init,
    .pool_fini = mtl_pool_fini_q,
    .pool_map_virtual = mtl_pool_map_q,
    .texture_register = mtl_texture_register,
    .sampler_register = mtl_sampler_register,
    .texture_release = mtl_release,
    .program_release = mtl_program_release,
    .submit = mtl_submit,
    .fence_wait = mtl_fence_wait,
    .fence_done = mtl_exec_fence_done,
    .present = mtl_present,
    .finish = mtl_finish,
    .read_texels = mtl_read_texels,
    .write_texels = mtl_write_texels,
    .guest_written = mtl_texture_guest_written,
    .guest_read = mtl_guest_read,
    .cpu_synced = mtl_cpu_synced,
    .window_start = mtl_window_start,
    .window_resize = mtl_window_resize,
    .present_mode = mtl_present_mode,
    .window_hdr10 = mtl_hdr10,
    .splash = mtl_splash,
    .boot_async = mtl_boot_async,
    .boot_prewarm = mtl_boot_prewarm,
    .save = mtl_keys_flush,
    .exit_wait = mtl_exit_wait_q,
    .exit_release = mtl_exit_release,
    .shader_tool = mtl_shader_tool,   // mtl_tools.m
    .thumbs_enable = mtl_thumbs_enable,
    .thumbs_read = mtl_thumbs_read,
    .exec_frame = mtl_exec_frame,
    .device_text = mtl_device_text,
    .dump_request = mtl_dump_request,
    .replay_async = mtl_replay_async,
    .replayed_submits = mtl_replayed_submits,
};

#endif   // DKB_METAL4
