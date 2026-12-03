// The Metal back end's shader tool (GfxBackend.shader_tool): --warm-shaders with DKB_GPU=metal builds a Metal
// render pipeline for every pipeline the game built in earlier runs (pipeline-keys.bin, the records vk_pipeline.c
// writes next to the pipeline cache) and a compute pipeline for every recorded compute shader, and reports what failed.
// The shaders come from the shader cache by input id (gfx_shader_load_input), translated again when the translator
// changed. It is the test of the shader and pipeline steps: the game's own states, without guest memory.
//
// The same records serve a game run (mtl_keys_note, mtl_boot_async): every render pipeline a draw builds is appended
// to pipeline-keys.bin in vk_pipeline.c's format (the two back ends share the file), and at the next boot background
// threads build every recorded pipeline and compute shader while the title screen runs, so play does not stop at the
// first sight of a material to translate and compile its shaders. A draw that needs a pipeline still being built
// builds it itself (mtl_pipeline_graphics keeps the first of two racing builds).
#include "gfx.h"   // DKB_METAL4
#if DKB_METAL4    // the macOS 26 SDK's Metal 4; an older SDK builds this file empty

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "cfg.h"
#include "gfx.h"
#include "host.h"
#include "mtl.h"
#include "mtl_int.h"
#include "platform/platform.h"
#include "vk.h"

// The record of vk_pipeline.c (KEYS_VERSION 3): shaders by input id, then the VkPipeState up to its gs field.
typedef struct { char magic[8]; uint32_t version, rec_size; } KeysHeader;
typedef struct {
    uint8_t vs[32], fs[32];
    uint32_t has_fs, pad;
    _Alignas(VkPipeState) uint8_t state[offsetof(VkPipeState, gs)];
} KeyRec;

static int keys_path(char *out, size_t cap) {
    const char *c = cfg_get("DKB_PIPELINE_CACHE");
    char dir[PLAT_PATH_MAX * 2];
    if (c && *c) snprintf(dir, sizeof dir, "%s", c);
    else if (!plat_exe_path(dir, sizeof dir)) return 0;
    char *cut = plat_last_sep(dir);
    if (!cut) return 0;
    *cut = 0;
    snprintf(out, cap, "%s/pipeline-keys.bin", dir);
    return 1;
}

static _Thread_local int t_warming;   // this thread builds from the records: nothing to record

static struct {
    const KeyRec *rec;
    size_t n;
    const GfxWarmEnt *cs;
    size_t n_cs;
    volatile int64_t next;
    volatile int64_t built, failed, missing, cbuilt, cfailed, cmissing;
} W;

static void warm_worker(void *arg) {
    if (arg) plat_thread_priority(PLAT_PRIO_BELOW_NORMAL);   // the boot's workers: the game's threads come first
    t_warming = 1;
    for (;;) {
        int64_t i = __atomic_fetch_add(&W.next, 1, __ATOMIC_RELAXED);
        if (i >= (int64_t)(W.n + W.n_cs)) return;
        @autoreleasepool {
            if (i < (int64_t)W.n) {
                const KeyRec *r = &W.rec[i];
                const GfxShader *vs = gfx_shader_load_input(r->vs, 1), *fs = r->has_fs ? gfx_shader_load_input(r->fs, 1) : NULL;
                if (!vs || (r->has_fs && !fs)) {
                    __atomic_fetch_add(&W.missing, 1, __ATOMIC_RELAXED);
                    continue;
                }
                VkPipeState s;
                vk_pipe_state_defaults(&s);
                memcpy(&s, r->state, sizeof r->state);
                s.vs = vs, s.fs = fs, s.gs = NULL, s.alpha_ref = 0;
                __atomic_fetch_add(mtl_pipeline_graphics(&s) ? &W.built : &W.failed, 1, __ATOMIC_RELAXED);
            } else {
                const GfxShader *cs = gfx_shader_load_input(W.cs[i - (int64_t)W.n].iid, 1);
                if (!cs) {
                    __atomic_fetch_add(&W.cmissing, 1, __ATOMIC_RELAXED);
                    continue;
                }
                __atomic_fetch_add(mtl_pipeline_compute(cs) ? &W.cbuilt : &W.cfailed, 1, __ATOMIC_RELAXED);
            }
        }
    }
}

static int warm(void) {
    if (!mtl_device_init()) {
        fprintf(stderr, "warm-shaders: no Metal 4 device\n");
        return 1;
    }
    char path[PLAT_PATH_MAX * 2 + 32];
    if (!keys_path(path, sizeof path)) return 1;
    FILE *f = fopen(path, "rb");
    if (!f) {
        fprintf(stderr, "warm-shaders: no %s (a game run with the Vulkan back end writes it)\n", path);
        return 1;
    }
    KeysHeader h;
    uint8_t *data = NULL;
    size_t n = 0;
    if (fread(&h, sizeof h, 1, f) == 1 && !memcmp(h.magic, "TOTKPKEY", 8) && h.version == 3 && h.rec_size == sizeof(KeyRec)) {
        fseek(f, 0, SEEK_END);
        long end = ftell(f);
        n = end > (long)sizeof h ? (size_t)(end - (long)sizeof h) / sizeof(KeyRec) : 0;
        data = malloc(n * sizeof(KeyRec) + 1);
        fseek(f, (long)sizeof h, SEEK_SET);
        n = data ? fread(data, sizeof(KeyRec), n, f) : 0;
    } else {
        fprintf(stderr, "warm-shaders: %s has another format\n", path);
    }
    fclose(f);
    // compute shaders the game resolved in play (shader-answers.bin next to the keys)
    gfx_shader_record_at(path);
    GfxWarmEnt *all = NULL;
    size_t na = gfx_shader_warm_list(&all), ncs = 0;
    GfxWarmEnt *cs = malloc((na + 1) * sizeof *cs);
    for (size_t i = 0; cs && i < na; i++)
        if (all[i].stage == GFX_STAGE_CS) cs[ncs++] = all[i];
    free(all);
    W.rec = (const KeyRec *)data, W.n = n, W.cs = cs, W.n_cs = ncs;
    int threads = (int)plat_cpu_count();
    if (threads > 8) threads = 8;
    if (threads < 1) threads = 1;
    uint64_t t0 = plat_now_ns();
    printf("warm-shaders: Metal: %zu pipeline records, %zu compute shaders, %d threads\n", n, ncs, threads);
    fflush(stdout);
    PlatThread *th[8];
    int started = 0;
    for (int i = 1; i < threads; i++)
        if ((th[started] = plat_thread_new(warm_worker, NULL, "mtl warm"))) started++;
    warm_worker(NULL);
    for (int i = 0; i < started; i++) plat_thread_join(th[i]);
    uint64_t sb, sf, rb, rf, cb, cf;
    mtl_shader_counts(&sb, &sf);
    mtl_pipeline_counts(&rb, &rf, &cb, &cf);
    printf("warm-shaders: Metal: render pipelines %lld built, %lld failed, %lld without their shaders; compute %lld built, "
           "%lld failed, %lld without their shader; %llu shader variants compiled, %llu failed; %.1f s\n",
           (long long)W.built, (long long)W.failed, (long long)W.missing, (long long)W.cbuilt, (long long)W.cfailed,
           (long long)W.cmissing, (unsigned long long)sb, (unsigned long long)sf, (plat_now_ns() - t0) / 1e9);
    free(data), free(cs);
    return W.failed || W.cfailed ? 1 : 0;
}

// ---- the records of a game run
static uint64_t fnv64(const void *p, size_t n) {
    uint64_t h = 1469598103934665603ull;
    for (size_t i = 0; i < n; i++) h = (h ^ ((const uint8_t *)p)[i]) * 1099511628211ull;
    return h ? h : 1;
}

static struct {
    PlatMutex lock;
    char path[PLAT_PATH_MAX * 2 + 32];
    int loaded, header_ok;
    uint8_t *file;            // the records read at boot, which the warm-up builds
    size_t file_n;
    uint64_t *seen;           // open addressing set of record hashes (0 empty)
    uint32_t seen_cap, seen_n;
    KeyRec *pend;             // records not written yet
    uint32_t pend_n, pend_cap;
} K = {.lock = PLAT_MUTEX_INIT};

static int seen_add(uint64_t h) {   // 1 if h was new; K.lock held
    if ((K.seen_n + 1) * 2 > K.seen_cap) {
        uint32_t cap = K.seen_cap ? K.seen_cap * 2 : 4096;
        uint64_t *t = calloc(cap, sizeof *t);
        if (!t) return 1;
        for (uint32_t i = 0; i < K.seen_cap; i++) {
            if (!K.seen[i]) continue;
            uint32_t j = (uint32_t)K.seen[i] & (cap - 1);
            while (t[j]) j = (j + 1) & (cap - 1);
            t[j] = K.seen[i];
        }
        free(K.seen);
        K.seen = t, K.seen_cap = cap;
    }
    uint32_t j = (uint32_t)h & (K.seen_cap - 1);
    while (K.seen[j]) {
        if (K.seen[j] == h) return 0;
        j = (j + 1) & (K.seen_cap - 1);
    }
    K.seen[j] = h;
    K.seen_n++;
    return 1;
}

// Reads pipeline-keys.bin once (K.lock held): the records to build and the set that keeps the file free of repeats
static void keys_load(void) {
    if (K.loaded) return;
    K.loaded = 1;
    if (!keys_path(K.path, sizeof K.path)) {
        K.path[0] = 0;
        return;
    }
    gfx_shader_record_at(K.path);   // the answers met in play go to shader-answers.bin next to it (the compute warm-up)
    FILE *f = fopen(K.path, "rb");
    if (!f) return;
    KeysHeader h;
    fseek(f, 0, SEEK_END);
    long len = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (len >= (long)sizeof h && fread(&h, sizeof h, 1, f) == 1 && !memcmp(h.magic, "TOTKPKEY", 8) && h.version == 3 &&
        h.rec_size == sizeof(KeyRec)) {
        size_t n = ((size_t)len - sizeof h) / sizeof(KeyRec);
        if (n && (K.file = malloc(n * sizeof(KeyRec))) && fread(K.file, sizeof(KeyRec), n, f) == n) K.file_n = n;
        else free(K.file), K.file = NULL;
        for (size_t i = 0; i < K.file_n; i++) seen_add(fnv64(K.file + i * sizeof(KeyRec), sizeof(KeyRec)));
        K.header_ok = len == (long)(sizeof h + n * sizeof(KeyRec));   // a torn append is rewritten
        if (!K.header_ok && K.file_n && (K.pend = malloc(K.file_n * sizeof(KeyRec)))) {
            memcpy(K.pend, K.file, K.file_n * sizeof(KeyRec));
            K.pend_n = K.pend_cap = (uint32_t)K.file_n;
        }
    } else {
        rt_log("mtl: %s has another format or version; it is rewritten", K.path);
    }
    fclose(f);
}

void mtl_keys_note(const VkPipeState *s) {
    if (t_warming || !s->vs || gfx_shader_is_variant(s->vs) || (s->fs && gfx_shader_is_variant(s->fs))) return;
    KeyRec r;   // vk_pipeline.c rec_fill: shaders by input id, the state's prefix with the pointers and dynamic state zeroed
    memset(&r, 0, sizeof r);
    memcpy(r.vs, gfx_shader_input_id(s->vs), 32);
    if (s->fs) memcpy(r.fs, gfx_shader_input_id(s->fs), 32), r.has_fs = 1;
    VkPipeState st = *s;
    st.vs = st.fs = st.gs = NULL;
    st.prim_restart = 0;
    memcpy(r.state, &st, sizeof r.state);
    plat_mutex_lock(&K.lock);
    keys_load();
    if (K.path[0] && seen_add(fnv64(&r, sizeof r))) {
        if (K.pend_n == K.pend_cap) {
            uint32_t cap = K.pend_cap ? K.pend_cap * 2 : 64;
            KeyRec *t = realloc(K.pend, cap * sizeof *t);
            if (t) K.pend = t, K.pend_cap = cap;
        }
        if (K.pend_n < K.pend_cap) K.pend[K.pend_n++] = r;
    }
    plat_mutex_unlock(&K.lock);
}

// Appends the pending records, and the shader answers met in play (the present thread now and then, and at exit)
void mtl_keys_flush(void) {
    plat_mutex_lock(&K.lock);
    KeyRec *r = K.pend;
    uint32_t n = K.pend_n;
    K.pend = NULL, K.pend_n = K.pend_cap = 0;
    if (n && K.path[0]) {
        FILE *f = fopen(K.path, K.header_ok ? "ab" : "wb");
        int ok = f != NULL;
        if (ok && !K.header_ok) {
            KeysHeader h = {{'T', 'O', 'T', 'K', 'P', 'K', 'E', 'Y'}, 3, sizeof(KeyRec)};
            ok = fwrite(&h, sizeof h, 1, f) == 1;
        }
        if (ok) ok = fwrite(r, sizeof *r, n, f) == n;
        if (f) ok = !fclose(f) && ok;
        if (ok) K.header_ok = 1;
        else rt_log("mtl: cannot write %s", K.path);
    }
    plat_mutex_unlock(&K.lock);
    free(r);
    if (K.loaded) gfx_shader_record_flush(0);
}

// GfxBackend.boot_prewarm (the guest waits for it): the records are read, and shader answers recorded from here on
void mtl_boot_prewarm(void) {
    plat_mutex_lock(&K.lock);
    keys_load();
    plat_mutex_unlock(&K.lock);
}

static void boot_warm(void *arg) {
    (void)arg;
    if (!mtl_device_init()) return;
    plat_mutex_lock(&K.lock);
    keys_load();
    plat_mutex_unlock(&K.lock);
    GfxWarmEnt *all = NULL;
    size_t na = gfx_shader_warm_list(&all), ncs = 0;
    GfxWarmEnt *cs = malloc((na + 1) * sizeof *cs);
    for (size_t i = 0; cs && i < na; i++)
        if (all[i].stage == GFX_STAGE_CS) cs[ncs++] = all[i];
    free(all);
    W.rec = (const KeyRec *)K.file, W.n = K.file_n, W.cs = cs, W.n_cs = ncs;
    int cpus = (int)plat_cpu_count(), threads = cpus / 2 > 4 ? 4 : cpus / 2 < 1 ? 1 : cpus / 2;
    uint64_t t0 = plat_now_ns();
    rt_log("mtl: building %zu recorded render pipelines and %zu compute shaders on %d background threads", W.n, ncs,
           threads);
    PlatThread *th[4];
    int started = 0;
    for (int i = 1; i < threads; i++)
        if ((th[started] = plat_thread_new(warm_worker, (void *)1, "mtl warm"))) started++;
    warm_worker((void *)1);
    for (int i = 0; i < started; i++) plat_thread_join(th[i]);
    rt_log("mtl: warm-up done in %.1f s: render pipelines %lld built, %lld failed, %lld without their shaders; compute "
           "%lld built, %lld failed", (plat_now_ns() - t0) / 1e9, (long long)W.built, (long long)W.failed,
           (long long)W.missing, (long long)W.cbuilt, (long long)W.cfailed);
}

// GfxBackend.boot_async: the warm-up runs beside the boot and the game (DKB_PIPE_PREBUILD=0 skips it)
void mtl_boot_async(void) {
    const char *e = cfg_get("DKB_PIPE_PREBUILD");
    if (e && !strcmp(e, "0")) return;
    if (!plat_thread_spawn(boot_warm, NULL, "mtl warm", 0)) rt_log("mtl: no warm-up thread");
}

int mtl_shader_tool(int tool) {
    if (tool == GFX_TOOL_WARM_SHADERS || tool == GFX_TOOL_WARM_SHADERS_IF_NEEDED) return warm();
    rt_logf("--prepare-shaders and --translate-shaders do not depend on the back end: run them without DKB_GPU=metal\n");
    return 1;
}

#endif   // DKB_METAL4
