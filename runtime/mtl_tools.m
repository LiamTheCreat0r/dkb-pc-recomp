// The Metal back end's shader tool (GfxBackend.shader_tool): --warm-shaders with DKB_GPU=metal builds a Metal
// render pipeline for every pipeline the game built in earlier runs (pipeline-keys.bin, the records vk_pipeline.c
// writes next to the pipeline cache) and a compute pipeline for every recorded compute shader, and reports what failed.
// The shaders come from the shader cache by input id (gfx_shader_load_input), translated again when the translator
// changed. It is the test of the shader and pipeline steps: the game's own states, without guest memory.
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

static struct {
    const KeyRec *rec;
    size_t n;
    const GfxWarmEnt *cs;
    size_t n_cs;
    volatile int64_t next;
    volatile int64_t built, failed, missing, cbuilt, cfailed, cmissing;
} W;

static void warm_worker(void *arg) {
    (void)arg;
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

int mtl_shader_tool(int tool) {
    if (tool == GFX_TOOL_WARM_SHADERS || tool == GFX_TOOL_WARM_SHADERS_IF_NEEDED) return warm();
    rt_logf("--prepare-shaders and --translate-shaders do not depend on the back end: run them without DKB_GPU=metal\n");
    return 1;
}
