// The Metal back end's shaders: a translator shader (gfx_shader.c, SPIR-V and reflection) as a Metal function. The
// module goes through the rewrites every back end applies (gfx_spirv.c gfx_spirv_final), then SPIRV-Cross (Apache-2.0,
// https://github.com/KhronosGroup/SPIRV-Cross, linked from Homebrew's spirv-cross) writes Metal shading language 3.1
// with argument buffers (tier 2, as every Apple silicon GPU has), which the device compiles.
//
// Resources (mtl_int.h MtlArg): the SPIR-V's descriptor set 0 becomes one argument buffer per stage at
// [[buffer(MTL_ARG_BUFFER)]]. Every descriptor gets its own [[id]]: the support buffer (binding 0) first, then the
// reflection's uniform buffers, storage buffers, textures and images in its order, a combined texture's samplers right
// after its textures, so the ids follow the reflection. The byte offset of each id is read back from the struct
// SPIRV-Cross wrote (msl_layout below) rather than assumed, and that struct also says where the buffer-size list goes
// when the stage reads a storage buffer's length.
#include "gfx.h"   // DKB_METAL4
#if DKB_METAL4    // the macOS 26 SDK's Metal 4; an older SDK builds this file empty

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <spirv_cross/spirv_cross_c.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "cfg.h"
#include "gfx.h"
#include "gfx_spirv.h"
#include "host.h"
#include "mtl_int.h"
#include "spirv_rewrite.h"
#include "platform/platform.h"

#define MAX_IDS 1024

static SpvExecutionModel model_of(int stage) {
    switch (stage) {
    case GFX_STAGE_VS: return SpvExecutionModelVertex;
    case GFX_STAGE_FS: return SpvExecutionModelFragment;
    case GFX_STAGE_CS: return SpvExecutionModelGLCompute;
    case GFX_STAGE_GS: return SpvExecutionModelGeometry;
    default: return SpvExecutionModelMax;
    }
}

// The descriptors of s in argument-buffer order (the ids), without byte offsets yet. Returns the count, -1 when there
// are more than MAX_IDS.
static int plan_args(const GfxShader *s, MtlArg *a, int cap, uint32_t *ids) {
    int n = 0;
    uint32_t id = 0;
    a[n++] = (MtlArg){.kind = MTL_ARG_SUPPORT, .count = 1, .at = id++, .samp_at = ~0u, .size_slot = ~0u};
    for (int k = 0; k < GFX_RES_KINDS; k++) {
        const GfxShaderRes *r;
        int m = gfx_shader_resources(s, k, &r);
        for (int i = 0; i < m; i++) {
            if (n == cap) return -1;
            uint16_t count = r[i].count ? r[i].count : 1;
            int combined = k == GFX_RES_TEX && (r[i].type & 0xff) != 2 && !r[i].separate;   // not a texture buffer
            a[n] = (MtlArg){.kind = (uint8_t)k, .count = count, .at = id, .samp_at = ~0u, .size_slot = ~0u, .res = &r[i]};
            id += count;
            if (combined) a[n].samp_at = id, id += count;
            if (id > MAX_IDS) return -1;
            n++;
        }
    }
    *ids = id;
    return n;
}

// Direct bindings instead (compute stages): the support and uniform and storage buffers take buffer slots from 0, the
// textures and images texture slots from 0, a combined texture's samplers sampler slots from 0, in the same order.
// Apple's compiler runs out of memory on some of the game's longest compute shaders when their resources come through an
// argument buffer (one of them crashed it after three minutes, the same module with direct bindings built in 38 s).
// -1 when the stage needs more slots than Metal has (30 buffers below the size list's slot, 128 textures, 16 samplers).
static int plan_direct(const GfxShader *s, MtlArg *a, int cap, uint32_t *nbuf) {
    int n = 0;
    uint32_t b = 0, t = 0, sm = 0;
    a[n++] = (MtlArg){.kind = MTL_ARG_SUPPORT, .count = 1, .at = b++, .samp_at = ~0u, .size_slot = ~0u};
    for (int k = 0; k < GFX_RES_KINDS; k++) {
        const GfxShaderRes *r;
        int m = gfx_shader_resources(s, k, &r);
        for (int i = 0; i < m; i++) {
            if (n == cap) return -1;
            uint16_t count = r[i].count ? r[i].count : 1;
            int combined = k == GFX_RES_TEX && (r[i].type & 0xff) != 2 && !r[i].separate;
            a[n] = (MtlArg){.kind = (uint8_t)k, .count = count, .samp_at = ~0u, .size_slot = ~0u, .res = &r[i]};
            if (k == GFX_RES_UBO || k == GFX_RES_SSBO) a[n].at = b, b += count;
            else a[n].at = t, t += count;
            if (combined) a[n].samp_at = sm, sm += count;
            n++;
        }
    }
    if (b > MTL_SIZES_BUFFER || t > 128 || sm > 16) return -1;
    *nbuf = b;
    return n;
}

// Byte offset of every [[id(n)]] member of the argument buffer struct of set 0 in msl, from its declaration order:
// buffer pointers, textures and samplers take 8 bytes each (tier 2), arrays 8 per element. off[n] is ~0u for an id
// the struct lacks; *sizes_at is the byte offset of the buffer-size list's pointer (~0u: none). Returns the struct's
// size, 0 when there is no such struct or it holds an id outside [0, nid).
static uint32_t msl_layout(const char *msl, uint32_t *off, uint32_t nid, uint32_t *sizes_at) {
    for (uint32_t i = 0; i < nid; i++) off[i] = ~0u;
    *sizes_at = ~0u;
    const char *p = strstr(msl, "struct spvDescriptorSetBuffer0\n{");
    const char *end = p ? strstr(p, "\n};") : NULL;
    if (!end) return 0;
    uint32_t at = 0;
    for (const char *line = strchr(p, '{') + 1; line < end;) {
        const char *nl = strchr(line, '\n');
        if (!nl || nl > end) nl = end;
        const char *idp = strstr(line, "[[id(");
        if (idp && idp < nl) {
            uint32_t id = (uint32_t)strtoul(idp + 5, NULL, 10), count = 1;
            const char *arr = strstr(line, "array<");   // array<T, N> name [[id(k)]]
            if (arr && arr < idp) {
                int depth = 0;
                for (const char *c = arr + 6; c < idp; c++) {
                    if (*c == '<') depth++;
                    else if (*c == '>') depth--;
                    else if (*c == ',' && depth == 0) { count = (uint32_t)strtoul(c + 1, NULL, 10); break; }
                }
            }
            const char *close = strstr(idp, "]]");   // T name [[id(k)]] [N] (buffer pointers)
            const char *br = close ? strchr(close + 2, '[') : NULL;
            if (br && br < nl) count = (uint32_t)strtoul(br + 1, NULL, 10);
            if (!count) count = 1;
            const char *sz = strstr(line, "spvBufferSizeConstants");
            if (sz && sz < nl) *sizes_at = at;
            else if (id < nid) off[id] = at;
            else return 0;
            at += 8 * count;
        }
        line = nl + 1;
    }
    return at;
}

static void sc_error(void *ud, const char *msg) {
    char *why = ud;
    if (why && !why[0]) snprintf(why, 256, "SPIRV-Cross: %s", msg);
}

// The variant's rewrites of s's module (vk_pipeline.c create_graphics order: alpha test before dual source); NULL with
// *n untouched when there are none, NULL with *failed set when one does not apply.
static uint32_t *rewrite(const GfxShader *s, const MtlVariant *v, const uint32_t *w, uint64_t *n, int *failed) {
    uint32_t *cur = NULL;
    uint64_t cn = *n;
    *failed = 0;
    if (!v) return NULL;
    if (v->add_mask) {
        uint64_t o = 0;
        uint32_t *r = spirv_add_outputs(w, cn, v->add_mask, v->add_io, &o);
        if (!r) return *failed = 1, NULL;
        cur = r, cn = o;
    }
    if (v->alpha_func) {
        uint64_t o = 0;
        uint32_t *r = spirv_alpha_test(cur ? cur : w, cn, v->alpha_func, v->alpha_ref, &o);
        free(cur);
        if (!r) return *failed = 1, NULL;
        cur = r, cn = o;
    }
    if (v->dual_src) {
        uint64_t o = 0;
        uint32_t *r = spirv_dual_source(cur ? cur : w, cn, &o);
        free(cur);
        if (!r) return *failed = 1, NULL;
        cur = r, cn = o;
    }
    (void)s;
    if (cur) *n = cn;
    return cur;
}

// MSL of s in variant v with the argument ids of a[0..n); NULL with why filled on failure. *entry: the entry point's
// MSL name.
static char *translate(const GfxShader *s, const MtlVariant *v, const MtlArg *a, int n, int direct, char *entry,
                       size_t entry_cap, char *why, size_t cap) {
    int flip_y = v && v->flip_y;
    int stage = gfx_shader_stage(s);
    SpvExecutionModel model = model_of(stage);
    if (model == SpvExecutionModelGeometry) {
        snprintf(why, cap, "Metal has no geometry stage");
        return NULL;
    }
    uint64_t words = 0, final_n = 0;
    const uint32_t *w = gfx_shader_spirv(s, &words);
    if (!w || !words) {
        snprintf(why, cap, "no SPIR-V");
        return NULL;
    }
    int failed = 0;
    uint32_t *patched = rewrite(s, v, w, &words, &failed);
    if (failed) {
        snprintf(why, cap, "a pipeline rewrite (added varyings, alpha test or dual source) does not apply");
        return NULL;
    }
    if (patched) w = patched;
    // Metal has 8 clip distances; the geometry chain is a Vulkan geometry-stage matter (none here)
    uint32_t *final = gfx_spirv_final(s, w, words, 0, 8, &final_n);
    if (final) w = final, words = final_n;
    char err[256] = "";
    spvc_context ctx = NULL;
    spvc_parsed_ir ir = NULL;
    spvc_compiler comp = NULL;
    spvc_compiler_options o = NULL;
    const char *src = NULL;
    char *out = NULL;
    if (spvc_context_create(&ctx) != SPVC_SUCCESS) {
        snprintf(why, cap, "SPIRV-Cross: no context");
        free(final), free(patched);
        return NULL;
    }
    spvc_context_set_error_callback(ctx, sc_error, err);
    if (spvc_context_parse_spirv(ctx, w, (size_t)words, &ir) != SPVC_SUCCESS ||
        spvc_context_create_compiler(ctx, SPVC_BACKEND_MSL, ir, SPVC_CAPTURE_MODE_TAKE_OWNERSHIP, &comp) != SPVC_SUCCESS ||
        spvc_compiler_create_compiler_options(comp, &o) != SPVC_SUCCESS)
        goto done;
    spvc_compiler_options_set_uint(o, SPVC_COMPILER_OPTION_MSL_VERSION, 30100);
    spvc_compiler_options_set_uint(o, SPVC_COMPILER_OPTION_MSL_PLATFORM, SPVC_MSL_PLATFORM_MACOS);
    spvc_compiler_options_set_bool(o, SPVC_COMPILER_OPTION_MSL_ARGUMENT_BUFFERS, direct ? SPVC_FALSE : SPVC_TRUE);
    spvc_compiler_options_set_uint(o, SPVC_COMPILER_OPTION_MSL_ARGUMENT_BUFFERS_TIER, 1);   // tier 2
    // every reflected descriptor keeps its id, whether the code reads it or not: the layout is the plan's
    spvc_compiler_options_set_bool(o, SPVC_COMPILER_OPTION_MSL_FORCE_ACTIVE_ARGUMENT_BUFFER_RESOURCES, SPVC_TRUE);
    spvc_compiler_options_set_bool(o, SPVC_COMPILER_OPTION_MSL_TEXTURE_BUFFER_NATIVE, SPVC_TRUE);
    spvc_compiler_options_set_uint(o, SPVC_COMPILER_OPTION_MSL_BUFFER_SIZE_BUFFER_INDEX, MTL_SIZES_BUFFER);
    spvc_compiler_options_set_uint(o, SPVC_COMPILER_OPTION_MSL_FIXED_SUBGROUP_SIZE, 32);   // the translator assumes 32
    spvc_compiler_options_set_bool(o, SPVC_COMPILER_OPTION_MSL_INVARIANT_FP_MATH, SPVC_FALSE);
    spvc_compiler_options_set_bool(o, SPVC_COMPILER_OPTION_FLIP_VERTEX_Y, flip_y && stage == GFX_STAGE_VS);
    spvc_compiler_options_set_bool(o, SPVC_COMPILER_OPTION_FIXUP_DEPTH_CONVENTION, stage == GFX_STAGE_VS && v && v->minus_w);
    spvc_compiler_options_set_bool(o, SPVC_COMPILER_OPTION_MSL_ENABLE_POINT_SIZE_BUILTIN,
                                   stage == GFX_STAGE_VS && v && v->points);
    if (spvc_compiler_install_compiler_options(comp, o) != SPVC_SUCCESS) goto done;
    if (!direct) {
        spvc_msl_resource_binding_2 b;
        spvc_msl_resource_binding_init_2(&b);
        b.stage = model, b.desc_set = 0, b.binding = SPVC_MSL_ARGUMENT_BUFFER_BINDING, b.msl_buffer = MTL_ARG_BUFFER;
        if (spvc_compiler_msl_add_resource_binding_2(comp, &b) != SPVC_SUCCESS) goto done;
    }
    for (int i = 0; i < n; i++) {
        spvc_msl_resource_binding_2 b;
        spvc_msl_resource_binding_init_2(&b);
        b.stage = model, b.desc_set = 0, b.binding = a[i].res ? a[i].res->binding : 0, b.count = a[i].count;
        b.msl_buffer = b.msl_texture = a[i].at;
        b.msl_sampler = a[i].samp_at != ~0u ? a[i].samp_at : a[i].at;
        if (spvc_compiler_msl_add_resource_binding_2(comp, &b) != SPVC_SUCCESS) goto done;
    }
    if (spvc_compiler_compile(comp, &src) != SPVC_SUCCESS || !src) goto done;
    snprintf(entry, entry_cap, "%s", spvc_compiler_get_cleansed_entry_point_name(comp, "main", model));
    out = strdup(src);
done:
    if (!out) snprintf(why, cap, "%s", err[0] ? err : "SPIRV-Cross failed");
    spvc_context_destroy(ctx);
    free(final), free(patched);
    return out;
}

char *mtl_shader_msl(const GfxShader *s, const MtlVariant *v, char *why, size_t cap) {
    MtlArg a[256];
    uint32_t ids = 0;
    char entry[64];
    int n = plan_args(s, a, 256, &ids);
    if (n < 0) {
        snprintf(why, cap, "more than %d descriptors", MAX_IDS);
        return NULL;
    }
    return translate(s, v, a, n, 0, entry, sizeof entry, why, cap);
}

// ---- the cache: one MtlShader per (shader, variant)
typedef struct { const GfxShader *s; MtlVariant v; MtlShader *m; int failed; } Ent;
static Ent *tab;
static uint32_t tab_cap, tab_n;
static PlatMutex tab_lock = PLAT_MUTEX_INIT;
static uint64_t n_built, n_failed;

static uint64_t var_hash(const MtlVariant *v) {
    uint64_t h = 1469598103934665603ull;
    const uint8_t *p = (const uint8_t *)v;
    for (size_t i = 0; i < sizeof *v; i++) h = (h ^ p[i]) * 1099511628211ull;
    return h;
}

static uint32_t slot_of(const GfxShader *s, const MtlVariant *v, uint32_t cap) {
    uint64_t h = ((uintptr_t)s * 0x9E3779B97F4A7C15ull) ^ var_hash(v);
    uint32_t i = (uint32_t)(h >> 32) & (cap - 1);
    while (tab[i].s && (tab[i].s != s || memcmp(&tab[i].v, v, sizeof *v))) i = (i + 1) & (cap - 1);
    return i;
}

static void tab_put(const GfxShader *s, const MtlVariant *v, MtlShader *m) {
    if ((tab_n + 1) * 2 > tab_cap) {
        uint32_t cap = tab_cap ? tab_cap * 2 : 1024;
        Ent *old = tab;
        uint32_t old_cap = tab_cap;
        tab = calloc(cap, sizeof *tab), tab_cap = cap;
        for (uint32_t i = 0; i < old_cap; i++)
            if (old[i].s) tab[slot_of(old[i].s, &old[i].v, cap)] = old[i];
        free(old);
    }
    uint32_t i = slot_of(s, v, tab_cap);
    if (!tab[i].s) tab_n++;
    tab[i] = (Ent){s, *v, m, m == NULL};
}

// Compiles msl into m (its library and entry point); frees msl, and m when the compile fails (logged). 1: compiled.
static int finish(MtlShader *m, char *msl, const char *entry) {
    const GfxShader *s = m->src;
    @autoreleasepool {
        NSError *err = nil;
        MTLCompileOptions *co = [MTLCompileOptions new];
        co.languageVersion = MTLLanguageVersion3_1;
        co.mathMode = MTLMathModeSafe;            // NaN and infinity as the SPIR-V means them
        co.preserveInvariance = YES;              // invariant positions match across passes
        id<MTLLibrary> lib = [mtl_device() newLibraryWithSource:@(msl) options:co error:&err];
        if (!lib) {
            const char *e = err.localizedDescription.UTF8String;
            rt_log("mtl: shader %016llx (stage %d) does not compile: %.400s", (unsigned long long)gfx_shader_spirv_fnv(s),
                   m->stage, e ? e : "?");
            free(m->args), free(m), free(msl);
            return 0;
        }
        m->lib = lib;
        m->entry = @(entry);
    }
    free(msl);
    return 1;
}

static MtlShader *build(const GfxShader *s, const MtlVariant *v) {
    char why[512] = "", entry[64] = "";
    MtlArg a[256];
    uint32_t ids = 0, nbuf = 0;
    int direct = gfx_shader_stage(s) == GFX_STAGE_CS, n = direct ? plan_direct(s, a, 256, &nbuf) : -1;
    if (n < 0) direct = 0, n = plan_args(s, a, 256, &ids);
    if (n < 0) {
        rt_log("mtl: shader %016llx has more than %d descriptors", (unsigned long long)gfx_shader_spirv_fnv(s), MAX_IDS);
        return NULL;
    }
    char *msl = translate(s, v, a, n, direct, entry, sizeof entry, why, sizeof why);
    if (!msl) {
        rt_log("mtl: shader %016llx (stage %d) has no MSL: %s", (unsigned long long)gfx_shader_spirv_fnv(s),
               gfx_shader_stage(s), why);
        return NULL;
    }
    // DKB_MTL_DUMP=<folder>: every stage's MSL goes there as <SPIR-V FNV>-<stage>.metal (the first variant of each)
    const char *dump = cfg_get("DKB_MTL_DUMP");
    if (dump && *dump) {
        char path[PLAT_PATH_MAX * 2];
        snprintf(path, sizeof path, "%s/%016llx-%d.metal", dump, (unsigned long long)gfx_shader_spirv_fnv(s),
                 gfx_shader_stage(s));
        if (!plat_file_exists(path)) {
            FILE *f = fopen(path, "wb");
            if (f) fputs(msl, f), fclose(f);
        }
    }
    if (direct) {   // slots as planned; the size list, when the stage reads one, is indexed by buffer slot
        MtlShader *m = calloc(1, sizeof *m);
        m->src = s, m->stage = gfx_shader_stage(s), m->n_args = (uint32_t)n, m->direct = 1;
        m->args = malloc((size_t)n * sizeof *m->args);
        memcpy(m->args, a, (size_t)n * sizeof *a);
        if (strstr(msl, "spvBufferSizeConstants")) {
            m->n_sizes = nbuf;
            for (int i = 0; i < n; i++)
                if (a[i].kind == GFX_RES_SSBO) m->args[i].size_slot = a[i].at;
        }
        return finish(m, msl, entry) ? m : NULL;
    }
    uint32_t *off = malloc((ids + 1) * sizeof *off), sizes_at = ~0u;
    uint32_t bytes = off ? msl_layout(msl, off, ids, &sizes_at) : 0;
    // every descriptor the plan made has a place; a stage that reads no resource has no struct at all
    int ok = bytes > 0 || (off && !strstr(msl, "spvDescriptorSetBuffer0"));
    for (int i = 0; ok && bytes && i < n; i++)
        if (off[a[i].at] == ~0u || (a[i].samp_at != ~0u && off[a[i].samp_at] == ~0u)) ok = 0;
    if (!ok) {
        rt_log("mtl: shader %016llx: the argument buffer of its MSL does not match the reflection",
               (unsigned long long)gfx_shader_spirv_fnv(s));
        free(off), free(msl);
        return NULL;
    }
    MtlShader *m = calloc(1, sizeof *m);
    m->src = s, m->stage = gfx_shader_stage(s), m->n_args = (uint32_t)n, m->arg_bytes = bytes;
    m->args = malloc((size_t)n * sizeof *m->args);
    for (int i = 0; i < n; i++) {
        m->args[i] = a[i];
        if (!bytes) continue;
        uint32_t id = a[i].at;
        m->args[i].at = off[id];
        if (a[i].samp_at != ~0u) m->args[i].samp_at = off[a[i].samp_at];
        if (a[i].kind == GFX_RES_SSBO && sizes_at != ~0u) m->args[i].size_slot = id;   // the list is indexed by id
    }
    m->n_sizes = sizes_at != ~0u ? ids : 0;   // the list is indexed by id, so it covers every id
    m->sizes_at = sizes_at;
    if (m->stage == GFX_STAGE_VS) {
        GfxShaderIo io[32];
        m->vs_inputs = gfx_shader_inputs(s, io);
    }
    free(off);
    return finish(m, msl, entry) ? m : NULL;
}

const MtlShader *mtl_shader(const GfxShader *s, const MtlVariant *var) {
    if (!s || !mtl_device()) return NULL;
    MtlVariant v;
    memset(&v, 0, sizeof v);
    if (var) v = *var;
    plat_mutex_lock(&tab_lock);
    if (tab_cap) {
        Ent *e = &tab[slot_of(s, &v, tab_cap)];
        if (e->s) {
            MtlShader *m = e->m;
            plat_mutex_unlock(&tab_lock);
            return m;
        }
    }
    plat_mutex_unlock(&tab_lock);
    MtlShader *m = build(s, &v);   // outside the lock: compiles take milliseconds; a race builds twice, one is kept
    plat_mutex_lock(&tab_lock);
    Ent *e = tab_cap ? &tab[slot_of(s, &v, tab_cap)] : NULL;
    if (e && e->s) {
        MtlShader *kept = e->m;
        plat_mutex_unlock(&tab_lock);
        if (m) free(m->args), free(m);
        return kept;
    }
    tab_put(s, &v, m);
    if (m) n_built++;
    else n_failed++;
    plat_mutex_unlock(&tab_lock);
    return m;
}

void mtl_shader_counts(uint64_t *built, uint64_t *failed) {
    plat_mutex_lock(&tab_lock);
    *built = n_built, *failed = n_failed;
    plat_mutex_unlock(&tab_lock);
}

#endif   // DKB_METAL4
