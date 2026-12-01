// Draws, binds and dispatches of the Vulkan op-stream replay: the strong
// vk_exec_op_draw behind vk_exec.c's weak hook. The bind ops fill the VkExec slots; a draw opens the pass, resolves the
// bound program to translated shaders (the translator's answers come from the bound state), asks vk_pipeline.c for the
// pipeline, pushes (or allocates) set 0 as VkPipeInfo.bindings says and records the dynamic state, vertex and index
// buffers and the draw. A dispatch ends the pass and does the same for the compute shader. UPDATE_UB is a buffer copy
// from transient memory between full barriers.
//
// Per command buffer the replay keeps transient memory (support buffers, copied uniform ranges, generated indices),
// descriptor pools, image views and the storage-buffer ranges the GPU may write; all of it is freed, and the ranges are
// reported with vk_gpu_written, from one completion callback once the submission's fence is done (the write watch
// does not see GPU writes). Nothing here locks: it runs on the submitting thread under vk_sync_submit's lock.
//
// The helper threads (vk_spec.h) run this same translator, each with a draw context of its own (the end of this file).
// Where the replay thread would write memory the guest reads, upload a texture, make an image or a stand-in, or wait
// for a pipeline, a helper gives its part up (vk_spec_fail) and the replay thread translates those draws. vk_spec.h
// lists what a helper does make.
//
// Provenance: the op semantics (bind ops, program and slot conventions, draw and dispatch flow, vertex streams with a
// zeroed buffer for unbound ones) follow MacNativeGames games/totk/third_party/d2r_gfx/gfx/nvn/nvn_mtl.m:7409-7460,
// 9365-9488, 9489-9921, 10013-10079 @ b75be8cf (MIT, Copyright (c) 2026 jhaizhou); the uniform-buffer spans, texture and
// sampler descriptor lookups and the dispatch flow follow LAS Recomp runtime/nvn/vulkan/exec.c:1851-1908, 2300-2516
// @ da35b83a (MIT, Copyright (c) 2026 Peiikai). The support buffer layout is Ryujinx's SupportBuffer.cs (MIT).
#include <stdarg.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "cfg.h"
#include "gfx_spirv.h"
#include "msort.h"
#include "host.h"
#include "nvn_api.h"
#include "nvn_hmap.h"
#include "nvn_geometry_control.h"
#include "nvn_indirect_reset.h"
#include "vk.h"
#include "vk_exec.h"
#include "vk_exec_draw_helper.h"
#include "vk_objmv.h"
#include "vk_spec.h"
#include "platform/platform.h"
#ifndef VK_EXEC_DRAW_HELPER
#include "indirect_reset_spv.h"
#endif

// A helper thread records part of a submission into its own command buffer while the replay thread and the other
// helpers record the parts before and after it. What lets them run without a lock is that the state a draw changes
// lives in a draw context per thread (DrawCtx below, reached as dc = DC_OF(ex)): the command-buffer state B, the
// descriptor memos, the transient chunks and pools of CbRes, the frame counters. Every function of the draw path takes
// it from its VkExec or as a parameter rather than from thread-local storage; the few thread-locals left in this file
// are off that path (the DKB_BIND_STATS repeat comparison, an RsList being built, the slow-wait log cap, the
// DKB_NATIVE_GS controls). What stays single is shared under its own lock or is made before a helper starts: the
// stand-ins (made by the replay thread; a helper that finds none gives its part up), the storage stand-ins
// (sd_lock), the recycled descriptor pools and chunks (spare_lock), and the image views of registered textures (the
// texture lock; a view a helper asks for that does not exist yet is created there, in the one cache). A helper differs
// where the replay thread's work has an effect another thread could see: it gives up its part instead (vk_spec_fail),
// and the replay thread records that part itself.
//
// This file is compiled twice. This copy is the replay thread's: its context is the static draw_main, so the compiler
// addresses every member of it directly, as plain statics. vk_exec_draw_helper.c compiles it again with
// VK_EXEC_DRAW_HELPER defined: the helper threads' copy, which takes its context from VkExec.draw (one per helper,
// made by vk_exec_draw_helper_begin). One context reached through a pointer on every thread cost the replay thread
// about 2.5% of each draw. The stand-ins, the recycled pools and chunks and the view cache exist once: this copy
// defines them and the helper copy names the same objects (DRAW_SHARED). The helper copy leaves out the entry points
// that only the replay thread calls and renames the others (vk_exec_draw_h_*); this copy's entry points pass a
// helper's VkExec on to them (ON_HELPER), because vk_exec.c calls them on every thread and the replay thread compares
// and rebases helpers' parts.
#ifdef VK_EXEC_DRAW_HELPER
#define HELPER_COPY 1
#define DC_OF(ex) ((ex)->draw)
#define ON_HELPER(ex) 0
#define DRAW_SHARED extern
#define DRAW_SHARED_INIT(...)
#define vk_exec_op_draw vk_exec_draw_h_op_draw
#define vk_exec_draw_new_cb vk_exec_draw_h_new_cb
#define vk_exec_draw_rebase vk_exec_draw_h_rebase
#define vk_exec_draw_digest_begin vk_exec_draw_h_digest_begin
#define vk_exec_draw_digest_draw vk_exec_draw_h_digest_draw
#define vk_exec_draw_digest_end vk_exec_draw_h_digest_end
#define vk_exec_reset_indirect vk_exec_draw_h_reset_indirect
#define vk_exec_draw_merge vk_exec_draw_h_merge
#else
#define HELPER_COPY 0
#define DC_OF(ex) ((void)(ex), &draw_main)
#define ON_HELPER(ex) __builtin_expect((ex)->draw != &draw_main, 0)
#define DRAW_SHARED
#define DRAW_SHARED_INIT(...) = __VA_ARGS__
#endif
// A context of another thread than the replay thread's: a helper's, or that of a thread recording slices of parallel
// passes (vk_exec.c par_record, DrawCtx.slice), which also runs the helper copy. Neither keeps the replay thread's
// census, slow-part notes or occlusion queries.
#define OFF_MAIN(dc) ((void)(dc), HELPER_COPY)
// A helper's context: the helper gives its part up where its work would differ from the replay thread's. A slice's
// thread records every draw as the replay thread would; what only the primary command buffer may take drops the call
// and marks a hazard (vk_exec_par_hazard).
#define IS_HELPER(dc) (HELPER_COPY && !(dc)->slice)
#define IN_SLICE(dc) (HELPER_COPY && (dc)->slice)
// The objects both copies share, under names of their own outside this file.
#define spare_lock vk_exec_draw_spare_lock
#define spare_pool vk_exec_draw_spare_pool
#define spare_chunk vk_exec_draw_spare_chunk
#define nspare_pool vk_exec_draw_nspare_pool
#define nspare_chunk vk_exec_draw_nspare_chunk
#define spare_pools vk_exec_draw_spare_pools
#define standins vk_exec_draw_standins
#define view_of vk_exec_draw_view_of
#define views_by_image vk_exec_draw_views_by_image
#define twin_snap vk_exec_draw_twin_snap
#define draw_fast_mode_val vk_exec_draw_fast_mode_val

// The calls below are the replay thread's alone.
#define vk_mem_count(cls, use, bytes) (OFF_MAIN(dc) ? (void)0 : vk_mem_count(cls, use, bytes))   // the census is not atomic
#undef VK_MEM_BOUND
#define VK_MEM_BOUND(sp) do { if (!OFF_MAIN(dc) && (rt_trace & RT_TRACE_PERF) && (sp).pool) vk_mem_bound_note((sp).pool); } while (0)
#define vk_sync_noting() (OFF_MAIN(dc) ? 0 : vk_sync_noting())   // the slow-part note is the replay thread's command buffer's
// No helper part while a counter counts (vk_spec.c); a sliced pass's query began before the pass (vk_exec_oq_begin_outside).
#define vk_exec_oq_draw(ex) (OFF_MAIN((ex)->draw) ? (void)0 : vk_exec_oq_draw(ex))

#define MAX_BINDINGS 128
#define MAX_DESC 1024
#define TK_N 2048   // token_of's slot tokens per context, by texture id (a power of two)
#define CHUNK_BYTES (4u << 20)
#define ZERO_BYTES 65536u
#define QUAD_MAX 65536u   // quads the shared index list covers (1.5 MiB); a longer draw builds its own list
#define SUPPORT_BYTES GFX_SUPPORT_BYTES
#define NVN_STAGE_VS 0
#define NVN_STAGE_FS 1
#define NVN_STAGE_GS 2
#define NVN_STAGE_CS 5
#define ONESHOT_WAIT_MS 30000u   // prepare_draw: how long a one-shot draw waits for its pipeline before it is skipped

enum { W_PROGRAM, W_SHADER, W_PIPELINE, W_NO_VS, W_INDEX, W_UB, W_BIND, W_SSBO_ALIGN, W_SSBO_SLOT, W_RESTART, W_INDIRECT, W_FAULT_SKIP, W_FAULT_SKIP2, W_SKIP_VS, W_SKIP_FS, W_SKIP_CS, W_RESET, W_GEOMETRY, W_LIST_RESTART, W_COUNT };

static void warn_once(int key, const char *fmt, ...) {
    static volatile int32_t seen[W_COUNT];
    if (__atomic_exchange_n(&seen[key], 1, __ATOMIC_RELAXED)) return;
    char msg[256];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(msg, sizeof msg, fmt, ap);
    va_end(ap);
    rt_log("vk: %s (logged once)", msg);
}

static void *grow(void *p, int *cap, size_t elem) {
    *cap = *cap ? *cap * 2 : 8;
    p = realloc(p, elem * (size_t)*cap);
    if (!p) rt_fatal("vk: out of memory");
    return p;
}

// ---- resources of one command buffer, freed by its completion callback

typedef struct { VkBuffer buf; VmaAllocation alloc; uint8_t *map; uint64_t size, used; } Chunk;
typedef struct {
    VkImage image;
    VkFormat format;
    VkImageViewType type;
    uint32_t aspect, level0, levels, layer0, layers, swz;
} ViewKey;
_Static_assert(sizeof(ViewKey) == 40, "ViewKey is hashed as bytes: no padding");
typedef VkGpuWrite Range;   // note_written: buf the one the GPU wrote, or none
typedef struct {
    Chunk *chunks;
    int nchunks, cchunks;
    VkDescriptorPool *pools;
    int npools, cpools;
    Range *written;
    int nwritten, cwritten;
    uint32_t *written_slot;              // note_written: open-addressed index of written, entry = index + 1, 0 empty
    uint32_t written_slots;              // a power of two
} CbRes;

// ---- the draw context

typedef struct { int n; uint64_t list[16]; } SkipList;   // DKB_SKIP_VS, DKB_SKIP_FS (skip_listed); n -1: not read yet
// A texture binding of bind_resources whose descriptors are filled under one texture lock after the others.
typedef struct { const GfxShaderRes *r; VkDescSlot *o; int st, img; uint32_t cnt; } TexPend;

// Contents of B.ds_last: the set's packed descriptors (VkDescSlot), which with its layout determine every write. A draw
// whose allocated set would hold the same reuses the set instead of allocating and writing one (a per-draw
// cost). psig: the same for the last push per set number; a push equal to it under the same layout is not recorded
// again (the descriptors stay bound across pipeline binds of that layout).
#define DS_SIG_BYTES (MAX_DESC * sizeof(VkDescSlot))

// DKB_BIND_STATS: which input of bind_sig's header differs from the previous draw's, one counter per field, plus why
// the body compare ran. A field that differs on most draws names what forces the rebuild that DKB_BIND_SKIP cannot
// skip.
enum {
    BSF_INFO, BSF_PROG, BSF_SERIAL, BSF_POOLS, BSF_TEXGEN, BSF_SAMPGEN, BSF_MEMGEN, BSF_FBL, BSF_SUPPORT, BSF_C0,
    BSF_UBO, BSF_N
};

// The inputs of the last graphics bind_resources (bind_sig) and what its build counted for the traffic census, which a
// skipped build counts again. RS_BYTES bounds the bound-slot bytes a pipeline reads (RsList): per binding at most one
// c0 storage table, otherwise one bound range or handle per descriptor.
#define RS_BYTES (MAX_BINDINGS * sizeof(((VkExec *)0)->ssbo[0]) + MAX_DESC * sizeof(p_bind_buf))
typedef struct { int cls, use; uint64_t bytes; } RsCount;

// The bound-slot bytes of VkExec a pipeline's descriptors read, as ranges merged where they touch, built once per
// pipeline info: c0's storage table, the uniform and storage ranges of the bound slots and the texture and image
// handles. sup and c0: the support inputs and the base instance count too. p: storage buffers whose address the shader
// loads from a user uniform block; the address read from the block counts too. ok 0: never skipped (too many
// descriptors or such buffers).
#define RS_PTRS 4
typedef struct { uint32_t off, len; } RsRange;
typedef struct { int st; const GfxShaderRes *res; } RsPtr;
// Pre-decoded per-binding metadata of VkPipeInfo, stored in the tail of RsList's single allocation so free(l) frees it.
typedef struct { int8_t st, ssbo_slot; uint8_t ssbo_ubo, tex_kind; } RsBind;
typedef struct {
    uint32_t n, bytes, lo[2], hi[2], d0[2], nd, n_sets;
    uint8_t sup, c0, ok, np, need_w, has_img, ndyn[2];
    uint16_t dyn_d[2][VK_DYN_UBO_MAX];
    RsPtr p[RS_PTRS];
    const RsBind *binds;
    RsRange r[];
} RsList;

// (program, stage, answers) -> shader, 4-way set-associative, most recently used first. A miss costs a SHA-256 of the
// whole shader code (gfx_shader.c req_init), slow on CPUs without SHA instructions: a field frame looks up ~3000 and
// the 2048-slot direct-mapped table this replaced missed 3% of them on conflicts.
#define SHADER_SETS 2048
#define SHADER_WAYS 4
typedef struct { uint64_t serial; int stage; int used; GfxShaderAnswers a; const GfxShader *s; } ShaderEnt;

// Which shader of a program serves each NVN stage, its code length and its NVN 2 origin, per program serial (new at
// every nvnProgramSetShaders): the scan reads two words of every stage's control block, cold guest cache lines, and
// nvn2_origin locks a mutex and searches a hash map several times a draw. Direct-mapped; a collision only scans again.
// With DKB_DESC_STAGE_ORIGIN off it uses the first 512 entries and keeps no origin: nvn2_origin runs at every ask.
#define STAGEM_N 2048

// The slots of (program, stage, GS input topology) whose types its translation reads (gfx_shader_slot_mask), learned from its first
// shader; ~0u while unknown. The types of other slots select the same shader, so answers_for leaves them zero instead
// of looking up all 64 handles. Direct-mapped by serial and stage; a collision only relearns.
#define SLOTM_N 4096

enum { DP_PASS, DP_SHADER, DP_PIPE, DP_STATE, DP_SIG, DP_UBO, DP_SSBO, DP_TEX, DP_SETS, DP_FEEDBACK, DP_VB, DP_TAIL,
       DP_OPS, DP_N };

// The recent pipelines a context found, by shader pair (DrawCtx PM): a draw whose state is one of them takes its
// pipeline without vk_pipeline.c's lock, which every lookup holds (graphics). The slices of a pass look up at once:
// with six replay threads a sliced draw spent 500 ns in the pipeline section against 134 with two.
#define PM_SETS 32
#define PM_WAYS 4

// DKB_DRAW_MERGE (vk_exec_draw_merge): at most MERGE_MAX draws go into one instanced draw. Their c4 blocks of
// MERGE_BLOCK bytes fill 64 KiB, all the shaders' c4 array (vec4[4096]) can index; a device whose maxUniformBufferRange
// is smaller takes fewer. A run of fewer than MERGE_MIN is replayed draw by draw: the instanced pipeline and the copy
// would cost about what the draws they spare do.
#define MERGE_MAX 256
#define MERGE_MIN 8
#define MERGE_BLOCK 256

// The inline uniform updates of the submission being replayed, newest last (a ring of UPD_N). op_update_ub writes them
// into the buffer's GPU copy; guest memory gets them only from the write-back when the submission ends. The terrain
// rewrites its pointer block this way before every draw, all at one address, so ubo_ptr reads the latest update that
// covers the pointer, else memory. Payloads stay in the recorded command buffer for the whole replay.
#define UPD_N 4096
typedef struct {
    uint64_t fence;                      // the submission the entries belong to
    uint32_t n;                          // updates noted in it
    struct { uint64_t lo, hi; const uint8_t *data; } u[UPD_N];
} UpdList;

// The image and the levels [l0, l1) and layers [a0, a1) a texture's view covers.
typedef struct { VkImage image; uint32_t l0, l1, a0, a1; } SubRange;

// The subresource a texture handle samples, per handle, kept while its slot resolves the same (slot_still): a draw's
// texture bindings change the whole-scan memo below, but the handles they bind were mostly looked up before, in this
// pass or an earlier one. Direct-mapped.
#define FM_N 8192

// Sampled-texture descriptors per (handle, resource type, separate), kept while nothing they derive from changed: the
// slot's resolution and texture entry (slot_still) and the samplers (vk_sampler_gen); the layout is set again on every
// hit from the images in the feedback layout (in_fbl of the image kept with it). The first binding of a slot in a submission (vk_texture_epoch) still makes the slot lookup
// for its storage check; a re-upload writes the same image, so the descriptor stays. Draws bind the same textures
// thousands of times a frame (15,000 lookups a frame in the monsters fight); a hit skips the slot lookup, the view key
// with its hash probe and the sampler lookup. Storage images, which note their binding per submission, are
// not kept. Direct-mapped; texture lock held. DKB_TEX_MEMO=0 turns it off; =check computes every hit again and stops
// on a difference.
#define TD_N 8192

#define DIG_MAX 8192   // vk_exec.c PAR_RUN_MAX
#define DIG_RES 9      // the words of a digest that describe descriptors

// The previous draw's shaders, kept while its program, bound pipeline state, the vertex and fragment stages' first 32
// texture and image handles and every slot's resolution (vk_texture_slots_gen, read unlocked: a registration racing
// with it is ordered after this draw, as answers_for's own check would order it) stay the same: answers_for reads
// nothing else, so shader_for would return the same shaders. About 65% of field draws repeat them
// (DKB_BIND_STATS). DKB_SHADER_MEMO=0 turns it off; =check looks the shaders up on every hit too, and every slot's
// texture type in answers_for, and stops on a difference.
// tex_serial (bumped by every texture and image bind) equal to the key's means the handles were not rebound since
// they were compared, so the 1 KiB compare is skipped; a rebind to the same handles still matches by the compare.
typedef struct {
    const prog_t *prog;
    uint64_t serial;
    uint32_t gen, tex_serial, pipe_serial;
    uint64_t tex[3][32], img[3][32];
    uint8_t geometry_input;
    VkPipeState pipe;
} MemoKey;

// Depth twins (twin_prepare): the twins the replay thread keeps, and those a sliced pass's slices sample, by value:
// the replay thread may copy twins for later passes, or replace one (its image then goes after the submission, which
// holds this pass), while they record. One snapshot per update snapshot (VK_EXEC_UPD_SNAPS), reused as those are.
#define TWINS 8
typedef struct TwinSnap {
    int n;
    struct { VkImage src; uint32_t w, h, layers; VkFormat fmt; VkImageView view[2]; } t[TWINS];
} TwinSnap;

typedef struct DrawCtx {
    // NVN 2 compute parameter layout of the program being dispatched (gfx_shader_c0_layout), NULL for NVN 1: read by
    // c0_fill, set by the dispatch ops around bind_resources like c0_dim.
    const Nvn2C0Layout *c0_lay;
    CbRes *cur;
    uint64_t cur_fence;
    struct { uint32_t n[2], pn[2]; uint8_t sig[2][DS_SIG_BYTES], psig[2][DS_SIG_BYTES]; } DS;
    nvn_hmap rs_lists;                // VkPipeInfo pointer -> RsList, until shutdown
    const VkPipeInfo *rs_last;        // the last lookup
    const RsList *rs_last_l;
    uint64_t bind_gen;            // bumped by every bind op that writes ex->prog, ubo, ssbo, tex or img
    ShaderEnt shader_tab[SHADER_SETS][SHADER_WAYS];
    struct {
        uint64_t serial;
        int8_t idx[6];
        uint8_t has_origin, ngs_state, vs_fault;
        uint32_t len[6];
        uint64_t origin[6];
    } stagem[STAGEM_N];
    int32_t stagem_last;
    // Texture and image types of a stage's first 32 slots, each kept with the handle and the generation and slot token it
    // was looked up under: a slot is looked up again, a hash probe, only when the handle changed or its slot may resolve
    // otherwise (slot_still).
    struct { uint64_t context, tex[32], img[32], ttok[32], itok[32]; uint32_t tgen[32], igen[32]; uint8_t tt[32], it[32]; } AC[6];
    struct { uint64_t serial; int st; uint32_t m; } slotm[SLOTM_N];
    struct { uint64_t context, h, tok; uint32_t gen; SubRange r; } FM[FM_N];
    // Per-stage feedback_scan memos (0 vertex, 1 fragment, 2 geometry) so native GS draws do not thrash one slot.
    // fb_memo, TW_MEMO and tw_cmp key by GfxShader pointer: the shaders gfx_shader_get returns live for the process
    // (vk_pipeline.c), and gfx_shader_drop_memory, the only free, is the shader probes', which replay no draws.
    struct { const VkExec *ex; const GfxShader *sh; uint64_t desc; uint32_t tser, pass, sg, mask; } fb_memo[3];
    // twin_prepare memo and per-shader compare-sampler presence cache (64-entry direct-mapped).
    struct { int valid; const VkExec *ex; const GfxShader *vs, *fs; uint64_t desc; uint32_t tser, pass, sg; int twv_n; } TW_MEMO;
    struct { const GfxShader *sh; int8_t has; } tw_cmp[64];
    struct { int on, valid, has_fs, has_gs; MemoKey k; const GfxShader *vs, *fs, *gs; } SM;
    // The pipeline memo (draw_impl): the last draw's state and pipeline, and the recent ones by shader pair (PM_SETS
    // sets of PM_WAYS, replaced in turn).
    struct {
        int on, valid;
        uint32_t pipe_serial;
        VkPipeState s;
        const VkPipeInfo *info;
        struct { VkPipeState s; const VkPipeInfo *info; } way[PM_SETS][PM_WAYS];
        uint8_t next[PM_SETS];
    } PM;
    struct {
        int on, active;
        uint64_t t, ticks[DP_N], draws, ops, win_tk, win_ns, op_n[OP_COUNT_], op_tk[OP_COUNT_];
        uint64_t last[DP_N], cont[DP_N], cont_n;   // the last draw's sections; those of draws that continue a merge run
    } DP;
    // DKB_DRAW_MERGE (vk_exec_draw_merge): the run of n draws being recorded as one instanced draw. want: the draw
    // being prepared may take the stages that read c4 at instance * 256 bytes (merge_pick); took: it did, and
    // ubo_info binds c4 of stage k (0 vertex, 1 fragment) from c4[k], the run's blocks copied one after the other.
    struct {
        int want, took, n;
        uint64_t addr[2][MERGE_MAX];
        uint32_t size[2][MERGE_MAX];
        VkDescriptorBufferInfo c4[2];
    } MR;
    uint32_t c0_dim[3], c0_binst;   // the dispatch size and base instance of the draw or dispatch being bound
    uint32_t ssbo_serial[6];          // bumped per stage by OP_BIND_SSBO, for c0_info's fast graphics check
    const GfxShader *native_gs_vs, *native_gs_fs;   // the draw's stages, set before its geometry lookup
    // State of the command buffer being recorded that the Vulkan command buffer itself holds.
    struct {
        VkPipeline pipe[2];                  // bound per bind point: 0 graphics, 1 compute
        VkPipeState st;                      // the state vk_pipeline_set_dynamic last recorded
        int st_valid, st_is_pm;              // st_is_pm: B.st equals current PM.s (cleared when either changes)
        VkBuffer vb[17];                     // vertex buffers last bound
        VkDeviceSize vo[17], vsz[17], vstr[17];
        int vcls[17];                        // their pool class and pool record, for the census
        void *vpool[17];
        NVNbufferRange vin[16];              // the ranges they were resolved from, under vk_mem_gen vgen
        uint64_t vgen;
        int vb_valid;
        uint16_t vb_dirty, vstr_dirty, vcls_mask, vpool_mask;
        VkBuffer ib;                         // index buffer last bound (bind_ib), valid while ib_valid
        VkDeviceSize ib_off;
        VkIndexType ib_type;
        int ib_valid;
        uint8_t support[SUPPORT_BYTES];      // last support buffer and where it lives
        float sup_in[3];                     // the gfx_support_fill arguments it was filled from
        VkBuffer sup_buf;
        VkDeviceSize sup_off;
        int sup_valid;
        uint8_t c0[4][VK_C0_BYTES];          // last c0 bank per stage (vertex, fragment, compute, geometry) and where it lives
        VkBuffer c0_buf[4];
        VkDeviceSize c0_off[4];
        int c0_valid[4];
        uint32_t c0_sser[4];                 // ssbo_serial when c0[k] was last checked
        struct { p_bind_buf ssbo[16], ubo[16]; uint32_t dim[3], binst; Nvn2C0Layout lay; uint8_t has_lay;
                 uint32_t roots[NVN2_ROOT_TABLES][NVN2_ROOT_WORDS]; } c0_in[4];   // what c0_fill read for c0[k]
        VkPipelineLayout ds_layout;          // graphics layout the sets below were last pushed or bound with
        VkDescriptorSet ds_bound[2];         // allocated set bound per set number (0: none or pushed since)
        VkDescriptorSet ds_last[2];          // last allocated and written set per set number, contents in DS
        VkDescriptorSetLayout ds_last_layout[2];
        int ds_pushed[2];                    // set number holds the push of DS.psig under ds_layout
        uint32_t ds_dyn[2][VK_DYN_UBO_MAX];  // dynamic offsets ds_bound[s] was bound with (DKB_DYN_UBO)
        uint32_t ds_ndyn[2];
        int res_valid;                       // the graphics sets bound hold what the inputs in RS give (bind_resources)
        float jit[2];                        // the DLSS jitter the recorded viewport carries (vk_dlss_jitter)
    } B;
    // DKB_BIND_STATS counters (bind_stats).
    struct {
        int on;
        uint64_t draws, bind[2], desc[2], push, push_skip, set_new, set_reuse, ac_miss, same_prog, same_all, bind_skip;
    } BS;
    struct {
        int on;                              // DKB_BIND_SKIP: 1 skip (default), 2 check, 0 off
        uint32_t hn;                         // words of h the last signature filled; 0: none
        uint64_t h[32];                      // generations, descriptor tables, feedback images, support inputs, base instance
        const VkPipeInfo *info;              // the pipeline whose RsList ranges body holds, as of bind op generation gen
        uint64_t gen;
        uint8_t body[RS_BYTES];
        int rec;                             // a graphics build is running: count_use records, scratch copies mark volatile
        int volatile_;                       // the build copied guest bytes into transient memory: a rebuild differs
        RsCount cnt[2 * VK_MCLS_N], pcnt[2 * VK_MCLS_N];
        int ncnt, pncnt, cnt_over;
        int cmds;                            // check mode: pushes, binds and set writes the build recorded
        uint32_t ckn;                        // check mode: the last build's packed descriptors (bytes in ck)
        uint8_t ck[DS_SIG_BYTES];
        uint32_t ckdn;                       // check mode: the dynamic offsets of the last build's sets (ck holds only bases)
        uint32_t ckdyn[2 * VK_DYN_UBO_MAX];
    } RS;
    struct {
        uint64_t context, h, tok;
        uint32_t gen, epoch, sgen;
        uint16_t type;
        uint8_t separate, valid;
        VkImage image;
        VkDescriptorImageInfo out;
    } TD[TD_N];
    const uint32_t (*c0_push)[NVN2_ROOT_WORDS];
    uint64_t pools_created, pools_taken;   // pools created, and pools a command buffer took (spare or new)
    struct {
        uint64_t n, hdr, body, forced, field[BSF_N], pipe_chg, gen_chg, cls[7];   // cls[]: which bound state differed first
    } BSF;
    UpdList UPD;
    const UpdList *updv;                     // what upd_read reads when set: a slice's pass's snapshot (vk_exec_draw_slice_view)
    const struct TwinSnap *twv;              // a slice's: the depth twins copied before its pass began (vk_exec_draw_twins_snap)
    struct {
        int on;
        uint32_t n;                        // draws closed
        int rec;                           // VkExec.recorded at the last one
        uint64_t res[DIG_RES];             // the descriptors of the last build (bind_resources)
        uint64_t now[VK_EXEC_DIG_W], d[DIG_MAX][VK_EXEC_DIG_W];   // the draw being digested (not "cur", the CbRes macro)
    } DIG;
    uint64_t descriptor_serial;
    VkExecFrame *frame;                  // the frame counters this thread's draws add to: vk_exec_frame or helper_frame
    VkExecFrame helper_frame;            // a helper's, added to vk_exec_frame when the replay thread takes its part
    uint8_t geometry_input;              // normalized actual draw primitive; zero outside opt-in GS
    int twin_dispatch;                   // op_dispatch*: the resources being bound are a dispatch's (helpers bind only
                                         // draws, which take no twin)
    // bind_resources: the descriptor writes, packed descriptors, texel buffer views and pending texture bindings of
    // the build in progress.
    VkWriteDescriptorSet bind_w[MAX_BINDINGS];
    VkDescSlot bind_d[MAX_DESC];
    VkBufferView bind_bv[MAX_DESC];
    TexPend bind_tp[MAX_BINDINGS];
    // descriptor_state: the descriptor tables, mappings and slot generation the descriptor serial was last bumped for.
    struct { const VkExec *ex; dpool_ref tex, samp; uint64_t pool_gen; uint32_t slots_gen; int keep; } desc_last;
    SkipList skip_vs, skip_fs, skip_cs;
    uint64_t wait_frame, wait_left_ns;   // prepare_draw: the frame the full-screen wait budget belongs to, what is left
    struct { int on, filtered; uint64_t filter; unsigned records; } GCL;   // geometry_context_log; on -1: not read yet
    // token_of: slot tokens by texture id, with the pool, slot generation and pool generation they were read under.
    struct { uint64_t pool, mg, tok; uint32_t id, sg; VkSlotStamp st; } tk[TK_N];
    // twin_prepare: textures found to need no depth twin, by texture id, with the token they resolved under.
    struct { uint64_t pool, tok; uint32_t id; } tw[64];
    int slice;                           // a slice thread's context (vk_exec_draw_slice_ctx)
    // The texture descriptors the context's last graphics build wrote into bind_d, and what they derive from
    // (tex_repeat): the pipeline (so the same bindings sit at the same places), the sampled handles, the descriptor
    // context and the generations tex_info keys its memo on, the pass and the attachments in the feedback layout,
    // which set the image layout. info NULL: none kept.
    struct {
        const VkPipeInfo *info;
        uint64_t serial, pass, h[MAX_DESC];
        uint32_t gen, ep, sg, nh, tex_serial;
        int nfbl;
        VkImage fbl[9];
    } TR;
} DrawCtx;

// The replay thread's draw context (VkExec.draw of vk_exec.c's state, and DC_OF of this copy); each helper has its
// own (helper_ctx below). It starts as zeros and vk_exec_draw_main sets the members that do not, so that it stays out
// of the exe's initialized data (an initializer would put all of its megabytes there).
#ifndef VK_EXEC_DRAW_HELPER
static DrawCtx draw_main;
#endif

static void c0_lay_set(VkExec *ex, const GfxShader *cs) {
    DrawCtx *const dc = DC_OF(ex);
    dc->c0_lay = gfx_shader_c0_layout(cs);
    dc->c0_push = ex->push[1];
}



// Descriptor pools and full-size transient chunks go back to these lists when their command buffer completes, instead
// of being destroyed and created again for the next one: each creation is a driver memory allocation (on Windows an
// allocation, a map and a paging-fence wait on the CPU), about ten of them per frame inside the replay.
// A pool holds 1024 sets, so 16 spares keep the driver memory they pin (about 150 MB with 64) small.
// Every thread that records slices of parallel passes takes pools of its own for each submission, so the spares grow by 8
// a recording thread (vk_exec_draw_slices_begin), up to SPARE_POOLS_MAX: with six threads and 16 spares the workers
// created pools in the frame, a profile put 17% of their time in kernel calls under vkAllocateDescriptorSets.
#define SPARE_POOLS 16
#define SPARE_POOLS_MAX 64
#define SPARE_CHUNKS 16
DRAW_SHARED PlatMutex spare_lock DRAW_SHARED_INIT(PLAT_MUTEX_INIT);
DRAW_SHARED VkDescriptorPool spare_pool[SPARE_POOLS_MAX];
DRAW_SHARED int spare_pools DRAW_SHARED_INIT(SPARE_POOLS);   // the spares kept (spare_lock)
DRAW_SHARED Chunk spare_chunk[SPARE_CHUNKS];
DRAW_SHARED int nspare_pool, nspare_chunk;


// The switches of the descriptor memo work. Off is bananza's earlier behaviour, and "ab" turns one on in the B blocks
// only (DKB_AB), so its gain is measured inside one run. Each one is safe to flip between draws: what it remembers is
// checked or reset whichever way it was last set. def is the default ("0" or "1").
static int knob_on(int *mode, const char *name, const char *def) {
    if (*mode < 0) *mode = rt_knob(name, def);
    return RT_KNOB_ON(*mode);
}
// DKB_DESC_C0_SERIAL: a graphics stage's c0 is reused while no storage buffer of the stage was bound (ssbo_serial).
static int c0_serial_on(void) {
    static int mode = -1;
    return knob_on(&mode, "DESC_C0_SERIAL", "1");
}
// DKB_DESC_TD_HASH (on by default): the texture descriptor memo hashes the resource type into its index. With it and
// DKB_DESC_SAMP_GEN off, 29% of the slice threads' texture lookups on Canyon Layer missed the memo and took the
// texture lock (56% of the misses for a sampler generation moved by texture registrations, 40% for an entry taken by
// another handle or type); with both on, 16%, and the replay took 10.5 ms a frame instead of 11.0 (four runs each,
// interleaved; Hilltop did not change).
static int td_hash_on(void) {
    static int mode = -1;
    return knob_on(&mode, "DESC_TD_HASH", "1");
}
// DKB_TEX_CHECK_SHARE (on by default): a slice thread's descriptor memo hit skips the texture lock for a slot's first
// binding in a submission when another thread already made the slot's storage check (tex_info_hit). On Canyon Layer,
// with DKB_DESC_SAMP_GEN and DKB_DESC_TD_HASH on, 55% of those first bindings found the check made, the slice
// lookups that took the lock fell from 15% to 9%, and the replay took 10.5 ms a frame instead of 10.8 (two rounds of
// four interleaved runs each, one run of each round left out for a busy machine).
static int tex_check_share_on(void) {
    static int mode = -1;
    return knob_on(&mode, "TEX_CHECK_SHARE", "1");
}
// DKB_DESC_STAGE_ORIGIN: the stage memo keeps each shader's NVN 2 origin and has 2048 entries instead of 512.
static int stage_origin_on(void) {
    static int mode = -1;
    return knob_on(&mode, "DESC_STAGE_ORIGIN", "1");
}
// DKB_DYN_KEEP (on by default): a pipeline bind keeps B.st, so a draw records only the dynamic states that differ
// from the last one set. Off forgets B.st at every graphics pipeline bind and records every state again, as before.
static int dyn_keep_on(void) {
    static int mode = -1;
    return knob_on(&mode, "DYN_KEEP", "1");
}
// DKB_DRAW_FAST (on by default; ab alternates in DKB_AB blocks): fast draw replay path — partial command-buffer state
// reset, pipe_serial shader/pipeline memo fast paths, cached stage/GS/fault metadata, memoized feedback_scan and
// twin_prepare, precomputed RsList descriptor metadata, in-place graphics c0 update, and fast draw-merge handling.
DRAW_SHARED int draw_fast_mode_val DRAW_SHARED_INIT(-1);
static inline int draw_fast_on(void) {
    int m = __atomic_load_n(&draw_fast_mode_val, __ATOMIC_ACQUIRE);
    if (m < 0) {
        m = rt_knob("DRAW_FAST", "1");
        __atomic_store_n(&draw_fast_mode_val, m, __ATOMIC_RELEASE);
    }
    return RT_KNOB_ON(m);
}

// Inline 8-byte aligned compare/copy helpers for small/medium descriptor and signature buffers to avoid ucrtbase.dll
// calls in the hot draw loop.
static inline int mem_eq_fast(const void *a, const void *b, size_t n) {
    if (((uintptr_t)a | (uintptr_t)b | n) & 7) return !memcmp(a, b, n);
    const uint64_t *p = a, *q = b;
    size_t nw = n >> 3;
    for (size_t i = 0; i < nw; i++)
        if (p[i] != q[i]) return 0;
    return 1;
}

static inline void mem_cp_fast(void *dst, const void *src, size_t n) {
    if (((uintptr_t)dst | (uintptr_t)src | n) & 7) {
        memcpy(dst, src, n);
        return;
    }
    uint64_t *d = dst;
    const uint64_t *s = src;
    size_t nw = n >> 3;
    for (size_t i = 0; i < nw; i++) d[i] = s[i];
}


static const char *const BSF_NAME[BSF_N] = {
    "pipeline", "program", "program serial", "pool tables", "texture generation", "sampler generation",
    "memory/snapshot generation", "framebuffers", "support", "base instance", "uniform pointers"};
static const char *const RS_CLS_NAME[7] = {"storage table", "uniform ranges", "texture handles", "image handles",
                                           "pushes", "push set", "other"};


static void cb_done(void *arg) {   // completion thread
    CbRes *r = arg;
    VkCtx *c = vk_ctx();
    vk_gpu_written_many(r->written, r->nwritten);
    for (int i = 0; i < r->npools; i++) {
        vkResetDescriptorPool(c->device, r->pools[i], 0);
        plat_mutex_lock(&spare_lock);
        int kept = nspare_pool < spare_pools;
        if (kept) spare_pool[nspare_pool++] = r->pools[i];
        plat_mutex_unlock(&spare_lock);
        if (!kept) vkDestroyDescriptorPool(c->device, r->pools[i], NULL);
    }
    for (int i = 0; i < r->nchunks; i++) {
        plat_mutex_lock(&spare_lock);
        int kept = r->chunks[i].size == CHUNK_BYTES && nspare_chunk < SPARE_CHUNKS;
        if (kept) spare_chunk[nspare_chunk++] = r->chunks[i];
        plat_mutex_unlock(&spare_lock);
        if (!kept) vmaDestroyBuffer(c->vma, r->chunks[i].buf, r->chunks[i].alloc);
    }
    free(r->written), free(r->written_slot), free(r->pools), free(r->chunks), free(r);
}

static inline void reset_cb_state(DrawCtx *dc) {
    if (!draw_fast_on()) {
        memset(&dc->B, 0, sizeof dc->B);
        return;
    }
    // Every large payload buffer in dc->B (c0[4], c0_in[4], support, st, vb/vo/vsz/vstr/vin, ib, ds_dyn) is guarded by
    // its validity flag or bound handle; clearing only the flags avoids a ~23 KiB memset at every slice and split.
    dc->B.pipe[0] = dc->B.pipe[1] = VK_NULL_HANDLE;
    dc->B.st_valid = 0, dc->B.st_is_pm = 0;
    dc->B.vb_valid = 0, dc->B.vb_dirty = 0, dc->B.vstr_dirty = 0;
    dc->B.ib_valid = 0;
    dc->B.sup_valid = 0;
    dc->B.c0_valid[0] = dc->B.c0_valid[1] = dc->B.c0_valid[2] = dc->B.c0_valid[3] = 0;
    dc->B.ds_layout = VK_NULL_HANDLE;
    dc->B.ds_bound[0] = dc->B.ds_bound[1] = VK_NULL_HANDLE;
    dc->B.ds_last[0] = dc->B.ds_last[1] = VK_NULL_HANDLE;
    dc->B.ds_last_layout[0] = dc->B.ds_last_layout[1] = VK_NULL_HANDLE;
    dc->B.ds_pushed[0] = dc->B.ds_pushed[1] = 0;
    dc->B.ds_ndyn[0] = dc->B.ds_ndyn[1] = 0;
    dc->B.res_valid = 0;
    dc->B.jit[0] = dc->B.jit[1] = 0;
}

void vk_exec_draw_new_cb(VkExec *ex) {
    if (ON_HELPER(ex)) {
        vk_exec_draw_h_new_cb(ex);
        return;
    }
    reset_cb_state(DC_OF(ex));
}

static CbRes *cb_res(VkExec *ex) {
    DrawCtx *const dc = DC_OF(ex);
    if (dc->cur && dc->cur_fence == ex->fence) return dc->cur;
    dc->cur = calloc(1, sizeof *dc->cur);
    if (!dc->cur) rt_fatal("vk: out of memory");
    dc->cur_fence = ex->fence;
    reset_cb_state(dc);
    vk_completion_add(ex->fence, cb_done, dc->cur);
    return dc->cur;
}

static uint8_t *scratch(VkExec *ex, uint64_t size, VkBuffer *buf, VkDeviceSize *off) {
    CbRes *r = cb_res(ex);
    size = (size + 255) & ~255ull;
    Chunk *c = r->nchunks ? &r->chunks[r->nchunks - 1] : NULL;
    if (!c || c->used + size > c->size) {
        if (r->nchunks == r->cchunks) r->chunks = grow(r->chunks, &r->cchunks, sizeof *r->chunks);
        c = &r->chunks[r->nchunks];
        uint64_t n = size > CHUNK_BYTES ? size : CHUNK_BYTES;
        int reused = 0;
        if (n == CHUNK_BYTES) {
            plat_mutex_lock(&spare_lock);
            if (nspare_chunk) *c = spare_chunk[--nspare_chunk], reused = 1;
            plat_mutex_unlock(&spare_lock);
        }
        if (reused) {
            c->used = 0;
            r->nchunks++;
            *buf = c->buf;
            *off = 0;
            c->used = size;
            return c->map;
        }
        VkBufferCreateInfo bi = {.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = n,
                                 .usage = VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                                          VK_BUFFER_USAGE_VERTEX_BUFFER_BIT | VK_BUFFER_USAGE_INDEX_BUFFER_BIT |
                                          VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT};
        VmaAllocationCreateInfo ai = {.usage = VMA_MEMORY_USAGE_AUTO_PREFER_HOST,
                                      .flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT};
        VmaAllocationInfo info;
        VkResult res = vmaCreateBuffer(vk_ctx()->vma, &bi, &ai, &c->buf, &c->alloc, &info);
        if (res != VK_SUCCESS) rt_fatal("vk: transient buffer of %llu bytes failed (%d)", (unsigned long long)n, (int)res);
        c->map = info.pMappedData, c->size = n, c->used = 0;
        r->nchunks++;
    }
    *buf = c->buf;
    *off = c->used;
    uint8_t *p = c->map + c->used;
    c->used += size;
    return p;
}

static uint32_t written_hash(uint64_t addr, uint64_t size) {
    size &= ~VK_WB_LAZY;
    uint64_t h = (addr ^ size * 0xc2b2ae3d27d4eb4full) * 0x9e3779b97f4a7c15ull;
    return (uint32_t)(h >> 32);
}

// Each distinct range once per command buffer, in first-write order. A scene with thousands of written ranges and tens
// of thousands of draws binding them spent most of the replay searching this list, so the search goes through a table.
// VK_WB_LAZY is not part of the range's key: one non-lazy write makes the merged range non-lazy.
// buf is the buffer the GPU writes the range through (a pool's VRAM mirror or its imported buffer, vk_memory.c
// vk_gpu_written_into); a range written through two keeps none.
static void note_written(VkExec *ex, uint64_t addr, uint64_t size, VkBuffer buf) {
    DrawCtx *const dc = DC_OF(ex);
    if (IS_HELPER(dc) && vk_spec_fail(VK_SPEC_WRITE)) return;   // the order of GPU writes is the replay thread's to keep
    CbRes *r = cb_res(ex);
    if ((uint32_t)r->nwritten * 2 >= r->written_slots) {
        uint32_t slots = r->written_slots ? r->written_slots * 2 : 256;
        uint32_t *table = calloc(slots, sizeof *table);
        if (!table) rt_fatal("vk: out of memory");
        for (int i = 0; i < r->nwritten; i++) {
            uint32_t at = written_hash(r->written[i].addr, r->written[i].size) & (slots - 1);
            while (table[at]) at = (at + 1) & (slots - 1);
            table[at] = (uint32_t)i + 1;
        }
        free(r->written_slot);
        r->written_slot = table, r->written_slots = slots;
    }
    uint32_t mask = r->written_slots - 1, at = written_hash(addr, size) & mask;
    for (; r->written_slot[at]; at = (at + 1) & mask) {
        Range *w = &r->written[r->written_slot[at] - 1];
        if (w->addr == addr && (w->size & ~VK_WB_LAZY) == (size & ~VK_WB_LAZY)) {
            w->size &= size | ~VK_WB_LAZY;
            if (w->buf != buf) w->buf = VK_NULL_HANDLE;
            return;
        }
    }
    if (r->nwritten == r->cwritten) r->written = grow(r->written, &r->cwritten, sizeof *r->written);
    r->written[r->nwritten++] = (Range){addr, size, buf};
    r->written_slot[at] = (uint32_t)r->nwritten;
    vk_mem_gpu_pending(addr, size & ~VK_WB_LAZY);   // the flag travels in the list only
}

// Batched note_written for nr disjoint runs [runs[i][0], runs[i][1]) written through buf: reserves both arrays once so
// an indirect reset of thousands of records does not rehash written_slot six times per reset.
static void note_written_many(VkExec *ex, const uint64_t (*runs)[2], uint32_t nr, VkBuffer buf) {
    DrawCtx *const dc = DC_OF(ex);
    if (!nr || (IS_HELPER(dc) && vk_spec_fail(VK_SPEC_WRITE))) return;
    CbRes *r = cb_res(ex);
    int total = r->nwritten + (int)nr;
    if (total > r->cwritten) {
        int want = r->cwritten ? r->cwritten : 64;
        while (want < total) want *= 2;
        Range *p = realloc(r->written, (size_t)want * sizeof *p);
        if (!p) rt_fatal("vk: out of memory");
        r->written = p, r->cwritten = want;
    }
    uint32_t need = (uint32_t)total * 2u + 1u;
    if (need > r->written_slots) {
        uint32_t slots = r->written_slots ? r->written_slots * 2 : 256;
        while (slots < need) slots *= 2;
        uint32_t *table = calloc(slots, sizeof *table);
        if (!table) rt_fatal("vk: out of memory");
        uint32_t mask = slots - 1;
        for (int i = 0; i < r->nwritten; i++) {
            uint32_t at = written_hash(r->written[i].addr, r->written[i].size) & mask;
            while (table[at]) at = (at + 1) & mask;
            table[at] = (uint32_t)i + 1;
        }
        free(r->written_slot);
        r->written_slot = table, r->written_slots = slots;
    }
    uint32_t mask = r->written_slots - 1;
    uint32_t *table = r->written_slot;
    const int shadow = vk_mem_shadow_on();
    if (!r->nwritten) {
        for (uint32_t i = 0; i < nr; i++) {
            uint64_t addr = runs[i][0], size = runs[i][1] - addr;
            if (!size) continue;
            uint32_t at = written_hash(addr, size) & mask;
            while (table[at]) at = (at + 1) & mask;
            r->written[r->nwritten++] = (Range){addr, size, buf};
            table[at] = (uint32_t)r->nwritten;
            if (shadow) vk_mem_gpu_pending(addr, size);
        }
        return;
    }
    for (uint32_t i = 0; i < nr; i++) {
        uint64_t addr = runs[i][0], size = runs[i][1] - addr;
        if (!size) continue;
        uint32_t at = written_hash(addr, size) & mask;
        int found = 0;
        for (; table[at]; at = (at + 1) & mask) {
            Range *w = &r->written[table[at] - 1];
            if (w->addr == addr && (w->size & ~VK_WB_LAZY) == size) {
                w->size &= ~VK_WB_LAZY;
                if (w->buf != buf) w->buf = VK_NULL_HANDLE;
                found = 1;
                break;
            }
        }
        if (found) continue;
        r->written[r->nwritten++] = (Range){addr, size, buf};
        table[at] = (uint32_t)r->nwritten;
        if (shadow) vk_mem_gpu_pending(addr, size);
    }
}

#ifndef VK_EXEC_DRAW_HELPER
// Compute pipeline for disjoint NVN 2 indirect-record resets (runtime/shaders/indirect_reset.comp): one dispatch per
// target buffer instead of thousands of 20-byte vkCmdCopyBuffer regions.
static struct {
    int tried;
    PFN_vkCmdPushDescriptorSetKHR push;
    VkDescriptorSetLayout set;
    VkPipelineLayout layout;
    VkPipeline pipeline;
} reset_pipe;

static int reset_pipe_init(VkCtx *c) {
    if (reset_pipe.tried) return reset_pipe.pipeline != VK_NULL_HANDLE;
    reset_pipe.tried = 1;
    reset_pipe.push = vk_pipeline_push_fn();
    if (!reset_pipe.push) return 0;
    VkDescriptorSetLayoutBinding bindings[2] = {
        {0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL},
        {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL},
    };
    VkDescriptorSetLayoutCreateInfo set = {.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
                                           .flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR,
                                           .bindingCount = 2, .pBindings = bindings};
    if (vkCreateDescriptorSetLayout(c->device, &set, NULL, &reset_pipe.set) != VK_SUCCESS) return 0;
    VkPushConstantRange push = {VK_SHADER_STAGE_COMPUTE_BIT, 0, 2 * sizeof(uint32_t)};
    VkPipelineLayoutCreateInfo layout = {.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
                                         .setLayoutCount = 1, .pSetLayouts = &reset_pipe.set,
                                         .pushConstantRangeCount = 1, .pPushConstantRanges = &push};
    if (vkCreatePipelineLayout(c->device, &layout, NULL, &reset_pipe.layout) != VK_SUCCESS) return 0;
    VkShaderModule shader;
    VkShaderModuleCreateInfo module = {.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
                                       .codeSize = sizeof indirect_reset_spv, .pCode = indirect_reset_spv};
    if (vkCreateShaderModule(c->device, &module, NULL, &shader) != VK_SUCCESS) return 0;
    VkComputePipelineCreateInfo pipe = {
        .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
        .stage = {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = VK_SHADER_STAGE_COMPUTE_BIT,
                  .module = shader, .pName = "main"},
        .layout = reset_pipe.layout
    };
    VkResult result = vkCreateComputePipelines(c->device, VK_NULL_HANDLE, 1, &pipe, NULL, &reset_pipe.pipeline);
    vkDestroyShaderModule(c->device, shader, NULL);
    return result == VK_SUCCESS;
}

static void reset_pipe_destroy(VkCtx *c) {
    if (reset_pipe.pipeline) vkDestroyPipeline(c->device, reset_pipe.pipeline, NULL);
    if (reset_pipe.layout) vkDestroyPipelineLayout(c->device, reset_pipe.layout, NULL);
    if (reset_pipe.set) vkDestroyDescriptorSetLayout(c->device, reset_pipe.set, NULL);
    memset(&reset_pipe, 0, sizeof reset_pipe);
}

// The compute dispatch is on by default only on NVIDIA, the one vendor it was measured on; DKB_RESET_FAST=1 turns it on
// elsewhere (0 turns the whole fast path off, vk_exec_reset_indirect), as DKB_SPARSE_MIRROR_COPY does for its dispatch.
static int reset_pipe_dispatch(VkExec *ex, VkBuffer dst, const uint64_t *offs, uint32_t n) {
    if (n < 64) return 0;
    VkCtx *c = vk_ctx();
    static int vendor_on = -1;
    if (vendor_on < 0) {
        const char *e = cfg_get("DKB_RESET_FAST");
        vendor_on = e && *e ? strcmp(e, "0") != 0 : c->props.vendorID == 0x10de;
    }
    if (!vendor_on) return 0;
    if (!reset_pipe_init(c)) return 0;
    uint32_t groups = (n + 63u) / 64u;
    if (groups > c->props.limits.maxComputeWorkGroupCount[0]) return 0;
    uint64_t align = c->props.limits.minStorageBufferOffsetAlignment;
    if (align < 4) align = 4;
    if (align > 256) return 0;   // scratch() guarantees 256-byte alignment
    uint64_t max_range = c->props.limits.maxStorageBufferRange;
    uint64_t off_bytes = (uint64_t)n * sizeof(uint32_t);
    if (off_bytes > max_range) return 0;
    // Require strictly increasing, 4-byte-aligned, non-overlapping destination offsets so threads never race even on
    // aliased virtual-pool mappings.
    for (uint32_t i = 0; i < n; i++) {
        if ((offs[i] & 3u) != 0) return 0;
        if (i && offs[i] < offs[i - 1] + NVN_INDIRECT_RESET_RECORD_BYTES) return 0;
    }
    uint64_t base_off = offs[0] - (offs[0] % align);
    uint64_t range = (offs[n - 1] + NVN_INDIRECT_RESET_RECORD_BYTES) - base_off;
    if (range > max_range) return 0;
    VkBuffer off_buf;
    VkDeviceSize off_pos;
    uint32_t *words = (uint32_t *)scratch(ex, off_bytes, &off_buf, &off_pos);
    for (uint32_t i = 0; i < n; i++) words[i] = (uint32_t)((offs[i] - base_off) >> 2);
    CbRes *resources = cb_res(ex);
    Chunk *chunk = &resources->chunks[resources->nchunks - 1];
    if (vmaFlushAllocation(c->vma, chunk->alloc, off_pos, off_bytes) != VK_SUCCESS)
        rt_fatal("vk: flushing indirect-reset offsets failed");
    VkDescriptorBufferInfo infos[2] = {{dst, base_off, range}, {off_buf, off_pos, off_bytes}};
    VkWriteDescriptorSet writes[2] = {
        {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 0, .descriptorCount = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &infos[0]},
        {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 1, .descriptorCount = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &infos[1]},
    };
    uint32_t params[2] = {0u, n};
    vkCmdBindPipeline(ex->cb, VK_PIPELINE_BIND_POINT_COMPUTE, reset_pipe.pipeline);
    DC_OF(ex)->B.pipe[1] = VK_NULL_HANDLE;
    rec_push(reset_pipe.push, ex->cb, VK_PIPELINE_BIND_POINT_COMPUTE, reset_pipe.layout, 0, 2, writes);
    vkCmdPushConstants(ex->cb, reset_pipe.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof params, params);
    vkCmdDispatch(ex->cb, groups, 1, 1);
    ex->recorded += 4;
    return 1;
}
#else
static int reset_pipe_dispatch(VkExec *ex, VkBuffer dst, const uint64_t *offs, uint32_t n) {
    (void)ex, (void)dst, (void)offs, (void)n;
    return 0;
}
#endif

typedef struct { uint64_t gen, lo, hi; } ResetMapCtx;

static int reset_mapped(void *context, uint64_t addr, uint32_t size) {
    (void)context;
    VkMemSpan span;
    return vk_mem_resolve(addr, size, &span);
}

static int reset_mapped_fast(void *context, uint64_t addr, uint32_t size) {
    ResetMapCtx *ctx = context;
    uint64_t g = vk_mem_gen();   // pool_gen alone misses a mirror change
    if (ctx->lo < ctx->hi && g == ctx->gen && addr >= ctx->lo && addr + size <= ctx->hi) return 1;
    VkMemSpan span;
    uint64_t lo = 0, hi = 0, base = 0;
    if (!vk_mem_resolve_range(addr, size, &span, &lo, &hi, &base)) return 0;
    if (lo < hi && vk_mem_gen() == g) ctx->gen = g, ctx->lo = lo, ctx->hi = hi;
    else ctx->lo = ctx->hi = 0;
    return 1;
}

#define U64_LESS(x, y) (*(x) < *(y))
MSORT_DEFINE(sort_u64, uint64_t, U64_LESS)   // without a call per comparison (msort.h)

// Whether two nonnull targets share a byte (duplicates included). Their copies then need a barrier between them to
// keep the input order; disjoint targets can all be copied after one barrier.
static int reset_targets_overlap(const uint64_t *pointers, uint32_t count) {
    uint64_t *sorted = malloc((size_t)count * sizeof *sorted);
    if (!sorted) rt_fatal("vk: out of memory checking indirect-reset targets");
    uint32_t n = 0;
    for (uint32_t i = 0; i < count; i++)
        if (pointers[i]) sorted[n++] = pointers[i];
    static uint64_t *sbuf;   // the replaying thread's
    static size_t scap;
    sort_u64(sorted, n, &sbuf, &scap);
    int overlap = 0;
    for (uint32_t i = 1; i < n && !overlap; i++) overlap = sorted[i] - sorted[i - 1] < NVN_INDIRECT_RESET_RECORD_BYTES;
    free(sorted);
    return overlap;
}

// Whether a GPU write this command buffer recorded (note_written) overlaps [addr, addr + size).
static int written_overlaps(VkExec *ex, uint64_t addr, uint64_t size) {
    const CbRes *r = cb_res(ex);
    for (int i = 0; i < r->nwritten; i++)
        if (r->written[i].addr < addr + size && addr < r->written[i].addr + (r->written[i].size & ~VK_WB_LAZY))
            return 1;
    return 0;
}

// DKB_RESET_BATCH: the nonnull targets in address order (*out, the replaying thread's buffer, *n of them), and whether
// two share a byte, as reset_targets_overlap answers. msort returns at once on a list already in order.
static int reset_sort(const uint64_t *pointers, uint32_t count, uint64_t **out, uint32_t *n) {
    static uint64_t *sorted, *sbuf;   // the replaying thread's
    static size_t cap, scap;
    if (cap < count) {
        free(sorted);
        cap = count;
        if (!(sorted = malloc(cap * sizeof *sorted))) rt_fatal("vk: out of memory checking indirect-reset targets");
    }
    uint32_t m = 0;
    for (uint32_t i = 0; i < count; i++)
        if (pointers[i]) sorted[m++] = pointers[i];
    sort_u64(sorted, m, &sbuf, &scap);
    int overlap = 0;
    for (uint32_t i = 1; i < m && !overlap; i++) overlap = sorted[i] - sorted[i - 1] < NVN_INDIRECT_RESET_RECORD_BYTES;
    *out = sorted, *n = m;
    return overlap;
}

// DKB_RESET_FAST: O(n) sorted check + 11-bit LSD radix sort on (addr - lo) >> 2 (nvn_indirect_reset_targets already
// verified 4-byte alignment of every nonnull target), falling back to sort_u64 when the address span exceeds 32 GiB.
static int reset_sort_fast(const uint64_t *pointers, uint32_t count, uint64_t **out, uint32_t *n) {
    static uint64_t *sorted, *sbuf;   // the replaying thread's
    static size_t cap, scap;
    if (cap < count) {
        free(sorted);
        cap = count;
        if (!(sorted = malloc(cap * sizeof *sorted))) rt_fatal("vk: out of memory checking indirect-reset targets");
    }
    uint32_t m = 0;
    uint64_t lo = UINT64_MAX, hi = 0, prev = 0;
    int unsorted = 0;
    for (uint32_t i = 0; i < count; i++) {
        uint64_t a = pointers[i];
        if (!a) continue;
        if (m && a < prev) unsorted = 1;
        prev = a;
        if (a < lo) lo = a;
        if (a > hi) hi = a;
        sorted[m++] = a;
    }
    if (unsorted && m >= 2) {
        uint64_t span = (hi - lo) >> 2;
        if (m >= 64 && !(span >> 33)) {
            if (scap < m) {
                uint64_t *t = realloc(sbuf, (size_t)m * sizeof *t);
                if (!t) rt_fatal("vk: out of memory sorting indirect-reset targets");
                sbuf = t, scap = m;
            }
            int passes = span < (1u << 11) ? 1 : span < (1u << 22) ? 2 : 3;
            uint64_t *src = sorted, *dst = sbuf;
            for (int pass = 0; pass < passes; pass++) {
                int shift = pass * 11;
                uint32_t cnt[2048] = {0};
                for (uint32_t i = 0; i < m; i++) cnt[((src[i] - lo) >> 2) >> shift & 2047]++;
                uint32_t sum = 0;
                for (uint32_t k = 0; k < 2048; k++) {
                    uint32_t c = cnt[k];
                    cnt[k] = sum, sum += c;
                }
                for (uint32_t i = 0; i < m; i++) dst[cnt[((src[i] - lo) >> 2) >> shift & 2047]++] = src[i];
                uint64_t *t = src;
                src = dst, dst = t;
            }
            if (src != sorted) memcpy(sorted, src, (size_t)m * sizeof *sorted);
        } else {
            sort_u64(sorted, m, &sbuf, &scap);
        }
    }
    int overlap = 0;
    for (uint32_t i = 1; i < m && !overlap; i++) overlap = sorted[i] - sorted[i - 1] < NVN_INDIRECT_RESET_RECORD_BYTES;
    *out = sorted, *n = m;
    return overlap;
}

static void reset_group_flush(VkExec *ex, void *pool, VkBuffer buf, int cls, const uint64_t *offs, uint32_t ng,
                              const uint64_t (*runs)[2], uint32_t nr, uint64_t bytes, VkBuffer *src_buf,
                              VkDeviceSize *src_off, uint64_t *n_dispatched) {
    DrawCtx *const dc = DC_OF(ex);
    const uint64_t rec = NVN_INDIRECT_RESET_RECORD_BYTES;
    if (reset_pipe_dispatch(ex, buf, offs, ng)) {
        (*n_dispatched) += ng;
    } else {
        if (!*src_buf) {
            static const uint32_t record[5] = {0, 1, 0, 0, 0};
            memcpy(scratch(ex, sizeof record, src_buf, src_off), record, sizeof record);
            CbRes *resources = cb_res(ex);
            Chunk *chunk = &resources->chunks[resources->nchunks - 1];
            if (vmaFlushAllocation(vk_ctx()->vma, chunk->alloc, *src_off, sizeof record) != VK_SUCCESS)
                rt_fatal("vk: flushing indirect-reset values failed");
        }
        VkBufferCopy regions[128];
        uint32_t nregions = 0;
        for (uint32_t i = 0; i < ng; i++) {
            if (nregions && (nregions == sizeof regions / sizeof regions[0] ||
                             offs[i] < regions[nregions - 1].dstOffset + rec)) {
                vkCmdCopyBuffer(ex->cb, *src_buf, buf, nregions, regions);
                ex->recorded++;
                nregions = 0;
            }
            regions[nregions++] = (VkBufferCopy){*src_off, offs[i], rec};
        }
        if (nregions) {
            vkCmdCopyBuffer(ex->cb, *src_buf, buf, nregions, regions);
            ex->recorded++;
        }
    }
    vk_mem_count(cls, VK_MUSE_GPU_WRITE, bytes);
    vk_mem_gpu_wrote_many(pool, buf, runs, nr);
    note_written_many(ex, runs, nr, buf);
}

// The bookkeeping of the records the reset just copied, sorted and disjoint: once per run of records that touch end
// to start, with the run's span, instead of once per record. A run covers exactly the bytes its records do, so the
// mirror's write-back (vk_mem_gpu_wrote), the written ranges of the command buffer (note_written) and the uniform
// snapshot's GPU writes (vk_usnap_drop_many, one lock for the reset) name the same bytes as before; only the census
// counts a run once. A run that does not lie in its first record's pool and buffer is noted record by record. With as
// many runs as records, what is saved is the copy commands (vk_exec_reset_indirect) and the snapshot's cost per
// record: the reset takes drop_lock once, where record by record each record took it (DKB_USNAP_DROP_LOCAL=0) or, by
// default, went into the thread's own list and took the lock only when a uniform copy covered it; each record is then
// resolved a second time here. With DKB_TRACE=perf the log says every 3600 resets how many records and runs a reset
// had.
static void reset_batch(VkExec *ex, const uint64_t *sorted, uint32_t n) {
    DrawCtx *const dc = DC_OF(ex);   // for vk_mem_count
    const uint64_t rec = NVN_INDIRECT_RESET_RECORD_BYTES;
    static uint64_t (*runs)[2];   // the replaying thread's
    static uint32_t cruns;
    static uint64_t n_resets, n_records, n_runs;
    if (cruns < n) {
        free(runs);
        cruns = n;
        if (!(runs = malloc(sizeof *runs * cruns))) rt_fatal("vk: out of memory noting indirect-reset writes");
    }
    uint32_t nr = 0;
    for (uint32_t i = 0, j; i < n; i = j) {
        if (!sorted[i]) {   // a target the copies skipped (vk_exec_reset_indirect): nothing written
            j = i + 1;
            continue;
        }
        uint64_t lo = sorted[i], hi = lo + rec;
        for (j = i + 1; j < n && sorted[j] == hi; j++) hi += rec;
        // The run's first record resolves as its copy did. A run of more records is noted with that span only when
        // the whole run resolves to the same pool and buffer: were pools ever to nest, the run could resolve to an
        // outer pool than its records do, and the bookkeeping would name a buffer the copies did not write.
        VkMemSpan span, whole;
        if (!vk_mem_resolve(lo, rec, &span)) rt_fatal("vk: an indirect-reset mapping changed during replay");
        if (j == i + 1 ||
            (vk_mem_resolve(lo, hi - lo, &whole) && whole.pool == span.pool && whole.buffer == span.buffer)) {
            VK_MEM_USE(span);
            vk_mem_gpu_wrote(&span, hi - lo);
            vk_mem_count(span.cls, VK_MUSE_GPU_WRITE, hi - lo);
            note_written(ex, lo, hi - lo, span.buffer);
        } else {
            for (uint32_t k = i; k < j; k++) {
                if (!vk_mem_resolve(sorted[k], rec, &span)) rt_fatal("vk: an indirect-reset mapping changed during replay");
                VK_MEM_USE(span);
                vk_mem_gpu_wrote(&span, rec);
                vk_mem_count(span.cls, VK_MUSE_GPU_WRITE, rec);
                note_written(ex, sorted[k], rec, span.buffer);
            }
        }
        runs[nr][0] = lo, runs[nr][1] = hi, nr++;
    }
    vk_usnap_drop_many((const uint64_t (*)[2])runs, nr);
    n_records += n, n_runs += nr;
    if ((rt_trace & RT_TRACE_PERF) && ++n_resets >= 3600) {
        rt_log("vk: indirect resets: %.1f records in %.1f runs of adjacent records a reset (DKB_RESET_BATCH)",
               (double)n_records / (double)n_resets, (double)n_runs / (double)n_resets);
        n_resets = n_records = n_runs = 0;
    }
}

// The pointer list may have been written earlier in this submission. Read its GPU-visible contents after submitting
// that prefix, then validate every target before recording a write. Null pointers have no record to reset.
//
// DKB_RESET_CPU_LIST (default 1) reads the list from guest memory instead (guest addresses are host addresses) when
// no GPU write can still land on it (below). vk_exec_read_buffer submits the replay so far and waits for
// the GPU: 1 to 6 ms of the replay thread per frame on Hill, whose list has about 5,455 entries. 2 reads both, logs
// how many guest copies differ from the GPU's every 300 lists, and uses the GPU's; 0 always reads through the GPU.
int vk_exec_reset_indirect(VkExec *ex, uint64_t list_addr, uint32_t descriptor_bytes, int64_t first, int64_t count) {
    DrawCtx *const dc = DC_OF(ex);
    if (IS_HELPER(dc) && vk_spec_fail(VK_SPEC_WRITE)) return 0;   // reads a buffer back and rewrites it: both need the earlier parts
    if (IN_SLICE(dc)) return vk_exec_par_hazard(), 0;   // its barriers and reads are the primary's (sliced passes)
    NvnIndirectResetList list;
    if (!nvn_indirect_reset_list(list_addr, descriptor_bytes, first, count, &list)) return 0;
    static int fast_mode = -1;
    const int fast = knob_on(&fast_mode, "RESET_FAST", "1");
    static uint64_t *ptrs_buf;
    static uint32_t ptrs_cap;
    uint64_t *pointers;
    if (fast) {
        if (ptrs_cap < list.count) {
            uint64_t *p = realloc(ptrs_buf, list.bytes);
            if (!p) rt_fatal("vk: out of memory reading an indirect-reset pointer list");
            ptrs_buf = p, ptrs_cap = list.count;
        }
        pointers = ptrs_buf;
    } else {
        pointers = malloc(list.bytes);
        if (!pointers) rt_fatal("vk: out of memory reading an indirect-reset pointer list");
    }
    static int cpu_list = -1;
    if (cpu_list < 0) cpu_list = cfg_int("DKB_RESET_CPU_LIST");
    VkMemSpan list_span;
    // Guest memory holds the list only when the host can read it (not the GPU window, and a host pool rather than a
    // device-local one, whose GPU writes land only in VRAM) and no GPU write can still land
    // there: none recorded in this command buffer (note_written), none noted with a fence not done yet (copies, fills,
    // reports and stores of this or an earlier submission, vk_usnap_gpu_writing), and no page kept in a VRAM mirror
    // (vk_mem_kept_overlaps), whose bytes never reach guest memory. The uniform snapshot trusts guest memory on the
    // same terms (vk_usnap.c vk_usnap_begin).
    const int guest_ok = cpu_list && !nvn_gpu_only(list.begin) && vk_mem_resolve(list.begin, list.bytes, &list_span) &&
                         !list_span.alloc && list_span.pool && list_span.avail >= list.bytes &&
                         (list_span.cls == VK_MCLS_HOST_CACHED || list_span.cls == VK_MCLS_HOST_UNC) &&
                         !written_overlaps(ex, list.begin, list.bytes) && !vk_usnap_gpu_writing(list.begin, list.bytes) &&
                         !vk_mem_kept_overlaps(list.begin, list.bytes);
    int have = 0;
    if (guest_ok && cpu_list == 1) {
        memcpy(pointers, (const void *)(uintptr_t)list.begin, list.bytes);
        have = 1;
    } else if (guest_ok && cpu_list == 2) {
        static uint64_t n_cmp, n_diff;
        uint64_t *guest = malloc(list.bytes);
        if (!guest) rt_fatal("vk: out of memory comparing an indirect-reset pointer list");
        memcpy(guest, (const void *)(uintptr_t)list.begin, list.bytes);
        have = vk_exec_read_buffer(ex, list.begin, list.bytes, pointers);
        n_cmp++, n_diff += have && memcmp(guest, pointers, list.bytes) != 0;
        if (n_cmp % 300 == 0)
            rt_log("vk: indirect-reset list: %llu of %llu guest copies differ from the GPU's (%u entries)",
                   (unsigned long long)n_diff, (unsigned long long)n_cmp, list.count);
        free(guest);
        if (!have) { if (!fast) free(pointers); return 0; }
    }
    ResetMapCtx rmctx = {0};
    if ((!have && !vk_exec_read_buffer(ex, list.begin, list.bytes, pointers)) ||
        !nvn_indirect_reset_targets(&list, pointers, fast ? reset_mapped_fast : reset_mapped, fast ? &rmctx : NULL)) {
        if (!fast) free(pointers);
        return 0;
    }
    // DKB_RESET_BATCH (on by default; 0 as before; ab alternates with the A/B blocks): disjoint targets are copied in
    // address order, so the copies into one buffer share commands of up to 128 regions, and their bookkeeping is done
    // once per run of adjacent records (reset_batch) instead of once per record.
    static int batch_mode = -1;
    uint32_t nsorted = 0;
    uint64_t *sorted = NULL;
    int ordered;
    if (knob_on(&batch_mode, "RESET_BATCH", "1"))
        ordered = fast ? reset_sort_fast(pointers, list.count, &sorted, &nsorted)
                       : reset_sort(pointers, list.count, &sorted, &nsorted);
    else ordered = reset_targets_overlap(pointers, list.count);
    int batch = sorted && !ordered;   // overlapping targets keep their input order, one barrier apart, as before
    if (batch && fast) {
        const uint64_t rec = NVN_INDIRECT_RESET_RECORD_BYTES;
        static uint64_t *g_offs;
        static uint64_t (*runs)[2];
        static uint32_t g_cap;
        static uint64_t n_resets, n_records, n_runs, n_dispatched;
        if (g_cap < nsorted) {
            uint64_t *o = realloc(g_offs, (size_t)nsorted * sizeof *o);
            uint64_t (*r)[2] = o ? realloc(runs, (size_t)nsorted * sizeof *r) : NULL;
            if (!o || !r) rt_fatal("vk: out of memory batching indirect-reset writes");
            g_offs = o, runs = r, g_cap = nsorted;
        }
        vk_exec_barrier(ex);   // the reset writes follow every earlier access to the records
        uint64_t c_gen = 0, c_lo = 0, c_hi = 0, c_base = 0;
        VkMemSpan c_span = {0};
        int c_valid = 0, unbacked = 0;
        void *g_pool = NULL;
        VkBuffer g_buf = VK_NULL_HANDLE, src_buf = VK_NULL_HANDLE;
        VkDeviceSize src_off = 0;
        int g_cls = 0;
        uint32_t g_n = 0, nr = 0, g_r0 = 0;
        uint64_t g_bytes = 0;
        for (uint32_t i = 0; i < nsorted; i++) {
            uint64_t addr = sorted[i];
            VkMemSpan span;
            if (c_valid && addr >= c_lo && addr + rec <= c_hi && vk_mem_gen() == c_gen) {
                span = c_span;
                span.offset = addr - c_base;
            } else {
                uint64_t lo = 0, hi = 0, base = 0, g = vk_mem_gen();
                int ok = vk_mem_resolve_range(addr, rec, &span, &lo, &hi, &base);
                if (!ok && !unbacked) rt_fatal("vk: an indirect-reset mapping changed during replay");
                if (ok) VK_MEM_USE(span);
                if (!ok || !span.buffer) {
                    unbacked = 1, c_valid = 0;
                    continue;
                }
                if (lo < hi && vk_mem_gen() == g)
                    c_gen = g, c_lo = lo, c_hi = hi, c_base = base, c_span = span, c_valid = 1;
                else c_valid = 0;
            }
            if (g_n && (span.pool != g_pool || span.buffer != g_buf || span.cls != g_cls)) {
                reset_group_flush(ex, g_pool, g_buf, g_cls, g_offs, g_n, (const uint64_t (*)[2])(runs + g_r0),
                                  nr - g_r0, g_bytes, &src_buf, &src_off, &n_dispatched);
                g_n = 0, g_bytes = 0, g_r0 = nr;
            }
            if (!g_n) g_pool = span.pool, g_buf = span.buffer, g_cls = span.cls;
            if (nr > g_r0 && runs[nr - 1][1] == addr && g_n && span.offset == g_offs[g_n - 1] + rec)
                runs[nr - 1][1] = addr + rec;
            else runs[nr][0] = addr, runs[nr][1] = addr + rec, nr++;
            g_offs[g_n++] = span.offset;
            g_bytes += rec;
        }
        if (g_n)
            reset_group_flush(ex, g_pool, g_buf, g_cls, g_offs, g_n, (const uint64_t (*)[2])(runs + g_r0),
                              nr - g_r0, g_bytes, &src_buf, &src_off, &n_dispatched);
        vk_usnap_drop_many((const uint64_t (*)[2])runs, nr);
        n_records += nsorted, n_runs += nr;
        if ((rt_trace & RT_TRACE_PERF) && ++n_resets >= 3600) {
            rt_log("vk: indirect resets: %.1f records in %.1f runs a reset (%.1f dispatched, DKB_RESET_FAST)",
                   (double)n_records / (double)n_resets, (double)n_runs / (double)n_resets,
                   (double)n_dispatched / (double)n_resets);
            n_resets = n_records = n_runs = n_dispatched = 0;
        }
        vk_exec_barrier(ex);   // subsequent shader accesses and indirect reads see every completed record
        return 1;
    }
    VkBuffer source;
    VkDeviceSize source_offset;
    static const uint32_t record[5] = {0, 1, 0, 0, 0};
    memcpy(scratch(ex, sizeof record, &source, &source_offset), record, sizeof record);
    CbRes *resources = cb_res(ex);
    Chunk *chunk = &resources->chunks[resources->nchunks - 1];
    if (vmaFlushAllocation(vk_ctx()->vma, chunk->alloc, source_offset, sizeof record) != VK_SUCCESS)
        rt_fatal("vk: flushing indirect-reset values failed");
    VkBuffer dst = VK_NULL_HANDLE;
    VkBufferCopy regions[128];
    uint32_t nregions = 0;
    vk_exec_barrier(ex);   // the copies follow every earlier access to the records
    int unbacked = 0;   // a staged pool was left unbacked by a use below
    for (uint32_t i = 0, n = batch ? nsorted : list.count; i < n; i++) {
        uint64_t addr = batch ? sorted[i] : pointers[i];
        if (!addr) continue;
        VkMemSpan span;
        // A staged pool left unbacked at a use (vk.h VK_MEM_USE): its records are not reset, nor noted by
        // reset_batch, whose resolve of them would now fail; neither do the later targets in that pool, which no
        // longer resolve. The other targets' records still are: a list with a target that was unbacked already is
        // refused whole by the check above, before any copy is recorded.
        int ok = vk_mem_resolve(addr, sizeof record, &span);
        if (!ok && !unbacked) rt_fatal("vk: an indirect-reset mapping changed during replay");
        // Commit first-use imports to their mirror before choosing the destination. A later indirect bind must
        // read this same backing rather than create a mirror from the old contents.
        if (ok) VK_MEM_USE(span);
        if (!ok || !span.buffer) {
            unbacked = 1;
            if (batch) sorted[i] = 0;
            continue;
        }
        if (ordered) vk_exec_barrier(ex);   // preserves the input order of duplicate or overlapping target ranges
        VkBufferCopy copy = {source_offset, span.offset, sizeof record};
        if (!ordered) {
            // Do not reorder overlapping targets (disjoint ones may go in any order: the bytes end the same). Within
            // one command the destination ranges must be disjoint, including when different guest addresses resolve
            // to the same Vulkan buffer.
            if (nregions && (dst != span.buffer || nregions == sizeof regions / sizeof regions[0] ||
                span.offset < regions[nregions - 1].dstOffset + sizeof record)) {
                vkCmdCopyBuffer(ex->cb, source, dst, nregions, regions);
                ex->recorded++;
                nregions = 0;
            }
            dst = span.buffer;
            regions[nregions++] = copy;
        } else {
            vkCmdCopyBuffer(ex->cb, source, span.buffer, 1, &copy);
            ex->recorded++;
        }
        if (batch) continue;   // reset_batch notes the writes below
        vk_mem_gpu_wrote(&span, sizeof record);
        vk_usnap_drop(addr, sizeof record);
        vk_mem_count(span.cls, VK_MUSE_GPU_WRITE, sizeof record);
        note_written(ex, addr, sizeof record, span.buffer);
    }
    if (nregions) {
        vkCmdCopyBuffer(ex->cb, source, dst, nregions, regions);
        ex->recorded++;
    }
    if (batch) reset_batch(ex, sorted, nsorted);
    if (!fast) free(pointers);
    vk_exec_barrier(ex);   // subsequent shader accesses and indirect reads see every completed record
    return 1;
}

// ---- stand-ins for what a binding names but the game did not bind (zeros, a 1x1 image, the default sampler)

enum { DV_1D, DV_1D_ARRAY, DV_2D, DV_2D_ARRAY, DV_3D, DV_CUBE, DV_CUBE_ARRAY, DV_2D_MS, DV_2D_MS_ARRAY, DV_COUNT };

typedef struct {
    int ready;
    VkBuffer zbuf;
    VmaAllocation zalloc;
    VkBufferView zview;
    VkBuffer qbuf;   // the index list of QUAD_MAX quads from vertex 0: {0,1,2,0,2,3} + 4i, shared by every quad draw
    VmaAllocation qalloc;
    VkSampler samp, samp_shadow;
    struct { VkImage image; VmaAllocation alloc; VkImageView view, sview; } img[DV_COUNT];
} Standins;
DRAW_SHARED Standins standins;

static const struct { VkImageType t; VkImageViewType vt; uint32_t layers; VkSampleCountFlagBits s; VkImageCreateFlags f; } dinfo[DV_COUNT] = {
    {VK_IMAGE_TYPE_1D, VK_IMAGE_VIEW_TYPE_1D, 1, VK_SAMPLE_COUNT_1_BIT, 0},
    {VK_IMAGE_TYPE_1D, VK_IMAGE_VIEW_TYPE_1D_ARRAY, 1, VK_SAMPLE_COUNT_1_BIT, 0},
    {VK_IMAGE_TYPE_2D, VK_IMAGE_VIEW_TYPE_2D, 1, VK_SAMPLE_COUNT_1_BIT, 0},
    {VK_IMAGE_TYPE_2D, VK_IMAGE_VIEW_TYPE_2D_ARRAY, 1, VK_SAMPLE_COUNT_1_BIT, 0},
    {VK_IMAGE_TYPE_3D, VK_IMAGE_VIEW_TYPE_3D, 1, VK_SAMPLE_COUNT_1_BIT, 0},
    {VK_IMAGE_TYPE_2D, VK_IMAGE_VIEW_TYPE_CUBE, 6, VK_SAMPLE_COUNT_1_BIT, VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT},
    {VK_IMAGE_TYPE_2D, VK_IMAGE_VIEW_TYPE_CUBE_ARRAY, 6, VK_SAMPLE_COUNT_1_BIT, VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT},
    {VK_IMAGE_TYPE_2D, VK_IMAGE_VIEW_TYPE_2D, 1, VK_SAMPLE_COUNT_4_BIT, 0},
    {VK_IMAGE_TYPE_2D, VK_IMAGE_VIEW_TYPE_2D_ARRAY, 1, VK_SAMPLE_COUNT_4_BIT, 0}};

// A 1x1 stand-in image of view type dinfo[i] in `fmt`, moved to GENERAL by the upload batch (which reaches the queue before
// the submission that uses it). *sview is the view a storage descriptor takes (a cube becomes a 2D array).
static void make_dummy(int i, VkFormat fmt, VkImage *image, VmaAllocation *alloc, VkImageView *view, VkImageView *sview) {
    VkCtx *c = vk_ctx();
    int ms = dinfo[i].s != VK_SAMPLE_COUNT_1_BIT;
    VkImageCreateInfo ii = {.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, .flags = dinfo[i].f, .imageType = dinfo[i].t,
                            .format = fmt, .extent = {1, 1, 1}, .mipLevels = 1, .arrayLayers = dinfo[i].layers,
                            .samples = dinfo[i].s, .tiling = VK_IMAGE_TILING_OPTIMAL,
                            .usage = VK_IMAGE_USAGE_SAMPLED_BIT | (ms ? 0 : VK_IMAGE_USAGE_STORAGE_BIT),
                            .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED};
    VmaAllocationCreateInfo ia = {.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE};
    if (vmaCreateImage(c->vma, &ii, &ia, image, alloc, NULL) != VK_SUCCESS) rt_fatal("vk: stand-in image %d failed", i);
    VkImageViewCreateInfo vi = {.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, .image = *image,
                                .viewType = dinfo[i].vt, .format = fmt,
                                .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, dinfo[i].layers}};
    if (vkCreateImageView(c->device, &vi, NULL, view) != VK_SUCCESS) rt_fatal("vk: stand-in view failed");
    *sview = *view;
    if (!ms && (dinfo[i].vt == VK_IMAGE_VIEW_TYPE_CUBE || dinfo[i].vt == VK_IMAGE_VIEW_TYPE_CUBE_ARRAY)) {
        vi.viewType = VK_IMAGE_VIEW_TYPE_2D_ARRAY;
        if (vkCreateImageView(c->device, &vi, NULL, sview) != VK_SUCCESS) rt_fatal("vk: stand-in view failed");
    }
    VkImageMemoryBarrier2 bar = {.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
                                 .dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                                 .dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT,
                                 .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED, .newLayout = VK_IMAGE_LAYOUT_GENERAL,
                                 .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED, .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                                 .image = *image, .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, dinfo[i].layers}};
    VkCommandBuffer cb = vk_upload_begin();
    VkDependencyInfo di = {.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .imageMemoryBarrierCount = 1, .pImageMemoryBarriers = &bar};
    vkCmdPipelineBarrier2(cb, &di);
    vk_upload_end();
}

// Storage image stand-ins in the format a shader declares (GfxShaderRes.format: Ryujinx TextureFormat order); Vulkan wants
// the view format to match the declaration. Created on first use.
static const VkFormat tex_format[40] = {
    VK_FORMAT_R8G8B8A8_UNORM, VK_FORMAT_R8_UNORM, VK_FORMAT_R8_SNORM, VK_FORMAT_R8_UINT, VK_FORMAT_R8_SINT,
    VK_FORMAT_R16_SFLOAT, VK_FORMAT_R16_UNORM, VK_FORMAT_R16_SNORM, VK_FORMAT_R16_UINT, VK_FORMAT_R16_SINT,
    VK_FORMAT_R32_SFLOAT, VK_FORMAT_R32_UINT, VK_FORMAT_R32_SINT, VK_FORMAT_R8G8_UNORM, VK_FORMAT_R8G8_SNORM,
    VK_FORMAT_R8G8_UINT, VK_FORMAT_R8G8_SINT, VK_FORMAT_R16G16_SFLOAT, VK_FORMAT_R16G16_UNORM, VK_FORMAT_R16G16_SNORM,
    VK_FORMAT_R16G16_UINT, VK_FORMAT_R16G16_SINT, VK_FORMAT_R32G32_SFLOAT, VK_FORMAT_R32G32_UINT, VK_FORMAT_R32G32_SINT,
    VK_FORMAT_R8G8B8A8_UNORM, VK_FORMAT_R8G8B8A8_SNORM, VK_FORMAT_R8G8B8A8_UINT, VK_FORMAT_R8G8B8A8_SINT,
    VK_FORMAT_R16G16B16A16_SFLOAT, VK_FORMAT_R16G16B16A16_UNORM, VK_FORMAT_R16G16B16A16_SNORM, VK_FORMAT_R16G16B16A16_UINT,
    VK_FORMAT_R16G16B16A16_SINT, VK_FORMAT_R32G32B32A32_SFLOAT, VK_FORMAT_R32G32B32A32_UINT, VK_FORMAT_R32G32B32A32_SINT,
    VK_FORMAT_A2B10G10R10_UNORM_PACK32, VK_FORMAT_A2B10G10R10_UINT_PACK32, VK_FORMAT_B10G11R11_UFLOAT_PACK32};
#ifndef VK_EXEC_DRAW_HELPER   // the storage stand-ins are this copy's
static struct { int used, di; VkFormat fmt; VkImage image; VmaAllocation alloc; VkImageView view, sview; } SD[48];
static PlatMutex sd_lock = PLAT_MUTEX_INIT;   // SD: the replay thread adds entries while the helper thread looks them up

// The storage stand-in of view type dinfo[di] in fmt; VK_NULL_HANDLE when the table is full or, with create 0 (the
// helper thread, which makes none), when there is none yet.
VkImageView vk_exec_draw_storage_standin(int di, VkFormat fmt, int create) {
    VkImageView v = VK_NULL_HANDLE;
    plat_mutex_lock(&sd_lock);
    for (int i = 0; i < 48; i++) {
        if (!SD[i].used) {
            if (!create) break;
            make_dummy(di, fmt, &SD[i].image, &SD[i].alloc, &SD[i].view, &SD[i].sview);
            SD[i].used = 1, SD[i].di = di, SD[i].fmt = fmt;
            v = SD[i].sview;
            break;
        }
        if (SD[i].di == di && SD[i].fmt == fmt) { v = SD[i].sview; break; }
    }
    plat_mutex_unlock(&sd_lock);
    return v;
}
#endif

static VkImageView storage_dummy(const DrawCtx *dc, int di, int code) {
    VkFormat fmt = code > 0 && code < 40 ? tex_format[code] : VK_FORMAT_R8G8B8A8_UNORM;
    if (fmt == VK_FORMAT_R8G8B8A8_UNORM || dinfo[di].s != VK_SAMPLE_COUNT_1_BIT) return standins.img[di].sview;
    VkImageView v = vk_exec_draw_storage_standin(di, fmt, !IS_HELPER(dc));   // a helper makes none
    if (!v && IS_HELPER(dc)) vk_spec_fail(VK_SPEC_STANDIN);
    return v ? v : standins.img[di].sview;
}

static void dummies_init(void) {
    if (standins.ready) return;
    if (HELPER_COPY) {   // a helper makes none: vk_exec_draw_helper_begin starts it only once the replay thread has
        vk_spec_fail(VK_SPEC_STANDIN);
        return;
    }
    VkCtx *c = vk_ctx();
    VkBufferCreateInfo bi = {.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = ZERO_BYTES,
                             .usage = VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                                      VK_BUFFER_USAGE_VERTEX_BUFFER_BIT | VK_BUFFER_USAGE_INDEX_BUFFER_BIT |
                                      VK_BUFFER_USAGE_UNIFORM_TEXEL_BUFFER_BIT | VK_BUFFER_USAGE_STORAGE_TEXEL_BUFFER_BIT};
    VmaAllocationCreateInfo ai = {.usage = VMA_MEMORY_USAGE_AUTO_PREFER_HOST,
                                  .flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT};
    VmaAllocationInfo info;
    if (vmaCreateBuffer(c->vma, &bi, &ai, &standins.zbuf, &standins.zalloc, &info) != VK_SUCCESS) rt_fatal("vk: zero buffer failed");
    memset(info.pMappedData, 0, ZERO_BYTES);
    bi.size = sizeof(uint32_t) * 6 * QUAD_MAX, bi.usage = VK_BUFFER_USAGE_INDEX_BUFFER_BIT;
    if (vmaCreateBuffer(c->vma, &bi, &ai, &standins.qbuf, &standins.qalloc, &info) != VK_SUCCESS) rt_fatal("vk: quad index buffer failed");
    for (uint32_t i = 0; i < QUAD_MAX; i++)
        for (int j = 0; j < 6; j++) ((uint32_t *)info.pMappedData)[6 * i + j] = 4 * i + (uint32_t[6]){0, 1, 2, 0, 2, 3}[j];
    // Host-cached memory need not be coherent: make both host writes visible to the device (no-op when coherent).
    vmaFlushAllocation(c->vma, standins.zalloc, 0, VK_WHOLE_SIZE);
    vmaFlushAllocation(c->vma, standins.qalloc, 0, VK_WHOLE_SIZE);
    VkBufferViewCreateInfo bv = {.sType = VK_STRUCTURE_TYPE_BUFFER_VIEW_CREATE_INFO, .buffer = standins.zbuf,
                                 .format = VK_FORMAT_R32G32B32A32_SFLOAT, .range = ZERO_BYTES};
    if (vkCreateBufferView(c->device, &bv, NULL, &standins.zview) != VK_SUCCESS) rt_fatal("vk: zero buffer view failed");
    samp_par sp;
    memset(&sp, 0, sizeof sp);
    sp.lod_max = 1000.0f;
    standins.samp = vk_sampler_for(&sp);
    sp.cmp_mode = 1, sp.cmp_func = NVN_DEPTH_FUNC_ALWAYS;
    standins.samp_shadow = vk_sampler_for(&sp);

    for (int i = 0; i < DV_COUNT; i++)
        make_dummy(i, VK_FORMAT_R8G8B8A8_UNORM, &standins.img[i].image, &standins.img[i].alloc, &standins.img[i].view, &standins.img[i].sview);
    standins.ready = 1;
}

#ifndef VK_EXEC_DRAW_HELPER   // the replay thread releases every context
// What a draw context keeps from one command buffer to the next (the resource lists by pipeline, the resources of the
// command buffer it recorded last) and the recycled descriptor pools and transient chunks, which the first call
// releases. The device must be idle, with every completion run.
static void kept_release(DrawCtx *dc, VkCtx *c) {
    nvn_hm_clear(&dc->rs_lists, free);
    dc->rs_last = NULL, dc->rs_last_l = NULL;
    for (int i = 0; i < nspare_pool; i++) vkDestroyDescriptorPool(c->device, spare_pool[i], NULL);
    for (int i = 0; i < nspare_chunk; i++) vmaDestroyBuffer(c->vma, spare_chunk[i].buf, spare_chunk[i].alloc);
    nspare_pool = nspare_chunk = 0;
    dc->cur = NULL, dc->cur_fence = 0;
}

static void twins_release(VkCtx *c);
static void helpers_release(VkCtx *c);

// Releases the stand-ins, the depth twins and what every translator kept, the helper threads' included. The device
// must be idle; the game path leaves them to process exit like the pipelines.
void vk_exec_draw_shutdown(void) {
    VkCtx *c = vk_ctx();
    if (!c) return;
    twins_release(c);
    for (int i = 0; standins.ready && i < DV_COUNT; i++) {
        if (standins.img[i].sview != standins.img[i].view) vkDestroyImageView(c->device, standins.img[i].sview, NULL);
        vkDestroyImageView(c->device, standins.img[i].view, NULL);
        vmaDestroyImage(c->vma, standins.img[i].image, standins.img[i].alloc);
    }
    for (int i = 0; i < 48 && SD[i].used; i++) {
        if (SD[i].sview != SD[i].view) vkDestroyImageView(c->device, SD[i].sview, NULL);
        vkDestroyImageView(c->device, SD[i].view, NULL);
        vmaDestroyImage(c->vma, SD[i].image, SD[i].alloc);
    }
    memset(SD, 0, sizeof SD);
    kept_release(&draw_main, c);
    helpers_release(c);
    reset_pipe_destroy(c);
    vk_usnap_shutdown();
    if (standins.ready) {
        vkDestroyBufferView(c->device, standins.zview, NULL);
        vmaDestroyBuffer(c->vma, standins.zbuf, standins.zalloc);
        vmaDestroyBuffer(c->vma, standins.qbuf, standins.qalloc);
    }
    memset(&standins, 0, sizeof standins);
}
#endif

// ---- resource types

static VkImageViewType res_view_type(uint16_t t) {
    int arr = t & 0x100;
    switch (t & 0xff) {
    case 1: return arr ? VK_IMAGE_VIEW_TYPE_1D_ARRAY : VK_IMAGE_VIEW_TYPE_1D;
    case 4: return VK_IMAGE_VIEW_TYPE_3D;
    case 5: return arr ? VK_IMAGE_VIEW_TYPE_CUBE_ARRAY : VK_IMAGE_VIEW_TYPE_CUBE;
    default: return arr ? VK_IMAGE_VIEW_TYPE_2D_ARRAY : VK_IMAGE_VIEW_TYPE_2D;
    }
}

static int dummy_index(VkImageViewType vt, int ms) {
    switch (vt) {
    case VK_IMAGE_VIEW_TYPE_1D: return DV_1D;
    case VK_IMAGE_VIEW_TYPE_1D_ARRAY: return DV_1D_ARRAY;
    case VK_IMAGE_VIEW_TYPE_3D: return DV_3D;
    case VK_IMAGE_VIEW_TYPE_CUBE: return DV_CUBE;
    case VK_IMAGE_VIEW_TYPE_CUBE_ARRAY: return DV_CUBE_ARRAY;
    case VK_IMAGE_VIEW_TYPE_2D_ARRAY: return ms ? DV_2D_MS_ARRAY : DV_2D_ARRAY;
    default: return ms ? DV_2D_MS : DV_2D;
    }
}

// GFX_TEX_* of a bound texture slot (the translator's tex_type / img_type answers).
static int gfx_type_of(const VkTexImage *img, const view_t *v, int hv) {
    if (hv && v->set_target) return vk_pipeline_tex_type(v->target);
    int ms = img->samples > 1;
    switch (img->view_type) {
    case VK_IMAGE_VIEW_TYPE_1D: return GFX_TEX_1D;
    case VK_IMAGE_VIEW_TYPE_1D_ARRAY: return GFX_TEX_1D_ARRAY;
    case VK_IMAGE_VIEW_TYPE_2D_ARRAY: return ms ? GFX_TEX_2D_MS_ARRAY : GFX_TEX_2D_ARRAY;
    case VK_IMAGE_VIEW_TYPE_3D: return GFX_TEX_3D;
    case VK_IMAGE_VIEW_TYPE_CUBE: return GFX_TEX_CUBE;
    case VK_IMAGE_VIEW_TYPE_CUBE_ARRAY: return GFX_TEX_CUBE_ARRAY;
    default: return ms ? GFX_TEX_2D_MS : GFX_TEX_2D;
    }
}

static VkComponentSwizzle swz_of(uint8_t s) {
    switch (s) {
    case NVN_TEXTURE_SWIZZLE_ZERO: return VK_COMPONENT_SWIZZLE_ZERO;
    case NVN_TEXTURE_SWIZZLE_ONE: return VK_COMPONENT_SWIZZLE_ONE;
    case NVN_TEXTURE_SWIZZLE_R: return VK_COMPONENT_SWIZZLE_R;
    case NVN_TEXTURE_SWIZZLE_G: return VK_COMPONENT_SWIZZLE_G;
    case NVN_TEXTURE_SWIZZLE_B: return VK_COMPONENT_SWIZZLE_B;
    default: return VK_COMPONENT_SWIZZLE_A;
    }
}

#ifndef VK_EXEC_DRAW_HELPER   // the helper copy calls this one
// A view in STENCIL mode samples the stencil plane (TextureViewSetDepthStencilMode); otherwise depth wins. The
// translator declares every sampled image float and the shader takes the raw bits, as for integer formats (nxnative
// nvn_mtl.m).
VkImageAspectFlags vk_exec_view_aspect(const VkTexImage *img, const view_t *v, int hv) {
    if (hv && v->set_dsmode && v->dsmode == NVN_TEXTURE_DEPTH_STENCIL_MODE_STENCIL && (img->aspect & VK_IMAGE_ASPECT_STENCIL_BIT))
        return VK_IMAGE_ASPECT_STENCIL_BIT;
    return img->aspect & VK_IMAGE_ASPECT_DEPTH_BIT     ? VK_IMAGE_ASPECT_DEPTH_BIT
           : img->aspect & VK_IMAGE_ASPECT_STENCIL_BIT ? VK_IMAGE_ASPECT_STENCIL_BIT
                                                       : VK_IMAGE_ASPECT_COLOR_BIT;
}
#endif

// Image views of registered textures, kept for their image's lifetime: made per command buffer they were created again
// every frame (vkCreateImageView took about 8% of the fight replay on the 7900X). Used under the texture lock, as
// vk_exec_image_gone is (destroy_tex), which hands the views of a destroyed image to the deferred release with it.
typedef struct ViewNode { struct ViewNode *next; ViewKey k; VkImageView view; } ViewNode;
DRAW_SHARED nvn_hmap view_of;            // ViewKey -> VkImageView
DRAW_SHARED nvn_hmap views_by_image;     // VkImage -> its first ViewNode

// An image view of a registered texture for a shader resource of type `rtype` (GfxShaderRes.type); VK_NULL_HANDLE when
// the image cannot serve it (the caller binds a stand-in). Texture lock held.
static VkImageView get_view(VkExec *ex, const VkTexImage *img, const view_t *v, int hv, uint16_t rtype, int storage) {
    (void)ex;
    VkImageViewType vt = res_view_type(rtype);
    int ms = (rtype & 0x200) != 0;
    if ((img->samples > 1) != ms || (storage && ms)) return VK_NULL_HANDLE;
    if (storage && !(img->usage & VK_IMAGE_USAGE_STORAGE_BIT)) return VK_NULL_HANDLE;
    int cube = vt == VK_IMAGE_VIEW_TYPE_CUBE || vt == VK_IMAGE_VIEW_TYPE_CUBE_ARRAY;
    int ok = 0;
    switch (vt) {
    case VK_IMAGE_VIEW_TYPE_1D:
    case VK_IMAGE_VIEW_TYPE_1D_ARRAY: ok = img->type == VK_IMAGE_TYPE_1D; break;
    case VK_IMAGE_VIEW_TYPE_3D: ok = img->type == VK_IMAGE_TYPE_3D; break;
    case VK_IMAGE_VIEW_TYPE_CUBE:
    case VK_IMAGE_VIEW_TYPE_CUBE_ARRAY:
        ok = img->type == VK_IMAGE_TYPE_2D && (img->view_type == VK_IMAGE_VIEW_TYPE_CUBE || img->view_type == VK_IMAGE_VIEW_TYPE_CUBE_ARRAY);
        break;
    default: ok = img->type == VK_IMAGE_TYPE_2D; break;
    }
    if (!ok) return VK_NULL_HANDLE;
    uint32_t l0 = hv && v->set_levels ? v->base_level : 0;
    if (l0 >= img->levels) return VK_NULL_HANDLE;
    uint32_t nl = hv && v->set_levels && v->nlevels ? v->nlevels : img->levels - l0;
    if (l0 + nl > img->levels) nl = img->levels - l0;
    if (storage) nl = 1;
    uint32_t y0 = 0, ny = 1;
    if (vt != VK_IMAGE_VIEW_TYPE_3D) {
        y0 = hv && v->set_layers ? v->min_layer : 0;
        if (y0 >= img->layers) return VK_NULL_HANDLE;
        uint32_t rest = hv && v->set_layers && v->nlayers ? v->nlayers : img->layers - y0;
        if (y0 + rest > img->layers) rest = img->layers - y0;
        if (vt == VK_IMAGE_VIEW_TYPE_1D || vt == VK_IMAGE_VIEW_TYPE_2D) ny = 1;
        else if (vt == VK_IMAGE_VIEW_TYPE_CUBE) ny = 6;
        else if (vt == VK_IMAGE_VIEW_TYPE_CUBE_ARRAY) ny = rest / 6 * 6;
        else ny = rest;
        if (!ny || y0 + ny > img->layers) return VK_NULL_HANDLE;
    }
    if (storage && cube) vt = VK_IMAGE_VIEW_TYPE_2D_ARRAY;
    uint32_t aspect = vk_exec_view_aspect(img, v, hv);
    uint8_t sw[4] = {NVN_TEXTURE_SWIZZLE_R, NVN_TEXTURE_SWIZZLE_G, NVN_TEXTURE_SWIZZLE_B, NVN_TEXTURE_SWIZZLE_A};
    if (!storage) {   // MNG nvn_mtl.m tex_swizzle_sel: view selectors replace the texture's, then the format remap
        memcpy(sw, hv && v->set_swizzle ? v->swz : img->swz, 4);
        if (img->alpha_one || img->chan[0])
            for (int i = 0; i < 4; i++) {
                if (img->alpha_one && sw[i] == NVN_TEXTURE_SWIZZLE_A) sw[i] = NVN_TEXTURE_SWIZZLE_ONE;
                else if (img->chan[0] && sw[i] >= NVN_TEXTURE_SWIZZLE_R && sw[i] <= NVN_TEXTURE_SWIZZLE_A)
                    sw[i] = img->chan[sw[i] - NVN_TEXTURE_SWIZZLE_R];
            }
    }
    uint32_t swz = (uint32_t)sw[0] | (uint32_t)sw[1] << 8 | (uint32_t)sw[2] << 16 | (uint32_t)sw[3] << 24;
    ViewKey k = {img->image, img->format, vt, aspect, l0, nl, y0, ny, swz};
    if (!view_of.klen) nvn_hm_init(&view_of, sizeof(ViewKey)), nvn_hm_init(&views_by_image, sizeof(VkImage));
    VkImageView found = (VkImageView)nvn_hm_get(&view_of, &k);
    if (found) return found;
    VkImageViewCreateInfo ci = {.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, .image = img->image, .viewType = vt,
                                .format = img->format,
                                .components = {swz_of(sw[0]), swz_of(sw[1]), swz_of(sw[2]), swz_of(sw[3])},
                                .subresourceRange = {aspect, l0, nl, y0, ny}};
    VkImageViewUsageCreateInfo use = {.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_USAGE_CREATE_INFO,
                                      .usage = VK_IMAGE_USAGE_SAMPLED_BIT};
    if (img->block_views) ci.pNext = &use;   // the image's COLOR_ATTACHMENT usage is its block views' (vk_texture.c)
    VkImageView view;
    if (vkCreateImageView(vk_ctx()->device, &ci, NULL, &view) != VK_SUCCESS) return VK_NULL_HANDLE;
    ViewNode *n = malloc(sizeof *n);
    if (!n) rt_fatal("vk: out of memory");
    *n = (ViewNode){nvn_hm_get(&views_by_image, &img->image), k, view};
    nvn_hm_put(&views_by_image, &img->image, n);
    nvn_hm_put(&view_of, &k, (void *)view);
    return view;
}

#ifndef VK_EXEC_DRAW_HELPER   // the replay thread's and vk_exec.c's
// An attachment view of a registered texture, kept with its sampled views for the image's lifetime: made per command
// buffer, every render target's views were created again each frame (vkCreateImageView under vk_exec_pass_begin, 2%
// of the fight replay on the 7900X). Attachment keys carry a swizzle word no sampled key has (those hold four NVN
// selectors, each below 8). The texture lock guards the tables, as for get_view; vk_exec_pass_begin may already hold it.
VkImageView vk_exec_target_view(const VkTexImage *img, VkFormat format, VkImageViewType type, uint32_t aspect,
                                uint32_t level, uint32_t base, uint32_t layers, int blocks) {
    ViewKey k = {img->image, format, type, aspect, level, 1, base, layers, blocks ? 0xfffffffeu : 0xffffffffu};
    vk_texture_lock();
    if (!view_of.klen) nvn_hm_init(&view_of, sizeof(ViewKey)), nvn_hm_init(&views_by_image, sizeof(VkImage));
    VkImageView view = (VkImageView)nvn_hm_get(&view_of, &k);
    if (!view) {
        VkImageViewCreateInfo ci = {.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, .image = img->image,
                                    .viewType = type, .format = format, .subresourceRange = {aspect, level, 1, base, layers}};
        VkImageViewUsageCreateInfo use = {.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_USAGE_CREATE_INFO,
                                          .usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT};
        if (blocks) ci.pNext = &use;   // not the BC image's sampling and transfer usages
        // A view in another format (an sRGB target over a UNORM texture) drops the image's storage usage, which that
        // format may lack: every colour texture that allows it is made with storage usage (vk_texture.c create_tex).
        else if (format != img->format && (img->usage & VK_IMAGE_USAGE_STORAGE_BIT))
            use.usage = img->usage & ~VK_IMAGE_USAGE_STORAGE_BIT, ci.pNext = &use;
        if (vkCreateImageView(vk_ctx()->device, &ci, NULL, &view) != VK_SUCCESS)
            rt_fatal("vk: render target view (format %d) could not be created", (int)format);
        ViewNode *n = malloc(sizeof *n);
        if (!n) rt_fatal("vk: out of memory");
        *n = (ViewNode){nvn_hm_get(&views_by_image, &img->image), k, view};
        nvn_hm_put(&views_by_image, &img->image, n);
        nvn_hm_put(&view_of, &k, (void *)view);
    }
    vk_texture_unlock();
    return view;
}

void vk_exec_image_gone(VkImage image) {
    vk_exec_bc_gone(image);
    vk_dlss_image_gone(image);
    if (!views_by_image.klen) return;
    for (ViewNode *n = nvn_hm_del(&views_by_image, &image), *next; n; n = next) {
        next = n->next;
        nvn_hm_del(&view_of, &n->k);
        vk_defer_view(n->view);
        free(n);
    }
}
#endif

// ---- program to shaders

static int find_stage_scan(const prog_t *p, int nvn_stage, const uint8_t **ctl, const uint8_t **code, uint32_t *len) {
    for (uint32_t i = 0; i < p->nstage && i < 6; i++) {
        const uint8_t *c = p->sd[i].control;
        if (!c || !p->sd[i].data) continue;
        uint32_t st;
        memcpy(&st, c + 0x714, 4);
        if ((int)st != nvn_stage) continue;
        memcpy(len, c + 0x704, 4);
        *ctl = c, *code = (const uint8_t *)(uintptr_t)p->sd[i].data;
        return 1;
    }
    return 0;
}

static typeof(((DrawCtx *)0)->stagem[0]) *stagem_get(DrawCtx *dc, const prog_t *p, int memo, int want_origin) {
    uint32_t slot;
    if (memo && draw_fast_on() && dc->stagem_last >= 0 && dc->stagem[dc->stagem_last].serial == p->serial) {
        slot = (uint32_t)dc->stagem_last;
    } else {
        slot = (uint32_t)(p->serial * 0x9E3779B97F4A7C15ull >> (memo ? 53 : 55));
        if (memo) dc->stagem_last = (int32_t)slot;
    }
    typeof(dc->stagem[0]) *m = &dc->stagem[slot];
    if (m->serial != p->serial) {
        m->serial = p->serial;
        m->has_origin = 0, m->ngs_state = 0, m->vs_fault = 0;
        memset(m->idx, -1, sizeof m->idx);
        for (uint32_t i = 0; i < p->nstage && i < 6; i++) {
            const uint8_t *c = p->sd[i].control;
            if (!c || !p->sd[i].data) continue;
            uint32_t st;
            memcpy(&st, c + 0x714, 4);
            if (st < 6 && m->idx[st] < 0) m->idx[st] = (int8_t)i, memcpy(&m->len[st], c + 0x704, 4);
        }
    }
    if (memo && want_origin && !m->has_origin) {   // the origins of an entry are looked up at its first ask for one
        for (int st = 0; st < 6; st++)
            m->origin[st] = m->idx[st] < 0 ? 0 : nvn2_origin((const uint8_t *)(uintptr_t)p->sd[m->idx[st]].data);
        uint64_t vo = m->origin[NVN_STAGE_VS];
        m->vs_fault = vo == 0xba1dd1e7ae8abb33ull ? 1 : vo == 0x45e1a6f48cb7872eull ? 2
                    : vo == 0xcae0ef8e9fe9147full ? 3 : 0;
        m->has_origin = 1;
    }
    return m;
}

static int find_stage_origin(DrawCtx *dc, const prog_t *p, int nvn_stage, const uint8_t **ctl, const uint8_t **code, uint32_t *len,
                             uint64_t *origin) {
    if (!p->serial || (unsigned)nvn_stage >= 6) {
        if (!find_stage_scan(p, nvn_stage, ctl, code, len)) return 0;
        if (origin) *origin = nvn2_origin(*code);
        return 1;
    }
    int memo = stage_origin_on();
    typeof(dc->stagem[0]) *m = stagem_get(dc, p, memo, origin != NULL);
    int i = m->idx[nvn_stage];
    if (i < 0) return 0;
    *ctl = p->sd[i].control, *code = (const uint8_t *)(uintptr_t)p->sd[i].data, *len = m->len[nvn_stage];
    if (origin) *origin = memo ? m->origin[nvn_stage] : nvn2_origin(*code);
    return 1;
}

static int find_stage(DrawCtx *dc, const prog_t *p, int nvn_stage, const uint8_t **ctl, const uint8_t **code, uint32_t *len) {
    return find_stage_origin(dc, p, nvn_stage, ctl, code, len, NULL);
}

static uint64_t stage_origin(DrawCtx *dc, const prog_t *p, int nvn_stage) {
    const uint8_t *ctl, *code;
    uint32_t len;
    uint64_t o = 0;
    return p && find_stage_origin(dc, p, nvn_stage, &ctl, &code, &len, &o) ? o : 0;
}


// vk_texture_slot_token of the slot a texture or image handle names; an empty handle always resolves to nothing.
// Each context keeps the tokens while the slot and pool generations stay: a token changes only with a registration or
// an entry change, which bump vk_texture_slots_gen, or with a remapped pool (vk_mem_pool_gen: the slot lookup,
// vk_mem_descriptor_key, reads only the pool index and page tables). A profile on eight threads had 7% of the slices'
// recording, and then 4% of the submitting thread's replay, waiting for the texture lock here.
// When the slot generation moved (Bananza registers descriptors all through a frame), the token is checked again without
// the lock while its own slot was not registered again (vk_texture_slot_token_again); a later profile still had a fifth
// of the slices' time waiting for the lock in the locked read. The tokens were then kept on vk_mem_gen, which also moves
// at every submission's start and with the buffer mirrors, so every slice thread read each texture's token again under
// the lock once a submission; keyed on the pool generation, the locked read took 3.7% of the slices' recording on
// Canyon Layer instead of 4.4%. Most of the rest were collisions: with 256 entries, two texture ids sharing one sent
// a tenth of the lookups to the lock. With TK_N (2048) 1.1% go there, and the Canyon Layer replay took 10.6 ms a frame
// instead of 11.3 (three runs each, interleaved). DKB_DESC_KEEP=0 keys them on vk_mem_gen again, with the descriptor
// memos (desc_keep, descriptor_state), so that they start every submission empty as before.
static int desc_keep(void) {
    static int mode = -1;
    if (mode < 0) mode = rt_knob("DESC_KEEP", "1");
    return RT_KNOB_ON(mode);
}

static uint64_t token_of(const VkExec *ex, uint64_t h) {
    if (!h) return 1;
    DrawCtx *const dc = DC_OF(ex);
    int id = (int)(h & 0xfffff);
    uint32_t sg = vk_texture_slots_gen();
    uint64_t mg = desc_keep() ? vk_mem_pool_gen() : vk_mem_gen();
    typeof(dc->tk[0]) *k = &dc->tk[(id ^ id >> 11) & (TK_N - 1)];
    if (k->tok && k->pool == ex->tex_pool.addr && k->id == (uint32_t)id && k->mg == mg) {
        if (k->sg == sg) return k->tok;
        uint64_t t = vk_texture_slot_token_again(&k->st);
        if (t) return k->tok = t, k->sg = sg, t;
    }
    VkSlotStamp st;
    uint64_t t = vk_texture_slot_token_stamped(&ex->tex_pool, id, &st);
    *k = (typeof(*k)){ex->tex_pool.addr, mg, t, (uint32_t)id, sg, st};
    return t;
}

static void descriptor_state(VkExec *ex);

// Whether what handle h resolved to under the global generation *egen and its slot token etok (both read before that
// lookup) still holds at global generation gen: nothing at all changed since, or not its slot (the token, read only when
// the global generation moved, about every 16 draws). A token hit moves *egen to gen.
static int slot_still(const VkExec *ex, uint32_t *egen, uint64_t etok, uint64_t h, uint32_t gen) {
    if (!etok && vk_texture_view_active()) return 0;
    if (*egen == gen) return 1;
    uint64_t t = token_of(ex, h);
    if (!t || t != etok) return 0;
    *egen = gen;
    return 1;
}
static int shader_memo_on(DrawCtx *dc);

static uint32_t slotm_idx(uint64_t serial, int st) { return (uint32_t)((serial * 8 + (uint64_t)st) * 0x9E3779B97F4A7C15ull >> 52); }

static int slot_mask_stage(DrawCtx *dc, int st) { return st == NVN_STAGE_GS ? st + 8 * dc->geometry_input : st; }

static uint32_t slot_mask_of(DrawCtx *dc, uint64_t serial, int st) {
    st = slot_mask_stage(dc, st);                           // GS topology can change which texture queries survive translation
    const typeof(dc->slotm[0]) *e = &dc->slotm[slotm_idx(serial, st)];
    return serial && e->serial == serial && e->st == st ? e->m : ~0u;
}

static void slot_mask_learn(DrawCtx *dc, uint64_t serial, int st, const GfxShader *s) {
    if (!serial || slot_mask_of(dc, serial, st) != ~0u) return;
    st = slot_mask_stage(dc, st);
    dc->slotm[slotm_idx(serial, st)] = (typeof(dc->slotm[0])){serial, st, gfx_shader_slot_mask(s)};
}

// vk_exec_draw_prefetch is looking up stages: texture types come from vk_texture_peek_by_id_locked, and the replay's
// counters leave its lookups out.
static _Thread_local int prefetching;

static uint8_t type_of_handle(const VkExec *ex, uint64_t h) {   // texture lock held
    view_t v;
    int hv;
    if (h && prefetching) {
        int target;
        const VkTexImage *img = vk_texture_peek_by_id_locked(&ex->tex_pool, (int)(h & 0xfffff), &v, &hv, &target);
        if (img) return (uint8_t)gfx_type_of(img, &v, hv);
        return target < 0 ? 0 : (uint8_t)vk_pipeline_tex_type(hv && v.set_target ? v.target : target);
    }
    const VkTexImage *img = h ? vk_texture_by_id_locked(&ex->tex_pool, (int)(h & 0xfffff), &v, &hv) : NULL;
    return img ? (uint8_t)gfx_type_of(img, &v, hv) : 0;
}

// The answers of stage st for the slots in mask; the types of other slots stay zero.
static void answers_for(VkExec *ex, int st, const uint8_t *ctl, uint32_t mask, GfxShaderAnswers *a) {
    DrawCtx *const dc = DC_OF(ex);
    descriptor_state(ex);
    memset(a, 0, sizeof *a);
    if (st == NVN_STAGE_VS) vk_pipeline_answers(&ex->pipe, a, NULL);
    else if (st == NVN_STAGE_FS) vk_pipeline_answers(&ex->pipe, NULL, a);
    else if (st == NVN_STAGE_GS) a->geometry_input = dc->geometry_input;
    else if (st == NVN_STAGE_CS)
        for (int k = 0; k < 3; k++) {
            uint32_t l;
            memcpy(&l, ctl + 0x748 + 4 * k, 4);
            a->local[k] = (uint16_t)(l ? l : 1);
        }
    typeof(dc->AC[0]) *c = &dc->AC[st];
    if (c->context != dc->descriptor_serial) {
        memset(c, 0, sizeof *c);
        c->context = dc->descriptor_serial;
    }
    // The generation and tokens are read before the lookups (one that creates an entry changes them) and unlocked: a
    // registration racing with them is ordered after this draw, and a slot stored under older ones is only looked up
    // again.
    uint32_t gen = vk_texture_slots_gen();
    int locked = 0, check = shader_memo_on(dc) == 2;
    for (uint32_t m = mask; m; m &= m - 1) {
        int slot = __builtin_ctz(m);
        uint64_t h = ex->tex[st][slot], hi = ex->img[st][slot];
        int tmiss = c->tex[slot] != h || !c->ttok[slot] || !slot_still(ex, &c->tgen[slot], c->ttok[slot], h, gen);
        int imiss = c->img[slot] != hi || !c->itok[slot] || !slot_still(ex, &c->igen[slot], c->itok[slot], hi, gen);
        uint64_t tt = tmiss ? token_of(ex, h) : 0, it = imiss ? token_of(ex, hi) : 0;
        if ((tmiss || imiss || check) && !locked) vk_texture_lock(), locked = 1, dc->BS.ac_miss += !prefetching;
        if (tmiss) c->tt[slot] = type_of_handle(ex, h), c->tex[slot] = h, c->ttok[slot] = tt, c->tgen[slot] = gen;
        if (imiss) c->it[slot] = type_of_handle(ex, hi), c->img[slot] = hi, c->itok[slot] = it, c->igen[slot] = gen;
        if (check && (type_of_handle(ex, h) != c->tt[slot] || type_of_handle(ex, hi) != c->it[slot]))   // DKB_SHADER_MEMO=check
            rt_fatal("vk_exec: kept texture types of stage %d slot %d differ from a lookup", st, slot);
        a->tex_type[slot] = c->tt[slot], a->img_type[slot] = c->it[slot];
    }
    if (locked) vk_texture_unlock();
}

// DKB_NATIVE_GS runs lowered native passthrough geometry stages through the portable path (issue #45). On by default
// (runtime/cfg.c): without it the destructible terrain draws black; DKB_NATIVE_GS=0 turns it off.
// Eglantine takes the varyings from the hardware skip mask (Maxwell register 0x1240, translate_program.cpp,
// LowerGeometryPassthrough); the host does not have that mask for NVN 2 programs, so this infers it: what the vertex
// stage writes and the fragment stage reads. On AMD's RDNA 1/2 Windows driver the mine voxel stage is the known
// exception: its captured hardware mask forwards locations 0 and 19 across both its depth and colour variants. RADV
// and the other drivers keep the reflected mask.
static int native_gs_on(void) {
    static int on = -1;
    if (on < 0) on = cfg_bool("DKB_NATIVE_GS");
    return on;
}

static const uint8_t *native_gs_control(DrawCtx *dc, const uint8_t *ctl, const uint8_t *code, uint32_t len) {
    // nvn2_lower.cpp::nvn2_lower keeps these source controls for the process lifetime. Keep the packed copies
    // just as long, including after the first 256 contexts; shader_for borrows them even on shader-cache hits.
    // Per thread, like a draw context: each helper keeps its own list (the copies are never freed either way).
    static _Thread_local struct { const uint8_t *ctl; uint32_t mask; uint8_t *copy; } *made;
    static _Thread_local size_t count, capacity;
    GfxShaderIo io[32];
    const uint32_t fs_in = gfx_shader_inputs(dc->native_gs_fs, io), vs_out = gfx_shader_outputs(dc->native_gs_vs, io);
    uint32_t mask = fs_in & vs_out;
    uint64_t org = nvn2_origin(code);
    if (vk_caps.amd_sc && (org == UINT64_C(0x3dbaaf649cb5f927) || org == UINT64_C(0xfe20eddfcbcf143e)))
        mask |= (UINT32_C(1) << 0) | (UINT32_C(1) << 19);
    for (size_t i = 0; i < count; i++)
        if (made[i].ctl == ctl && made[i].mask == mask) return made[i].copy;
    uint32_t skip[8];
    skip[0] = 0x0fffffffu;
    for (unsigned i = 1; i < 8; i++) skip[i] = UINT32_MAX;
    for (unsigned l = 0; l < 32; l++)
        if (mask >> l & 1) skip[1 + l / 8] &= ~(15u << (l % 8 * 4));
    uint8_t *copy = malloc(0x880);
    if (!copy) return NULL;
    memcpy(copy, ctl, 0x880);
    if (!nvn_geometry_control_pack_lowered(copy, 0x880, code, len, skip)) {
        rt_log("native GS: stage %016llx does not fit the portable control", (unsigned long long)nvn2_origin(code));
        free(copy);
        return NULL;
    }
    if (count == capacity) {
        if (capacity > SIZE_MAX / 2) { free(copy); return NULL; }
        size_t next = capacity ? capacity * 2 : 256;
        if (next > SIZE_MAX / sizeof *made) { free(copy); return NULL; }
        void *grown = realloc(made, next * sizeof *made);
        if (!grown) { free(copy); return NULL; }
        made = grown, capacity = next;
    }
    made[count].ctl = ctl, made[count].mask = mask, made[count].copy = copy;
    count++;
    rt_log("native GS: stage %016llx forwards locations %#x (vertex writes %#x, fragment reads %#x)",
           (unsigned long long)nvn2_origin(code), mask, vs_out, fs_in);
    return copy;
}

// *present: the program has this stage. Returns NULL when it has not or the translation failed. pending (graphics
// stages, vk_pipeline_async_on): a shader not translated yet is queued and NULL returned with *pending = 1. await: a
// shader queued earlier is waited for (gfx_shader_await) instead.
static const GfxShader *shader_for(VkExec *ex, int st, int *present, int *pending, int await) {
    DrawCtx *const dc = DC_OF(ex);
    const uint8_t *ctl, *code;
    uint32_t len;
    uint64_t origin = 0;
    *present = 0;
    if (pending) *pending = 0;
    int want_origin = st == NVN_STAGE_GS && native_gs_on();
    if (!ex->prog || !find_stage_origin(dc, ex->prog, st, &ctl, &code, &len, want_origin ? &origin : NULL)) return NULL;
    *present = 1;
    if (want_origin && origin) {
        if (!dc->native_gs_vs || !dc->native_gs_fs) {   // its varyings follow from the other stages, which are still pending
            if (pending) *pending = 1;
            return NULL;
        }
        if (!(ctl = native_gs_control(dc, ctl, code, len))) return NULL;
    }
    GfxShaderAnswers a;
    uint64_t serial = ex->prog->serial;
    answers_for(ex, st, ctl, slot_mask_of(dc, serial, st), &a);
    ShaderEnt *set = NULL;
    if (serial) {
        uint64_t h = (serial * 0x9E3779B97F4A7C15ull ^ (uint64_t)st) ^ nvn_hm_hash(&a, sizeof a);   // a is zero-padded
        set = dc->shader_tab[(h ^ h >> 29) & (SHADER_SETS - 1)];
        for (int w = 0; w < SHADER_WAYS && set[w].used; w++) {
            ShaderEnt *e = &set[w];
            if (e->serial != serial || e->stage != st || memcmp(&e->a, &a, sizeof a)) continue;
            if (w) {   // to the front
                ShaderEnt hit = *e;
                memmove(&set[1], &set[0], w * sizeof *set);
                set[0] = hit;
            }
            return set[0].s;
        }
    }
    int gs = st == NVN_STAGE_VS ? GFX_STAGE_VS : st == NVN_STAGE_FS ? GFX_STAGE_FS :
             st == NVN_STAGE_GS ? GFX_STAGE_GS : st == NVN_STAGE_CS ? GFX_STAGE_CS : -1;
    if (gs < 0) return NULL;
    uint64_t ph = prefetching ? 0 : perf_ph_begin();   // DKB_TRACE=perf: a part of the replay (perf.c ph_frame); a translation inside counts apart
    const GfxShader *s = await ? gfx_shader_await(gs, ctl, code, len, &a)
                       : pending && vk_pipeline_async_on() ? gfx_shader_get_async(gs, ctl, code, len, &a, pending)
                                                           : gfx_shader_get(gs, ctl, code, len, NULL, &a);
    if (!prefetching) perf_ph_end(PERF_PH_SHADER, ph);
    if (pending && *pending) return NULL;
    if (s) slot_mask_learn(dc, serial, st, s);
    if (!s) warn_once(W_SHADER, "a stage %d shader of program %llu failed to translate: draws with it are skipped", st,
                      (unsigned long long)serial);
    else if (set) {   // in front, the least recently used way drops out
        memmove(&set[1], &set[0], (SHADER_WAYS - 1) * sizeof *set);
        set[0] = (ShaderEnt){.serial = serial, .stage = st, .used = 1, .a = a, .s = s};
    }
    return s;
}

// ---- descriptors

static int nvn_stage_of(int gfx_stage) {
    return gfx_stage == GFX_STAGE_VS ? NVN_STAGE_VS : gfx_stage == GFX_STAGE_FS ? NVN_STAGE_FS :
           gfx_stage == GFX_STAGE_GS ? NVN_STAGE_GS : gfx_stage == GFX_STAGE_CS ? NVN_STAGE_CS : -1;
}

static VkDescriptorBufferInfo zero_info(uint64_t max) {
    return (VkDescriptorBufferInfo){standins.zbuf, 0, max < ZERO_BYTES ? max : ZERO_BYTES};
}

// DKB_DRAW_PROFILE=1: where a draw's replay time goes, by section, logged every 60000 draws as nanoseconds per draw.
// The sections follow prepare_draw from the pass to the vertex buffers; DP_OPS is the rest of vk_exec_op_draw (the
// bind ops, index buffers, the draw command). The "other-ops" section also counts the time of dispatches and uniform
// updates, and is divided by draws only. Time comes from the TSC (x86) and is scaled to nanoseconds against the
// clock over each window. Off by default: one TSC read per mark.

static const char *const dp_name[DP_N] = {"pass", "shaders", "pipeline", "state", "bind-sig", "ubo", "ssbo", "textures",
                                          "sets", "feedback", "vertex-buffers", "tail", "other-ops"};

static inline uint64_t dp_now(void) {
#if defined(__x86_64__) || defined(_M_X64)
    return __builtin_ia32_rdtsc();
#else
    return kern_now_ns();
#endif
}

// The replay thread's draws only: a helper's copy would log a profile of its own parts in the same words.
static int dp_on(DrawCtx *dc) {
    if (IS_HELPER(dc)) return 0;
    if (dc->DP.on < 0) {
        const char *e = cfg_get("DKB_DRAW_PROFILE");
        dc->DP.on = e && *e && strcmp(e, "0");
    }
    return dc->DP.on;
}

#define DP_MARK(i) do { if (dc->DP.active) { uint64_t t_ = dp_now(); dc->DP.ticks[i] += t_ - dc->DP.t; dc->DP.t = t_; } } while (0)

static void dp_log(DrawCtx *dc) {
    uint64_t tk = dp_now(), ns = kern_now_ns();
    if (!dc->DP.win_tk) { dc->DP.win_tk = tk, dc->DP.win_ns = ns; memset(dc->DP.ticks, 0, sizeof dc->DP.ticks), memset(dc->DP.op_n, 0, sizeof dc->DP.op_n), memset(dc->DP.op_tk, 0, sizeof dc->DP.op_tk); memset(dc->DP.cont, 0, sizeof dc->DP.cont); dc->DP.draws = dc->DP.ops = dc->DP.cont_n = 0; return; }
    double per = tk > dc->DP.win_tk ? (double)(ns - dc->DP.win_ns) / (double)(tk - dc->DP.win_tk) : 0;   // ns per tick
    char line[600];
    size_t o = 0;
    double sum = 0;
    for (int i = 0; i < DP_N; i++) {
        double v = dc->DP.ticks[i] * per / (double)dc->DP.draws;
        sum += v;
        o += (size_t)snprintf(line + o, sizeof line - o, "%s%s %.0f", i ? ", " : "", dp_name[i], v);
    }
    // Per op kind through vk_exec_op_draw (its own time, without prepare_draw's sections): the top 10 by time.
    char ol[700];
    size_t oo = 0;
    for (int k = 0; k < 10; k++) {
        int b = -1;
        for (int i = 0; i < OP_COUNT_; i++)
            if (dc->DP.op_tk[i] && (b < 0 || dc->DP.op_tk[i] > dc->DP.op_tk[b])) b = i;
        if (b < 0) break;
        oo += (size_t)snprintf(ol + oo, sizeof ol - oo, "%s%s %.2f %.0f", k ? ", " : "", nvn_op_name((uint32_t)b),
                               (double)dc->DP.op_n[b] / (double)dc->DP.draws, dc->DP.op_tk[b] * per / (double)dc->DP.draws);
        dc->DP.op_tk[b] = 0;   // taken; the window resets them anyway
    }
    ol[oo] = 0;
    rt_log("vk_exec: draw profile (%s) over %llu draws (%llu other ops), ns per draw: %s; total %.0f",
           dc->slice ? "slices" : "replay thread", (unsigned long long)dc->DP.draws, (unsigned long long)dc->DP.ops, line, sum);
    rt_log("vk_exec: draw profile ops (%s): %s", dc->slice ? "slices" : "replay thread", ol);
    // With DKB_MERGE_STATS: the same sections for the draws that continue the previous draw's merge run, and for the rest.
    if (dc->DP.cont_n) {
        char cl[400], rl[400];
        size_t co = 0, ro = 0;
        double cs = 0, rs = 0, rest = (double)(dc->DP.draws - dc->DP.cont_n);
        for (int i = 0; i < DP_OPS; i++) {
            double c = dc->DP.cont[i] * per / (double)dc->DP.cont_n;
            double r = rest > 0 ? (dc->DP.ticks[i] - dc->DP.cont[i]) * per / rest : 0;
            cs += c, rs += r;
            co += (size_t)snprintf(cl + co, sizeof cl - co, "%s%s %.0f", i ? ", " : "", dp_name[i], c);
            ro += (size_t)snprintf(rl + ro, sizeof rl - ro, "%s%s %.0f", i ? ", " : "", dp_name[i], r);
        }
        rt_log("vk_exec: draw profile split: %llu of %llu draws continue a merge run, ns per draw: %s; total %.0f",
               (unsigned long long)dc->DP.cont_n, (unsigned long long)dc->DP.draws, cl, cs);
        rt_log("vk_exec: draw profile split: the other draws, ns per draw: %s; total %.0f", rl, rs);
    }
    memset(dc->DP.cont, 0, sizeof dc->DP.cont), dc->DP.cont_n = 0;
    memset(dc->DP.ticks, 0, sizeof dc->DP.ticks), memset(dc->DP.op_n, 0, sizeof dc->DP.op_n), memset(dc->DP.op_tk, 0, sizeof dc->DP.op_tk);
    dc->DP.draws = dc->DP.ops = 0, dc->DP.win_tk = tk, dc->DP.win_ns = ns;
}

// vk_mem_count, also kept per (class, use) while a graphics build runs (RS).
static void count_use(DrawCtx *dc, int cls, int use, uint64_t n) {
    vk_mem_count(cls, use, n);
    if (!dc->RS.rec) return;
    for (int i = 0; i < dc->RS.ncnt; i++)
        if (dc->RS.cnt[i].cls == cls && dc->RS.cnt[i].use == use) {
            dc->RS.cnt[i].bytes += n;
            return;
        }
    if (dc->RS.ncnt < (int)(sizeof dc->RS.cnt / sizeof dc->RS.cnt[0])) dc->RS.cnt[dc->RS.ncnt++] = (RsCount){cls, use, n};
    else dc->RS.cnt_over = 1;
}

// A buffer descriptor for [addr, addr+size) of guest memory: its backing (a pool's VRAM mirror when it has one) when
// aligned, a copy in transient memory when the backing is host memory with an unaligned offset. 0 when neither works.
// written: the shader stores into it (a mirror's range goes back to guest memory at the end of the submission).
// direct_only: guarded aliases must share the real backing; a transient copy would lose writes and alias coherence.
static int bind_range(VkExec *ex, uint64_t addr, uint64_t size, uint64_t align, uint64_t max, int use, int written,
                      int direct_only, VkDescriptorBufferInfo *out) {
    DrawCtx *const dc = DC_OF(ex);
    VkMemSpan sp;
    if (!addr || !vk_mem_resolve(addr, 1, &sp)) return 0;
    uint64_t n = size && size < sp.avail ? size : sp.avail;
    if (n > max) n = max;
    if (!n) return 0;
    if (sp.offset % align == 0) {
        if (written && IS_HELPER(dc) && vk_spec_fail(VK_SPEC_WRITE)) return 0;   // as note_written
        VK_MEM_USE(sp);
        if (!sp.buffer) return 0;   // a staged pool left unbacked (vk.h VK_MEM_USE): as an unbacked address
        *out = (VkDescriptorBufferInfo){sp.buffer, sp.offset, n};
        if (written) {
            // In a slice, a store over a uniform snapshot copy depends on the draw order (vk_usnap.c vk_usnap_drop).
            if (IN_SLICE(dc) && vk_usnap_covers(addr, n)) vk_exec_par_order_hazard();
            if (written == 1) vk_mem_gpu_wrote(&sp, n);
            else vk_mem_gpu_kept(&sp, n);   // 2: kept in VRAM (gs_storage_writeback)
            vk_usnap_drop(addr, n);
        }
        count_use(dc, sp.cls, use, n);
        VK_MEM_BOUND(sp);
        return 1;
    }
    if (sp.alloc || direct_only) return 0;
    VkBuffer b;
    VkDeviceSize o;
    dc->RS.volatile_ = 1;
    memcpy(scratch(ex, n, &b, &o), (const void *)(uintptr_t)addr, n);
    vk_mem_count(sp.cls, VK_MUSE_CPU_READ, n);
    vk_mem_count(VK_MCLS_SCRATCH, use, n);
    *out = (VkDescriptorBufferInfo){b, o, n};
    return 1;
}

// c0 of one stage for the Vulkan replay: gfx_c0.c fills it, here with the NVN 2 parameter layout and root words of the
// program being dispatched (c0_lay, c0_push; NULL for an NVN 1 program).
static void c0_fill(DrawCtx *dc, uint8_t bank[VK_C0_BYTES], int stage, const p_bind_buf ssbo[16], const p_bind_buf ubo[16],
                const uint32_t dispatch[3], uint32_t base_instance) {
    if (!gfx_c0_fill(bank, stage, ssbo, ubo, dispatch, base_instance, dc->c0_lay, dc->c0_push))
        rt_fatal("vk: invalid NVN 2 compute parameter-block layout");
}

static int c0_on(void) {   // DKB_FIX_C0=0: c0 reads zeros instead of the driver constants
    static int on = -1;
    if (on < 0) {
        on = cfg_bool("DKB_FIX_C0");
    }
    return on;
}

// c0 from replay scratch; a bank equal to the stage's previous one reuses its range, so it costs no copy.
static VkDescriptorBufferInfo c0_info(VkExec *ex, int st) {
    DrawCtx *const dc = DC_OF(ex);
    if (st != NVN_STAGE_VS && st != NVN_STAGE_FS && st != NVN_STAGE_CS && st != NVN_STAGE_GS)
        rt_fatal("vk_exec: synthetic c0 is unavailable for stage %d", st);
    int k = st == NVN_STAGE_VS ? 0 : st == NVN_STAGE_FS ? 1 : st == NVN_STAGE_GS ? 3 : 2;
    // c0_fill reads buffer bindings, compute root words and dispatch size, or the graphics base instance:
    // equal inputs give the same bank, so neither the fill nor the 2 KiB compare is needed. Graphics stages read only
    // ex->ssbo[st] and c0_binst, so ssbo_serial avoids building or comparing the 2.8 KiB compute input struct
    // (DKB_DESC_C0_SERIAL). Both paths leave B.c0_in[k] with the same ssbo and binst, so either may follow the other.
    if (st != NVN_STAGE_CS && c0_serial_on()) {
        uint32_t sser = dc->ssbo_serial[st];
        if (dc->B.c0_valid[k] && dc->B.c0_in[k].binst == dc->c0_binst && dc->B.c0_sser[k] == sser)
            return (VkDescriptorBufferInfo){dc->B.c0_buf[k], dc->B.c0_off[k], VK_C0_BYTES};
        if (draw_fast_on()) {
            // Graphics c0 is all zeros except the stage's 16-entry storage table at `base`, max point size at 0x610, and
            // base_instance at 0x644 (gfx_c0.c gfx_c0_fill). Updating dc->B.c0[k] in place skips a 2 KiB memset, a 2 KiB
            // memcmp, and an extra 2 KiB memcpy on every storage-buffer change (the GS terrain pass).
            if (!dc->B.c0_valid[k]) {
                c0_fill(dc, dc->B.c0[k], st, ex->ssbo[st], ex->ubo[st], dc->c0_dim, dc->c0_binst);
                memcpy(scratch(ex, VK_C0_BYTES, &dc->B.c0_buf[k], &dc->B.c0_off[k]), dc->B.c0[k], VK_C0_BYTES);
                memcpy(dc->B.c0_in[k].ssbo, ex->ssbo[st], sizeof ex->ssbo[st]);
                dc->B.c0_in[k].binst = dc->c0_binst;
                dc->B.c0_sser[k] = sser;
                dc->B.c0_valid[k] = 1;
            } else {
                int base = st == NVN_STAGE_VS ? 0x110 : st == NVN_STAGE_FS ? 0x510 : 0x410;
                uint8_t *bank = dc->B.c0[k];
                int changed = 0;
                if (dc->B.c0_sser[k] != sser) {
                    uint8_t *tbl = bank + base;
                    for (int r = 0; r < 16; r++) {
                        uint64_t a = ex->ssbo[st][r].addr, oa;
                        uint32_t n = (uint32_t)ex->ssbo[st][r].size, on;
                        memcpy(&oa, tbl + 16 * r, 8);
                        memcpy(&on, tbl + 16 * r + 8, 4);
                        if (oa != a || on != n) {
                            memcpy(tbl + 16 * r, &a, 8);
                            memcpy(tbl + 16 * r + 8, &n, 4);
                            changed = 1;
                        }
                    }
                    memcpy(dc->B.c0_in[k].ssbo, ex->ssbo[st], sizeof ex->ssbo[st]);
                    dc->B.c0_sser[k] = sser;
                }
                if (dc->B.c0_in[k].binst != dc->c0_binst) {
                    memcpy(bank + 0x644, &dc->c0_binst, 4);
                    dc->B.c0_in[k].binst = dc->c0_binst;
                    changed = 1;
                }
                if (changed)
                    memcpy(scratch(ex, VK_C0_BYTES, &dc->B.c0_buf[k], &dc->B.c0_off[k]), bank, VK_C0_BYTES);
            }
            return (VkDescriptorBufferInfo){dc->B.c0_buf[k], dc->B.c0_off[k], VK_C0_BYTES};
        }
        if (dc->B.c0_valid[k] && dc->B.c0_in[k].binst == dc->c0_binst &&
            !memcmp(dc->B.c0_in[k].ssbo, ex->ssbo[st], sizeof ex->ssbo[st])) {
            dc->B.c0_sser[k] = sser;
            return (VkDescriptorBufferInfo){dc->B.c0_buf[k], dc->B.c0_off[k], VK_C0_BYTES};
        }
        memcpy(dc->B.c0_in[k].ssbo, ex->ssbo[st], sizeof ex->ssbo[st]);
        dc->B.c0_in[k].binst = dc->c0_binst;
        dc->B.c0_sser[k] = sser;
        uint8_t tmp[VK_C0_BYTES];
        c0_fill(dc, tmp, st, ex->ssbo[st], ex->ubo[st], dc->c0_dim, dc->c0_binst);
        if (!dc->B.c0_valid[k] || memcmp(tmp, dc->B.c0[k], VK_C0_BYTES)) {
            memcpy(scratch(ex, VK_C0_BYTES, &dc->B.c0_buf[k], &dc->B.c0_off[k]), tmp, VK_C0_BYTES);
            memcpy(dc->B.c0[k], tmp, VK_C0_BYTES);
            dc->B.c0_valid[k] = 1;
        }
        return (VkDescriptorBufferInfo){dc->B.c0_buf[k], dc->B.c0_off[k], VK_C0_BYTES};
    }
    typeof(dc->B.c0_in[0]) in;
    memset(&in, 0, sizeof in);
    memcpy(in.ssbo, ex->ssbo[st], sizeof in.ssbo);
    if (st == NVN_STAGE_CS) memcpy(in.ubo, ex->ubo[st], sizeof in.ubo), memcpy(in.dim, dc->c0_dim, sizeof in.dim);
    else in.binst = dc->c0_binst;
    if (st == NVN_STAGE_CS && dc->c0_lay) {
        in.lay = *dc->c0_lay, in.has_lay = 1;
        for (unsigned i = 0; i < NVN2_ROOT_TABLES; i++)
            memcpy(in.roots[i], ex->push[1][i], 4u * dc->c0_lay->roots[i]);
    }
    if (dc->B.c0_valid[k] && !memcmp(&in, &dc->B.c0_in[k], sizeof in))
        return (VkDescriptorBufferInfo){dc->B.c0_buf[k], dc->B.c0_off[k], VK_C0_BYTES};
    dc->B.c0_in[k] = in;
    uint8_t tmp[VK_C0_BYTES];
    c0_fill(dc, tmp, st, ex->ssbo[st], ex->ubo[st], dc->c0_dim, dc->c0_binst);
    if (!dc->B.c0_valid[k] || memcmp(tmp, dc->B.c0[k], VK_C0_BYTES)) {
        memcpy(scratch(ex, VK_C0_BYTES, &dc->B.c0_buf[k], &dc->B.c0_off[k]), tmp, VK_C0_BYTES);
        memcpy(dc->B.c0[k], tmp, VK_C0_BYTES);
        dc->B.c0_valid[k] = 1;
    }
    return (VkDescriptorBufferInfo){dc->B.c0_buf[k], dc->B.c0_off[k], VK_C0_BYTES};
}

// The buffer range limits, read once: the device's properties are a cold cache line on every binding of every draw.
static struct { uint64_t ubo_max, ubo_align, sbo_max, sbo_align; } LIM;

static void limits_init(void) {
    const VkPhysicalDeviceLimits *l = &vk_ctx()->props.limits;
    LIM.ubo_align = l->minUniformBufferOffsetAlignment, LIM.sbo_max = l->maxStorageBufferRange;
    LIM.sbo_align = l->minStorageBufferOffsetAlignment;
    __atomic_store_n(&LIM.ubo_max, l->maxUniformBufferRange, __ATOMIC_RELEASE);
}

static VkDescriptorBufferInfo ubo_info(VkExec *ex, int st, int slot) {
    DrawCtx *const dc = DC_OF(ex);
    if (!__atomic_load_n(&LIM.ubo_max, __ATOMIC_ACQUIRE)) limits_init();
    uint64_t max = LIM.ubo_max, align = LIM.ubo_align;
    VkDescriptorBufferInfo bi;
    if (slot == 0 && c0_on()) return c0_info(ex, st);
    if (slot == 1 && ex->prog) {   // compiler constants stored after the shader code
        const uint8_t *ctl, *code;
        uint32_t len, c1;
        if (find_stage(dc, ex->prog, st, &ctl, &code, &len)) {
            memcpy(&c1, ctl + 0x700, 4);
            if (c1 < len && bind_range(ex, (uint64_t)(uintptr_t)code + c1, len - c1, align, max, VK_MUSE_UBO, 0, 0, &bi))
                return bi;
            if (c1 < len && len - c1 <= max) {   // NVN 2 stages: the lowered code (nvn2_lower.cpp) is host memory
                VkBuffer b;
                VkDeviceSize o;
                dc->RS.volatile_ = 1;
                memcpy(scratch(ex, len - c1, &b, &o), code + c1, len - c1);
                return (VkDescriptorBufferInfo){b, o, len - c1};
            }
        }
    } else if (slot == 17 && st != NVN_STAGE_GS) {
        // Switch 2 full-screen blits read a parameter block the console supplies from bank 24, which the lowering moves
        // to bank 17 (never bound by games). For a blit over the whole render area (Eglantine, ir_opt/position_pass.cpp
        // BlitConstantsPass): texel size at 0x0/0x4 and 0x10/0x14, size at 0x8/0xc, UV scale 1 at 0x18/0x1c, UV clamp
        // rectangle 0,0..1,1 at 0x30-0x3c, zero dither bias, integer source rectangle 0,0..W-1,H-1 at 0x50-0x5c.
        // Bank 24 is NVN 2's graphics root table 0: the words the game pushed (OP_PUSH_CONST) replace the guess
        // (Bananza pushes 1/w, 1/h, w, h). No Bananza compute stage reads bank 24; one that did would get zeros plus
        // the compute pushes, never the graphics guess.
        float w = ex->pass_w ? (float)ex->pass_w : 1.0f, h = ex->pass_h ? (float)ex->pass_h : 1.0f;
        union { float f[64]; uint32_t u[64]; } blk = {{1 / w, 1 / h, w, h, 1 / w, 1 / h, 1, 1, 0, 0, 0, 0, 0, 0, 1, 1}};
        blk.u[22] = (uint32_t)(w - 1), blk.u[23] = (uint32_t)(h - 1);
        int k = st == NVN_STAGE_CS;
        if (k) memset(&blk, 0, sizeof blk);
        for (int i = 0; i < 64; i++)
            if (ex->push_set[k][0] >> i & 1) blk.u[i] = ex->push[k][0][i];
        VkBuffer b;
        VkDeviceSize o;
        dc->RS.volatile_ = 1;
        memcpy(scratch(ex, sizeof blk, &b, &o), &blk, sizeof blk);
        return (VkDescriptorBufferInfo){b, o, sizeof blk};
    } else if (slot >= 3 && slot - 3 < 18) {
        if (slot == 4 && dc->MR.took && st <= NVN_STAGE_FS && dc->MR.c4[st].buffer) {   // a merged run (merge_pick)
            dc->RS.volatile_ = 1;   // the copy is this draw's alone: the next draw builds its sets again
            return dc->MR.c4[st];
        }
        const p_bind_buf *b = &ex->ubo[st][slot - 3];
        if (b->size && vk_usnap_find(b->addr, b->size < max ? b->size : max, align, &bi)) {   // as of the submit call
            count_use(dc, VK_MCLS_SCRATCH, VK_MUSE_UBO, bi.range);
            return bi;
        }
        if (bind_range(ex, b->addr, b->size, align, max, VK_MUSE_UBO, 0, 0, &bi)) return bi;
    }
    return zero_info(max);
}

// The NVN slot of a storage binding. Ryujinx numbers a shader's storage buffers in the order it meets them
// (GfxShaderRes.slot); the NVN slot is the entry of the driver constant buffer c0 that holds the buffer's address
// (cbuf_slot 0, handle = word offset): 16-byte entries at byte 0x110 (vertex), 0x510 (fragment) and 0x310 (compute).
// A compute address at c0 0x210..0x30f is uniform block (offset - 0x210) / 16 read as storage: *ubo is set. -1: the
// address is not in c0 (the shader loads it from a user uniform block: ubo_ptr) or the stage has no known table.
// Mapping: MacNativeGames games/totk/tools/totk_xlate/Service.cs:206-222 @ b75be8cf (MIT, Copyright (c) 2026 jhaizhou).
static int ssbo_slot(const GfxShaderRes *r, int st, int *ubo) {
    *ubo = 0;
    if (r->cbuf_slot != 0) return -1;
    // Eglantine shader_recompiler/frontend/maxwell/translate_program.cpp::AddNVNStorageBuffers uses a distinct
    // ordinary geometry table at c0+0x410. This only maps declared
    // bindings; it does not synthesize that driver bank or establish the native NVN2 geometry ABI.
    int off = r->handle * 4, base = st == NVN_STAGE_VS ? 0x110 : st == NVN_STAGE_FS ? 0x510 :
                                  st == NVN_STAGE_GS ? 0x410 : st == NVN_STAGE_CS ? 0x310 : -1;
    if (st == NVN_STAGE_CS && off >= 0x210 && off < 0x310 && (off - 0x210) % 16 == 0) {
        *ubo = 1;
        return (off - 0x210) / 16;
    }
    return base >= 0 && off >= base && off < base + 0x100 && (off - base) % 16 == 0 ? (off - base) / 16 : -1;
}

// 1 when the shader loads the storage buffer's address from a user uniform block (cbuf_slot 3.., NVN uniform slot
// cbuf_slot - 3, byte offset handle * 4). The Depths terrain reads its vertices through one, about 500 draws a frame;
// with a zero buffer they collapse and the ground is missing. MacNativeGames resolves these the same way (NVN_RB_SBUFU,
// games/totk/third_party/d2r_gfx/gfx/nvn/nvn_mtl.m @ b75be8cf).
static int ubo_ptr_res(const GfxShaderRes *r) {
    return r->cbuf_slot >= 3 && r->cbuf_slot - 3 < 18;
}

static void upd_note(const VkExec *ex, const p_update_ub *u) {
    DrawCtx *const dc = DC_OF(ex);
    if (dc->UPD.fence != ex->fence) dc->UPD.fence = ex->fence, dc->UPD.n = 0;
    dc->UPD.u[dc->UPD.n++ % UPD_N] = (typeof(dc->UPD.u[0])){u->dst, u->dst + u->size, u->data};
}

// 1 when an update of this submission supplied [a, a+n).
static int upd_read(const VkExec *ex, uint64_t a, void *out, size_t n) {
    DrawCtx *const dc = DC_OF(ex);
    const UpdList *L = dc->updv ? dc->updv : &dc->UPD;
    if (L->fence != ex->fence) return 0;
    for (uint32_t i = L->n, end = L->n > UPD_N ? L->n - UPD_N : 0; i-- > end;) {
        const typeof(L->u[0]) *e = &L->u[i % UPD_N];
        if (a >= e->hi || a + n <= e->lo) continue;
        if (a < e->lo || a + n > e->hi) return 0;   // partly covered: memory
        memcpy(out, e->data + (a - e->lo), n);
        return 1;
    }
    return 0;
}

// That address as the bound block holds it at this point of the replay; 0 when the block is unbound or too short. The
// block has no size field.
static uint64_t ubo_ptr(const VkExec *ex, int st, const GfxShaderRes *r) {
    const p_bind_buf *u = &ex->ubo[st][r->cbuf_slot - 3];
    uint64_t off = (uint64_t)r->handle * 4, a = 0;
    VkMemSpan sp;
    if (!u->addr || u->size < off + 8 || upd_read(ex, u->addr + off, &a, 8)) return a;
    if (vk_mem_resolve(u->addr + off, 8, &sp)) memcpy(&a, (const void *)(uintptr_t)(u->addr + off), 8);
    return a;
}

// Guarded NVN 2 candidates use the same bytes that the dispatch binds as uniform banks. Bank 0 includes pushed
// roots and packed descriptor tables; bank 1 is the program's bounded compiler-constant data. No scalar is guessed
// to be a pointer here: bind_range determines whether a candidate has backing, and the shader checks the true range.
static p_bind_buf guarded_storage_binding(const VkExec *ex, int st, const GfxShaderRes *r) {
    DrawCtx *const dc = DC_OF(ex);
    uint64_t off = (uint64_t)r->handle * 4;
    p_bind_buf b = {0};
    if (st != NVN_STAGE_CS || !dc->c0_lay) return b;
    if (r->cbuf_slot == 0) {
        if (!c0_on() || off > VK_C0_BYTES - 8) return b;
        uint8_t bank[VK_C0_BYTES];
        c0_fill(dc, bank, st, ex->ssbo[st], ex->ubo[st], dc->c0_dim, dc->c0_binst);
        memcpy(&b.addr, bank + off, 8);
        size_t ub = nvn2_c0_part(dc->c0_lay, 1), end = nvn2_c0_part(dc->c0_lay, 3);
        if (off >= ub && off < end && (off - ub) % 16 == 0) {
            uint32_t bytes;
            memcpy(&bytes, bank + off + 8, 4);
            b.size = bytes;   // preserve a typed table's declared extent, not the remainder of its pool
        }
    } else if (r->cbuf_slot == 1 && ex->prog) {
        const uint8_t *ctl, *code;
        uint32_t len, c1;
        if (!find_stage(dc, ex->prog, st, &ctl, &code, &len)) return b;
        memcpy(&c1, ctl + 0x700, 4);
        if (c1 > len || off > len - c1 || len - c1 - off < 8) return b;
        memcpy(&b.addr, code + c1 + off, 8);
    } else if (r->cbuf_slot == 17) {
        // ubo_info binds the synthetic compute push bank here, before its user-UBO mapping. Unwritten words are zero.
        if (off > sizeof ex->push[1][0] - 8) return b;
        uint32_t words[2] = {0};
        for (unsigned i = 0; i < 2; i++) {
            unsigned word = r->handle + i;
            if (ex->push_set[1][0] >> word & 1) words[i] = ex->push[1][0][word];
        }
        memcpy(&b.addr, words, 8);
    } else if (ubo_ptr_res(r)) {
        b.addr = ubo_ptr(ex, st, r);
    }
    return b;
}

// Storage the geometry stage writes stays in the VRAM mirror: the replay does not copy it back into guest memory at the
// end of the submission (vk_memory.c vk_mem_mirror_end). Bananza's only geometry stage is the destructible terrain's
// (native_gs_on), whose every draw writes the records of a 15,000-byte storage buffer at an address of its own that only
// later GPU draws read: in the Hilltop Layer of Surf Hills (3.2.0) that was 70.5 of the 75 MiB written back a frame,
// 7.7 ms of an RTX 5090's 17.7 ms a frame. The CPU writes none of those pages (the uploads into the mirrors stayed at
// 76 MiB a frame without the write-back), so no later sync overwrites the GPU's bytes. Eglantine copies no GPU-written
// buffer back for a Switch 2 title unless the CPU is seen reading it (buffer_cache_base.h AsyncBufferDownloads,
// NoteCpuRead). Guest memory stays stale for these ranges, so two readers of it are kept away:
// - the uniform snapshots (vk_usnap.c): vk_usnap_begin asks vk_mem_kept_overlaps and copies no kept range into a
//   snapshot, whatever binds it later; a CPU rewrite of a page takes it out of the kept list (vk_memory.c mirror_sync);
// - the mirror's re-uploads (vk_memory.c mirror_sync) work on 4 KiB pages: vk_mem_gpu_kept writes the partial first and
//   last pages back, and mirror_sync leaves the whole pages out of a pool's flush range.
// DKB_GS_STORAGE_WRITEBACK=1 copies them back as every other GPU write; ab alternates with the A/B blocks.
static int gs_storage_writeback(void) {
    static int mode = -1;
    int m = __atomic_load_n(&mode, __ATOMIC_ACQUIRE);
    if (m < 0) {   // slice workers may get here together: the one whose store lands logs
        int first = -1;
        m = rt_knob("GS_STORAGE_WRITEBACK", "0");
        if (__atomic_compare_exchange_n(&mode, &first, m, 0, __ATOMIC_RELEASE, __ATOMIC_ACQUIRE))
            rt_log("vk: storage the geometry stage writes %s (DKB_GS_STORAGE_WRITEBACK=%s)",
                   m == 2 ? "is copied back to guest memory in the B blocks" : m ? "is copied back to guest memory"
                                                                                 : "stays in VRAM",
                   m == 2 ? "ab" : m ? "1" : "0");
        else m = first;
    }
    return RT_KNOB_ON(m);
}

static VkDescriptorBufferInfo ssbo_info(VkExec *ex, int st, const GfxShaderRes *r, int written) {
    DrawCtx *const dc = DC_OF(ex);
    if (!__atomic_load_n(&LIM.ubo_max, __ATOMIC_ACQUIRE)) limits_init();
    uint64_t max = LIM.sbo_max, align = LIM.sbo_align;
    VkDescriptorBufferInfo bi;
    int ubo = 0, slot = -1;
    p_bind_buf up = {0};
    const p_bind_buf *b = NULL;
    int guarded = !!(r->flags & GFX_RES_SSBO_GUARDED);
    if (!guarded) slot = ssbo_slot(r, st, &ubo);
    if (guarded) up = guarded_storage_binding(ex, st, r), b = &up;
    else if (slot >= 0 && slot < 16) b = ubo ? &ex->ubo[st][slot] : &ex->ssbo[st][slot];
    else if (ubo_ptr_res(r)) up.addr = ubo_ptr(ex, st, r), b = &up;   // size 0: up to the end of the backing
    if (b) {
        // vk_caps.c: shaders translated for sbuf_align address the buffer from its address rounded down to it.
        uint64_t lead = vk_caps.sbuf_align ? b->addr & (vk_caps.sbuf_align - 1) : 0;
        int how = !written ? 0 : st == NVN_STAGE_GS && !gs_storage_writeback() ? 2 : 1;
        // Unsized storage bindings (size 0: NVN 2 raw root pointers, UBO pointers, or zero-sized c0 slots) cap the
        // bound range itself at 8 MiB past b->addr (matching Eglantine video_core/buffer_cache/buffer_cache.h
        // BufferCache::StorageBufferBinding), so the
        // descriptor range, write-back, and uniform-snapshot invalidation agree instead of sweeping a large arena.
        uint64_t bound_max = !b->size && !ubo && (8ull << 20) + lead < max ? (8ull << 20) + lead : max;
        if (bind_range(ex, b->addr - lead, b->size ? b->size + lead : 0, align, bound_max, ubo ? VK_MUSE_UBO : VK_MUSE_SSBO,
                       how, guarded, &bi)) {
            if (written && bi.buffer != VK_NULL_HANDLE) {
                note_written(ex, b->addr - lead, bi.range | VK_WB_LAZY, bi.buffer);   // a shader's storage write: vk.h
                const uint8_t *ctl, *code;
                uint32_t len;
                uint64_t o;
                if (vk_sync_noting() && ex->prog && find_stage_origin(dc, ex->prog, st, &ctl, &code, &len, &o))
                    vk_sync_note_write(b->addr - lead, bi.range, o);
            }
            return bi;
        }
        if (b->addr && !guarded) warn_once(W_SSBO_ALIGN, "storage buffer %#llx is not backed or not aligned: a zero buffer is bound",
                               (unsigned long long)b->addr);
    } else {
        warn_once(W_SSBO_SLOT, "a storage buffer whose address is at c%d+%#x (stage %d) is not replayed: a zero buffer is bound",
                  r->cbuf_slot, r->handle * 4, st);
    }
    bi = zero_info(max);
    // Vulkan requires a nonzero descriptor range. One byte is zero elements of the shader's uint runtime array;
    // the guarded operation branches away without touching it. Unguarded users retain the existing 64 KiB dummy.
    if (guarded) bi.range = 1;
    return bi;
}

// ---- feedback loops (maxwell.md 1.9, vk.h VkCtx.feedback)
// TotK's G-buffer and terrain shaders sample targets of the pass that renders them, at their own pixel, after earlier
// draws of the pass wrote them (albedo, normals, R32F linear depth). Maxwell reads see those writes; in Vulkan the read
// is undefined without a barrier, and on the RX 9070 it showed as dark screen-aligned blocks on the island ground
// and hid Tulin's sage spirit. Before a draw whose fragment shader samples an attachment of
// the open pass that a draw or clear of the pass wrote since the pass began or the last barrier:
// - VK_FEEDBACK_LAYOUT: the image is learned (VkTexImage.fb_learned; it has the feedback usage since its creation), the
//   pass restarts once with it in ATTACHMENT_FEEDBACK_LOOP_OPTIMAL_EXT, and from then on its passes attach it in that
//   layout, its descriptors carry that layout, the draws that sample it use a pipeline with the feedback flag
//   (VkPipeState.feedback) and a by-region barrier precedes such a draw.
// - VK_FEEDBACK_RESTART: the pass ends and restarts behind the full barrier (vk_exec_pass_begin).
static int in_fbl(const VkExec *ex, VkImage img) {
    for (int i = 0; i < ex->nfbl; i++)
        if (ex->fbl_img[i] == img) return 1;
    return 0;
}

static SubRange sub_of(const VkTexImage *img, const view_t *v, int hv) {
    SubRange r = {img->image, 0, img->levels, 0, img->layers};
    if (hv && v->set_levels) r.l0 = v->base_level, r.l1 = v->base_level + (v->nlevels ? v->nlevels : img->levels);
    if (hv && v->set_layers) r.a0 = v->min_layer, r.a1 = v->min_layer + (v->nlayers ? v->nlayers : img->layers);
    return r;
}

// Attachment slots of the open pass (bit 8 depth) whose subresource r covers.
static uint32_t attached_as(const VkExec *ex, const SubRange *r) {
    uint32_t m = 0;
    if (!r->image) return 0;
    for (uint32_t i = 0; i < 9; i++) {
        const VkExecTarget *t = i < 8 ? &ex->color[i] : &ex->depth;
        if ((i < 8 && i >= ex->pass_ncolor) || t->image != r->image) continue;
        if (t->level < r->l0 || t->level >= r->l1) continue;
        if (!t->is3d && (t->base_layer + t->layers <= r->a0 || t->base_layer >= r->a1)) continue;
        m |= 1u << i;
    }
    return m;
}

// DKB_TEX_MEMO (tex_info, feedback_scan): 0 off, 1 on, 2 (=check) computes every hit again and stops on a difference.
static int td_mode(void) {
    static int on = -1;
    if (on < 0) {
        const char *e = cfg_value("DKB_TEX_MEMO");
        on = !strcmp(e, "check") ? 2 : strcmp(e, "0") != 0;
    }
    return on;
}

static SubRange sampled_sub(const VkExec *ex, uint64_t h) {   // texture lock held
    view_t v;
    int hv;
    const VkTexImage *img = vk_texture_by_id_locked(&ex->tex_pool, (int)(h & 0xfffff), &v, &hv);
    return img ? sub_of(img, &v, hv) : (SubRange){0};
}

// Attachments of the open pass the shader fs samples; kept while the shader, its stage's texture bindings, the
// descriptor context and the pass stay the same.
static uint32_t feedback_scan(VkExec *ex, const GfxShader *fs) {
    DrawCtx *const dc = DC_OF(ex);
    int fast = draw_fast_on();
    int st = nvn_stage_of(gfx_shader_stage(fs));
    if (st < 0) return 0;
    if (fast && (unsigned)st < 3) {
        descriptor_state(ex);
        uint32_t tser = st == NVN_STAGE_FS ? ex->fs_tex_serial : ex->tex_serial;
        uint32_t sg = dc->desc_last.slots_gen;
        typeof(dc->fb_memo[0]) *fm = &dc->fb_memo[st];
        if (fm->ex == ex && fm->sh == fs && fm->tser == tser && fm->pass == ex->pass_serial &&
            fm->desc == dc->descriptor_serial && fm->sg == sg)
            return fm->mask;
        const GfxShaderRes *res;
        int n = gfx_shader_resources(fs, GFX_RES_TEX, &res);
        uint32_t m = 0;
        if (n) {
            uint32_t gen = sg;
            int memo = td_mode(), locked = 0;
            for (int r = 0; r < n; r++)
                for (int k = 0; k < (res[r].count ? res[r].count : 1); k++) {
                    int slot = res[r].slot + k;
                    uint64_t h = slot >= 0 && slot < 128 ? ex->tex[st][slot] : 0;
                    if (!h) continue;
                    typeof(dc->FM[0]) *f = &dc->FM[(h * 0x9E3779B97F4A7C15ull) >> 51];
                    if (memo && f->context == dc->descriptor_serial && f->h == h && slot_still(ex, &f->gen, f->tok, h, gen)) {
                        if (memo == 2) {
                            if (!locked) vk_texture_lock(), locked = 1;
                            SubRange c = sampled_sub(ex, h);
                            if (memcmp(&c, &f->r, sizeof c))
                                rt_fatal("vk_exec: feedback memo of handle %#llx differs from a lookup", (unsigned long long)h);
                        }
                        m |= attached_as(ex, &f->r);
                        continue;
                    }
                    uint64_t tok = token_of(ex, h);   // before the lookup
                    if (!locked) vk_texture_lock(), locked = 1;
                    SubRange sr = sampled_sub(ex, h);
                    m |= attached_as(ex, &sr);
                    if (tok) *f = (typeof(*f)){.context = dc->descriptor_serial, .h = h, .tok = tok, .gen = gen, .r = sr};
                    else f->h = 0;
                }
            if (locked) vk_texture_unlock();
        }
        *fm = (typeof(*fm)){ex, fs, dc->descriptor_serial, tser, ex->pass_serial, sg, m};
        return m;
    }
    dc->fb_memo[0].sh = dc->fb_memo[1].sh = dc->fb_memo[2].sh = NULL;
    descriptor_state(ex);
    if (ex->fb_fs == fs && ex->fb_serial == ex->tex_serial && ex->fb_pass == ex->pass_serial) return ex->fb_sampled;
    const GfxShaderRes *res;
    int n = gfx_shader_resources(fs, GFX_RES_TEX, &res);
    uint32_t m = 0, gen = vk_texture_slots_gen();   // before any lookup
    int memo = td_mode(), locked = 0;
    for (int r = 0; r < n; r++)
        for (int k = 0; k < (res[r].count ? res[r].count : 1); k++) {
            int slot = res[r].slot + k;
            uint64_t h = slot >= 0 && slot < 128 ? ex->tex[st][slot] : 0;
            if (!h) continue;
            typeof(dc->FM[0]) *f = &dc->FM[(h * 0x9E3779B97F4A7C15ull) >> 51];
            if (memo && f->context == dc->descriptor_serial && f->h == h && slot_still(ex, &f->gen, f->tok, h, gen)) {
                if (memo == 2) {
                    if (!locked) vk_texture_lock(), locked = 1;
                    SubRange c = sampled_sub(ex, h);
                    if (memcmp(&c, &f->r, sizeof c))
                        rt_fatal("vk_exec: feedback memo of handle %#llx differs from a lookup", (unsigned long long)h);
                }
                m |= attached_as(ex, &f->r);
                continue;
            }
            uint64_t tok = token_of(ex, h);   // before the lookup
            if (!locked) vk_texture_lock(), locked = 1;
            SubRange sr = sampled_sub(ex, h);
            m |= attached_as(ex, &sr);
            if (tok) *f = (typeof(*f)){.context = dc->descriptor_serial, .h = h, .tok = tok, .gen = gen, .r = sr};
            else f->h = 0;
        }
    if (locked) vk_texture_unlock();
    ex->fb_fs = fs, ex->fb_serial = ex->tex_serial, ex->fb_pass = ex->pass_serial, ex->fb_sampled = m;
    return m;
}

static int geometry_feedback_safe(VkExec *ex, const GfxShader *vs, const GfxShader *gs) {
    // The existing in-pass feedback dependency is fragment-only. Pre-raster reads of an attachment need a different
    // synchronization contract; reject them rather than reuse that by-region fragment barrier.
    if (gs && (feedback_scan(ex, vs) || feedback_scan(ex, gs))) {
        warn_once(W_GEOMETRY, "experimental geometry draw samples an attachment before rasterization: skipped");
        return 0;
    }
    return 1;
}

static void twins_restamp(uint32_t old, uint32_t now);

// Ends the pass and opens it again for the same draw stream (not a new pass): the depth twins copied for the old pass
// stay fresh, since their sources are no attachment of it and their texels have not changed.
static void pass_restart(VkExec *ex) {
    uint32_t old = ex->pass_serial;
    vk_exec_pass_end(ex);
    vk_exec_pass_begin(ex);
    twins_restamp(old, ex->pass_serial);
}

// Before the pipeline lookup of a draw with fragment shader fs: learns and restarts as the mode says. Returns the
// sampled attachments in the feedback layout (the pipeline's feedback flag and feedback_barrier).
static uint32_t feedback_prepare(VkExec *ex, const GfxShader *fs) {
    DrawCtx *const dc = DC_OF(ex);
    int mode = vk_ctx()->feedback;
    if (mode == VK_FEEDBACK_OFF || !fs || !ex->in_pass) return 0;
    if (draw_fast_on() && !(ex->fb_dirty | ex->fbl_mask)) return 0;
    uint32_t m = feedback_scan(ex, fs);
    uint32_t d = m & ex->fb_dirty;
    if (d) dc->frame->fb_draws++;
    if (d & ~(mode == VK_FEEDBACK_LAYOUT ? ex->fbl_mask : 0)) {
        if (mode == VK_FEEDBACK_LAYOUT)
            for (uint32_t i = 0; i < 9; i++) {
                const VkExecTarget *t = i < 8 ? &ex->color[i] : &ex->depth;
                if (!((d >> i & 1) && t->img && t->img->fb_usage) || vk_tex_fb_learned(t->img)) continue;
                if (IS_HELPER(dc) && vk_spec_fail(VK_SPEC_FEEDBACK)) return 0;   // the replay thread's open pass would begin differently
                vk_texture_hold_barrier();   // a held slice of an earlier pass reads the mark (vk_exec.c par_defer)
                vk_tex_fb_learn((VkTexImage *)t->img);
                vk_spec_world_changed();
            }
        pass_restart(ex);   // learned targets now in the feedback layout; the full barrier cleared fb_dirty
        dc->frame->fb_restarts++;
    }
    return mode == VK_FEEDBACK_LAYOUT ? m & ex->fbl_mask : 0;
}

// By-region barrier inside the pass: earlier attachment writes become visible to this draw's fragment shader reads.
static void feedback_barrier(VkExec *ex) {
    DrawCtx *const dc = DC_OF(ex);
    VkMemoryBarrier2 mb = {.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
                           .srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT |
                                           VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
                           .srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
                           .dstStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
                           .dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT};
    VkDependencyInfo di = {.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .dependencyFlags = VK_DEPENDENCY_BY_REGION_BIT,
                           .memoryBarrierCount = 1, .pMemoryBarriers = &mb};
    vkCmdPipelineBarrier2(ex->cb, &di);
    ex->recorded++;
    ex->fb_dirty = 0;
    dc->frame->fb_barriers++;
}

// Marks the attachments the draw with state s writes: colour targets with a nonzero effective write mask, depth with
// depth writes or the stencil test on.
static void feedback_written(VkExec *ex, const VkPipeState *s) {
    if (vk_ctx()->feedback == VK_FEEDBACK_OFF) return;
    if (ex->depth.image && !(ex->fb_dirty & 0x100) && ((s->ds.dt && s->ds.dw) || s->ds.st)) ex->fb_dirty |= 0x100;
    for (uint32_t i = 0; i < ex->pass_ncolor; i++)
        if (ex->color[i].image && !(ex->fb_dirty >> i & 1) && vk_pipeline_target_wmask(s, (int)i)) ex->fb_dirty |= 1u << i;
}

static void tex_info_full(VkExec *ex, const GfxShaderRes *r, uint64_t h, int storage, int separate,
                          VkDescriptorImageInfo *out, VkImage *image);


// The memo hit of tex_info_lookup without the texture lock, for the slices of a parallel pass (vk_exec.c par_record):
// every slice thread has its own memo, and the hit reads nothing the lock guards (slot_still takes it itself when the
// global generation moved). With four threads taking the lock for every texture of every draw, the threads spent their
// time handing it to each other and the replay got slower than on one thread. 0: not a plain hit, take the lock.
static int tex_info_hit(VkExec *ex, const GfxShaderRes *r, uint64_t h, int separate, VkDescriptorImageInfo *out) {
    DrawCtx *const dc = DC_OF(ex);
    // The memo holds the colour view: a compare-sampled texture of a pass with depth twins goes to tex_info.
    if (!h || td_mode() != 1 || (dc->twv && dc->twv->n && (r->type & 0x400))) return 0;
    descriptor_state(ex);
    uint32_t gen = vk_texture_slots_gen(), ep = vk_texture_epoch(), sg = vk_sampler_gen();
    uint64_t key = td_hash_on() ? (h ^ (uint64_t)r->type << 32 ^ (uint64_t)separate << 48) * 0x9E3779B97F4A7C15ull
                                : h * 0x9E3779B97F4A7C15ull ^ (uint64_t)r->type << 7 ^ (uint64_t)separate;   // as tex_info_lookup
    typeof(dc->TD[0]) *m = &dc->TD[key >> 51];
    if (!m->valid || m->context != dc->descriptor_serial || m->h != h || m->type != r->type || m->separate != separate ||
        m->sgen != sg || !slot_still(ex, &m->gen, m->tok, h, gen))
        return 0;
    // The slot's first binding in this submission by this thread: its storage check is due unless another thread has
    // made it (vk_texture_slot_checked; the token, checked above, still names the registration it was made for).
    if (m->epoch != ep) {
        if (!tex_check_share_on() || !vk_texture_slot_checked((uint32_t)(m->tok >> 32), ep)) return 0;
        m->epoch = ep;
    }
    *out = m->out;
    out->imageLayout = m->image && ex->nfbl && in_fbl(ex, m->image) ? VK_IMAGE_LAYOUT_ATTACHMENT_FEEDBACK_LOOP_OPTIMAL_EXT
                                                                      : VK_IMAGE_LAYOUT_GENERAL;
    return 1;
}

static void tex_info_lookup(VkExec *ex, const GfxShaderRes *r, uint64_t h, int storage, int separate, uint32_t gen,
                            uint32_t ep, uint32_t sg, int *locked, VkDescriptorImageInfo *out) {
    DrawCtx *const dc = DC_OF(ex);
    int td_on = td_mode();
    VkImage image;
    if (!h || storage || !td_on) {
        if (h && !*locked) vk_texture_lock(), *locked = 1;
        tex_info_full(ex, r, h, storage, separate, out, &image);
        return;
    }
    // The type and the separate flag go in above the handle's 32 bits, before the multiply: xored into the product's
    // low bits they never reached the index, and a handle read through two resource types evicted itself at every
    // other lookup (half of all misses in Bananza's field).
    // DKB_DESC_TD_HASH off: bananza's index, with the type and the flag xored in after the multiply.
    uint64_t key = td_hash_on() ? (h ^ (uint64_t)r->type << 32 ^ (uint64_t)separate << 48) * 0x9E3779B97F4A7C15ull
                                : h * 0x9E3779B97F4A7C15ull ^ (uint64_t)r->type << 7 ^ (uint64_t)separate;
    typeof(dc->TD[0]) *m = &dc->TD[key >> 51];
    if (m->valid && m->context == dc->descriptor_serial && m->h == h && m->type == r->type && m->separate == separate && m->sgen == sg &&
        slot_still(ex, &m->gen, m->tok, h, gen)) {
        if (m->epoch != ep) {   // the slot's first binding in this submission: only its storage check is due
            if (!*locked) vk_texture_lock(), *locked = 1;
            vk_texture_by_id_locked(&ex->tex_pool, (int)(h & 0xfffff), NULL, NULL);
            m->epoch = ep;
        }
        *out = m->out;
        out->imageLayout = m->image && ex->nfbl && in_fbl(ex, m->image) ? VK_IMAGE_LAYOUT_ATTACHMENT_FEEDBACK_LOOP_OPTIMAL_EXT
                                                                          : VK_IMAGE_LAYOUT_GENERAL;
        if (td_on == 2) {
            if (!*locked) vk_texture_lock(), *locked = 1;
            VkDescriptorImageInfo full;
            tex_info_full(ex, r, h, storage, separate, &full, &image);
            if (full.sampler != out->sampler || full.imageView != out->imageView || full.imageLayout != out->imageLayout)
                rt_fatal("vk_exec: texture descriptor memo of handle %#llx type %#x differs from a lookup",
                         (unsigned long long)h, r->type);
        }
        return;
    }
    uint64_t tok = token_of(ex, h);   // before the lookup
    if (!*locked) vk_texture_lock(), *locked = 1;
    tex_info_full(ex, r, h, storage, separate, out, &image);
    if (tok || !vk_texture_view_active())
        *m = (typeof(*m)){.context = dc->descriptor_serial, .h = h, .tok = tok, .gen = gen, .epoch = ep, .sgen = sg, .type = r->type,
                          .separate = (uint8_t)separate, .valid = 1, .image = image, .out = *out};
    else
        m->valid = 0;
}

static void tex_info_full(VkExec *ex, const GfxShaderRes *r, uint64_t h, int storage, int separate,
                          VkDescriptorImageInfo *out, VkImage *image) {
    DrawCtx *const dc = DC_OF(ex);
    int ms = (r->type & 0x200) != 0;
    *image = VK_NULL_HANDLE;
    VkImageView view = VK_NULL_HANDLE;
    VkSampler samp = VK_NULL_HANDLE;
    VkImageLayout layout = VK_IMAGE_LAYOUT_GENERAL;
    if (h) {
        view_t v;
        int hv;
        const VkTexImage *img = vk_texture_by_id_locked(&ex->tex_pool, (int)(h & 0xfffff), &v, &hv);
        if (img) view = get_view(ex, img, &v, hv, r->type, storage), *image = img->image;
        if (img && storage) vk_texture_storage_bound_locked(img);
        if (img && !storage && ex->nfbl && in_fbl(ex, img->image)) layout = VK_IMAGE_LAYOUT_ATTACHMENT_FEEDBACK_LOOP_OPTIMAL_EXT;
        if (!storage && !separate) {
            // A depth texture sampled without a compare reads one texel on the Switch, whatever the sampler's filter:
            // blending neighbouring depths puts reconstructed positions in mid-air at object edges (shadow masks).
            int sid = (int)(h >> 20 & 0xfff);
            int point = img && (img->aspect & VK_IMAGE_ASPECT_DEPTH_BIT) && !(r->type & 0x400) &&
                        vk_exec_view_aspect(img, &v, hv) != VK_IMAGE_ASPECT_STENCIL_BIT;
            samp = point ? vk_sampler_point_by_id_locked(&ex->samp_pool, sid) : vk_sampler_by_id_locked(&ex->samp_pool, sid);
        }
    }
    if (!view) {
        int di = dummy_index(res_view_type(r->type), ms);
        view = storage ? storage_dummy(dc, di, r->format) : standins.img[di].view;
    }
    if (!samp) samp = r->type & 0x400 ? standins.samp_shadow : standins.samp;
    *out = (VkDescriptorImageInfo){separate || storage ? VK_NULL_HANDLE : samp, view, layout};
}

// ---- depth twins: colour images under a compare sampler in a compute shader
// TotK's compute passes sample an R32_SFLOAT texture through a shadow sampler. Maxwell compares any single-channel
// float or unorm texel; Vulkan only formats with SAMPLED_IMAGE_DEPTH_COMPARISON (VUID-vkCmdDispatch-None-06479), which
// AMD's drivers do not give R32_SFLOAT, so the result there is undefined. Such an image gets a depth twin of the same
// size and bits (R32_SFLOAT -> D32_SFLOAT, R16_UNORM -> D16_UNORM), copied through a buffer right before each dispatch
// that samples it (a dispatch is outside any render pass), and the dispatch samples the twin. A copy cannot go inside
// a render pass, so a draw that samples such an image (and does not render into it) ends its pass first, copies, and
// opens the pass again (twin_prepare); the pass's later draws sample the same twin (Twin.pass). Cost: one pass restart
// per pass that samples such an image. A helper's draws that would need a twin are handed back (vk_spec_fail in
// twin_prepare). A slice cannot end its pass either: vk_exec.c par_start copies the twins the target set's slices needed
// before, ahead of the pass (vk_exec_draw_twins_copy), and the slices read their views from the pass's snapshot
// (TwinSnap); a draw that finds none keeps the colour image, and the target set learns the texture (vk_exec_par_twin).
// Design: Savage Wind Recomp runtime/nvn/vulkan/exec.c depth_twin_update
// (https://github.com/Revivedx/SavageWindRecomp, MIT); the code is ours. DKB_DEPTH_TWIN=0: off.
#define TWIN_MAX (64u << 20)   // bytes of the largest twin
typedef struct { VkImage src, img; VmaAllocation mem; VkImageView view[2]; uint32_t w, h, layers, pass; VkFormat fmt; } Twin;   // pass: VkExec.pass_serial it was copied for
static Twin twins[TWINS];
static unsigned twin_next;
static uint32_t twin_pass;   // the last pass twin_prepare copied twins for (a cheap test before any lookup)
static VkBuffer twin_buf;
static VmaAllocation twin_buf_mem;
static VkDeviceSize twin_buf_cap;
DRAW_SHARED TwinSnap twin_snap[VK_EXEC_UPD_SNAPS];   // the replay thread writes them (vk_exec_draw_twins_snap), slices read

static void twin_free(void *arg) {   // completion thread, after the last submission that may sample it
    Twin *t = arg;
    VkCtx *c = vk_ctx();
    for (int k = 0; k < 2; k++)
        if (t->view[k]) vkDestroyImageView(c->device, t->view[k], NULL);
    vmaDestroyImage(c->vma, t->img, t->mem);
    free(t);
}

typedef struct { VkBuffer buf; VmaAllocation mem; } TwinBuf;
static void twin_buf_free(void *arg) {   // completion thread, after the last submission that may copy through it
    TwinBuf *b = arg;
    vmaDestroyBuffer(vk_ctx()->vma, b->buf, b->mem);
    free(b);
}

// The depth format that stands in for the colour format src under a compare sampler; UNDEFINED when src needs none.
static VkFormat twin_df(VkFormat src) {
    static int on = -1;
    if (on < 0) on = rt_knob("DEPTH_TWIN", "1");
    VkFormat df = src == VK_FORMAT_R32_SFLOAT ? VK_FORMAT_D32_SFLOAT
                : src == VK_FORMAT_R16_UNORM  ? VK_FORMAT_D16_UNORM : VK_FORMAT_UNDEFINED;
    if (!on || !df) return VK_FORMAT_UNDEFINED;
    static int compares[2] = {-1, -1};   // per source format: the driver compares it as it is
    int i = df == VK_FORMAT_D16_UNORM;
    if (compares[i] < 0) {
        VkFormatProperties3 p3 = {.sType = VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_3};
        VkFormatProperties2 p2 = {.sType = VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_2, .pNext = &p3};
        vkGetPhysicalDeviceFormatProperties2(vk_ctx()->phys, src, &p2);
        compares[i] = (p3.optimalTilingFeatures & VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_DEPTH_COMPARISON_BIT) != 0;
        rt_log("vk_exec: %s under a compare sampler: %s", i ? "R16_UNORM" : "R32_SFLOAT",
               compares[i] ? "compared by the driver" : "sampled through a depth twin");
    }
    return compares[i] ? VK_FORMAT_UNDEFINED : df;
}

static VkFormat twin_format(const VkTexImage *img) {
    if ((img->aspect & VK_IMAGE_ASPECT_DEPTH_BIT) || img->samples > 1 || img->depth > 1) return VK_FORMAT_UNDEFINED;
    return twin_df(img->format);
}

// pass_restart: the twins copied for pass old belong to pass now.
static void twins_restamp(uint32_t old, uint32_t now) {
    for (int i = 0; i < TWINS; i++)
        if (twins[i].img && twins[i].pass == old) twins[i].pass = now;
    if (twin_pass == old) twin_pass = now;
}

static void twins_release(VkCtx *c) {
    for (int i = 0; i < TWINS; i++) {
        for (int k = 0; k < 2; k++)
            if (twins[i].view[k]) vkDestroyImageView(c->device, twins[i].view[k], NULL);
        if (twins[i].img) vmaDestroyImage(c->vma, twins[i].img, twins[i].mem);
    }
    memset(twins, 0, sizeof twins);
    if (twin_buf) vmaDestroyBuffer(c->vma, twin_buf, twin_buf_mem);
    twin_buf = VK_NULL_HANDLE, twin_buf_mem = NULL, twin_buf_cap = 0;
}

static Twin *twin_find(const VkTexImage *img, VkFormat df, uint32_t layers) {
    for (int i = 0; i < TWINS; i++)
        if (twins[i].img && twins[i].src == img->image && twins[i].w == img->width && twins[i].h == img->height &&
            twins[i].layers == layers && twins[i].fmt == df)
            return &twins[i];
    return NULL;
}

// The twin of img holding img's current texels, the copies recorded into ex->cb; NULL when img needs none or it cannot
// be made.
static Twin *twin_update(VkExec *ex, const VkTexImage *img) {
    VkFormat df = twin_format(img);
    if (!df) return NULL;
    if (!IS_HELPER(DC_OF(ex))) vk_sync_mark(ex->cb, 2 | 254ull << 2);   // DKB_PASS_GPU: the copy's GPU time
    VkCtx *c = vk_ctx();
    uint32_t bpp = df == VK_FORMAT_D32_SFLOAT ? 4 : 2, layers = img->layers ? img->layers : 1;
    VkDeviceSize bytes = (VkDeviceSize)img->width * img->height * layers * bpp;
    if (bytes > TWIN_MAX) return NULL;
    if (bytes > twin_buf_cap) {   // one copy buffer, grown; the old one goes after the submission being recorded
        VkDeviceSize want = twin_buf_cap ? twin_buf_cap * 2 : 1u << 16;
        while (want < bytes) want *= 2;
        VkBufferCreateInfo bi = {.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = want,
                                 .usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT};
        VmaAllocationCreateInfo ai = {.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE};
        VkBuffer nb;
        VmaAllocation nm;
        if (vmaCreateBuffer(c->vma, &bi, &ai, &nb, &nm, NULL) != VK_SUCCESS) return NULL;
        if (twin_buf) {
            TwinBuf *old = malloc(sizeof *old);
            if (!old) rt_fatal("vk: out of memory (depth twin)");
            *old = (TwinBuf){twin_buf, twin_buf_mem};
            vk_completion_add(vk_sync_issued() + 1, twin_buf_free, old);
        }
        twin_buf = nb, twin_buf_mem = nm, twin_buf_cap = want;
    }
    Twin *t = twin_find(img, df, layers);
    if (!t) {
        t = &twins[twin_next++ % TWINS];
        if (t->img) {   // the submission being recorded may still sample the replaced twin
            Twin *old = malloc(sizeof *old);
            if (!old) rt_fatal("vk: out of memory (depth twin)");
            *old = *t;
            vk_completion_add(vk_sync_issued() + 1, twin_free, old);
        }
        *t = (Twin){.src = img->image, .w = img->width, .h = img->height, .layers = layers, .fmt = df};
        VkImageCreateInfo ci = {.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, .imageType = VK_IMAGE_TYPE_2D, .format = df,
                                .extent = {img->width, img->height, 1}, .mipLevels = 1, .arrayLayers = layers,
                                .samples = VK_SAMPLE_COUNT_1_BIT, .tiling = VK_IMAGE_TILING_OPTIMAL,
                                .usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT};
        VmaAllocationCreateInfo ai = {.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE};
        if (vmaCreateImage(c->vma, &ci, &ai, &t->img, &t->mem, NULL) != VK_SUCCESS) {
            *t = (Twin){0};
            return NULL;
        }
        for (int k = 0; k < 2; k++) {
            VkImageViewCreateInfo vi = {.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, .image = t->img,
                                        .viewType = k ? VK_IMAGE_VIEW_TYPE_2D_ARRAY : VK_IMAGE_VIEW_TYPE_2D, .format = df,
                                        .subresourceRange = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, k ? layers : 1}};
            if (vkCreateImageView(c->device, &vi, NULL, &t->view[k]) != VK_SUCCESS) t->view[k] = VK_NULL_HANDLE;
        }
        static int nlog;
        if (nlog++ < 8)
            rt_log("vk_exec: depth twin %ux%ux%u %s for a compare sampler", img->width, img->height,
                   layers, df == VK_FORMAT_D32_SFLOAT ? "D32_SFLOAT" : "D16_UNORM");
    }
    // The source's earlier writes and the twin's earlier readers before the copies; the twin's old texels are dropped.
    VkMemoryBarrier2 m0 = {.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2, .srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                           .srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT, .dstStageMask = VK_PIPELINE_STAGE_2_COPY_BIT,
                           .dstAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT};
    VkImageMemoryBarrier2 ib = {.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
                                .srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                                .dstStageMask = VK_PIPELINE_STAGE_2_COPY_BIT, .dstAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT,
                                .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED, .newLayout = VK_IMAGE_LAYOUT_GENERAL,
                                .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED, .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                                .image = t->img, .subresourceRange = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, layers}};
    VkDependencyInfo d0 = {.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .memoryBarrierCount = 1, .pMemoryBarriers = &m0,
                           .imageMemoryBarrierCount = 1, .pImageMemoryBarriers = &ib};
    vkCmdPipelineBarrier2(ex->cb, &d0);
    VkBufferImageCopy src = {.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, layers},
                             .imageExtent = {img->width, img->height, 1}};
    vkCmdCopyImageToBuffer(ex->cb, img->image, VK_IMAGE_LAYOUT_GENERAL, twin_buf, 1, &src);
    VkMemoryBarrier2 m1 = {.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2, .srcStageMask = VK_PIPELINE_STAGE_2_COPY_BIT,
                           .srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT, .dstStageMask = VK_PIPELINE_STAGE_2_COPY_BIT,
                           .dstAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT};
    VkDependencyInfo d1 = {.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .memoryBarrierCount = 1, .pMemoryBarriers = &m1};
    vkCmdPipelineBarrier2(ex->cb, &d1);
    VkBufferImageCopy dst = {.imageSubresource = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 0, layers},
                             .imageExtent = {img->width, img->height, 1}};
    vkCmdCopyBufferToImage(ex->cb, twin_buf, t->img, VK_IMAGE_LAYOUT_GENERAL, 1, &dst);
    // The twin's texels before the dispatch; the source's next writers and the buffer's next copy after these copies.
    VkMemoryBarrier2 m2 = {.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2, .srcStageMask = VK_PIPELINE_STAGE_2_COPY_BIT,
                           .srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT, .dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                           .dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT};
    VkDependencyInfo d2 = {.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .memoryBarrierCount = 1, .pMemoryBarriers = &m2};
    vkCmdPipelineBarrier2(ex->cb, &d2);
    ex->recorded += 5;
    return t;
}

// The entry of snapshot s that is img's depth twin; -1 when it has none.
static int twin_snap_find(const TwinSnap *s, const VkTexImage *img) {
    VkFormat df = s && s->n ? twin_format(img) : VK_FORMAT_UNDEFINED;
    uint32_t layers = img->layers ? img->layers : 1;
    for (int i = 0; df && i < s->n; i++)
        if (s->t[i].src == img->image && s->t[i].w == img->width && s->t[i].h == img->height && s->t[i].layers == layers &&
            s->t[i].fmt == df)
            return i;
    return -1;
}

// The image descriptor of slot h; in a dispatch, a compare-sampled colour image the driver cannot compare is swapped
// for its depth twin.
static void tex_info(VkExec *ex, const GfxShaderRes *r, uint64_t h, int storage, int separate, uint32_t gen,
                     uint32_t ep, uint32_t sg, int *locked, VkDescriptorImageInfo *out) {
    DrawCtx *const dc = DC_OF(ex);
    tex_info_lookup(ex, r, h, storage, separate, gen, ep, sg, locked, out);
    int on = IN_SLICE(dc) ? dc->twv && dc->twv->n : dc->twin_dispatch || twin_pass == ex->pass_serial;
    if (!on || storage || separate || !h || !(r->type & 0x400)) return;
    VkImageViewType vt = res_view_type(r->type);
    if (vt != VK_IMAGE_VIEW_TYPE_2D && vt != VK_IMAGE_VIEW_TYPE_2D_ARRAY) return;
    if (!*locked) vk_texture_lock(), *locked = 1;
    const VkTexImage *img = vk_texture_by_id_locked(&ex->tex_pool, (int)(h & 0xfffff), NULL, NULL);
    Twin *t = NULL;
    VkImageView v = VK_NULL_HANDLE;
    if (img && IN_SLICE(dc)) {   // a slice's draw: the pass's snapshot
        int i = twin_snap_find(dc->twv, img);
        if (i >= 0) v = dc->twv->t[i].view[vt == VK_IMAGE_VIEW_TYPE_2D_ARRAY];
    } else if (img && dc->twin_dispatch) t = twin_update(ex, img);
    else if (img && twin_format(img)) {   // a draw: the twin twin_prepare copied for this pass, if any
        t = twin_find(img, twin_format(img), img->layers ? img->layers : 1);
        if (t && t->pass != ex->pass_serial) t = NULL;
    }
    if (t) v = t->view[vt == VK_IMAGE_VIEW_TYPE_2D_ARRAY];
    if (v) out->imageView = v, out->imageLayout = VK_IMAGE_LAYOUT_GENERAL;
}

// Before the pipeline lookup of a draw: the compare-sampled colour images of its shaders that need a depth twin and
// have none for this pass (and are not its attachments) are copied between ending the pass and opening it again.
static void twin_prepare(VkExec *ex, const GfxShader *vs, const GfxShader *fs) {
    DrawCtx *const dc = DC_OF(ex);
    if (!ex->in_pass || (!twin_df(VK_FORMAT_R32_SFLOAT) && !twin_df(VK_FORMAT_R16_UNORM))) return;
    int fast = draw_fast_on();
    int twv_n = dc->twv ? dc->twv->n : 0;
    uint32_t sg = 0;
    if (fast) {
        descriptor_state(ex);
        sg = dc->desc_last.slots_gen;
        if (dc->TW_MEMO.valid && dc->TW_MEMO.ex == ex && dc->TW_MEMO.vs == vs && dc->TW_MEMO.fs == fs &&
            dc->TW_MEMO.tser == ex->tex_serial && dc->TW_MEMO.pass == ex->pass_serial &&
            dc->TW_MEMO.desc == dc->descriptor_serial && dc->TW_MEMO.sg == sg && dc->TW_MEMO.twv_n == twv_n)
            return;
    } else {
        dc->TW_MEMO.valid = 0;
    }
    const GfxShader *const sh[2] = {fs, vs};
    uint64_t ids[TWINS];
    VkImage seen[TWINS];
    int n = 0, locked = 0;
    for (int s = 0; s < 2; s++) {
        if (!sh[s]) continue;
        typeof(dc->tw_cmp[0]) *tc = NULL;
        if (fast) {
            tc = &dc->tw_cmp[((uint32_t)((uintptr_t)sh[s] >> 4) * 0x9e3779b1u) >> 26];
            if (tc->sh == sh[s] && !tc->has) continue;
        }
        const GfxShaderRes *res;
        int nr = gfx_shader_resources(sh[s], GFX_RES_TEX, &res);
        int st = nvn_stage_of(gfx_shader_stage(sh[s]));
        int any_cmp = 0;
        for (int r = 0; st >= 0 && r < nr; r++) {
            VkImageViewType vt = res_view_type(res[r].type);
            if (!(res[r].type & 0x400) || res[r].separate || (vt != VK_IMAGE_VIEW_TYPE_2D && vt != VK_IMAGE_VIEW_TYPE_2D_ARRAY))
                continue;
            any_cmp = 1;
            for (int k = 0; k < (res[r].count ? res[r].count : 1); k++) {
                int slot = res[r].slot + k;
                uint64_t h = slot >= 0 && slot < 128 ? ex->tex[st][slot] : 0;
                if (!h) continue;
                // Most compare-sampled textures need no twin, and whether one does follows from the image its slot
                // resolves to, which stays while the slot's token does: those are answered here without the texture
                // lock, which every slice of the pass takes here for each of its draws. The token is read before the
                // lookup, so a slot registered again in between leaves an entry under the old token, which never
                // comes back.
                uint32_t id = (uint32_t)(h & 0xfffff);
                uint64_t tok = token_of(ex, h);
                typeof(dc->tw[0]) *w = &dc->tw[(id ^ id >> 6) & 63];
                if (tok && w->tok == tok && w->id == id && w->pool == ex->tex_pool.addr) continue;
                if (!locked) vk_texture_lock(), locked = 1;
                const VkTexImage *img = vk_texture_by_id_locked(&ex->tex_pool, (int)id, NULL, NULL);
                VkFormat df = img ? twin_format(img) : VK_FORMAT_UNDEFINED;
                if (img && (!df || (VkDeviceSize)img->width * img->height * (img->layers ? img->layers : 1) * 4 > TWIN_MAX)) {
                    *w = (typeof(*w)){ex->tex_pool.addr, tok, id};   // needs no twin while the token stays
                    continue;
                }
                if (!df || n == TWINS) continue;
                int skip = 0;
                for (int i = 0; i < n; i++) skip |= seen[i] == img->image;
                for (uint32_t i = 0; i < 9; i++) {
                    const VkExecTarget *t = i < 8 ? &ex->color[i] : &ex->depth;
                    skip |= !(i < 8 && i >= ex->pass_ncolor) && t->image == img->image;
                }
                if (skip) continue;
                if (IN_SLICE(dc)) {   // twins[] is the replay thread's: a slice has its pass's snapshot
                    if (twin_snap_find(dc->twv, img) >= 0) continue;
                } else {
                    Twin *t = twin_find(img, df, img->layers ? img->layers : 1);
                    if (t && t->pass == ex->pass_serial) continue;
                }
                seen[n] = img->image, ids[n++] = h;
            }
        }
        if (tc) tc->sh = sh[s], tc->has = (int8_t)any_cmp;
    }
    if (locked) vk_texture_unlock();
    if (!n) {
        if (fast)
            dc->TW_MEMO = (typeof(dc->TW_MEMO)){1, ex, vs, fs, dc->descriptor_serial, ex->tex_serial, ex->pass_serial, sg, twv_n};
        return;
    }
    // A slice cannot end the pass: its draw keeps the colour image, and the target set learns the texture, whose twin
    // vk_exec.c par_start copies before its next sliced pass begins.
    if (n && IN_SLICE(dc)) {
        for (int i = 0; i < n; i++) vk_exec_par_twin((uint32_t)(ids[i] & 0xfffff));
        return;
    }
    if (!n || (IS_HELPER(dc) && vk_spec_fail(VK_SPEC_FEEDBACK))) return;   // the replay thread's pass would restart
    if (!HELPER_COPY)   // the target set learns them for its sliced passes
        for (int i = 0; i < n; i++) vk_exec_par_twin_seen(ex, (uint32_t)(ids[i] & 0xfffff));
    uint32_t old = ex->pass_serial;
    vk_exec_pass_end(ex);
    Twin *made[TWINS];
    vk_texture_lock();
    for (int i = 0; i < n; i++) {
        const VkTexImage *img = vk_texture_by_id_locked(&ex->tex_pool, (int)(ids[i] & 0xfffff), NULL, NULL);
        made[i] = img ? twin_update(ex, img) : NULL;
    }
    vk_texture_unlock();
    vk_exec_pass_begin(ex);
    int any = 0;
    for (int i = 0; i < n; i++) any |= made[i] != NULL;
    if (!any) return;   // no twin could be made: leave twin_pass alone, or every later draw would restart the pass
    twins_restamp(old, ex->pass_serial);   // the twins an earlier restart of this pass made
    for (int i = 0; i < n; i++)
        if (made[i]) made[i]->pass = ex->pass_serial;   // an evicted twin's slot holds a twin copied just now
    twin_pass = ex->pass_serial;
    dc->frame->twin_restarts++;
}

#ifndef VK_EXEC_DRAW_HELPER   // the replay thread's, from vk_exec.c par_start
// The twins vk_exec_draw_twins_copy copied for the pass about to begin, by value as each was copied: twin_update takes
// twins[] slots round-robin, so a later id of the same pass may take the slot an earlier one's twin is in (its image
// then goes after the submission, which holds the pass, and its views stay valid until then). The pointer stamps the
// slot with the pass only while it still holds that twin.
static struct { Twin *slot; VkImage img; typeof(((TwinSnap *)0)->t[0]) v; } twin_par[TWINS];
static int twin_npar;

int vk_exec_draw_twins_copy(VkExec *ex, const uint32_t *ids, int n, uint32_t *gone) {
    twin_npar = 0, *gone = 0;
    if (!twin_df(VK_FORMAT_R32_SFLOAT) && !twin_df(VK_FORMAT_R16_UNORM)) return 0;
    vk_texture_lock();
    for (int i = 0; i < n && twin_npar < TWINS; i++) {
        const VkTexImage *img = vk_texture_by_id_locked(&ex->tex_pool, (int)ids[i], NULL, NULL);
        if (!img || !twin_format(img) ||
            (VkDeviceSize)img->width * img->height * (img->layers ? img->layers : 1) * 4 > TWIN_MAX) {
            *gone |= 1u << i;   // the slot holds another texture now, or one twin_prepare would not twin
            continue;
        }
        int skip = 0;   // an attachment of the pass is sampled as it is (twin_prepare)
        for (uint32_t k = 0; k < 9; k++) skip |= (k < 8 ? &ex->color[k] : &ex->depth)->image == img->image;
        for (int k = 0; k < twin_npar; k++) skip |= twin_par[k].v.src == img->image;
        Twin *t = skip ? NULL : twin_update(ex, img);
        if (t)
            twin_par[twin_npar++] = (typeof(twin_par[0])){t, t->img, {t->src, t->w, t->h, t->layers, t->fmt, {t->view[0], t->view[1]}}};
    }
    vk_texture_unlock();
    if (twin_npar) DC_OF(ex)->frame->twin_sliced += (uint64_t)twin_npar;
    return twin_npar;
}

void vk_exec_draw_twins_snap(VkExec *ex, int snap, int copied) {
    TwinSnap *s = &twin_snap[snap];
    s->n = 0;
    for (int i = 0; i < copied && i < twin_npar; i++) {
        Twin *t = twin_par[i].slot;
        if (t->img == twin_par[i].img) t->pass = ex->pass_serial;   // the slot still holds this twin
        s->t[s->n++] = twin_par[i].v;
    }
    if (s->n) twin_pass = ex->pass_serial;
    twin_npar = 0;
}
#endif

#ifndef VK_EXEC_DRAW_HELPER   // draw_main's counts
#define SLICE_THREADS 16
static DrawCtx *slice_ctx[SLICE_THREADS];   // the slice threads' contexts (vk_exec_draw_slices_begin)
void vk_exec_pool_counts(uint64_t *created, uint64_t *taken) {   // DKB_TRACE=perf, replay thread
    *created = draw_main.pools_created, *taken = draw_main.pools_taken;
    for (int k = 0; k < SLICE_THREADS; k++)   // and the slice threads' (read while they may record: a trace count)
        if (slice_ctx[k])
            *created += __atomic_load_n(&slice_ctx[k]->pools_created, __ATOMIC_RELAXED),
            *taken += __atomic_load_n(&slice_ctx[k]->pools_taken, __ATOMIC_RELAXED);
}
#endif

static VkDescriptorSet alloc_set(VkExec *ex, VkDescriptorSetLayout layout) {
    DrawCtx *const dc = DC_OF(ex);
    CbRes *r = cb_res(ex);
    VkCtx *c = vk_ctx();
    for (int attempt = 0; attempt < 2; attempt++) {
        if (r->npools) {
            VkDescriptorSetAllocateInfo ai = {.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
                                              .descriptorPool = r->pools[r->npools - 1], .descriptorSetCount = 1,
                                              .pSetLayouts = &layout};
            VkDescriptorSet set;
            VkResult res = vkAllocateDescriptorSets(c->device, &ai, &set);
            if (res == VK_SUCCESS) return set;
            if (res != VK_ERROR_OUT_OF_POOL_MEMORY && res != VK_ERROR_FRAGMENTED_POOL) rt_fatal("vk: descriptor set allocation failed (%d)", (int)res);
        }
        // 1024 sets a pool (256 before). In a profile of a busy area on an RX 9070 XT, alloc_set took about 5% of the
        // render thread, half of it in kernel calls (win32u) under vkAllocateDescriptorSets: a pool's first sets and a
        // new pool cost a driver allocation. Fewer, larger pools make that rarer. DKB_TRACE=perf counts the pools
        // created (vk_exec_pool_counts).
        static const VkDescriptorPoolSize sizes[] = {
            {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 16384}, {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, 16384},
            {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 8192},
            {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 16384}, {VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 4096},
            {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 4096}, {VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER, 1024},
            {VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER, 1024}};
        VkDescriptorPoolCreateInfo pi = {.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, .maxSets = 1024,
                                         .poolSizeCount = sizeof sizes / sizeof sizes[0], .pPoolSizes = sizes};
        if (r->npools == r->cpools) r->pools = grow(r->pools, &r->cpools, sizeof *r->pools);
        VkDescriptorPool pool = VK_NULL_HANDLE;
        plat_mutex_lock(&spare_lock);
        if (nspare_pool) pool = spare_pool[--nspare_pool];
        plat_mutex_unlock(&spare_lock);
        if (!pool) {
            if (vkCreateDescriptorPool(c->device, &pi, NULL, &pool) != VK_SUCCESS) rt_fatal("vk: descriptor pool failed");
            dc->pools_created++;
        }
        dc->pools_taken++;
        r->pools[r->npools++] = pool;
    }
    rt_fatal("vk: descriptor set allocation failed twice");
    return VK_NULL_HANDLE;
}

static void support_in(const VkExec *ex, float in[3]) {   // what gfx_support_fill reads: viewport size, point size
    in[0] = ex->in_pass && ex->has_vp ? ex->vp[0][2] : (float)ex->pass_w;
    in[1] = ex->in_pass && ex->has_vp ? ex->vp[0][3] : (float)ex->pass_h;
    in[2] = ex->point_size > 0 ? ex->point_size : 1.0f;
}

// DKB_BIND_STATS=1: bindings and descriptors per draw of each stage (Task 2.2's choice of the pushed stage), and how
// often a draw repeats the previous one, logged every 20000 draws: pushes recorded and skipped, allocated sets written
// and reused, stage texture-type recomputations (answers_for), draws with the previous draw's program, bound state
// and textures (shaders and pipeline would be the same) and those that also have its buffers and viewport (all
// descriptors would be the same). BS is declared beside DS.
static int bind_stats_on(DrawCtx *dc) {
    if (dc->BS.on < 0) {
        const char *e = cfg_get("DKB_BIND_STATS");
        dc->BS.on = e && *e && strcmp(e, "0");
    }
    return dc->BS.on;
}

static void bind_stats(DrawCtx *dc, const VkPipeInfo *info) {
    if (!bind_stats_on(dc) || info->bind_point != VK_PIPELINE_BIND_POINT_GRAPHICS) return;
    for (uint32_t i = 0; i < info->n_bindings; i++) {
        const VkPipeBinding *b = &info->bindings[i];
        int fs = info->n_sets > 1 ? b->set : !(b->stages & VK_SHADER_STAGE_VERTEX_BIT);
        dc->BS.bind[fs]++, dc->BS.desc[fs] += b->count ? b->count : 1;
    }
    if (++dc->BS.draws % 20000 == 0) {
        double d = (double)dc->BS.draws;
        rt_log("vk_exec: per draw over %llu draws: vertex %.2f bindings %.2f descriptors, fragment %.2f bindings %.2f descriptors",
               (unsigned long long)dc->BS.draws, dc->BS.bind[0] / d, dc->BS.desc[0] / d, dc->BS.bind[1] / d, dc->BS.desc[1] / d);
        rt_log("vk_exec: per draw: pushes %.3f skipped %.3f, sets written %.3f reused %.3f, texture types %.3f; "
               "same program and state as the draw before %.3f, also same buffers %.3f; descriptor builds skipped %.3f",
               dc->BS.push / d, dc->BS.push_skip / d, dc->BS.set_new / d, dc->BS.set_reuse / d, dc->BS.ac_miss / d, dc->BS.same_prog / d,
               dc->BS.same_all / d, dc->BS.bind_skip / d);
        if (dc->BSF.n) {
            double s = (double)dc->BSF.n;
            char f[512];
            size_t at = 0;
            for (int i = 0; i < BSF_N; i++)
                if (dc->BSF.field[i] && at < sizeof f)
                    at += (size_t)snprintf(f + at, sizeof f - at, "%s%s %.3f", at ? ", " : "", BSF_NAME[i],
                                           dc->BSF.field[i] / s);
            rt_log("vk_exec: descriptor rebuilds: header %.3f, body %.3f, of %llu builds "
                   "(body compared after a bind op %.3f); rebuilt on a new pipeline %.3f, on a bind op %.3f; "
                   "header fields that differed: %s",
                   dc->BSF.hdr / s, dc->BSF.body / s, (unsigned long long)dc->BSF.n, dc->BSF.forced / s, dc->BSF.pipe_chg / s,
                   dc->BSF.gen_chg / s, at ? f : "none");
            char g[256];
            size_t gt = 0;
            for (int i = 0; i < 7; i++)
                if (dc->BSF.cls[i] && gt < sizeof g)
                    gt += (size_t)snprintf(g + gt, sizeof g - gt, "%s%s %.3f", gt ? ", " : "", RS_CLS_NAME[i],
                                           dc->BSF.cls[i] / s);
            rt_log("vk_exec: descriptor rebuilds: bound state that differed first: %s", gt ? g : "none");
        }
    }
}

// The bound state a draw reads, compared with the previous draw's (DKB_BIND_STATS only).
static void repeat_stats(const VkExec *ex, const VkPipeInfo *info) {
    DrawCtx *const dc = DC_OF(ex);
    static _Thread_local struct {   // per recording thread: each compares its own draws (not "cur", the CbRes macro)
        const prog_t *prog;
        VkPipeState pipe;
        uint64_t tex[2][128], img[2][32];
        const VkPipeInfo *info;
        p_bind_buf ubo[2][18], ssbo[2][16];
        float vp[6], point_size;
    } last, now;
    if (!bind_stats_on(dc)) return;
    memset(&now, 0, sizeof now);
    now.prog = ex->prog, now.pipe = ex->pipe, now.info = info;
    const int st[2] = {NVN_STAGE_VS, NVN_STAGE_FS};
    for (int k = 0; k < 2; k++) {
        memcpy(now.tex[k], ex->tex[st[k]], sizeof now.tex[k]), memcpy(now.img[k], ex->img[st[k]], sizeof now.img[k]);
        memcpy(now.ubo[k], ex->ubo[st[k]], sizeof now.ubo[k]), memcpy(now.ssbo[k], ex->ssbo[st[k]], sizeof now.ssbo[k]);
    }
    memcpy(now.vp, ex->vp[0], sizeof now.vp), now.point_size = ex->point_size;
    size_t prog_part = offsetof(typeof(now), info);
    if (!memcmp(&now, &last, prog_part)) {
        dc->BS.same_prog++;
        if (!memcmp((const char *)&now + prog_part, (const char *)&last + prog_part, sizeof now - prog_part)) dc->BS.same_all++;
    }
    last = now;
}

// DKB_MERGE_STATS=1: how many draws one instanced draw could replace, counted before any merging
// exists. A draw continues the previous draw's run when both have the same command buffer, pass, pipeline, fixed
// state, textures, samplers, images, storage buffers, vertex buffers and draw arguments, no barrier or uniform update
// lies between them, and both draw one instance from base instance 0. Only the uniform blocks and the graphics root
// push constants may differ: such a run could be one draw of that many instances if its shaders read the per-draw data
// by the instance index. Every 120 presented frames each recording thread logs, per frame: its draws, the runs of two
// or more and the draws in them, a run-length histogram, what the draws in those runs vary (blocks only the vertex
// stage reads, blocks the fragment stage reads, blocks that hold storage buffer addresses, push constants), the first
// difference that ended every other run, and the vertex program of the longest run. For the runs of MG_LONG draws or
// more a third line says which uniform slots varied per stage, and for the lowest varying slot (the vertex stage's if
// it has one) its size, whether the fragment stage binds the same range in the same slot, and whether its address moves
// by one constant stride through the run: then one bound range could cover the whole run, read at the instance's
// offset, without copying a block per draw. A run ended by the vertex buffers
// or the index range alone shares everything else: such draws could share one multi-draw instead. The snapshots cost
// microseconds a draw, so frame times measured with it on are not comparable. Sliced passes and helpers cut runs at
// their part edges: measure with DKB_REPLAY_THREADS=0 and no helpers for the ceiling of a whole frame.
enum { MG_INDIRECT, MG_CB, MG_PASS, MG_BARRIER, MG_UPDATE, MG_PIPE, MG_FIXED, MG_TEX, MG_SSBO, MG_INST, MG_KIND, MG_VBUF,
       MG_RANGE, MG_N };
static const char *const MG_NAME[MG_N] = {"indirect", "command buffer", "pass", "barrier", "uniform update", "pipeline",
                                          "fixed state", "textures", "storage buffers", "instanced", "draw kind",
                                          "vertex buffers", "index range"};
enum { MG_VAR_VS = 1, MG_VAR_FS = 2, MG_VAR_PTR = 4, MG_VAR_PUSH = 8 };
#define MG_BUCKETS 7   // run lengths 1, 2-3, 4-7, 8-15, 16-63, 64-255, 256 and more
#define MG_FRAMES 120
#define MG_LONG 16     // runs this long or longer are described slot by slot
#define MG_TALLY 8

typedef struct { int64_t v; uint64_t n; } MergeTally;

// What a draw reads, in the order merge_note compares it: the first differing part names the break.
typedef struct {
    VkCommandBuffer cb;
    uint32_t pass;
    int barrier;
    uint64_t upd;
    const prog_t *prog;
    const VkPipeInfo *info;
    VkPipeState s;
    float vp[16][6], depth_range[2], point_size, blend_color[4];
    p_scissor scissor;
    int has_vp, has_scissor;
    uint32_t st_vmask[2], st_wmask[2], st_ref[2];
    p_poly_offset poly_offset;
    p_prim_restart prim_restart;
    uint64_t tex[2][128], samp[2][128], img[2][32];
    p_bind_buf ssbo[2][16];
    NVNbufferRange vbuf[16];
    p_bind_buf ubo[2][18];
    uint32_t push[NVN2_ROOT_WORDS];
    int32_t kind, prim, count, first, itype, instances, base_instance;   // kind: 0 arrays, 1 indexed, 2 indirect
    uint64_t ibuf;
} MergeKey;

typedef struct {
    int ready;            // merge_prep filled key[cur] for the draw being recorded
    int have;             // key[!cur] holds the previous recorded draw
    int cur;
    uint64_t upd;         // uniform updates recorded by this thread (op_update_ub)
    MergeKey key[2];
    uint32_t len, var;    // the open run: draws, MG_VAR_* of its draws after the first
    struct {              // the open run's uniform slots, from its second draw (merge_note)
        uint32_t slots[2];    // the slots each stage reads that varied
        int track, tk;        // the slot followed and its stage (0 vertex, 1 fragment); track -1: none varies
        uint64_t prev, size;  // its last address and its first size
        int64_t stride;       // its address step between the first two draws
        int steady, same_size, shared;   // every step was stride; every size was size; the fragment stage bound the same
        uint64_t clo, chi;    // the followed slot's blocks of the open window: one 64 KiB range, at most 256 blocks
        uint32_t cn, chunks;  // blocks in the open window; windows closed before it
    } run;
    uint64_t frame0;      // the presented frame the window started at
    struct {              // the window merge_log reports and clears
        uint64_t draws, merged, saved, var_draws[4], clean, brk[MG_N], hist_runs[MG_BUCKETS], hist_draws[MG_BUCKETS];
        uint32_t longest;
        uint64_t longest_vs;
        uint64_t long_draws, slot_draws[2][18], shared, steady, irregular, size_changes, sizes_other, strides_other;
        MergeTally sizes[MG_TALLY], strides[MG_TALLY];
        uint64_t win_calls, copy_calls;   // instanced draws for those runs: one per 64 KiB window; one per 256 draws
    } w;
} MergeStats;

// DKB_MERGE_STATS is read once (-1: not yet). Each recording thread allocates its counters on its first draw with
// it on: as a thread-local struct they would take about 15 KiB in every thread of the process, guest threads included.
static int merge_stats = -1;
static _Thread_local MergeStats *MG;

static int merge_on(void) {
    if (merge_stats < 0) {
        const char *e = cfg_get("DKB_MERGE_STATS");
        merge_stats = e && *e && strcmp(e, "0");
    }
    if (!merge_stats) return 0;
    if (!MG) MG = calloc(1, sizeof *MG);   // kept for the thread's life
    return MG != NULL;
}

// The uniform slots (c3 and up, as ex->ubo indices) a stage of the pipeline reads, as blocks and as the source of
// storage buffer addresses (ubo_ptr_res).
static void merge_reads(const VkPipeInfo *info, uint32_t rd[2], uint32_t ptr[2]) {
    rd[0] = rd[1] = ptr[0] = ptr[1] = 0;
    for (uint32_t i = 0; i < info->n_bindings; i++) {
        const VkPipeBinding *b = &info->bindings[i];
        const GfxShaderRes *r = b->res;
        int st = nvn_stage_of(b->stage), k = st == NVN_STAGE_VS ? 0 : st == NVN_STAGE_FS ? 1 : -1;
        if (k < 0 || !r) continue;
        if (b->kind == GFX_RES_UBO) {
            for (uint32_t j = 0; j < (b->count ? b->count : 1u); j++) {
                int slot = r->slot + (int)j;
                if (slot >= 3 && slot - 3 < 18) rd[k] |= 1u << (slot - 3);
            }
        } else if (b->kind == GFX_RES_SSBO && ubo_ptr_res(r)) {
            ptr[k] |= 1u << (r->cbuf_slot - 3);
        }
    }
}

static int merge_bucket(uint32_t n) {
    return n <= 1 ? 0 : n <= 3 ? 1 : n <= 7 ? 2 : n <= 15 ? 3 : n <= 63 ? 4 : n <= 255 ? 5 : 6;
}

// n draws of value v into a table of the most common values; past MG_TALLY distinct values they go to *other.
static void merge_tally(MergeTally t[MG_TALLY], int64_t v, uint64_t n, uint64_t *other) {
    for (int i = 0; i < MG_TALLY; i++) {
        if (t[i].n && t[i].v == v) { t[i].n += n; return; }
        if (!t[i].n) { t[i].v = v, t[i].n = n; return; }
    }
    *other += n;
}

static size_t merge_tally_str(char *o, size_t cap, const MergeTally t[MG_TALLY], uint64_t other, double f) {
    size_t at = 0;
    for (int i = 0; i < MG_TALLY && t[i].n && at < cap; i++)
        at += (size_t)snprintf(o + at, cap - at, "%s%lld x %.0f", at ? ", " : "", (long long)t[i].v, t[i].n / f);
    if (other && at < cap) at += (size_t)snprintf(o + at, cap - at, "%sother %.0f", at ? ", " : "", other / f);
    if (!at) snprintf(o, cap, "none");
    return at;
}

// The followed slot's next block: in the open window when the window still spans at most 64 KiB (one uniform buffer
// range, the 4096 vec4 the translator declares) and 256 blocks, else in a new one.
static void merge_window(uint64_t addr, uint64_t size) {
    typeof(MG->run) *const r = &MG->run;
    uint64_t lo = addr < r->clo ? addr : r->clo, hi = addr + size > r->chi ? addr + size : r->chi;
    if (!r->cn) r->clo = addr, r->chi = addr + size, r->cn = 1;
    else if (hi - lo > 65536 || r->cn == 256) r->chunks++, r->clo = addr, r->chi = addr + size, r->cn = 1;
    else r->clo = lo, r->chi = hi, r->cn++;
}

// The open run ends; `last` is its last draw.
static void merge_close(DrawCtx *dc, const MergeKey *last) {
    if (!MG->len) return;
    if (MG->len >= MG_LONG) {
        uint64_t n = MG->len;
        MG->w.long_draws += n;
        for (int k = 0; k < 2; k++)
            for (int j = 0; j < 18; j++)
                if (MG->run.slots[k] >> j & 1) MG->w.slot_draws[k][j] += n;
        if (MG->run.track >= 0) {
            if (MG->run.shared) MG->w.shared += n;
            if (!MG->run.same_size) MG->w.size_changes += n;
            merge_tally(MG->w.sizes, (int64_t)MG->run.size, n, &MG->w.sizes_other);
            if (MG->run.steady) MG->w.steady += n, merge_tally(MG->w.strides, MG->run.stride, n, &MG->w.strides_other);
            else MG->w.irregular += n;
            MG->w.win_calls += MG->run.chunks + 1, MG->w.copy_calls += (n + 255) / 256;
        }
    }
    int b = merge_bucket(MG->len);
    MG->w.hist_runs[b]++, MG->w.hist_draws[b] += MG->len;
    if (MG->len >= 2) {
        MG->w.merged += MG->len, MG->w.saved += MG->len - 1;
        for (int i = 0; i < 4; i++)
            if (MG->var >> i & 1) MG->w.var_draws[i] += MG->len;
        if (!(MG->var & ~MG_VAR_VS)) MG->w.clean += MG->len;
        if (MG->len > MG->w.longest) MG->w.longest = MG->len, MG->w.longest_vs = stage_origin(dc, last->prog, NVN_STAGE_VS);
    }
    MG->len = 0, MG->var = 0;
}

static void merge_log(DrawCtx *dc, uint64_t frames) {
    double f = (double)frames;
    const char *who = IN_SLICE(dc) ? "slice" : IS_HELPER(dc) ? "helper" : "replay";
    char h[192], r[512];
    size_t at = 0;
    for (int i = 0; i < MG_BUCKETS && at < sizeof h; i++)
        at += (size_t)snprintf(h + at, sizeof h - at, "%s%.0f/%.0f", i ? " " : "", MG->w.hist_runs[i] / f, MG->w.hist_draws[i] / f);
    size_t rt = 0;
    for (int i = 0; i < MG_N && rt < sizeof r; i++)
        if (MG->w.brk[i]) rt += (size_t)snprintf(r + rt, sizeof r - rt, "%s%s %.0f", rt ? ", " : "", MG_NAME[i], MG->w.brk[i] / f);
    rt_log("vk_exec: merge stats (%s thread, per frame over %llu frames): %.0f draws, %.0f of them in %.0f runs of 2 or "
           "more (%.0f draw calls fewer); runs by length 1/2-3/4-7/8-15/16-63/64-255/256+ as runs/draws: %s",
           who, (unsigned long long)frames, MG->w.draws / f, MG->w.merged / f, (MG->w.merged - MG->w.saved) / f,
           MG->w.saved / f, h);
    rt_log("vk_exec: merge stats: draws in those runs that vary vertex-only blocks %.0f, fragment blocks %.0f, address "
           "blocks %.0f, push constants %.0f; runs varying vertex-only blocks or nothing %.0f draws; longest run %u "
           "draws, vertex program %016llx; runs ended by: %s",
           MG->w.var_draws[0] / f, MG->w.var_draws[1] / f, MG->w.var_draws[2] / f, MG->w.var_draws[3] / f, MG->w.clean / f,
           MG->w.longest, (unsigned long long)MG->w.longest_vs, rt ? r : "nothing");
    char sl[2][256], sz[256], sd[256];
    for (int k = 0; k < 2; k++) {
        size_t a = 0;
        for (int j = 0; j < 18 && a < sizeof sl[k]; j++)
            if (MG->w.slot_draws[k][j])
                a += (size_t)snprintf(sl[k] + a, sizeof sl[k] - a, "%sslot %d (c%d) %.0f", a ? ", " : "", j, j + 3,
                                      MG->w.slot_draws[k][j] / f);
        if (!a) snprintf(sl[k], sizeof sl[k], "none");
    }
    merge_tally_str(sz, sizeof sz, MG->w.sizes, MG->w.sizes_other, f);
    merge_tally_str(sd, sizeof sd, MG->w.strides, MG->w.strides_other, f);
    rt_log("vk_exec: merge stats: runs of %d or more, %.0f draws; varying slots, vertex: %s; fragment: %s; followed "
           "slot: fragment binds the same range %.0f, sizes (bytes x draws) %s, size changed in the run %.0f; address "
           "steps by a constant stride %.0f (stride x draws: %s), irregular %.0f",
           MG_LONG, MG->w.long_draws / f, sl[0], sl[1], MG->w.shared / f, sz, MG->w.size_changes / f, MG->w.steady / f, sd,
           MG->w.irregular / f);
    rt_log("vk_exec: merge stats: those runs as instanced draws: %.0f with the followed slot's blocks bound as 64 KiB "
           "windows, %.0f with them copied 256 at a time",
           MG->w.win_calls / f, MG->w.copy_calls / f);
    memset(&MG->w, 0, sizeof MG->w);
}

// prepare_draw_impl, once the draw will be recorded: what it reads besides its own arguments, into key[cur].
static void merge_prep(const VkExec *ex, const VkPipeInfo *info, const VkPipeState *s) {
    if (!merge_on()) return;
    MergeKey *k = &MG->key[MG->cur];
    memset(k, 0, sizeof *k);
    k->cb = ex->cb, k->pass = ex->pass_serial, k->barrier = ex->barrier_at, k->upd = MG->upd;
    k->prog = ex->prog, k->info = info;
    memcpy(&k->s, s, sizeof k->s);   // with its padding, as the pipeline memo compares it
    memcpy(k->vp, ex->vp, sizeof k->vp), memcpy(k->depth_range, ex->depth_range, sizeof k->depth_range);
    k->point_size = ex->point_size, memcpy(k->blend_color, ex->blend_color, sizeof k->blend_color);
    k->scissor = ex->scissor, k->has_vp = ex->has_vp, k->has_scissor = ex->has_scissor;
    memcpy(k->st_vmask, ex->st_vmask, sizeof k->st_vmask), memcpy(k->st_wmask, ex->st_wmask, sizeof k->st_wmask);
    memcpy(k->st_ref, ex->st_ref, sizeof k->st_ref);
    k->poly_offset = ex->poly_offset, k->prim_restart = ex->prim_restart;
    const int st[2] = {NVN_STAGE_VS, NVN_STAGE_FS};
    for (int i = 0; i < 2; i++) {
        memcpy(k->tex[i], ex->tex[st[i]], sizeof k->tex[i]), memcpy(k->samp[i], ex->samp[st[i]], sizeof k->samp[i]);
        memcpy(k->img[i], ex->img[st[i]], sizeof k->img[i]), memcpy(k->ssbo[i], ex->ssbo[st[i]], sizeof k->ssbo[i]);
        memcpy(k->ubo[i], ex->ubo[st[i]], sizeof k->ubo[i]);
    }
    memcpy(k->vbuf, ex->vbuf, sizeof k->vbuf);
    for (int w = 0; w < NVN2_ROOT_WORDS && w < 64; w++)   // only written words: the rest are not part of the draw
        if (ex->push_set[0][0] >> w & 1) k->push[w] = ex->push[0][0][w];
    MG->ready = 1;
}

#define MG_DIFF(a, b, field) memcmp(&(a)->field, &(b)->field, sizeof (a)->field)

// The draw prepared by merge_prep is recorded with these arguments: extend the open run or end it.
static void merge_note(VkExec *ex, int kind, int prim, int32_t count, int32_t first, int itype, uint64_t ibuf,
                       int32_t instances, int32_t base_instance) {
    if (!MG || !MG->ready) return;
    DrawCtx *const dc = DC_OF(ex);
    MG->ready = 0;
    MergeKey *n = &MG->key[MG->cur];
    const MergeKey *p = &MG->key[!MG->cur];
    n->kind = kind, n->prim = prim, n->count = count, n->first = first, n->itype = itype, n->ibuf = ibuf;
    n->instances = instances > 1 ? instances : 1, n->base_instance = base_instance;
    int why = -1;
    uint32_t var = 0;
    if (!MG->have) why = MG_N;   // the thread's first draw: a run starts without a counted break
    else if (n->kind == 2 || p->kind == 2) why = MG_INDIRECT;
    else if (n->cb != p->cb) why = MG_CB;
    else if (n->pass != p->pass) why = MG_PASS;
    else if (n->barrier != p->barrier) why = MG_BARRIER;
    else if (n->upd != p->upd) why = MG_UPDATE;
    else if (n->prog != p->prog || n->info != p->info || MG_DIFF(n, p, s)) why = MG_PIPE;
    else if (memcmp(n->vp, p->vp, offsetof(MergeKey, tex) - offsetof(MergeKey, vp))) why = MG_FIXED;
    else if (MG_DIFF(n, p, tex) || MG_DIFF(n, p, samp) || MG_DIFF(n, p, img)) why = MG_TEX;
    else if (MG_DIFF(n, p, ssbo)) why = MG_SSBO;
    else if (n->instances != 1 || p->instances != 1 || n->base_instance || p->base_instance) why = MG_INST;
    else if (n->kind != p->kind) why = MG_KIND;
    else if (MG_DIFF(n, p, vbuf)) why = MG_VBUF;
    else if (n->prim != p->prim || n->count != p->count || n->first != p->first || n->itype != p->itype || n->ibuf != p->ibuf)
        why = MG_RANGE;
    else {
        uint32_t rd[2], ptr[2], dv[2];
        merge_reads(n->info, rd, ptr);
        for (int i = 0; i < 2; i++) {
            uint32_t d = 0;
            for (int j = 0; j < 18; j++)
                if (n->ubo[i][j].addr != p->ubo[i][j].addr || n->ubo[i][j].size != p->ubo[i][j].size) d |= 1u << j;
            dv[i] = d & rd[i];
            if (dv[i]) var |= i ? MG_VAR_FS : MG_VAR_VS;
            if (d & ptr[i]) var |= MG_VAR_PTR;
        }
        if (MG_DIFF(n, p, push)) var |= MG_VAR_PUSH;
        typeof(MG->run) *const r = &MG->run;
        if (MG->len == 1) {   // the run's second draw: follow its lowest varying slot, the vertex stage's first
            memset(r, 0, sizeof *r);
            r->tk = dv[0] ? 0 : 1, r->track = dv[r->tk] ? __builtin_ctz(dv[r->tk]) : -1;
            if (r->track >= 0) {
                const p_bind_buf *a = &p->ubo[r->tk][r->track], *b = &n->ubo[r->tk][r->track];
                r->stride = (int64_t)(b->addr - a->addr), r->prev = b->addr, r->size = a->size;
                r->steady = 1, r->same_size = a->size == b->size;
                r->shared = r->tk == 0 && (rd[1] >> r->track & 1) && p->ubo[1][r->track].addr == a->addr &&
                            n->ubo[1][r->track].addr == b->addr;
                merge_window(a->addr, a->size), merge_window(b->addr, b->size);
            }
        } else if (r->track >= 0) {
            const p_bind_buf *b = &n->ubo[r->tk][r->track];
            r->steady &= (int64_t)(b->addr - r->prev) == r->stride;
            r->same_size &= b->size == r->size;
            r->shared &= n->ubo[1][r->track].addr == b->addr;
            r->prev = b->addr;
            merge_window(b->addr, b->size);
        }
        r->slots[0] |= dv[0], r->slots[1] |= dv[1];
    }
    if (why >= 0) {
        merge_close(dc, p);
        if (why < MG_N) MG->w.brk[why]++;
    } else {
        MG->var |= var;
        if (dc->DP.on > 0 && !IS_HELPER(dc)) {   // with DKB_DRAW_PROFILE: this draw's sections are what a merge saves
            for (int i = 0; i < DP_N; i++) dc->DP.cont[i] += dc->DP.last[i];
            dc->DP.cont_n++;
        }
    }
    MG->len++, MG->w.draws++, MG->have = 1, MG->cur = !MG->cur;
    uint64_t f = __atomic_load_n(&gfx_counters.frames, __ATOMIC_RELAXED);
    if (!MG->frame0) MG->frame0 = f ? f : 1;
    else if (f >= MG->frame0 + MG_FRAMES) {
        uint64_t frames = f - MG->frame0;
        merge_log(dc, frames);
        MG->frame0 = f;
    }
}

static int push_skip_on(void) {   // DKB_PUSH_SKIP=0: every graphics draw pushes its set again
    static int on = -1;
    if (on < 0) {
        on = cfg_bool("DKB_PUSH_SKIP");
    }
    return on;
}

// A graphics draw whose descriptor inputs equal the previous graphics draw's in this command buffer skips building its
// sets: every write would be the same, the push would be skipped and the allocated set reused without a bind (about a
// quarter of field and monsters2 draws, DKB_BIND_STATS). The inputs, compared and stored in place, are what
// bind_resources and its helpers read beyond the pipeline info's fixed bindings and the stand-ins:
// - the info (bindings, layouts), the program and its serial (the compiler-constant range of UBO slot 1);
// - vk_texture_slots_gen, vk_texture_epoch (a slot's image, view and once-per-submit storage check), vk_sampler_gen;
// - vk_mem_gen (buffer and offset of a span, mirror creation and per-submission sync);
// - the images in the feedback layout (the sampled layout);
// - per binding: the support inputs, c0's storage table and base instance, the bound uniform and storage ranges, the
//   texture and image handles (RsList; compared only when a bind op ran since the last draw, bind_gen);
// - storage buffer addresses read from user uniform blocks (RsList.p, ubo_ptr): compared on every draw, since the
//   block's contents change without a bind op.
// The side effects of a build repeat as no-ops in the same command buffer and submission: c0 and support buffers kept
// in B, note_written's ranges, vk_mem_gpu_wrote's write-backs, the per-submission mirror sync and dirty census note,
// the views cached per submission. The census counts are added again. A build that copied guest bytes into transient
// memory (an unaligned host range) is never skipped after: the copy may differ. B.res_valid says the sets bound hold
// the last build; vk_exec_draw_new_cb's memset clears it, and every build clears it until it ends.
// DKB_BIND_SKIP=0 builds every draw; =check builds every draw and stops when a draw with equal inputs gets other
// writes, census counts or descriptor commands.
static int bind_skip_on(DrawCtx *dc) {
    if (dc->RS.on < 0) {
        const char *e = cfg_value("DKB_BIND_SKIP");
        dc->RS.on = !strcmp(e, "check") ? 2 : strcmp(e, "0") != 0;
        if (dc->RS.on != 1) rt_log("vk_exec: descriptor build skip %s", dc->RS.on ? "check" : "off");
    }
    return dc->RS.on;
}

// Rebuilding only the bindings whose bound ranges changed was tried and removed, and this is the record of why,
// because the idea keeps looking free: bind_sig's inputs do not determine the descriptors. With the same pipeline, an
// unchanged header, the same bound bytes, one submission and one non-volatile previous build, the same binding still
// resolved to a different VkDescriptorBufferInfo in three independent ways, each found by a checking build that
// recomputed everything and compared (a draw of program 5319, fragment UBO slot 3, buffer equal and offset moved by
// one range):
//   1. per-submission scratch: the compiler-constant bank, the slot 17 block and c0 get a new range per submission;
//   2. rs_add merges adjacent ranges, so a binding whose slots sit next to another's owns no range to compare;
//   3. the snapshot arena is rebuilt per submission part and hands the same guest bytes a new offset.
// So the signature is not a descriptor identity, and a partial rebuild cannot be justified from it. DKB_BIND_SKIP
// stays all-or-nothing for that reason.

static void rs_add(RsRange *r, uint32_t *n, const VkExec *ex, const void *at, size_t len) {
    uint32_t off = (uint32_t)((const uint8_t *)at - (const uint8_t *)ex);
    if (*n && r[*n - 1].off + r[*n - 1].len == off) r[*n - 1].len += (uint32_t)len;
    else r[(*n)++] = (RsRange){off, (uint32_t)len};
}

static const RsList *rs_list(const VkExec *ex, const VkPipeInfo *info) {
    DrawCtx *const dc = DC_OF(ex);
    if (info == dc->rs_last) return dc->rs_last_l;
    if (!dc->rs_lists.klen) nvn_hm_init(&dc->rs_lists, sizeof info);
    RsList *l = nvn_hm_get(&dc->rs_lists, &info);
    if (!l) {
        static _Thread_local RsRange tmp[MAX_DESC];
        static _Thread_local RsBind btmp[MAX_BINDINGS];
        RsPtr ptr[RS_PTRS];
        uint32_t n = 0, nd = 0, np = 0;
        uint32_t n_sets = info->n_sets ? info->n_sets : 1;
        uint32_t lo[2] = {0, 0}, hi[2] = {0, 0}, d0[2] = {0, 0};
        uint8_t need_w = 0, has_img = 0, ndyn[2] = {0, 0};
        uint16_t dyn_d[2][VK_DYN_UBO_MAX];
        for (uint32_t s = 0, i0 = 0; s < n_sets; s++) {
            uint32_t i1 = i0;
            while (i1 < info->n_bindings && (n_sets == 1 || info->bindings[i1].set == s)) i1++;
            lo[s] = i0, hi[s] = i1, i0 = i1;
            if (i1 > lo[s] && !info->tpl[s]) need_w = 1;
        }
        int sup = 0, c0 = 0, ok = 1;
        for (uint32_t i = 0; i < info->n_bindings; i++) {
            const VkPipeBinding *b = &info->bindings[i];
            const GfxShaderRes *r = b->res;
            uint32_t cnt = b->count ? b->count : 1;
            if (n_sets == 2 && i == lo[1]) d0[1] = nd;
            int st = nvn_stage_of(b->stage);
            if (st < 0) rt_fatal("vk_exec: unsupported descriptor stage %u", b->stage);
            RsBind rb = {.st = (int8_t)st, .ssbo_slot = -1, .ssbo_ubo = 0, .tex_kind = 0};
            uint32_t s = n_sets == 1 ? 0 : b->set;
            if (s < 2 && b->type == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC) {
                for (uint32_t k = 0; k < cnt && ndyn[s] < VK_DYN_UBO_MAX; k++)
                    dyn_d[s][ndyn[s]++] = (uint16_t)(nd + k);
            }
            if (nd + cnt > MAX_DESC) ok = 0;
            if (b->kind == VK_PIPE_SUPPORT) {
                sup = 1;
            } else if (b->kind == GFX_RES_UBO) {
                if (ok) {
                    for (uint32_t k = 0; k < cnt; k++) {
                        int slot = r->slot + (int)k;
                        if (slot == 0 && c0_on()) c0 = 1, rs_add(tmp, &n, ex, ex->ssbo[st], sizeof ex->ssbo[st]);
                        else if (slot >= 3 && slot - 3 < 18) rs_add(tmp, &n, ex, &ex->ubo[st][slot - 3], sizeof(p_bind_buf));
                    }   // slot 1: the program (bind_sig); others: the zero buffer
                }
            } else if (b->kind == GFX_RES_SSBO) {   // every descriptor of the binding is the same range
                int ubo = 0, slot = -1;
                if (!(r->flags & GFX_RES_SSBO_GUARDED)) slot = ssbo_slot(r, st, &ubo);
                rb.ssbo_slot = (int8_t)slot, rb.ssbo_ubo = (uint8_t)ubo;
                if (ok) {
                    if (slot >= 0 && slot < 16) {
                        rs_add(tmp, &n, ex, ubo ? &ex->ubo[st][slot] : &ex->ssbo[st][slot], sizeof(p_bind_buf));
                    } else if (ubo_ptr_res(r)) {
                        if (np == RS_PTRS) ok = 0;
                        else {
                            rs_add(tmp, &n, ex, &ex->ubo[st][r->cbuf_slot - 3], sizeof(p_bind_buf));
                            ptr[np++] = (RsPtr){st, r};
                        }
                    }
                }
            } else if (b->kind == GFX_RES_TEX || b->kind == GFX_RES_IMG) {
                if (b->type == VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER || b->type == VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER) {
                    rb.tex_kind = 3;
                } else {
                    int img = b->kind == GFX_RES_IMG, cap = img ? 32 : 128;
                    rb.tex_kind = img ? 2 : 1;
                    if (img) has_img = 1;
                    if (ok) {
                        for (uint32_t k = 0; k < cnt; k++) {
                            int slot = r->slot + (int)k;
                            if (slot >= 0 && slot < cap) rs_add(tmp, &n, ex, img ? &ex->img[st][slot] : &ex->tex[st][slot], 8);
                        }
                    }
                }
            }
            if (i < MAX_BINDINGS) btmp[i] = rb;
            nd += cnt;
        }
        if (n_sets == 2 && lo[1] == info->n_bindings) d0[1] = nd;
        uint64_t bytes = 0;
        for (uint32_t i = 0; i < n; i++) bytes += tmp[i].len;
        if (bytes > RS_BYTES) ok = 0;
        size_t rbytes = sizeof *tmp * n;
        size_t nb = info->n_bindings <= MAX_BINDINGS ? info->n_bindings : 0;
        l = malloc(sizeof *l + rbytes + sizeof *btmp * nb);
        if (!l) rt_fatal("vk: out of memory");
        l->n = n, l->bytes = (uint32_t)bytes, l->n_sets = n_sets, l->nd = nd;
        l->lo[0] = lo[0], l->lo[1] = lo[1], l->hi[0] = hi[0], l->hi[1] = hi[1], l->d0[0] = d0[0], l->d0[1] = d0[1];
        l->sup = (uint8_t)sup, l->c0 = (uint8_t)c0, l->ok = (uint8_t)ok, l->np = (uint8_t)np;
        l->need_w = need_w, l->has_img = has_img, l->ndyn[0] = ndyn[0], l->ndyn[1] = ndyn[1];
        memcpy(l->dyn_d, dyn_d, sizeof dyn_d);
        memcpy(l->p, ptr, sizeof *ptr * np);
        memcpy(l->r, tmp, rbytes);
        RsBind *bdst = (RsBind *)((uint8_t *)l->r + rbytes);
        if (nb) memcpy(bdst, btmp, sizeof *btmp * nb);
        l->binds = nb ? bdst : NULL;
        nvn_hm_put(&dc->rs_lists, &info, l);
    }
    dc->rs_last = info, dc->rs_last_l = l;
    return l;
}

// The signature of a graphics draw's descriptor inputs into RS; 1 when it equals the stored one. The bound-slot bytes
// are compared only when a bind op ran since they were stored or the pipeline changed: otherwise they are the same.
// Check mode compares them anyway and stops when the bind op generation said they could not differ but they do.
// DKB_BIND_STATS: which part of VkExec a differing bound range starts in, so the rebuild names its cause.
static int rs_class(const VkExec *ex, const RsRange *r) {
    const uint8_t *p = (const uint8_t *)ex + r->off;
    const struct { const void *at; size_t len; } m[6] = {
        {&ex->ssbo[0][0], sizeof ex->ssbo}, {&ex->ubo[0][0], sizeof ex->ubo}, {&ex->tex[0][0], sizeof ex->tex},
        {&ex->img[0][0], sizeof ex->img},   {&ex->push[0][0][0], sizeof ex->push},
        {&ex->push_set[0][0], sizeof ex->push_set}};
    for (int i = 0; i < 6; i++)
        if (p >= (const uint8_t *)m[i].at && p < (const uint8_t *)m[i].at + m[i].len) return i;
    return 6;
}

static int bind_sig(const VkExec *ex, const VkPipeInfo *info) {
    DrawCtx *const dc = DC_OF(ex);
    const RsList *l = rs_list(ex, info);
    if (!l->ok) return dc->RS.hn = 0, dc->RS.info = NULL, 0;
    uint64_t *h = dc->RS.h, diff = 0;
    uint32_t n = 0;
    int st = bind_stats_on(dc);
#define PUT(f, v)                                                                                                  \
    do {                                                                                                           \
        uint64_t v_ = (uint64_t)(v), d_ = h[n] ^ v_;                                                               \
        if (st && d_) dc->BSF.field[f]++;                                                                              \
        diff |= d_;                                                                                                \
        h[n++] = v_;                                                                                               \
    } while (0)
    PUT(BSF_INFO, (uintptr_t)info);
    PUT(BSF_PROG, (uintptr_t)ex->prog);
    PUT(BSF_SERIAL, ex->prog->serial);
    PUT(BSF_POOLS, ex->tex_pool.addr);
    PUT(BSF_POOLS, ex->tex_pool.count);
    PUT(BSF_POOLS, ex->samp_pool.addr);
    PUT(BSF_POOLS, ex->samp_pool.count);
    PUT(BSF_TEXGEN, (uint64_t)vk_texture_slots_gen() << 32 | vk_texture_epoch());
    PUT(BSF_SAMPGEN, (uint64_t)vk_sampler_gen() << 32 | (uint32_t)ex->nfbl);
    PUT(BSF_MEMGEN, vk_mem_gen() + vk_usnap_gen());   // both only grow
    // The colour view or this pass's depth twin of a compare sampler.
    PUT(BSF_FBL, (IN_SLICE(dc) ? dc->twv && dc->twv->n : twin_pass == ex->pass_serial) ? ex->pass_serial : 0);
    for (int i = 0; i < ex->nfbl && i < 9; i++) PUT(BSF_FBL, (uintptr_t)ex->fbl_img[i]);
    if (l->sup) {
        float in[3];
        support_in(ex, in);
        uint64_t a;
        uint32_t ps;
        memcpy(&a, in, 8), memcpy(&ps, &in[2], 4);
        PUT(BSF_SUPPORT, a);
        PUT(BSF_SUPPORT, ps);
    }
    if (l->c0) PUT(BSF_C0, dc->c0_binst);
    for (int i = 0; i < l->np; i++) PUT(BSF_UBO, ubo_ptr(ex, l->p[i].st, l->p[i].res));
#undef PUT
    diff |= n != dc->RS.hn;
    dc->RS.hn = n;
    int fast = dc->RS.info == info && dc->RS.gen == dc->bind_gen;
    if (st) {
        dc->BSF.n++;
        if (diff) dc->BSF.hdr++;
    }
    if (st && !fast) {
        if (dc->RS.info != info) dc->BSF.pipe_chg++;
        else dc->BSF.gen_chg++;
    }
    if (fast && dc->RS.on != 2) return !diff;
    const uint8_t *e = (const uint8_t *)ex;
    uint8_t *d = dc->RS.body;
    int bd = diff != 0 && dc->RS.on != 2;
    int fast_mem = draw_fast_on();
    if (st && !fast) dc->BSF.forced++;   // a bind op ran: the body has to be compared
    for (uint32_t i = 0; i < l->n; i++) {
        const RsRange *r = &l->r[i];
        if (!bd && (fast_mem ? !mem_eq_fast(d, e + r->off, r->len) : memcmp(d, e + r->off, r->len) != 0)) {
            bd = 1;
            if (st) dc->BSF.cls[rs_class(ex, r)]++;
        }
        if (bd) {
            if (fast_mem) mem_cp_fast(d, e + r->off, r->len);
            else memcpy(d, e + r->off, r->len);
        }
        d += r->len;
    }
    if (st && bd) dc->BSF.body++;
    if (fast && bd) rt_fatal("vk_exec: descriptor build skip check: bound slots changed without a bind op");
    dc->RS.info = info, dc->RS.gen = dc->bind_gen;
    return !diff && !bd;
}

// Writes allocated set s from its packed descriptors d: through the layout's update template, or with the write
// structs w[i0..i1) when it has none.
static void write_set(const VkPipeInfo *info, uint32_t s, VkDescriptorSet set, const VkDescSlot *d, VkWriteDescriptorSet *w,
                      uint32_t i0, uint32_t i1) {
    if (i1 == i0) return;
    if (info->tpl[s]) {
        vk_pipeline_update_tpl_fn()(vk_ctx()->device, set, info->tpl[s], d);
        return;
    }
    for (uint32_t k = i0; k < i1; k++) w[k].dstSet = set;
    vkUpdateDescriptorSets(vk_ctx()->device, i1 - i0, w + i0, 0, NULL);
}

// ---- DKB_REPLAY_PAR=check: what each draw bound and recorded, for the comparison of the two translators

static uint64_t dig_mix(uint64_t h, uint64_t v) { return ((h ^ v) * 0x9E3779B97F4A7C15ull) ^ (h >> 29); }

// The descriptors a draw has bound are those of the last build: a draw with the inputs of the one before it builds
// nothing (DKB_BIND_SKIP), and whether a draw is such a repeat is each translator's own matter (a texture registered
// between two draws makes one build again and not the other).
static void dig_bound(DrawCtx *dc) {
    for (int w = 0; w < DIG_RES; w++) dc->DIG.now[w] = dig_mix(dc->DIG.now[w], dc->DIG.res[w]);
}

// The descriptors of a build. A scratch buffer is this translator's own: its range and its bytes count, not where
// they are.
static void dig_desc(DrawCtx *dc, const VkPipeInfo *info, const VkDescSlot *d) {
    uint64_t *h = dc->DIG.res;
    uint32_t nd = 0;
    memset(dc->DIG.res, 0, sizeof dc->DIG.res);
    h[8] = (uintptr_t)info->layout;
    for (uint32_t i = 0; i < info->n_bindings; i++) {
        const VkPipeBinding *b = &info->bindings[i];
        uint32_t cnt = b->count ? b->count : 1;
        for (uint32_t k = 0; k < cnt; k++) {
            const VkDescSlot *o = &d[nd + k];
            if (b->kind == GFX_RES_TEX || b->kind == GFX_RES_IMG) {
                h[0] = dig_mix(h[0], (uintptr_t)o->image.imageView);
                h[1] = dig_mix(h[1], (uintptr_t)o->image.sampler);
                h[2] = dig_mix(h[2], (uint64_t)o->image.imageLayout);
                continue;
            }
            int w = b->kind == GFX_RES_SSBO ? 6 : 3;
            const Chunk *own = NULL;
            for (int c = 0; dc->cur && c < dc->cur->nchunks && !own; c++)
                if (dc->cur->chunks[c].buf == o->buffer.buffer) own = &dc->cur->chunks[c];
            h[w] = dig_mix(h[w], o->buffer.range);
            if (!own) h[w + 1] = dig_mix(dig_mix(h[w + 1], (uintptr_t)o->buffer.buffer), o->buffer.offset);
            else if (o->buffer.offset + o->buffer.range <= own->size)
                h[5] = dig_mix(h[5], nvn_hm_hash(own->map + o->buffer.offset, (uint32_t)o->buffer.range));
        }
        nd += cnt;
    }
    dig_bound(dc);
}

void vk_exec_draw_digest_begin(const VkExec *ex) {
    if (ON_HELPER(ex)) {
        vk_exec_draw_h_digest_begin(ex);
        return;
    }
    DrawCtx *const dc = DC_OF(ex);
    dc->DIG.on = 1, dc->DIG.n = 0, dc->DIG.rec = ex->recorded;
    memset(dc->DIG.now, 0, sizeof dc->DIG.now);
}

void vk_exec_draw_digest_draw(const VkExec *ex) {
    if (ON_HELPER(ex)) {
        vk_exec_draw_h_digest_draw(ex);
        return;
    }
    DrawCtx *const dc = DC_OF(ex);
    if (!dc->DIG.on) return;
    dc->DIG.now[8] = dig_mix(dc->DIG.now[8], (uintptr_t)dc->B.pipe[0]);
    dc->DIG.now[10] = (uint64_t)(ex->recorded - dc->DIG.rec);
    if (dc->DIG.n < DIG_MAX) memcpy(dc->DIG.d[dc->DIG.n++], dc->DIG.now, sizeof dc->DIG.now);
    memset(dc->DIG.now, 0, sizeof dc->DIG.now);
    dc->DIG.rec = ex->recorded;
}

// The dynamic state and the vertex buffers a draw has bound.
static void dig_state(DrawCtx *dc) {
    if (dc->B.st_valid) dc->DIG.now[8] = dig_mix(dc->DIG.now[8], nvn_hm_hash(&dc->B.st, sizeof dc->B.st));
    if (!dc->B.vb_valid) return;
    uint64_t h = dig_mix(nvn_hm_hash(dc->B.vb, sizeof dc->B.vb), nvn_hm_hash(dc->B.vo, sizeof dc->B.vo));
    dc->DIG.now[9] = dig_mix(dc->DIG.now[9], dig_mix(h, nvn_hm_hash(dc->B.vsz, sizeof dc->B.vsz)));
}

// The index buffer of a draw; data: the indices this translator made itself, in a buffer of its own.
static void dig_index(DrawCtx *dc, VkBuffer b, VkDeviceSize o, const void *data, uint64_t bytes) {
    if (!dc->DIG.on) return;
    dc->DIG.now[9] = data ? dig_mix(dc->DIG.now[9], nvn_hm_hash(data, (uint32_t)bytes))
                      : dig_mix(dig_mix(dc->DIG.now[9], (uintptr_t)b), o);
}

uint32_t vk_exec_draw_digest_end(const VkExec *ex, const uint64_t **d) {
    if (ON_HELPER(ex)) return vk_exec_draw_h_digest_end(ex, d);
    DrawCtx *const dc = DC_OF(ex);
    vk_exec_draw_digest_draw(ex);
    dc->DIG.on = 0;
    *d = &dc->DIG.d[0][0];
    return dc->DIG.n;
}

// Writes the pipeline's sets from the bound state: set 0, and set 1 with independent layouts. Each is pushed into the
// command buffer, or allocated, written and bound; a graphics set whose contents equal the last one allocated for that
// set number in this command buffer is reused, and bound again only when another layout or a push came between. A
// graphics push equal to the last one at its set number, with no other layout or bind between, is not recorded.
// The descriptors go into one packed array d, a VkDescSlot per descriptor in binding order, which a set's update
// template reads directly (VkPipeInfo.tpl); write structs are filled only when a set has no template.

// DKB_TEX_REPEAT (on by default; ab: on in the B blocks of DKB_AB only).
static int tex_repeat_on(void) {
    static int mode = -1;
    if (mode < 0) mode = rt_knob("TEX_REPEAT", "1");
    return RT_KNOB_ON(mode);
}

// 1: the n texture bindings in tp hold the same descriptors as the context's last graphics build wrote, which are still
// in bind_d. 0: they must be looked up; the key is kept, and the lookups that follow fill bind_d for the next draw. A
// storage image notes its binding at every lookup, so a draw with any is always looked up. A memo hit of tex_info has no
// effect either while the epoch stays, which the key holds.
static int tex_repeat(VkExec *ex, const VkPipeInfo *info, const TexPend *tp, int n, int has_img) {
    DrawCtx *const dc = DC_OF(ex);
    // Only with the texture memo in its normal mode: DKB_TEX_MEMO=0 turns the lookups on, and the check mode (2)
    // must compare every lookup.
    if (!tex_repeat_on() || td_mode() != 1) return dc->TR.info = NULL, 0;
    if (has_img) return dc->TR.info = NULL, 0;
    typeof(dc->TR) *k = &dc->TR;
    if (draw_fast_on()) {
        descriptor_state(ex);   // a new descriptor context bumps descriptor_serial
        uint32_t gen = dc->desc_last.slots_gen, ep = vk_texture_epoch(), sg = vk_sampler_gen();
        int hdr_ok = k->info == info && k->serial == dc->descriptor_serial && k->gen == gen && k->ep == ep && k->sg == sg &&
                     k->pass == ex->pass_serial && k->nfbl == ex->nfbl &&
                     (!ex->nfbl || !memcmp(k->fbl, ex->fbl_img, sizeof(VkImage) * (size_t)ex->nfbl));
        if (hdr_ok && k->tex_serial == ex->tex_serial) return 1;
        uint32_t nh = 0;
        int same = hdr_ok;
        for (int t = 0; t < n; t++) {
            if (tp[t].img) return k->info = NULL, 0;
            const uint64_t *ts = ex->tex[tp[t].st];
            int base = tp[t].r->slot;
            for (uint32_t j = 0; j < tp[t].cnt; j++) {
                int slot = base + (int)j;
                uint64_t hv = slot >= 0 && slot < 128 ? ts[slot] : 0;
                if (same && (nh >= k->nh || k->h[nh] != hv)) same = 0;
                k->h[nh++] = hv;
            }
        }
        if (same && k->nh == nh) {
            k->tex_serial = ex->tex_serial;
            return 1;
        }
        k->info = info, k->nh = nh, k->serial = dc->descriptor_serial, k->gen = gen, k->ep = ep, k->sg = sg;
        k->pass = ex->pass_serial, k->nfbl = ex->nfbl, k->tex_serial = ex->tex_serial;
        if (ex->nfbl) memcpy(k->fbl, ex->fbl_img, sizeof(VkImage) * (size_t)ex->nfbl);
        return 0;
    }
    uint64_t h[MAX_DESC];
    uint32_t nh = 0;
    for (int t = 0; t < n; t++) {
        if (tp[t].img) return dc->TR.info = NULL, 0;
        for (uint32_t j = 0; j < tp[t].cnt; j++) {
            int slot = tp[t].r->slot + (int)j;
            h[nh++] = slot >= 0 && slot < 128 ? ex->tex[tp[t].st][slot] : 0;
        }
    }
    descriptor_state(ex);   // a new descriptor context bumps descriptor_serial
    uint32_t gen = vk_texture_slots_gen(), ep = vk_texture_epoch(), sg = vk_sampler_gen();
    if (k->info == info && k->nh == nh && k->serial == dc->descriptor_serial && k->gen == gen && k->ep == ep && k->sg == sg &&
        k->pass == ex->pass_serial && k->nfbl == ex->nfbl && !memcmp(k->fbl, ex->fbl_img, sizeof(VkImage) * (size_t)ex->nfbl) &&
        !memcmp(k->h, h, sizeof(uint64_t) * nh)) {
        k->tex_serial = ex->tex_serial;
        return 1;
    }
    k->info = info, k->nh = nh, k->serial = dc->descriptor_serial, k->gen = gen, k->ep = ep, k->sg = sg;
    k->pass = ex->pass_serial, k->nfbl = ex->nfbl, k->tex_serial = ex->tex_serial;
    memcpy(k->fbl, ex->fbl_img, sizeof k->fbl), memcpy(k->h, h, sizeof(uint64_t) * nh);
    return 0;
}

static void bind_resources(VkExec *ex, const VkPipeInfo *info) {
    DrawCtx *const dc = DC_OF(ex);
    VkWriteDescriptorSet *const w = dc->bind_w;
    VkDescSlot *const d = dc->bind_d;
    VkBufferView *const bv = dc->bind_bv;
    if (info->n_bindings > MAX_BINDINGS) rt_fatal("vk: %u descriptor bindings exceed the replay's %d", info->n_bindings, MAX_BINDINGS);
    bind_stats(dc, info);
    int gfx = info->bind_point == VK_PIPELINE_BIND_POINT_GRAPHICS;
    int skip = gfx ? bind_skip_on(dc) : 0, same = 0, was_valid = dc->B.res_valid;
    if (skip) {
        same = bind_sig(ex, info);
        DP_MARK(DP_SIG);
        if (same && was_valid && skip == 1) {
            for (int i = 0; i < dc->RS.ncnt; i++) vk_mem_count(dc->RS.cnt[i].cls, dc->RS.cnt[i].use, dc->RS.cnt[i].bytes);
            dc->BS.bind_skip++;
            ex->recorded++;
            DP_MARK(DP_SETS);
            if (dc->DIG.on) dig_bound(dc);
            return;
        }
        dc->B.res_valid = 0;   // until the build below ends
        if (skip == 2) memcpy(dc->RS.pcnt, dc->RS.cnt, sizeof dc->RS.cnt), dc->RS.pncnt = dc->RS.ncnt;
        dc->RS.rec = 1, dc->RS.ncnt = 0, dc->RS.cnt_over = 0, dc->RS.volatile_ = 0, dc->RS.cmds = 0;
    }
    int fast = draw_fast_on();
    const RsList *rl = fast ? rs_list(ex, info) : NULL;
    uint32_t n_sets, lo[2], hi[2], d0[2] = {0, 0};
    int need_w;
    if (rl && rl->binds) {
        n_sets = rl->n_sets;
        lo[0] = rl->lo[0], lo[1] = rl->lo[1], hi[0] = rl->hi[0], hi[1] = rl->hi[1];
        d0[0] = rl->d0[0], d0[1] = rl->d0[1], need_w = rl->need_w;
    } else {
        n_sets = info->n_sets ? info->n_sets : 1;
        lo[0] = lo[1] = hi[0] = hi[1] = 0;
        need_w = 0;                                             // a set without a template: fill the write structs
        for (uint32_t s = 0, i0 = 0; s < n_sets; s++) {
            uint32_t i1 = i0;
            while (i1 < info->n_bindings && (n_sets == 1 || info->bindings[i1].set == s)) i1++;
            lo[s] = i0, hi[s] = i1, i0 = i1;
            if (i1 > lo[s] && !info->tpl[s]) need_w = 1;
        }
    }
    const RsBind *rbs = rl ? rl->binds : NULL;
    uint32_t nd = 0;
    int tex_locked = 0;
    TexPend *const tp = dc->bind_tp;
    int ntp = 0;
    for (uint32_t i = 0; i < info->n_bindings; i++) {
        const VkPipeBinding *b = &info->bindings[i];
        const GfxShaderRes *r = b->res;
        uint32_t cnt = b->count ? b->count : 1;
        if (nd + cnt > MAX_DESC) rt_fatal("vk: %u descriptors exceed the replay's %d", nd + cnt, MAX_DESC);
        if (!rbs && n_sets == 2 && i == lo[1]) d0[1] = nd;
        VkDescSlot *o = &d[nd];
        int st = rbs ? rbs[i].st : nvn_stage_of(b->stage), kind = 0;   // kind: 0 buffer, 1 image, 2 texel buffer view
        if (st < 0) rt_fatal("vk_exec: unsupported descriptor stage %u", b->stage);
        if (b->kind == VK_PIPE_SUPPORT) {
            float in[3];
            support_in(ex, in);
            if (!dc->B.sup_valid || memcmp(in, dc->B.sup_in, sizeof in)) {   // gfx_support_fill reads only these
                uint8_t tmp[SUPPORT_BYTES];
                gfx_support_fill(tmp, in[0], in[1], in[2]);
                memcpy(dc->B.sup_in, in, sizeof in);
                if (!dc->B.sup_valid || memcmp(tmp, dc->B.support, SUPPORT_BYTES)) {   // a new buffer only when the contents changed
                    VkBuffer sb;
                    VkDeviceSize so;
                    memcpy(scratch(ex, SUPPORT_BYTES, &sb, &so), tmp, SUPPORT_BYTES);
                    memcpy(dc->B.support, tmp, SUPPORT_BYTES);
                    dc->B.sup_buf = sb, dc->B.sup_off = so, dc->B.sup_valid = 1;
                }
            }
            o->buffer = (VkDescriptorBufferInfo){dc->B.sup_buf, dc->B.sup_off, SUPPORT_BYTES};
        } else if (b->kind == GFX_RES_UBO) {
            DP_MARK(DP_SIG);   // the loop's own work since the last binding
            for (uint32_t k = 0; k < cnt; k++) o[k].buffer = ubo_info(ex, st, r->slot + (int)k);
            DP_MARK(DP_UBO);
        } else if (b->kind == GFX_RES_SSBO) {
            DP_MARK(DP_SIG);
            for (uint32_t k = 0; k < cnt; k++) o[k].buffer = ssbo_info(ex, st, r, r->flags & 1);
            DP_MARK(DP_SSBO);
        } else if (b->kind == GFX_RES_TEX || b->kind == GFX_RES_IMG) {
            int img = b->kind == GFX_RES_IMG;
            if (b->type == VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER || b->type == VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER) {
                kind = 2;
                for (uint32_t k = 0; k < cnt; k++) {   // buffer textures are not replayed yet
                    o[k].w[0] = 0, o[k].w[1] = 0, o[k].w[2] = 0;
                    o[k].view = standins.zview;
                    if (need_w) bv[nd + k] = standins.zview;
                }
            } else {
                kind = 1;
                tp[ntp++] = (TexPend){r, o, st, img, cnt};   // filled below under one texture lock
            }
        } else {
            rt_fatal("vk: binding %u has an unknown kind %d", (unsigned)b->binding, (int)b->kind);
        }
        if (need_w) {
            w[i] = (VkWriteDescriptorSet){.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                                          .dstBinding = b->binding, .descriptorCount = cnt, .descriptorType = b->type};
            if (kind == 0) w[i].pBufferInfo = &o->buffer;   // a VkDescSlot is as large as either info struct
            else if (kind == 1) w[i].pImageInfo = &o->image;
            else w[i].pTexelBufferView = &bv[nd];
        }
        nd += cnt;
    }
    // A draw with the same pipeline as the last build, the same sampled texture handles and nothing changed that a
    // texture descriptor derives from finds them in bind_d already: in the hills region of Bananza 3.2.0 four programs
    // make 70% of the draws in runs of thousands, and DKB_BIND_STATS put what differs between those draws in the
    // uniform ranges (58%) and the storage table (16%), in the textures 0.1%. The lookups took 92 ns of a draw's 780
    // (DKB_DRAW_PROFILE); with the reuse 13.
    if (ntp && gfx && tex_repeat(ex, info, tp, ntp, rl ? rl->has_img : 0)) {
        DP_MARK(DP_SIG);
        ntp = 0;
        DP_MARK(DP_TEX);
    } else if (!ntp || !gfx) {
        dc->TR.info = NULL;   // this build writes bind_d without texture lookups: nothing in it is the last build's any more
    }
    if (ntp) {
        // tex_info looks up with the texture lock held: once for the draw's texture bindings. A slice of a parallel pass
        // first tries its context's memo without the lock (tex_info_hit) and takes the lock for what is left.
        DP_MARK(DP_SIG);
        int slice = IN_SLICE(dc);
        if (!slice) vk_texture_lock(), tex_locked = 1;
        descriptor_state(ex);   // the generations and the epoch are read under the lock, before any lookup
        uint32_t tex_gen = vk_texture_slots_gen(), tex_ep = vk_texture_epoch(), samp_sg = vk_sampler_gen();
        for (int t = 0; t < ntp; t++) {
            const TexPend *q = &tp[t];
            for (uint32_t k = 0; k < q->cnt; k++) {
                int slot = q->r->slot + (int)k;
                uint64_t h = 0;
                if (q->img) h = slot >= 0 && slot < 32 ? ex->img[q->st][slot] : 0;
                else h = slot >= 0 && slot < 128 ? ex->tex[q->st][slot] : 0;
                if (!(slice && !q->img && tex_info_hit(ex, q->r, h, q->r->separate, &q->o[k].image)))
                    tex_info(ex, q->r, h, q->img, q->r->separate, tex_gen, tex_ep, samp_sg, &tex_locked, &q->o[k].image);
                q->o[k].w[2] = (uint32_t)q->o[k].image.imageLayout;   // zero the tail padding
            }
        }
        if (tex_locked) vk_texture_unlock();
        DP_MARK(DP_TEX);
    }
    tex_locked = 0;
    if (dc->DIG.on) dig_desc(dc, info, d);
    // Set 1's first descriptor is noted when the loop reaches its first binding. A set 1 without bindings (a fragment
    // stage with no resources) starts at the end instead, so set 0's byte count (d0[1] - d0[0]) covers its descriptors.
    // Left at 0, it pushed set 0's template with 0 bytes copied into the recording, and the driver read the
    // descriptors from whatever followed in the recording.
    DP_MARK(DP_SIG);
    if (n_sets == 2 && lo[1] == info->n_bindings) d0[1] = nd;
    // Under the validation layer, a new graphics layout binds set 1 before set 0 is pushed or bound. The layer (SDK
    // 1.4.363, PipelineLayoutCompatDef::operator==) takes any two INDEPENDENT_SETS layouts as compatible, so
    // vkCmdPushDescriptorSetKHR keeps the push set it made for an earlier layout and drops writes to bindings that
    // layout lacks (false VUID-vkCmdDrawIndexed-None-08114, then an access violation inside the layer). A bind at set 1
    // disturbs set 0 by its canonical id, which drops the layer's push set: the push after it gets a new one.
    int set1_first = 0;
    if (gfx && info->layout != dc->B.ds_layout) {   // another layout: sets bound before may be disturbed
        dc->B.ds_layout = info->layout;
        dc->B.ds_bound[0] = dc->B.ds_bound[1] = VK_NULL_HANDLE;
        dc->B.ds_pushed[0] = dc->B.ds_pushed[1] = 0;
        set1_first = n_sets == 2 && vk_ctx()->validation;
    }
    uint32_t alld[2 * VK_DYN_UBO_MAX], nall = 0;   // the dynamic offsets of every set, for the check mode
    for (uint32_t k = 0; k < n_sets; k++) {
        uint32_t s = set1_first ? 1 - k : k, i0 = lo[s], i1 = hi[s];
        const VkDescSlot *ds = &d[d0[s]];
        uint32_t dbytes = (uint32_t)(((s + 1 < n_sets ? d0[s + 1] : nd) - d0[s]) * sizeof *d);
        if (s && i1 == i0) {               // no fragment stage: set 1 is empty and unused
            if (set1_first) {              // bound only to drop the layer's push set (comment above)
                VkDescriptorSet set = alloc_set(ex, info->set_layout1);
                vkCmdBindDescriptorSets(ex->cb, info->bind_point, info->layout, 1, 1, &set, 0, NULL);
                dc->B.ds_bound[1] = set, dc->B.ds_pushed[1] = 0;
                dc->RS.cmds++;
            }
            continue;
        }
        if (s ? info->push1 : info->push) {
            uint32_t n = gfx && push_skip_on() ? dbytes : 0;
            if (n && dc->B.ds_pushed[s] && dc->DS.pn[s] == n &&
                (fast ? mem_eq_fast(dc->DS.psig[s], ds, n) : !memcmp(dc->DS.psig[s], ds, n))) {
                dc->BS.push_skip++;
                continue;
            }
            if (info->tpl[s]) rec_push_tpl(vk_pipeline_push_tpl_fn(), ex->cb, info->tpl[s], info->layout, s, ds, dbytes);
            else rec_push(vk_pipeline_push_fn(), ex->cb, info->bind_point, info->layout, s, i1 - i0, w + i0);
            dc->BS.push++;
            dc->RS.cmds++;
            if (gfx) {
                dc->B.ds_bound[s] = VK_NULL_HANDLE, dc->B.ds_pushed[s] = n != 0;
                if (n) {
                    dc->DS.pn[s] = n;
                    if (fast) mem_cp_fast(dc->DS.psig[s], ds, n);
                    else memcpy(dc->DS.psig[s], ds, n);
                }
            }
        } else if (!gfx || s > 1) {
            VkDescriptorSet set = alloc_set(ex, s ? info->set_layout1 : info->set_layout);
            write_set(info, s, set, ds, w, i0, i1);
            vkCmdBindDescriptorSets(ex->cb, info->bind_point, info->layout, s, 1, &set, 0, NULL);
        } else {
            VkDescriptorSetLayout sl = s ? info->set_layout1 : info->set_layout;
            // Dynamic uniform buffers (DKB_DYN_UBO): the offset leaves the descriptor for the bind, so a set that
            // differs from the last only there is reused. The descriptor keeps a 2 GiB-aligned base, a multiple of
            // any offset alignment, so the bind's 32-bit offset always reaches; base + offset is the buffer's offset.
            // DKB_DYN_UBO=ab: the layouts keep their dynamic buffers, and in the A blocks the offsets stay in the
            // descriptors (dynamic offsets 0), so each set is written anew as before: the reuse alone is measured.
            static int dyn_mode = -1;
            if (dyn_mode < 0) dyn_mode = rt_knob("DYN_UBO", vk_caps.intel ? "0" : "1");   // same default as vk_pipeline.c ensure_init
            int dyn_split = RT_KNOB_ON(dyn_mode);
            uint32_t dyn[VK_DYN_UBO_MAX], ndyn = 0;
            if (rl) {
                ndyn = rl->ndyn[s];
                for (uint32_t m = 0; m < ndyn; m++) {
                    VkDescriptorBufferInfo *bi = &d[rl->dyn_d[s][m]].buffer;
                    VkDeviceSize base = bi->range == VK_WHOLE_SIZE || !dyn_split ? bi->offset
                                                                                 : bi->offset & ~(VkDeviceSize)0x7fffffff;
                    dyn[m] = (uint32_t)(bi->offset - base);
                    bi->offset = base;
                }
            } else {
                for (uint32_t i = i0, j = d0[s]; i < i1; i++) {
                    const VkPipeBinding *b = &info->bindings[i];
                    uint32_t cnt = b->count ? b->count : 1;
                    if (b->type == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC)
                        for (uint32_t k = 0; k < cnt && ndyn < VK_DYN_UBO_MAX; k++) {
                            VkDescriptorBufferInfo *bi = &d[j + k].buffer;
                            VkDeviceSize base = bi->range == VK_WHOLE_SIZE || !dyn_split ? bi->offset
                                                                                         : bi->offset & ~(VkDeviceSize)0x7fffffff;
                            dyn[ndyn++] = (uint32_t)(bi->offset - base);
                            bi->offset = base;
                        }
                    j += cnt;
                }
            }
            if (skip == 2 && ndyn) memcpy(alld + nall, dyn, ndyn * sizeof *dyn), nall += ndyn;
            VkDescriptorSet set = dc->B.ds_last[s];
            if (!set || dc->B.ds_last_layout[s] != sl || dc->DS.n[s] != dbytes ||
                (fast ? !mem_eq_fast(dc->DS.sig[s], ds, dbytes) : memcmp(dc->DS.sig[s], ds, dbytes) != 0)) {
                set = alloc_set(ex, sl);
                write_set(info, s, set, ds, w, i0, i1);
                dc->B.ds_last[s] = set, dc->B.ds_last_layout[s] = sl, dc->DS.n[s] = dbytes;
                if (fast) mem_cp_fast(dc->DS.sig[s], ds, dbytes);
                else memcpy(dc->DS.sig[s], ds, dbytes);
                dc->BS.set_new++;
                dc->RS.cmds++;
            } else {
                dc->BS.set_reuse++;
            }
            if (dc->B.ds_bound[s] != set || dc->B.ds_ndyn[s] != ndyn || (ndyn && memcmp(dc->B.ds_dyn[s], dyn, ndyn * sizeof *dyn))) {
                vkCmdBindDescriptorSets(ex->cb, info->bind_point, info->layout, s, 1, &set, ndyn, ndyn ? dyn : NULL);
                dc->B.ds_bound[s] = set, dc->B.ds_pushed[s] = 0, dc->B.ds_ndyn[s] = ndyn;
                if (ndyn) memcpy(dc->B.ds_dyn[s], dyn, ndyn * sizeof *dyn);
                dc->RS.cmds++;
            }
        }
    }
    if (skip) {
        dc->RS.rec = 0;
        // An equal next draw records nothing when every push set holds its push (DKB_PUSH_SKIP on) and nothing made
        // the build unrepeatable; allocated sets are always bound to the one written last.
        int valid = !dc->RS.volatile_ && !dc->RS.cnt_over && dc->RS.hn;
        for (uint32_t s = 0; s < n_sets; s++)
            if (hi[s] > lo[s] && (s ? info->push1 : info->push) && !dc->B.ds_pushed[s]) valid = 0;
        if (skip == 2) {   // with the pipeline info equal (bind_sig), the packed descriptors determine every write
            uint32_t n = (uint32_t)(nd * sizeof *d);
            int wr = n != dc->RS.ckn || memcmp(dc->RS.ck, d, n) || nall != dc->RS.ckdn || memcmp(dc->RS.ckdyn, alld, nall * sizeof *alld);
            int cn = dc->RS.ncnt != dc->RS.pncnt || memcmp(dc->RS.cnt, dc->RS.pcnt, sizeof dc->RS.cnt[0] * (size_t)dc->RS.ncnt);
            if (same && was_valid && (wr || cn || dc->RS.cmds))
                rt_fatal("vk_exec: descriptor build skip check: a draw of program %llu with the inputs of the previous one "
                         "gets %s", (unsigned long long)ex->prog->serial,
                         dc->RS.cmds ? "descriptor commands" : wr ? "other writes" : "other census counts");
            if (same && was_valid) dc->BS.bind_skip++;   // the draws a skip would have spared, compared instead
            dc->RS.ckn = n;
            memcpy(dc->RS.ck, d, n);
            dc->RS.ckdn = nall;
            memcpy(dc->RS.ckdyn, alld, nall * sizeof *alld);
        }
        dc->B.res_valid = valid;
    }
    ex->recorded++;
    DP_MARK(DP_SETS);
}

// ---- draws

static void bind_pipeline(VkExec *ex, VkPipelineBindPoint bp, VkPipeline p) {
    DrawCtx *const dc = DC_OF(ex);
    int k = bp == VK_PIPELINE_BIND_POINT_COMPUTE;
    if (dc->B.pipe[k] == p) return;
    vkCmdBindPipeline(ex->cb, bp, p);
    int ck = vk_ctx()->has_nv_checkpoints && vk_checkpoints_on(), crumb = vk_crumb_bind_on();
    if (ck || crumb) {   // DKB_GPU_CHECKPOINTS=1 or DKB_CRUMB_BIND=1: name the shaders the checkpoint's pipeline holds
        uint64_t o[3] = {0};
        static const int stages[2][3] = {{NVN_STAGE_VS, NVN_STAGE_GS, NVN_STAGE_FS}, {NVN_STAGE_CS, -1, -1}};
        for (int i = 0; i < 3 && ex->prog; i++)
            if (stages[k][i] >= 0) o[i] = stage_origin(dc, ex->prog, stages[k][i]);
        if (ck) {
            vk_checkpoint_note(p, o[0], o[1], o[2]);
            rec_checkpoint(ex->cb, p);
        }
        if (crumb) rec_crumb(ex->cb, VK_CRUMB_BIND, vk_crumb_bind_note(p, o[0], o[1], o[2]));
    }
    ex->recorded++;
    dc->B.pipe[k] = p;   // B.st stays: every replay pipeline has the same dynamic states, which a bind leaves as set
    if (!k && !dyn_keep_on()) dc->B.st_valid = 0, dc->B.st_is_pm = 0;   // DKB_DYN_KEEP=0: record every state after a bind
}

static void record_fixed(VkExec *ex) {
    DrawCtx *const dc = DC_OF(ex);
    VkCommandBuffer cb = ex->cb;
    // upscaler = dlss or fsr3: the scene's draws are moved by the sub-pixel jitter (vk_dlss.c); a change of it, entering or
    // leaving the scene's passes included, records the viewport again.
    float j[2] = {0, 0};
    // Only draws that test depth (depth is never written with the test off, so the test alone says it): the game also
    // binds the scene depth to full-screen passes that do not test it (its tone mapping pass among them), and moving
    // those shifts the finished picture a second time, so the colour ended up displaced by twice the offset the
    // upscaler is told while the depth had it once (measured on 3.2.0 from consecutive inputs with a still camera:
    // colour 1.9 to 2.0 times the offset, depth 1.0). Scene draws that use the stencil alone or leave depth off (the
    // sky, some effects) are not jittered either.
    if (ex->depth.image && ex->pipe.ds.dt && vk_temporal_wanted()) vk_dlss_jitter(ex->depth.image, j);
    if (j[0] != dc->B.jit[0] || j[1] != dc->B.jit[1]) ex->dirty |= VK_EXEC_DIRTY_VIEWPORT;
    if (ex->dirty & VK_EXEC_DIRTY_VIEWPORT) {
        float x = 0, y = 0, w = (float)ex->pass_w, h = (float)ex->pass_h;
        if (ex->has_vp) x = ex->vp[0][0], y = ex->vp[0][1], w = ex->vp[0][2], h = ex->vp[0][3];
        if (w < 1) w = 1;
        if (h < 1) h = 1;
        VkViewport v = {x, y + h, w, -h, ex->depth_range[0], ex->depth_range[1]};   // the y flip: negative height
        if (j[0] != 0 || j[1] != 0) v.x += j[0], v.y += j[1];
        dc->B.jit[0] = j[0], dc->B.jit[1] = j[1];
        vkCmdSetViewportWithCount(cb, 1, &v);
        ex->recorded++;
    }
    if (ex->dirty & VK_EXEC_DIRTY_SCISSOR) {
        VkRect2D r = vk_exec_scissor(ex);
        vkCmdSetScissorWithCount(cb, 1, &r);
        ex->recorded++;
    }
    if (ex->dirty & VK_EXEC_DIRTY_DEPTH_BIAS) {
        vkCmdSetDepthBias(cb, ex->poly_offset.units, ex->poly_offset.clamp, ex->poly_offset.factor);
        ex->recorded++;
    }
    if (ex->dirty & VK_EXEC_DIRTY_BLEND_CONST) {
        vkCmdSetBlendConstants(cb, ex->blend_color);
        ex->recorded++;
    }
    if (ex->dirty & VK_EXEC_DIRTY_STENCIL) {
        for (int f = 0; f < 2; f++) {
            VkStencilFaceFlags face = f ? VK_STENCIL_FACE_BACK_BIT : VK_STENCIL_FACE_FRONT_BIT;
            vkCmdSetStencilCompareMask(cb, face, ex->st_vmask[f]);
            vkCmdSetStencilWriteMask(cb, face, ex->st_wmask[f]);
            vkCmdSetStencilReference(cb, face, ex->st_ref[f]);
            ex->recorded += 3;
        }
    }
    ex->dirty = 0;
}

static void bind_vertex_buffers(VkExec *ex) {
    DrawCtx *const dc = DC_OF(ex);
    int dyn = vk_pipeline_vertex_input_dynamic();
    // A stream whose range is the one its bound buffer was resolved from, with no pool or mirror change since
    // (vk_mem_gen, read before any resolve), resolves to that buffer again: most draws change one stream or none.
    uint64_t gen = vk_mem_gen();
    if (!dc->B.vb_valid) {
        uint16_t cmask = 0, pmask = 0;
        for (int b = 0; b < 16; b++) {
            const NVNbufferRange *r = &ex->vbuf[b];
            dc->B.vin[b] = *r;
            if (!dyn) dc->B.vstr[b] = ex->pipe.vstream[b].stride;
            VkMemSpan sp;
            if (r->address && vk_mem_resolve(r->address, 1, &sp)) {
                VK_MEM_USE(sp);
                if (sp.buffer) {
                    uint64_t n = r->size && r->size < sp.avail ? r->size : sp.avail;
                    dc->B.vb[b] = sp.buffer, dc->B.vo[b] = sp.offset, dc->B.vsz[b] = n;
                    dc->B.vcls[b] = sp.cls, dc->B.vpool[b] = sp.pool;
                    if (sp.cls) cmask |= (uint16_t)(1u << b);
                    if (sp.pool) pmask |= (uint16_t)(1u << b);
                    continue;
                }
            }
            dc->B.vb[b] = standins.zbuf, dc->B.vo[b] = 0, dc->B.vsz[b] = ZERO_BYTES;
            dc->B.vcls[b] = 0, dc->B.vpool[b] = NULL;
        }
        dc->B.vb[VK_PIPE_ZERO_BINDING] = standins.zbuf, dc->B.vo[VK_PIPE_ZERO_BINDING] = 0;
        dc->B.vsz[VK_PIPE_ZERO_BINDING] = ZERO_BYTES, dc->B.vstr[VK_PIPE_ZERO_BINDING] = 0;
        dc->B.vcls[VK_PIPE_ZERO_BINDING] = 0, dc->B.vpool[VK_PIPE_ZERO_BINDING] = NULL;
        dc->B.vcls_mask = cmask, dc->B.vpool_mask = pmask;
        dc->B.vb_dirty = 0, dc->B.vstr_dirty = 0;
        dc->B.vgen = gen;
        dc->B.vb_valid = 1;
        vkCmdBindVertexBuffers2(ex->cb, 0, 17, dc->B.vb, dc->B.vo, dc->B.vsz, dyn ? NULL : dc->B.vstr);
        ex->recorded++;
        for (uint32_t m = cmask; m; m &= m - 1) {
            int b = __builtin_ctz(m);
            vk_mem_count(dc->B.vcls[b], VK_MUSE_VB, dc->B.vsz[b]);
        }
        if (rt_trace & RT_TRACE_PERF)
            for (uint32_t m = pmask; m; m &= m - 1)
                vk_mem_bound_note(dc->B.vpool[__builtin_ctz(m)]);
        return;
    }
    int same_gen = dc->B.vgen == gen;
    uint32_t mask = same_gen ? (uint32_t)(dc->B.vb_dirty | (dyn ? 0u : dc->B.vstr_dirty)) : 0xFFFFu;
    if (!mask) return;
    int lo = 17, hi = -1;
    uint16_t cmask = dc->B.vcls_mask, pmask = dc->B.vpool_mask;
    for (uint32_t m = mask; m; m &= m - 1) {
        int b = __builtin_ctz(m);
        const NVNbufferRange *r = &ex->vbuf[b];
        VkDeviceSize nstr = dyn ? 0 : ex->pipe.vstream[b].stride;
        int diff = !dyn && dc->B.vstr[b] != nstr;
        if (!dyn) dc->B.vstr[b] = nstr;
        if (!(same_gen && dc->B.vin[b].address == r->address && dc->B.vin[b].size == r->size)) {
            dc->B.vin[b] = *r;
            VkBuffer nb = standins.zbuf;
            VkDeviceSize no = 0, nsz = ZERO_BYTES;
            int ncls = 0;
            void *npool = NULL;
            VkMemSpan sp;
            if (r->address && vk_mem_resolve(r->address, 1, &sp)) {
                VK_MEM_USE(sp);
                if (sp.buffer) {
                    uint64_t n = r->size && r->size < sp.avail ? r->size : sp.avail;
                    nb = sp.buffer, no = sp.offset, nsz = n, ncls = sp.cls, npool = sp.pool;
                }
            }
            if (dc->B.vb[b] != nb || dc->B.vo[b] != no || dc->B.vsz[b] != nsz) diff = 1;
            dc->B.vb[b] = nb, dc->B.vo[b] = no, dc->B.vsz[b] = nsz;
            dc->B.vcls[b] = ncls, dc->B.vpool[b] = npool;
            uint16_t bit = (uint16_t)(1u << b);
            if (ncls) cmask |= bit; else cmask &= (uint16_t)~bit;
            if (npool) pmask |= bit; else pmask &= (uint16_t)~bit;
        }
        if (diff) {
            if (b < lo) lo = b;
            hi = b;
        }
    }
    dc->B.vcls_mask = cmask, dc->B.vpool_mask = pmask;
    dc->B.vb_dirty = 0, dc->B.vstr_dirty = 0;
    dc->B.vgen = gen;
    // Only the bindings from the first that differs from the bound one to the last are bound again: most draws change
    // one or two streams, and the driver's cost on a slice grows with the count.
    if (lo > hi) return;
    vkCmdBindVertexBuffers2(ex->cb, (uint32_t)lo, (uint32_t)(hi - lo + 1), dc->B.vb + lo, dc->B.vo + lo, dc->B.vsz + lo,
                            dyn ? NULL : dc->B.vstr + lo);
    ex->recorded++;
    for (uint32_t m = cmask; m; m &= m - 1) {
        int b = __builtin_ctz(m);
        vk_mem_count(dc->B.vcls[b], VK_MUSE_VB, dc->B.vsz[b]);
    }
    if (rt_trace & RT_TRACE_PERF)
        for (uint32_t m = pmask; m; m &= m - 1)
            vk_mem_bound_note(dc->B.vpool[__builtin_ctz(m)]);
}

// DKB_PIPE_SKIP: which draws are skipped, rather than waited for, while their shaders or pipeline build.
// strict (0): only draws whose pass targets were all rendered in the previous presented frame; a pass with a target
//   that was not counts as one-shot and waits.
// any (1): also draws in a pass with at least one target rendered in the previous frame (a per-frame depth
//   buffer or g-buffer with a colour target the frame before did not use: half-resolution effect buffers in fights).
//   Passes with none (volumes, LUTs, shadow layers seen for the first time) still wait.
// fullscreen (2, default): as any, and full-screen draws into such passes are skipped instead of waiting from their
//   budget. A full-screen pass whose stage libraries are cold in the driver cache took 86 ms on average (up to 194 ms)
//   in a fight on an RX 9070: three frames in a row each spent the 50 ms budget, and some of the draws were skipped
//   after all. Skipping costs the pass for the frames until the pipeline is ready.
static int pipe_skip_mode(void) {
    static int mode = -1;
    if (mode < 0) {
        const char *e = cfg_value("DKB_PIPE_SKIP");
        mode = !strcmp(e, "strict") || !strcmp(e, "0") ? 0 : !strcmp(e, "fullscreen") || !strcmp(e, "2") ? 2 : 1;
        static const char *const what[3] = {"only draws into per-frame passes (DKB_PIPE_SKIP=strict)",
                                            "draws into passes with a target the previous frame rendered",
                                            "those and full-screen draws (DKB_PIPE_SKIP=fullscreen)"};
        rt_log("vk_exec: draws skipped while their pipeline builds: %s", what[mode]);
    }
    return mode;
}

// Workaround for the GPU fault after the first guide movie (#9). On NVIDIA (drivers 617.14, 617.42 and 621.01) the
// draws of Bananza's instanced light quads whose vertex stage fetches ten per-instance streams (an input at Location
// 9) and whose fragment stage reads the storage buffer at c0+0x530 fault the device with an invalid instruction
// pointer, or crash the driver's shader compiler. Leaving out one such shader moves the fault to another of the
// family, and the same SPIR-V drawn on its own does not fault, so the cause is still open. Skipping these draws
// loses those lights; the family's quads without an input at Location 9 draw as before. It is a mitigation, not a fix:
// in 600 s runs on an RTX 5060 Ti the fault came minutes later in one run of two (another shader), where without it
// every run faulted right after the first guide movie. DKB_FIX_VS_FAULT=0 draws them.
//
// The later fault, around seven minutes in, comes from one more quad of the same shape whose fragment stage does not
// read c0+0x530: NVN 2 vertex stage cae0ef8e9fe9147f, nine per-instance RGBA32F streams, one instance. In 9 runs of
// 600 s every run where it drew faulted, with its draw among those in flight at the device loss, and the runs where it
// never drew did not; skipping it gave 0 faults in 4 runs. Quads that never fault have its shape: vertex stages
// 782b2585777d2b4e, 392e2956038a9e64 and 7d85669ac430f01a read Location 9, feed every attribute per instance and carry
// the same integer code (four reads of c9 at a computed index), and skipping every such quad left out ten vertex stages
// that drew in all 17 logged runs. So it is matched by the name of its NVN 2 stage.
//
// Vertex stage ba1dd1e7ae8abb33 has the same shape (ten per-instance streams up to Location 9, a fragment stage
// without c0+0x530) and faults the device later in the game, in the Snow World descent of #196 and #197 (RTX 5060 Ti,
// 5070 Ti, 5080, 5090). On a replayed route that faulted in every run that drew it, zeroing its attribute or uniform
// values only avoided the fault where that culls the instance (Location 6.w is its draw-or-not test), so as in #9 the
// fault does not follow the values. Skipping it by name gave 0 faults in 7 runs that reached the spot.
//
// Vertex stage 45e1a6f48cb7872e (fragment stage d8fd5bc376a98b3d) loses the device at the first checkpoint of the
// Landfill Layer on 3.2.0 (#304, RTX 5070 and RTX 5090, driver 621.24): the GPU checkpoints name it as the last draw
// that started on 0.4.1, and skip_vs of it with 347fa80c9be79539 avoided the device loss for the reporter. It does not
// fault on our RTX 5060 Ti, so it is skipped by name like ba1dd1e7ae8abb33.
static int light_quad_fault_skip(const VkExec *ex, const GfxShader *vs, const GfxShader *fs) {
    DrawCtx *const dc = DC_OF(ex);
    static int on = -1;
    if (on < 0) {
        // 0: Bananza. DKB_FIX_VS_FAULT=all runs the skip on every vendor, to A/B the AMD device loss against it.
        int nv = vk_ctx()->props.vendorID == 0x10de;
        on = !rt_game_version && cfg_bool("DKB_FIX_VS_FAULT") && (nv || !strcasecmp(cfg_value("DKB_FIX_VS_FAULT"), "all"));
        if (on && !nv) rt_log("vk: DKB_FIX_VS_FAULT=all: the light quad skip (#196, #197) also runs on this non-NVIDIA GPU");
    }
    if (!on || !vs || !fs) return 0;
    static int nine = -1;
    if (nine < 0) nine = !strcasecmp(cfg_value("DKB_FIX_VS_FAULT"), "9");
    if (draw_fast_on() && !nine && ex->prog && ex->prog->serial && stage_origin_on()) {
        const typeof(dc->stagem[0]) *m = stagem_get(dc, ex->prog, 1, 1);
        if (!m->vs_fault || m->vs_fault == 3) return 0;
        if (m->vs_fault == 1) {
            warn_once(W_FAULT_SKIP2, "the light quads of NVN 2 vertex stage ba1dd1e7ae8abb33 are skipped (#196, #197)");
            return 1;
        }
        warn_once(W_FAULT_SKIP, "the draws of NVN 2 vertex stage 45e1a6f48cb7872e are skipped (#304)");
        return 1;
    }
    const uint64_t vs_origin = stage_origin(dc, ex->prog, NVN_STAGE_VS);
    if (vs_origin == 0xba1dd1e7ae8abb33ull) {
        warn_once(W_FAULT_SKIP2, "the light quads of NVN 2 vertex stage ba1dd1e7ae8abb33 are skipped (#196, #197)");
        return 1;
    }
    if (vs_origin == 0x45e1a6f48cb7872eull) {
        warn_once(W_FAULT_SKIP, "the draws of NVN 2 vertex stage 45e1a6f48cb7872e are skipped (#304)");
        return 1;
    }
    // The #9 part (cae0ef8e9fe9147f and the c0+0x530 family) is off unless DKB_FIX_VS_FAULT=9: on current builds the
    // #9 route (new game, first guide movie, mining tunnel, 600 s) ran twice without a fault here with those quads
    // drawn (RTX 5060 Ti), and a player's runs drew them past the first guide movie and later layers on Turing, Ada
    // and Blackwell (#62). Skipping them hid the particles they draw.
    if (!nine) return 0;
    if (gfx_spirv_lq_folded(vs)) return 0;   // gfx_spirv.c folds this vertex stage, so its draws are drawn
    if (vs_origin == 0xcae0ef8e9fe9147full) {
        warn_once(W_FAULT_SKIP2, "the light quads of NVN 2 vertex stage cae0ef8e9fe9147f are skipped (#9)");
        return 1;
    }
    const GfxShaderRes *r;
    int n = gfx_shader_resources(fs, GFX_RES_SSBO, &r), lights = 0;
    for (int i = 0; i < n; i++) lights |= r[i].cbuf_slot == 0 && r[i].handle * 4 == 0x530;
    GfxShaderIo io[32];
    if (!lights || !(gfx_shader_inputs(vs, io) >> 9 & 1)) return 0;
    warn_once(W_FAULT_SKIP, "light-quad draws with ten instance streams are skipped (#9; DKB_FIX_VS_FAULT=0 draws them)");
    return 1;
}

// DKB_SKIP_VS / DKB_SKIP_FS / DKB_SKIP_CS (debug only, for bisecting the device loss of #75): comma-separated 16-digit hex NVN 2
// stage origins. A draw whose vertex (fragment) stage is listed in the matching variable is skipped, so a run that
// stops faulting names the culprit shader. Parsed once; unset costs one flag test per draw.
static int skip_listed(const VkExec *ex, int stage, SkipList *sl, const char *var, int warn, const char *msg) {
    DrawCtx *const dc = DC_OF(ex);
    if (sl->n < 0) {
        sl->n = 0;
        const char *e = cfg_get(var);
        while (e && *e && sl->n < 16) {
            char *end;
            uint64_t v = strtoull(e, &end, 16);
            if (end == e) break;
            sl->list[sl->n++] = v;
            e = *end == ',' ? end + 1 : end;
        }
    }
    if (!sl->n) return 0;
    uint64_t o = stage_origin(dc, ex->prog, stage);
    if (!o) return 0;
    for (int i = 0; i < sl->n; i++)
        if (sl->list[i] == o) return warn_once(warn, msg), 1;
    return 0;
}

static int skip_vs_listed(const VkExec *ex) {
    return skip_listed(ex, NVN_STAGE_VS, &DC_OF(ex)->skip_vs, "DKB_SKIP_VS", W_SKIP_VS, "DKB_SKIP_VS is active: draws of the listed NVN 2 vertex stages are skipped");
}

// DKB_SKIP_CS covers direct dispatches only (op_dispatch), not indirect ones.
static int skip_cs_listed(const VkExec *ex) {
    return skip_listed(ex, NVN_STAGE_CS, &DC_OF(ex)->skip_cs, "DKB_SKIP_CS", W_SKIP_CS, "DKB_SKIP_CS is active: direct dispatches of the listed NVN 2 compute stages are skipped");
}

static int skip_fs_listed(const VkExec *ex) {
    return skip_listed(ex, NVN_STAGE_FS, &DC_OF(ex)->skip_fs, "DKB_SKIP_FS", W_SKIP_FS, "DKB_SKIP_FS is active: draws of the listed NVN 2 fragment stages are skipped");
}


// Numeric handles are relative to the active descriptor tables. Keep the per-handle memos only while those tables
// and their address mappings stay unchanged. A sampler table switch also changes combined image descriptors.
// The mappings are vk_mem_pool_gen's: vk_mem_gen also moves at every submission's start and with the buffer mirrors,
// which no descriptor key reads, and under it every memo here started each submission empty.
// DKB_DESC_KEEP=0 keys them on vk_mem_gen as before, so that they start every submission empty again, and the texture
// slot tokens with them (token_of); ab alternates the two with the A/B blocks, which is how the gain of keeping them is
// measured inside one run.
static void descriptor_state(VkExec *ex) {
    DrawCtx *const dc = DC_OF(ex);
    typeof(dc->desc_last) *const last = &dc->desc_last;
    int keep = desc_keep();
    uint64_t mg = keep ? vk_mem_pool_gen() : vk_mem_gen();
    uint32_t sg = vk_texture_slots_gen();
    if (last->ex != ex || last->tex.addr != ex->tex_pool.addr || last->tex.count != ex->tex_pool.count ||
        last->samp.addr != ex->samp_pool.addr || last->samp.count != ex->samp_pool.count || last->pool_gen != mg ||
        last->keep != keep) {
        if (!++dc->descriptor_serial) rt_fatal("vk_exec: descriptor context serial exhausted");
        dc->SM.valid = 0;
        ex->fb_fs = NULL;
        last->ex = ex, last->tex = ex->tex_pool, last->samp = ex->samp_pool, last->pool_gen = mg, last->keep = keep;
    }
    if (last->slots_gen != sg) ex->fb_fs = NULL;
    last->slots_gen = sg;
}

static void memo_key(const VkExec *ex, uint32_t gen, MemoKey *k) {
    DrawCtx *const dc = DC_OF(ex);
    k->prog = ex->prog, k->serial = ex->prog->serial, k->gen = gen, k->tex_serial = ex->tex_serial, k->pipe_serial = ex->pipe_serial;
    memcpy(k->tex[0], ex->tex[NVN_STAGE_VS], sizeof k->tex[0]), memcpy(k->tex[1], ex->tex[NVN_STAGE_FS], sizeof k->tex[1]);
    memcpy(k->img[0], ex->img[NVN_STAGE_VS], sizeof k->img[0]), memcpy(k->img[1], ex->img[NVN_STAGE_FS], sizeof k->img[1]);
    k->geometry_input = dc->geometry_input;
    if (dc->geometry_input) {
        memcpy(k->tex[2], ex->tex[NVN_STAGE_GS], sizeof k->tex[2]);
        memcpy(k->img[2], ex->img[NVN_STAGE_GS], sizeof k->img[2]);
    }
    memcpy(&k->pipe, &ex->pipe, sizeof k->pipe);
}

static int memo_match(VkExec *ex, uint32_t gen, MemoKey *k) {
    DrawCtx *const dc = DC_OF(ex);
    descriptor_state(ex);
    if (!dc->SM.valid) return 0;
    int fast = draw_fast_on();
    if (k->prog != ex->prog || k->serial != ex->prog->serial || k->gen != gen || k->geometry_input != dc->geometry_input)
        return 0;
    if (!(fast && k->pipe_serial == ex->pipe_serial)) {
        if (memcmp(&k->pipe, &ex->pipe, sizeof k->pipe)) return 0;
        k->pipe_serial = ex->pipe_serial;
    }
    if (fast && k->tex_serial == ex->tex_serial) return 1;
    if (dc->geometry_input && (memcmp(k->tex[2], ex->tex[NVN_STAGE_GS], sizeof k->tex[2]) ||
                           memcmp(k->img[2], ex->img[NVN_STAGE_GS], sizeof k->img[2]))) return 0;
    if (k->tex_serial == ex->tex_serial) return 1;
    if (memcmp(k->tex[0], ex->tex[NVN_STAGE_VS], sizeof k->tex[0]) || memcmp(k->tex[1], ex->tex[NVN_STAGE_FS], sizeof k->tex[1]) ||
        memcmp(k->img[0], ex->img[NVN_STAGE_VS], sizeof k->img[0]) || memcmp(k->img[1], ex->img[NVN_STAGE_FS], sizeof k->img[1]))
        return 0;
    k->tex_serial = ex->tex_serial;
    return 1;
}

static int shader_memo_on(DrawCtx *dc) {
    if (dc->SM.on < 0) {
        const char *e = cfg_value("DKB_SHADER_MEMO");
        dc->SM.on = !strcmp(e, "check") ? 2 : strcmp(e, "0") != 0;
    }
    return dc->SM.on;
}


static int pipe_memo_on(DrawCtx *dc) {
    if (dc->PM.on < 0) dc->PM.on = cfg_bool("DKB_PIPE_MEMO");
    return dc->PM.on;
}

static int experimental_geometry_on(void) {
    static int on = -1;
    if (on < 0) on = cfg_bool("DKB_EXPERIMENTAL_GEOMETRY");
    return on;
}

// 1: an opted-in ordinary GS is required; 0: preserve the existing VS/FS path; -1: this opted-in draw is unsupported.
// Inspect raw NVN2 markers before any NVN1 control offsets. DKB_EXPERIMENTAL_GEOMETRY admits no native shader; only
// DKB_NATIVE_GS does, for the passthrough subset checked first.
static int geometry_draw(VkExec *ex, uint32_t prim) {
    DrawCtx *const dc = DC_OF(ex);
    dc->geometry_input = 0;
    if (native_gs_on() && ex->prog) {   // native failures keep VS/FS; ordinary stages retain their separate opt-in
        if (draw_fast_on() && ex->prog->serial && stage_origin_on()) {
            typeof(dc->stagem[0]) *m = stagem_get(dc, ex->prog, 1, 1);
            // ngs_state: 0 unknown, 1 no GS, 2 ordinary GS (origin 0), 3 native GS ineligible (short or no FS),
            // 4 native GS non-passthrough (warn), 5 native GS valid passthrough triangles.
            if (!m->ngs_state) {
                int gi = m->idx[NVN_STAGE_GS];
                if (gi < 0) m->ngs_state = 1;
                else if (!m->origin[NVN_STAGE_GS]) m->ngs_state = 2;
                else if (m->len[NVN_STAGE_GS] < 0x30 + 0x60 || m->idx[NVN_STAGE_FS] < 0) m->ngs_state = 3;
                else {
                    uint32_t sph[5];
                    const uint8_t *code = (const uint8_t *)(uintptr_t)ex->prog->sd[gi].data;
                    memcpy(sph, code + 0x30, sizeof sph);
                    m->ngs_state = (!(sph[0] & (1u << 24)) || sph[2] >> 24 != 1 || (sph[3] >> 24 & 15) != 7 ||
                                    (sph[4] & 0xfff) != 1)
                                       ? 4
                                       : 5;
                }
            }
            if (m->ngs_state == 1 || m->ngs_state == 3) return 0;
            if (m->ngs_state == 5) {
                if (vk_geometry_input(prim) != GFX_GEOMETRY_TRIANGLES) return 0;
                if (!vk_geometry_supported()) {
                    warn_once(W_GEOMETRY, "native GS: the device has no geometryShader: draws that need one are skipped");
                    __atomic_fetch_add(&gfx_counters.draws_skipped, 1, __ATOMIC_RELAXED);
                    return -1;
                }
                dc->geometry_input = GFX_GEOMETRY_TRIANGLES;
                return 1;
            }
            if (m->ngs_state == 4) {
                if (vk_geometry_input(prim) == GFX_GEOMETRY_TRIANGLES)
                    warn_once(W_GEOMETRY, "native GS: a stage outside the passthrough subset keeps the vertex and fragment path");
                return 0;
            }
            // ngs_state == 2: ordinary GS falls through to experimental_geometry_on() below.
        } else {
            const uint8_t *ctl, *code, *fctl, *fcode;
            uint32_t len, flen, sph[5];
            uint64_t origin = 0;
            if (!find_stage_origin(dc, ex->prog, NVN_STAGE_GS, &ctl, &code, &len, &origin)) return 0;
            if (origin) {
                if (len < 0x30 + 0x60 || !find_stage(dc, ex->prog, NVN_STAGE_FS, &fctl, &fcode, &flen) ||
                    vk_geometry_input(prim) != GFX_GEOMETRY_TRIANGLES) return 0;
                memcpy(sph, code + 0x30, sizeof sph);
                if (!(sph[0] & (1u << 24)) || sph[2] >> 24 != 1 || (sph[3] >> 24 & 15) != 7 || (sph[4] & 0xfff) != 1) {
                    warn_once(W_GEOMETRY, "native GS: a stage outside the passthrough subset keeps the vertex and fragment path");
                    return 0;
                }
                // Metal has no geometry stage (MoltenVK): skip before the pipeline and the lowered GS are built. The vertex
                // and fragment stages alone would draw black, so the draw is dropped and counted in draws skipped.
                if (!vk_geometry_supported()) {
                    warn_once(W_GEOMETRY, "native GS: the device has no geometryShader: draws that need one are skipped");
                    __atomic_fetch_add(&gfx_counters.draws_skipped, 1, __ATOMIC_RELAXED);
                    return -1;
                }
                dc->geometry_input = GFX_GEOMETRY_TRIANGLES;
                return 1;
            }
            // An ordinary GS still follows its own opt-in and validation below.
        }
    }
    if (!experimental_geometry_on() || !ex->prog) return 0;
    int found = 0, portable = 0;
    uint32_t stages = 0;
    if (ex->prog->nstage > 6) goto unsupported;
    for (uint32_t i = 0; i < ex->prog->nstage; i++) {
        const uint8_t *ctl = ex->prog->sd[i].control;
        const uint8_t *code = (const uint8_t *)(uintptr_t)ex->prog->sd[i].data;
        if (!ctl || !code || gfx_shader_is_nvn2(ctl)) goto unsupported;
        uint32_t stage, len;
        memcpy(&stage, ctl + 0x714, 4);
        if (stage == NVN_STAGE_VS || stage == NVN_STAGE_FS) { stages |= 1u << stage; continue; }
        if (stage == NVN_STAGE_CS) continue;
        if (stage != NVN_STAGE_GS || found++) goto unsupported;   // no tessellation, duplicate or unknown stage
        stages |= 1u << stage;
        memcpy(&len, ctl + 0x704, 4);
        if (len < 0x30 + 0x60 || nvn2_origin(code) || c0_on()) goto unsupported;
        uint32_t sph;
        memcpy(&sph, code + 0x30, 4);
        if ((sph >> 10 & 15) != 4) goto unsupported;
        if (sph & (1u << 24)) {
            uint32_t skip[8];
            if (nvn_geometry_control_get(ctl, 0x880, code, len, skip) != 1 ||
                vk_geometry_input(prim) != GFX_GEOMETRY_TRIANGLES) goto unsupported;
            portable = 1;
        }
    }
    if (found) {
        // Replay currently replaces a complete program, not individual stages. Partial GS binds need a separate
        // merging contract; do not execute a GS which this bind did not request.
        if (!(stages & (1u << NVN_STAGE_VS)) || ((uint32_t)ex->prog_stages & stages) != stages) goto unsupported;
        // Portable metadata currently follows the verified whole-program SDK binding path.
        if (portable && ((uint32_t)ex->prog_stages != NVN_SHADER_STAGE_ALL_GRAPHICS_BITS ||
                         !(stages & (1u << NVN_STAGE_FS)))) goto unsupported;
        dc->geometry_input = vk_geometry_input(prim);
        if (!dc->geometry_input) goto unsupported;
    }
    return found;
unsupported:
    dc->geometry_input = 0;
    warn_once(W_GEOMETRY, "experimental geometry draw rejected: ordinary GS, complete stage mask, supported primitive and FIX_C0=0 are required");
    return -1;
}

// Pass, shaders, pipeline, fixed state and resources for a draw. 0: the draw is skipped.
// DKB_DRAW_MERGE counters, shared by every recording thread: runs drawn instanced, the draws in them, and the runs
// replayed draw by draw, by reason (merge_pick). Logged about every MERGE_LOG_FRAMES frames (merge_count).
enum { MC_RUNS, MC_DRAWS, MC_STATE, MC_SHADER, MC_ADDR, MC_PENDING, MC_SNAP, MC_N };
#define MERGE_LOG_FRAMES 600
#define merge_cnt vk_exec_draw_merge_cnt
#define merge_logged vk_exec_draw_merge_logged
DRAW_SHARED volatile int64_t merge_cnt[MC_N];
DRAW_SHARED volatile int64_t merge_logged;   // the frame of the last log

static void merge_count(int k, int64_t n) {
    plat_add64(&merge_cnt[k], n);
    int64_t f = (int64_t)__atomic_load_n(&gfx_counters.frames, __ATOMIC_RELAXED), last = __atomic_load_n(&merge_logged, __ATOMIC_RELAXED);
    if (f < last + MERGE_LOG_FRAMES || !__atomic_compare_exchange_n(&merge_logged, &last, f, 0, __ATOMIC_RELAXED, __ATOMIC_RELAXED))
        return;
    int64_t c[MC_N];
    for (int i = 0; i < MC_N; i++) c[i] = __atomic_exchange_n(&merge_cnt[i], 0, __ATOMIC_RELAXED);
    if (!last) return;   // the first call starts the window
    double fr = (double)(f - last);
    rt_log("vk: draw merge: %.1f runs a frame drew %.1f draws as instances; runs replayed draw by draw a frame: state "
           "%.1f, shader %.1f, c4-derived resource %.1f, pipeline building %.1f, c4 not snapshotted %.1f",
           c[MC_RUNS] / fr, c[MC_DRAWS] / fr, c[MC_STATE] / fr, c[MC_SHADER] / fr, c[MC_ADDR] / fr, c[MC_PENDING] / fr,
           c[MC_SNAP] / fr);
}

static uint32_t pm_set_of(const VkPipeState *s) {
    return (uint32_t)((((uintptr_t)s->vs >> 4) * 0x9e3779b1u ^ ((uintptr_t)s->fs >> 4)) * 0x85ebca6bu >> 27) &
           (PM_SETS - 1);
}

static const VkPipeInfo *pm_way_find(const DrawCtx *dc, uint32_t set, const VkPipeState *s) {
    for (int w = 0; w < PM_WAYS; w++)
        if (dc->PM.way[set][w].info && !memcmp(&dc->PM.way[set][w].s, s, sizeof *s))
            return dc->PM.way[set][w].info;
    return NULL;
}

static void pm_way_put(DrawCtx *dc, uint32_t set, const VkPipeState *s, const VkPipeInfo *info) {
    int w = dc->PM.next[set]++ % PM_WAYS;
    dc->PM.way[set][w].s = *s, dc->PM.way[set][w].info = info;
}

// The draw being prepared heads a run of dc->MR.n draws (vk_exec_draw_merge) that differ only in their c4 blocks.
// When the pipeline found for it, *p and *info under state *s, can take them as instances, this puts in its place
// the one whose vertex stage, and fragment stage if it reads c4, index c4 by the instance (gfx_shader_instance_c4),
// copies the run's blocks one after another into transient memory for ubo_info, and sets dc->MR.took. Otherwise the
// run is replayed draw by draw: a geometry stage or attachment feedback (barriers between the draws), a per-instance
// vertex stream (its element would follow the instance), a texture, image or storage buffer whose handle or address
// is read from c4 (it would differ per draw), a stage the rewrite refused, an instanced pipeline still building (it
// was asked for, and a later frame takes it), or a block outside the uniform snapshot, which alone holds the bytes the
// draw would bind as of its submit call (vk_usnap.c).
static void merge_pick(VkExec *ex, VkPipeState *s, VkPipeline *p, const VkPipeInfo **info) {
    DrawCtx *const dc = DC_OF(ex);
    int why = MC_STATE, n = dc->MR.n;
    uint32_t rd[2], ptr[2];
    const GfxShader *vs, *fs = s->fs;
    const VkPipeInfo *info2 = NULL;
    VkPipeline p2;
    int pending = 0;
    dc->MR.c4[0].buffer = dc->MR.c4[1].buffer = VK_NULL_HANDLE;
    if (s->gs || s->feedback) goto fall;
    for (int i = 0; i < 16; i++)
        if (s->vstream[i].divisor) goto fall;
    why = MC_ADDR;
    merge_reads(*info, rd, ptr);
    if ((ptr[0] | ptr[1]) & 2) goto fall;
    for (uint32_t i = 0; i < (*info)->n_bindings; i++) {
        const VkPipeBinding *b = &(*info)->bindings[i];
        if ((b->kind == GFX_RES_TEX || b->kind == GFX_RES_IMG) && b->res && b->res->cbuf_slot == 4) goto fall;
    }
    why = MC_SHADER;
    if (!(vs = gfx_shader_instance_c4(s->vs)) || (rd[1] & 2 && !(fs = gfx_shader_instance_c4(s->fs)))) goto fall;
    // A fragment stage kept as it is would read the vertex copy's instance if it has an input at that Location.
    if (fs == s->fs && fs && gfx_shader_inputs(fs, NULL) >> GFX_INSTANCE_C4_LOC & 1) goto fall;
    why = MC_PENDING;
    VkPipeState s2 = *s;
    s2.vs = vs, s2.fs = fs;
    int pmemo = pipe_memo_on(dc);
    uint32_t set2 = pmemo ? pm_set_of(&s2) : 0;
    if (pmemo && (info2 = pm_way_find(dc, set2, &s2))) {
        p2 = __atomic_load_n(&info2->pipeline, __ATOMIC_ACQUIRE);
        pending = 0;
    } else {
        p2 = vk_pipeline_graphics_async(&s2, &info2, &pending, 0);
        if (pmemo && !pending && p2 && info2) pm_way_put(dc, set2, &s2, info2);
    }
    if (pending || !p2 || !info2) goto fall;
    why = MC_SNAP;
    for (int k = 0; k < 2; k++) {
        if (!(rd[k] & 2)) continue;
        if (k && rd[0] & 2 && !memcmp(dc->MR.addr[0], dc->MR.addr[1], sizeof dc->MR.addr[0][0] * (size_t)n) &&
            !memcmp(dc->MR.size[0], dc->MR.size[1], sizeof dc->MR.size[0][0] * (size_t)n)) {
            dc->MR.c4[1] = dc->MR.c4[0];   // the stages read the same blocks: one copy
            continue;
        }
        int fast = draw_fast_on();
        if (fast) {
            // Contiguous 256-byte c4 blocks already lying in one snapshot region bind straight from the arena with zero
            // CPU copies and one snapshot lookup instead of n.
            uint64_t base = dc->MR.addr[k][0];
            int contig = base != 0 && dc->MR.size[k][0] == MERGE_BLOCK;
            for (int i = 1; contig && i < n; i++)
                contig = dc->MR.size[k][i] == MERGE_BLOCK && dc->MR.addr[k][i] == base + (uint64_t)i * MERGE_BLOCK;
            if (contig && vk_usnap_find(base, (uint64_t)n * MERGE_BLOCK, LIM.ubo_align, &dc->MR.c4[k])) continue;
        }
        VkBuffer b;
        VkDeviceSize o;
        uint8_t *dst = scratch(ex, (uint64_t)n * MERGE_BLOCK, &b, &o);
        for (int i = 0; i < n; i++, dst += MERGE_BLOCK) {
            uint32_t sz = dc->MR.size[k][i];
            const void *src = NULL;
            // As ubo_info would bind it: the snapshot range at the uniform alignment; a zero size binds zeros.
            if (sz && !(src = vk_usnap_bytes_aligned(dc->MR.addr[k][i], sz, LIM.ubo_align)))
                goto fall;
            if (fast && sz == MERGE_BLOCK) {
                memcpy(dst, src, MERGE_BLOCK);
            } else {
                if (sz) memcpy(dst, src, sz);
                if (sz < MERGE_BLOCK) memset(dst + sz, 0, MERGE_BLOCK - sz);
            }
        }
        dc->MR.c4[k] = (VkDescriptorBufferInfo){b, o, (VkDeviceSize)n * MERGE_BLOCK};
    }
    *s = s2, *p = p2, *info = info2;
    dc->MR.took = 1;
    merge_count(MC_RUNS, 1), merge_count(MC_DRAWS, n);
    return;
fall:
    dc->MR.c4[0].buffer = dc->MR.c4[1].buffer = VK_NULL_HANDLE;
    merge_count(why, 1);
}

static int prepare_draw_impl(VkExec *ex, int prim, int32_t count, int restart) {
    DrawCtx *const dc = DC_OF(ex);
    if (ex->render_disabled || ex->skip_shadow) return 0;
    static int skip_all = -1;   // DKB_SKIP_DRAWS=1: drop every draw (bisecting GPU faults)
    if (skip_all < 0) skip_all = getenv("DKB_SKIP_DRAWS") != NULL;
    if (skip_all) return 0;
    int want_gs = geometry_draw(ex, (uint32_t)prim);
    if (want_gs < 0) return 0;
    cb_res(ex);
    dummies_init();
    if (!standins.ready) return 0;   // a helper that found no stand-ins (dummies_init gave its part up)
    if (ex->pass_noatt) {   // no attachment: the pass covers this draw's viewport or scissor, reopened when it needs more
        uint32_t w, h;
        vk_exec_noatt_dims(ex, &w, &h);
        if (ex->in_pass && (w > ex->pass_w || h > ex->pass_h)) vk_exec_pass_end(ex);
        if (!ex->in_pass) ex->rt_resolved = 0;
    }
    if (!ex->in_pass) ex->dirty |= VK_EXEC_DIRTY_VIEWPORT | VK_EXEC_DIRTY_SCISSOR;
    vk_exec_pass_begin(ex);
    // A helper's part that is lost is dropped whole. Its pass may lack a target the helper could not resolve, so the
    // draw asks for no pipeline and records nothing.
    if (IS_HELPER(dc) && vk_spec_failed()) return 0;
    VkRect2D sc = vk_exec_scissor(ex);
    DP_MARK(DP_PASS);
    if (!sc.extent.width || !sc.extent.height) return 0;
    if (!ex->prog) return warn_once(W_PROGRAM, "a draw without a bound program is skipped"), 0;
    int has_vs, has_fs, has_gs = 0, vs_wait = 0, fs_wait = 0, gs_wait = 0, memo = shader_memo_on(dc);
    const GfxShader *vs, *fs, *gs = NULL;
    uint32_t gen = memo ? vk_texture_slots_gen() : 0;   // before shader_for, whose lookups may bump it
    if (memo && dc->SM.valid && memo_match(ex, gen, &dc->SM.k)) {
        vs = dc->SM.vs, fs = dc->SM.fs, gs = dc->SM.gs, has_vs = 1, has_fs = dc->SM.has_fs, has_gs = dc->SM.has_gs;
        if (memo == 2) {
            int hv, hf, hg = 0, wv, wf, wg = 0;
            const GfxShader *v2 = shader_for(ex, NVN_STAGE_VS, &hv, &wv, 0), *f2 = shader_for(ex, NVN_STAGE_FS, &hf, &wf, 0);
            const GfxShader *g2 = want_gs ? shader_for(ex, NVN_STAGE_GS, &hg, &wg, 0) : NULL;
            if (v2 != vs || f2 != fs || g2 != gs || hf != has_fs || hg != has_gs || wv || wf || wg)
                rt_fatal("vk_exec: shader memo of program %llu differs from the lookup", (unsigned long long)ex->prog->serial);
        }
    } else {
        dc->SM.valid = 0;
        vs = shader_for(ex, NVN_STAGE_VS, &has_vs, &vs_wait, 0);
        fs = shader_for(ex, NVN_STAGE_FS, &has_fs, &fs_wait, 0);
        dc->native_gs_vs = vs, dc->native_gs_fs = fs;
        if (want_gs) gs = shader_for(ex, NVN_STAGE_GS, &has_gs, &gs_wait, 0);
        if (memo && vs && !vs_wait && !fs_wait && !gs_wait && (!has_fs || fs) && (!want_gs || (has_gs && gs)))
            memo_key(ex, gen, &dc->SM.k), dc->SM.vs = vs, dc->SM.fs = fs, dc->SM.gs = gs, dc->SM.has_fs = has_fs, dc->SM.has_gs = has_gs, dc->SM.valid = 1;
    }
    if (!has_vs) return warn_once(W_NO_VS, "a draw with a program that has no vertex stage is skipped"), 0;
    static int bis_lo = -1, bis_hi = 255;   // DKB_DRAW_BISECT=lo-hi (hex): only draws whose program byte is in range
    if (__atomic_load_n(&bis_lo, __ATOMIC_ACQUIRE) < 0) {   // a helper may read it first: bis_lo is set last
        const char *e = getenv("DKB_DRAW_BISECT");
        int lo = 0, hi = 255;
        if (e) sscanf(e, "%x-%x", &lo, &hi);
        bis_hi = hi;
        __atomic_store_n(&bis_lo, lo, __ATOMIC_RELEASE);
    }
    if (vs && (bis_lo > 0 || bis_hi < 255)) {
        int b = gfx_shader_input_id(vs)[0] ^ (fs ? gfx_shader_input_id(fs)[0] : 0);
        if (b < bis_lo || b > bis_hi) return 0;
        if (bis_lo == bis_hi) {
            static int told;
            if (told++ < 4) {   // the cache file names (shader-cache/<key>.spv)
                char k[2][65] = {{0}};
                for (int i = 0; i < 32; i++) {
                    sprintf(k[0] + 2 * i, "%02x", gfx_shader_key(vs)[i]);
                    if (fs) sprintf(k[1] + 2 * i, "%02x", gfx_shader_key(fs)[i]);
                }
                const uint8_t *ctl, *vcode = NULL, *fcode = NULL;
                uint32_t len;
                find_stage(dc, ex->prog, NVN_STAGE_VS, &ctl, &vcode, &len), find_stage(dc, ex->prog, NVN_STAGE_FS, &ctl, &fcode, &len);
                rt_log("bisect: draw byte %#x vs %s (NVN 2 dump %016llx) fs %s (%016llx)", b, k[0],
                       (unsigned long long)nvn2_origin(vcode), k[1], (unsigned long long)nvn2_origin(fcode));
            }
        }
    }
    // A draw into a target the previous frame did not render (or into none) waits for a pending shader or pipeline:
    // one-shot draws (volumes and LUTs generated once, later only sampled) would leave their target empty for the
    // session. A draw into per-frame targets is skipped until they are ready and comes back next frame.
    int oneshot = -1, skip = pipe_skip_mode();   // -1: not looked up
    if (vs_wait || fs_wait || gs_wait) {
        if (IS_HELPER(dc) && vk_spec_fail(VK_SPEC_PENDING)) return 0;   // whether to wait or skip is decided on the replay thread
        if (!(oneshot = !vk_exec_targets_recent(ex, skip >= 1))) return perf_count(PERF_CNT_SHADER_SKIP), 0;   // skipped until ready
        perf_count(PERF_CNT_ONESHOT_WAIT);
        if (!OFF_MAIN(dc)) vk_exec_lookahead(ex);   // the draws after it queue their shaders and pipelines meanwhile
        if (vs_wait) vs = shader_for(ex, NVN_STAGE_VS, &has_vs, NULL, 1);
        if (fs_wait) fs = shader_for(ex, NVN_STAGE_FS, &has_fs, NULL, 1);
        dc->native_gs_vs = vs, dc->native_gs_fs = fs;
        if (gs_wait) gs = shader_for(ex, NVN_STAGE_GS, &has_gs, NULL, 1);
    }
    if (light_quad_fault_skip(ex, vs, fs) || skip_vs_listed(ex) || skip_fs_listed(ex)) return 0;
    DP_MARK(DP_SHADER);
    if (!vs || (has_fs && !fs) || (want_gs && (!has_gs || !gs))) return 0;
    if (!geometry_feedback_safe(ex, vs, gs)) return 0;
    uint32_t fbl = feedback_prepare(ex, fs);
    twin_prepare(ex, vs, fs);   // after feedback_prepare: its restart keeps the twins fresh (pass_restart)
    uint8_t fb_bits = (uint8_t)((fbl & 0xff ? 1 : 0) | (fbl & 0x100 ? 2 : 0));
    uint8_t dmw = (uint8_t)(nvn_depth_minus_w() != 0);
    uint8_t pr = (uint8_t)(restart != 0);
    const VkPipeInfo *info = NULL;
    int pending;
    // A draw of at most 6 vertices over half the render area or more (a full-screen triangle or quad, a tile) waits for
    // its pipeline: skipping it can leave a black tile. The waits share 50 ms per presented frame
    // (DKB_PIPE_SKIP=fullscreen skips them instead). A one-shot draw waits without that budget. Everything else is
    // skipped while its pipeline is built.
    uint32_t wait_ms = 0;
    uint64_t t0 = 0;
    if (oneshot > 0) {
        wait_ms = ONESHOT_WAIT_MS;
    } else if (skip < 2 && count <= 6 && (uint64_t)sc.extent.width * sc.extent.height * 2 >= (uint64_t)ex->pass_w * ex->pass_h) {
        uint64_t f = __atomic_load_n(&gfx_counters.frames, __ATOMIC_RELAXED);
        if (f != dc->wait_frame) dc->wait_frame = f, dc->wait_left_ns = 50000000;
        wait_ms = (uint32_t)(dc->wait_left_ns / 1000000);
        if (wait_ms) t0 = kern_now_ns();
    }
    if (IS_HELPER(dc)) wait_ms = 0, t0 = 0;   // a helper never waits: a pending pipeline gives its part back
    // The previous draw's pipeline while its state repeats, else one of the context's recent ones (PM, DKB_PIPE_MEMO=0
    // turns both off): the cache key is made from the state alone, a pipeline once found only changes from its fast
    // link to its optimised build, read from the info the cache entry keeps, and vk_pipeline.c frees its entries only
    // at shutdown. So the ways stay valid across command buffers and slices; only the last-draw memo is reset there.
    VkPipeline p;
    const char *why = NULL;
    uint64_t w0 = 0;
    int pmemo = pipe_memo_on(dc);
    VkPipeState s;
    const VkPipeState *sp = NULL;
    int pm_same_as_prev = pmemo && draw_fast_on() && dc->PM.valid && dc->PM.pipe_serial == ex->pipe_serial &&
                          dc->PM.s.vs == vs && dc->PM.s.fs == fs && dc->PM.s.gs == gs && dc->PM.s.prim == (uint8_t)prim &&
                          dc->PM.s.feedback == fb_bits && dc->PM.s.depth_minus_w == dmw && dc->PM.s.prim_restart == pr;
    int pm_hit = pm_same_as_prev;
    if (pm_hit) {
        sp = &dc->PM.s;
    } else {
        s = ex->pipe;
        s.vs = vs, s.fs = fs, s.gs = gs;
        s.feedback = fb_bits;
        s.prim = (uint8_t)prim;
        s.depth_minus_w = dmw;
        s.y_flip = 1;
        s.prim_restart = pr;
        sp = &s;
        pm_same_as_prev = pmemo && dc->PM.valid && !memcmp(&dc->PM.s, &s, sizeof s);
        if (pm_same_as_prev) dc->PM.pipe_serial = ex->pipe_serial;
        pm_hit = pm_same_as_prev;
        if (pmemo && !pm_hit) {
            uint32_t pm_set = pm_set_of(&s);
            const VkPipeInfo *wi = pm_way_find(dc, pm_set, &s);
            if (wi) pm_hit = 1, dc->PM.valid = 1, dc->PM.pipe_serial = ex->pipe_serial, dc->PM.s = s, dc->PM.info = wi, dc->B.st_is_pm = 0;
        }
    }
    if (pm_hit) {
        info = dc->PM.info, pending = 0;
        p = __atomic_load_n(&info->pipeline, __ATOMIC_ACQUIRE);
    } else {
        uint32_t pm_set = pm_set_of(&s);
        w0 = t0 ? t0 : wait_ms ? kern_now_ns() : 0;   // the clock is read only for draws that may wait
        p = vk_pipeline_graphics_async(&s, &info, &pending, wait_ms);
        if (t0) {
            uint64_t spent = kern_now_ns() - t0;
            dc->wait_left_ns = spent < dc->wait_left_ns ? dc->wait_left_ns - spent : 0;
        }
        why = oneshot > 0 ? "one-shot, shader" : wait_ms ? "full-screen" : NULL;
        if (pending && IS_HELPER(dc) && vk_spec_fail(VK_SPEC_PENDING)) return 0;
        if (pending && oneshot < 0 && !vk_exec_targets_recent(ex, skip >= 1)) {
            perf_count(PERF_CNT_ONESHOT_WAIT);
            why = "one-shot";
            if (!w0) w0 = kern_now_ns();
            if (!OFF_MAIN(dc)) vk_exec_lookahead(ex);   // the draws after it queue their pipelines meanwhile
            p = vk_pipeline_graphics_async(&s, &info, &pending, ONESHOT_WAIT_MS);
        }
        dc->PM.valid = !pending && p && info;
        dc->B.st_is_pm = 0;
        if (dc->PM.valid) {
            dc->PM.pipe_serial = ex->pipe_serial, dc->PM.s = s, dc->PM.info = info;
            pm_way_put(dc, pm_set, &s, info);
        }
    }
    uint64_t waited = w0 ? kern_now_ns() - w0 : 0;
    static _Thread_local int wait_logs;
    if (why && waited >= 2000000 && wait_logs < 200) {
        char tg[512];
        wait_logs++;
        vk_exec_targets_describe(ex, tg, sizeof tg);
        rt_log("vk_exec: frame %llu: a draw waited %.1f ms for its pipeline (%s%s): %u vertices, pass %ux%u, %s",
               (unsigned long long)__atomic_load_n(&gfx_counters.frames, __ATOMIC_RELAXED) + 1, waited / 1e6, why,
               pending ? ", skipped after all" : "", count, ex->pass_w, ex->pass_h, tg);
    }
    DP_MARK(DP_PIPE);
    if (pending) return 0;   // a background worker is building it: the draw is skipped until it is ready
    if (!p || !info) return warn_once(W_PIPELINE, "a graphics pipeline could not be created: draws with it are skipped"), 0;
    // DKB_OBJMV: the vertex stage's uniform slots and inputs
    if (__builtin_expect(vk_objmv_on, 0)) vk_objmv_note_info(ex->prog, info, vs);
    if (dc->MR.want) {
        if (sp != &s) s = *sp, sp = &s;
        merge_pick(ex, &s, &p, &info);   // a run of draws that may go as instances (vk_exec_draw_merge)
    }
    bind_pipeline(ex, VK_PIPELINE_BIND_POINT_GRAPHICS, p);
    if (!(pm_same_as_prev && dc->B.st_valid && dc->B.st_is_pm && !dc->MR.want)) {
        if (!dc->B.st_valid || memcmp(&dc->B.st, sp, sizeof *sp)) {
            vk_pipeline_set_dynamic_from(ex->cb, sp, dc->B.st_valid ? &dc->B.st : NULL);   // only what differs from B.st
            ex->recorded++;
            dc->B.st = *sp, dc->B.st_valid = 1;
        }
        dc->B.st_is_pm = dc->PM.valid && !dc->MR.want;
    }
    // Before the jitter in record_fixed. A slice's draws were noted when the pass was collected (vk_exec.c par_take).
    if (ex->depth.image && !IN_SLICE(dc) && vk_temporal_wanted()) vk_dlss_scene_draw(ex);
    record_fixed(ex);
    repeat_stats(ex, info);
    DP_MARK(DP_STATE);
    merge_prep(ex, info, sp);
    if (dc->DP.active) dc->DP.t = dp_now();   // the detector's snapshot stays out of the profile
    bind_resources(ex, info);
    if (fbl & ex->fb_dirty) feedback_barrier(ex);
    feedback_written(ex, sp);
    DP_MARK(DP_FEEDBACK);
    bind_vertex_buffers(ex);
    DP_MARK(DP_VB);
    if (dc->DIG.on) dig_state(dc);
    if (vk_dump_armed && !OFF_MAIN(dc)) vk_dump_draw(ex, sp, p, info);   // the dump is the replay thread's
    vk_exec_oq_draw(ex);
    DP_MARK(DP_TAIL);
    return 1;
}

static int prepare_draw(VkExec *ex, int prim, int32_t count, int restart) {
    DrawCtx *const dc = DC_OF(ex);
    if (!dp_on(dc)) return prepare_draw_impl(ex, prim, count, restart);
    uint64_t before[DP_N];
    memcpy(before, dc->DP.ticks, sizeof before);
    dc->DP.t = dp_now(), dc->DP.active = 1;
    int r = prepare_draw_impl(ex, prim, count, restart);
    DP_MARK(DP_TAIL);   // an early return
    dc->DP.active = 0;
    for (int i = 0; i < DP_N; i++) dc->DP.last[i] = dc->DP.ticks[i] - before[i];
    if (++dc->DP.draws >= 60000) dp_log(dc);
    return r;
}

// DKB_TRACE=perf: the draw or dispatch just recorded, with the NVN 2 names of its stages, for the slow-part line
// (vk_sync.c vk_sync_note). kind: 0 draw, 1 indirect draw, 2 dispatch, 3 indirect dispatch.
static void note_work(const VkExec *ex, int kind, uint64_t work) {
    DrawCtx *const dc = DC_OF(ex);
    if (!vk_sync_noting() || !ex->prog) return;
    int cs = kind >= 2;
    uint64_t a = stage_origin(dc, ex->prog, cs ? NVN_STAGE_CS : NVN_STAGE_VS);
    uint64_t b = !cs ? stage_origin(dc, ex->prog, NVN_STAGE_FS) : 0;
    vk_sync_note(kind, a, b, work);
}

// Binds an index buffer unless the command buffer has it bound already: a run of draws of one mesh, which the game
// repeats with only a uniform block changed, binds the same buffer at every draw, and on a slice each bind is a driver
// call. Nothing else in a command buffer changes its index buffer binding; B starts invalid in every new one. The
// bind counts in ex->recorded either way, as a skipped descriptor build does (bind_resources), so the counts of two
// translators with different B still agree.
static void bind_ib(VkExec *ex, VkBuffer b, VkDeviceSize o, VkIndexType type) {
    DrawCtx *const dc = DC_OF(ex);
    ex->recorded++;
    if (dc->B.ib_valid && dc->B.ib == b && dc->B.ib_off == o && dc->B.ib_type == type) return;
    vkCmdBindIndexBuffer(ex->cb, b, o, type);
    dc->B.ib = b, dc->B.ib_off = o, dc->B.ib_type = type, dc->B.ib_valid = 1;
}

static void bind_index(VkExec *ex, const void *data, uint64_t bytes, VkIndexType type) {
    DrawCtx *const dc = DC_OF(ex);
    VkBuffer b;
    VkDeviceSize o;
    memcpy(scratch(ex, bytes, &b, &o), data, bytes);
    dig_index(dc, b, o, data, bytes);
    bind_ib(ex, b, o, type);
}

// The Bananza reset vertex program loses stores through pointers loaded from a list. Match both locally confirmed
// stages and the observed one-instance point-draw form. Other programs and parameter forms keep the shader path.
static int indirect_reset_draw(VkExec *ex, const p_draw *d) {
    DrawCtx *const dc = DC_OF(ex);
    // Both settings are fixed for the run (DKB_FIX_INDIRECT_RESET needs a restart), so read them once: this
    // runs ahead of every draw.
    static int on = -1;
    if (on < 0) on = !rt_game_version && cfg_bool("DKB_FIX_INDIRECT_RESET") && !getenv("DKB_SKIP_DRAWS");
    if (!on || !c0_on() || ex->render_disabled ||
        !ex->prog || ex->prog->nstage != 2 || d->prim != NVN_DRAW_PRIMITIVE_POINTS ||
        d->count <= 0 || d->first < 0 || d->base_instance || d->instances != 1) return 0;
    if (stage_origin(dc, ex->prog, NVN_STAGE_VS) != 0xe78abde51f2d6bfaull ||
        stage_origin(dc, ex->prog, NVN_STAGE_FS) != 0x57b0d7b4959f03c0ull) return 0;
    const p_bind_buf *list = &ex->ssbo[NVN_STAGE_VS][0];
    // c0_table encodes the binding's size as u32 at +0x118; use the same extent, including its zero rejection.
    if (!vk_exec_reset_indirect(ex, list->addr, (uint32_t)list->size, d->first, d->count)) {
        warn_once(W_RESET, "the matched indirect reset has an unsupported list or record: using its shader");
        return 0;
    }
    return 1;
}

static int blit_ok(VkFormat f, int dst);

// DKB_SMAA_BYPASS=1 (from evolis-game's low-spec fork): the game's SMAA edge-detect and blend-weight draws (fragment
// shaders 3c050d9686cf358a and 5ea510329f353dba, by NVN 2 origin) are dropped and the neighbourhood-blend draw
// (1daec4428216177b) becomes a copy, or a linear blit when the sizes or formats differ, of its texture 0 into colour
// target 0. Returns 1 when the draw was handled or dropped, 0 to draw it as usual (also when the copy cannot be made).
// On a helper thread the part is given up: the replay thread records the copy.
static int smaa_bypass_draw(VkExec *ex, uint64_t fs_origin) {
    if (fs_origin == 0x3c050d9686cf358aull || fs_origin == 0x5ea510329f353dbaull) return 1;
    if (fs_origin != 0x1daec4428216177bull) return 0;
    DrawCtx *const dc = DC_OF(ex);
    if (HELPER_COPY && dc->slice) { vk_exec_par_hazard(); return 0; }   // a slice cannot copy: the draw runs as it was
    if (IS_HELPER(dc)) { vk_spec_fail(VK_SPEC_WRITE); return 1; }
    uint64_t hs = ex->tex[NVN_STAGE_FS][0];
    if (!hs) return 0;
    vk_exec_resolve_targets(ex);
    VkExecTarget *t = &ex->color[0];
    if (!t->image || !t->img || t->is3d || t->blocks || t->samples > 1) return 0;
    view_t vs;
    int hvs = 0;
    const VkTexImage *s = vk_texture_by_id(&ex->tex_pool, NVN_HANDLE_TEX(hs), &vs, &hvs);
    if (!s || s->samples > 1 || s->type != VK_IMAGE_TYPE_2D) return 0;
    if (!(s->usage & VK_IMAGE_USAGE_TRANSFER_SRC_BIT) || !(t->img->usage & VK_IMAGE_USAGE_TRANSFER_DST_BIT)) return 0;
    // The copy and blit take the whole image, mip 0 and layer 0, in the images' own formats: a view that picks another
    // level or layer, or the target's, is left to the shader.
    if ((hvs && ((vs.set_levels && vs.base_level) || (vs.set_layers && vs.min_layer))) || t->level || t->base_layer) return 0;
    int same = s->format == t->img->format && s->width == t->width && s->height == t->height;
    if (!same && (!blit_ok(s->format, 0) || !blit_ok(t->img->format, 1))) return 0;
    vk_exec_barrier(ex);   // ends the open pass and orders the copy after what wrote the source
    static int logged;
    if (!logged++)
        rt_log("vk_exec: SMAA bypassed (%s %ux%u fmt %d -> %ux%u fmt %d)", same ? "copy" : "blit", s->width, s->height,
               (int)s->format, t->width, t->height, (int)t->img->format);
    if (s->image != t->image) {
        if (same) {
            VkImageCopy cp = {
                .srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
                .dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, t->level, t->base_layer, 1},
                .extent = {t->width, t->height, 1},
            };
            vkCmdCopyImage(ex->cb, s->image, VK_IMAGE_LAYOUT_GENERAL, t->image, VK_IMAGE_LAYOUT_GENERAL, 1, &cp);
        } else {
            VkImageBlit bl = {
                .srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
                .dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, t->level, t->base_layer, 1},
            };
            bl.srcOffsets[1] = (VkOffset3D){(int32_t)s->width, (int32_t)s->height, 1};
            bl.dstOffsets[1] = (VkOffset3D){(int32_t)t->width, (int32_t)t->height, 1};
            vkCmdBlitImage(ex->cb, s->image, VK_IMAGE_LAYOUT_GENERAL, t->image, VK_IMAGE_LAYOUT_GENERAL, 1, &bl,
                           VK_FILTER_LINEAR);
        }
        ex->recorded++;
    }
    if (t->tex) vk_texture_gpu_written(t->tex);
    vk_exec_barrier(ex);
    return 1;
}

static int post_fx_skip(VkExec *ex) {
    static int smaa = -1;
    if (smaa < 0) smaa = cfg_int("DKB_SMAA_BYPASS") > 0;
    if (!smaa || !ex->prog) return 0;
    uint64_t fso = stage_origin(DC_OF(ex), ex->prog, NVN_STAGE_FS);
    return fso && smaa_bypass_draw(ex, fso);
}

static void op_draw(VkExec *ex, const p_draw *d) {
    DrawCtx *const dc = DC_OF(ex);
    dc->c0_binst = (uint32_t)d->base_instance;
    if (indirect_reset_draw(ex, d)) return;
    if (post_fx_skip(ex)) return;
    if (d->count <= 0 || !prepare_draw(ex, d->prim, d->count, 0)) return;
    dc->frame->draws++;
    merge_note(ex, 0, d->prim, d->count, d->first, 0, 0, d->instances, d->base_instance);
    uint32_t inst = d->instances > 0 ? (uint32_t)d->instances : 1, first = (uint32_t)d->first, n = (uint32_t)d->count;
    if (d->prim == NVN_DRAW_PRIMITIVE_QUADS && n >= 4) {   // quads become two triangles each
        uint32_t q = n / 4;
        if (q <= QUAD_MAX && standins.ready) {   // the shared list, shifted to the first vertex by the vertex offset
            dig_index(dc, standins.qbuf, (uint64_t)first << 32 | q, NULL, 0);   // the digest still tells draws apart
            bind_ib(ex, standins.qbuf, 0, VK_INDEX_TYPE_UINT32);
            vkCmdDrawIndexed(ex->cb, 6 * q, inst, 0, (int32_t)first, (uint32_t)d->base_instance);
            ex->recorded++;
            note_work(ex, 0, (uint64_t)n * inst);
            return;
        }
        uint32_t *ix = malloc(sizeof *ix * 6 * q);
        if (!ix) rt_fatal("vk: out of memory");
        for (uint32_t i = 0; i < q; i++) {
            uint32_t v = first + 4 * i, k[6] = {0, 1, 2, 0, 2, 3};
            for (int j = 0; j < 6; j++) ix[6 * i + j] = v + k[j];
        }
        bind_index(ex, ix, sizeof *ix * 6 * q, VK_INDEX_TYPE_UINT32);
        free(ix);
        vkCmdDrawIndexed(ex->cb, 6 * q, inst, 0, 0, (uint32_t)d->base_instance);
    } else if (d->prim == NVN_DRAW_PRIMITIVE_LINE_LOOP && n >= 2) {   // a strip that returns to its first vertex
        uint32_t *ix = malloc(sizeof *ix * (n + 1));
        if (!ix) rt_fatal("vk: out of memory");
        for (uint32_t i = 0; i < n; i++) ix[i] = first + i;
        ix[n] = first;
        bind_index(ex, ix, sizeof *ix * (n + 1), VK_INDEX_TYPE_UINT32);
        free(ix);
        vkCmdDrawIndexed(ex->cb, n + 1, inst, 0, 0, (uint32_t)d->base_instance);
    } else {
        vkCmdDraw(ex->cb, n, inst, first, (uint32_t)d->base_instance);
    }
    ex->recorded++;
    note_work(ex, 0, (uint64_t)n * inst);
}

// Primitive restart of an indexed draw. NVN restarts wherever an index equals the SetPrimitiveRestart value, on lists
// as well as strips (docs/maxwell.md 5.2): in a list the restart drops the unfinished primitive and the next one starts
// after it. Vulkan restarts only at the all-ones value of the bound index type, and on lists only with
// primitiveTopologyListRestart, which Eglantine enables too (renderer_vulkan/vk_rasterizer.cpp,
// IsPrimitiveRestartSupported). Byte indices are widened to 16 bits, so their restart value becomes 0xffff
// (op_draw_idx). Without restart the all-ones entries are fetched as vertices: 65535 + base, or about 4 billion with
// 32-bit indices, out of the vertex buffer. In TotK's terrain and cliff strips the triangles around them dropped out;
// in a list every later triangle also loses its alignment, and the out-of-range vertices give long sheets across the
// screen (Bananza's map). DKB_LIST_RESTART=0 keeps lists without restart, as before.
static int list_restart(void) {
    static int on = -1;
    if (on < 0) on = vk_ctx()->has_list_restart && cfg_bool("DKB_LIST_RESTART");
    return on;
}

static int restart_for(const VkExec *ex, int prim, int itype) {
    if (!ex->prim_restart.enable) return 0;
    switch (vk_pipeline_topology(prim)) {
    case VK_PRIMITIVE_TOPOLOGY_LINE_STRIP: case VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP: case VK_PRIMITIVE_TOPOLOGY_TRIANGLE_FAN:
    case VK_PRIMITIVE_TOPOLOGY_LINE_STRIP_WITH_ADJACENCY: case VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP_WITH_ADJACENCY: break;
    case VK_PRIMITIVE_TOPOLOGY_POINT_LIST: case VK_PRIMITIVE_TOPOLOGY_LINE_LIST: case VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST:
    case VK_PRIMITIVE_TOPOLOGY_LINE_LIST_WITH_ADJACENCY: case VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST_WITH_ADJACENCY:
        if (list_restart()) break;
        warn_once(W_LIST_RESTART, "primitive restart on a list draw is not replayed (no primitiveTopologyListRestart, or "
                  "DKB_LIST_RESTART=0): its restart indices are fetched as vertices");
        return 0;
    default: return 0;   // patch lists: no restart
    }
    static const uint32_t all_ones[3] = {0xffu, 0xffffu, 0xffffffffu};
    if (ex->prim_restart.index == all_ones[itype]) return 1;
    warn_once(W_RESTART, "primitive restart index %#x with %d-byte indices is not replayed: strips drawn without restart",
              ex->prim_restart.index, 1 << itype);
    return 0;
}

static void op_draw_idx(VkExec *ex, const p_draw_idx *d) {
    DrawCtx *const dc = DC_OF(ex);
    dc->c0_binst = (uint32_t)d->base_instance;
    static const uint32_t isize[3] = {1, 2, 4};
    if (d->itype < 0 || d->itype > 2) return warn_once(W_INDEX, "index type %d is unknown: draw skipped", d->itype);
    int restart = restart_for(ex, d->prim, d->itype);
    if (post_fx_skip(ex)) return;
    if (d->count <= 0 || !prepare_draw(ex, d->prim, d->count, restart)) return;
    dc->frame->draws++;
    uint64_t bytes = (uint64_t)d->count * isize[d->itype];
    VkMemSpan sp;
    if (!vk_mem_resolve(d->ibuf, bytes, &sp)) return warn_once(W_INDEX, "index buffer %#llx is not backed: draws with it are skipped", (unsigned long long)d->ibuf);
    if (d->itype == NVN_INDEX_TYPE_UNSIGNED_BYTE) {   // no uint8 index type here: widen (host-readable backing only)
        if (sp.alloc) return warn_once(W_INDEX, "byte indices in device-local memory: draw skipped");
        vk_mem_count(sp.cls, VK_MUSE_CPU_READ, bytes);
        vk_mem_count(VK_MCLS_SCRATCH, VK_MUSE_IB, 2 * bytes);
        uint16_t *ix = malloc(sizeof *ix * (size_t)d->count);
        if (!ix) rt_fatal("vk: out of memory");
        for (int i = 0; i < d->count; i++) {
            uint8_t v = ((const uint8_t *)(uintptr_t)d->ibuf)[i];
            ix[i] = restart && v == 0xff ? 0xffff : v;
        }
        bind_index(ex, ix, sizeof *ix * (size_t)d->count, VK_INDEX_TYPE_UINT16);
        free(ix);
    } else if (sp.offset % isize[d->itype]) {
        return warn_once(W_INDEX, "index buffer %#llx is not aligned to its index size: draw skipped", (unsigned long long)d->ibuf);
    } else {
        VK_MEM_USE(sp);
        if (!sp.buffer)   // a staged pool left unbacked (vk.h VK_MEM_USE)
            return warn_once(W_INDEX, "index buffer %#llx is not backed: draws with it are skipped", (unsigned long long)d->ibuf);
        dig_index(dc, sp.buffer, sp.offset, NULL, 0);
        bind_ib(ex, sp.buffer, sp.offset, d->itype == NVN_INDEX_TYPE_UNSIGNED_SHORT ? VK_INDEX_TYPE_UINT16 : VK_INDEX_TYPE_UINT32);
        vk_mem_count(sp.cls, VK_MUSE_IB, bytes);
        VK_MEM_BOUND(sp);
    }
    merge_note(ex, 1, d->prim, d->count, d->base_vertex, d->itype, d->ibuf, d->instances, d->base_instance);
    uint32_t inst = d->instances > 0 ? (uint32_t)d->instances : 1;
    if (dc->MR.took) inst = (uint32_t)dc->MR.n, dc->frame->draws += inst - 1;   // a merged run: one instance per draw
    vkCmdDrawIndexed(ex->cb, (uint32_t)d->count, inst, 0, d->base_vertex, (uint32_t)d->base_instance);
    ex->recorded++;
    note_work(ex, 0, (uint64_t)d->count * inst);
}

// DrawElementsIndirect: the arguments are read by the GPU from the pool buffer (they are often written by an earlier
// dispatch), as nxnative nvn_mtl.m does. The base instance stays out of c0 (0x644): c0 cannot be patched by a transfer
// inside a pass; gl_BaseInstance of the Vulkan draw is the argument's. Byte indices need the count to be widened: skipped.
static void op_draw_idx_ind(VkExec *ex, const p_draw_idx_ind *d) {
    DrawCtx *const dc = DC_OF(ex);
    dc->c0_binst = 0;
    if (d->itype != NVN_INDEX_TYPE_UNSIGNED_SHORT && d->itype != NVN_INDEX_TYPE_UNSIGNED_INT)
        return warn_once(W_INDEX, "indirect draw with index type %d: skipped", d->itype);
    VkMemSpan ib, ip;
    if (!vk_mem_resolve(d->ind, sizeof(VkDrawIndexedIndirectCommand), &ip) || ip.offset % 4)
        return warn_once(W_INDIRECT, "indirect draw arguments at %#llx are not backed or not aligned: draws skipped", (unsigned long long)d->ind);
    if (!vk_mem_resolve(d->ibuf, 1, &ib) || ib.offset % (d->itype == NVN_INDEX_TYPE_UNSIGNED_SHORT ? 2 : 4))
        return warn_once(W_INDEX, "index buffer %#llx is not backed or not aligned: indirect draws skipped", (unsigned long long)d->ibuf);
    if (!prepare_draw(ex, d->prim, 0x7fffffff, restart_for(ex, d->prim, d->itype))) return;
    dc->frame->draws++;
    merge_note(ex, 2, d->prim, 0, 0, d->itype, d->ibuf, 1, 0);
    VK_MEM_USE(ip);
    VK_MEM_USE(ib);
    if (!ip.buffer || !ib.buffer)   // a staged pool left unbacked (vk.h VK_MEM_USE)
        return warn_once(W_INDIRECT, "indirect draw arguments at %#llx or index buffer %#llx are not backed: draws skipped",
                         (unsigned long long)d->ind, (unsigned long long)d->ibuf);
    dig_index(dc, ib.buffer, ib.offset, NULL, 0), dig_index(dc, ip.buffer, ip.offset, NULL, 0);
    bind_ib(ex, ib.buffer, ib.offset, d->itype == NVN_INDEX_TYPE_UNSIGNED_SHORT ? VK_INDEX_TYPE_UINT16 : VK_INDEX_TYPE_UINT32);
    vkCmdDrawIndexedIndirect(ex->cb, ip.buffer, ip.offset, 1, sizeof(VkDrawIndexedIndirectCommand));
    ex->recorded++;
    note_work(ex, 1, 0);
    // An imported pool's GPU address is its host address (bind_range reads it the same way); device memory is not.
    if (!ip.alloc && vk_sync_noting()) vk_sync_note_args(d->ind);
    vk_mem_count(ip.cls, VK_MUSE_IND, sizeof(VkDrawIndexedIndirectCommand));
    VK_MEM_BOUND(ip);
    VK_MEM_BOUND(ib);
}

// ---- dispatch and uniform buffer updates

// WORKAROUND, MoltenVK (DKB_MVK_UPSCALE_BLIT, on by default there, 0 turns it off; 1 turns it on on any GPU):
// Bananza's own compute upscaler (the dispatch that scales the graded frame to the output size) gives wrong results on
// Metal. Its input is right; its output keeps a dim red channel, little green and blue, and blocks, so every scene is
// dark red and blue. The cause is not found: fast math off (MVK_CONFIG_FAST_MATH_ENABLED=0), a write-only binding of the
// R11G11B10F output and the shared memory size (12 KiB) are ruled out; the shader also uses subgroup shuffles and votes
// and texel fetches. Until it is found the dispatch is replaced by a linear blit of its input (texture slot 0) to its
// output (image slot 1): the picture is right, without the game's own reconstruction and sharpening. The shaders are
// matched by the hash of their SPIR-V (the name DKB_DUMP prints), so a translator change that alters them turns this
// off by itself. The blit is the MoltenVK-only part; on other drivers the hash table below only identifies the
// upscaler's shader (game_upscaler falls back to it after its shape check, on every platform).
// Whole images, mip 0, layer 0: the game makes each input texture at the size it renders (1920x1080 and 1280x720 for
// the intro, the current dynamic resolution such as 2095x1179 in play, a new texture when it changes), so the full
// extent is the rendered area; a run in the mining tunnel showed no stretch or border.
// The upscaler's variants: fixed resolution (the intro: 1920x1080 or 1280x720 in) and dynamic resolution (gameplay
// after the intro, e.g. 2095x1179 in).
// The hashes move with the translator: the first two are from an older translator, the next two from the one of
// 2026-11-09, the last two from the 0.4.2 build's translator (0x9bf9c9b0219fa9b4 the fixed 1280x720-in
// variant, 0xc714f7479e0e112b the dynamic-resolution one; both from the log line "compute shader ... is taken for
// the game's upscaler by its images" of the seen_log above).
static int mvk_upscale_cs(uint64_t h) {
    return h == 0x3f3390cfdfa1f9e8ull || h == 0x4f9090b273fa7e4full || h == 0xb14741d70eb26339ull ||
           h == 0xbd63ebb7ee8d50eaull || h == 0x9bf9c9b0219fa9b4ull || h == 0xc714f7479e0e112bull;
}

// The upscaler's compute shaders: by SPIR-V hash and, with DKB_MVK_UPSCALE_BLIT set explicitly (from evolis-game's
// low-spec fork), also by NVN 2 origin, which does not move with the translator or the host's shader options. MoltenVK's
// default stays on the hashes alone.
static int mvk_upscale_match(VkExec *ex, const GfxShader *cs) {
    if (mvk_upscale_cs(gfx_shader_spirv_fnv(cs))) return 1;
    if (!cfg_is_set("DKB_MVK_UPSCALE_BLIT")) return 0;
    uint64_t o = stage_origin(DC_OF(ex), ex->prog, NVN_STAGE_CS);
    return o == 0xe27e4707534b74e8ull || o == 0x3582d55d1149d49bull;
}

// Whether the device can blit from format f with linear filtering (src) or into it (dst), optimal tiling.
static int blit_ok(VkFormat f, int dst) {
    VkFormatProperties fp;
    vkGetPhysicalDeviceFormatProperties(vk_ctx()->phys, f, &fp);
    VkFormatFeatureFlags want = dst ? VK_FORMAT_FEATURE_BLIT_DST_BIT
                                    : VK_FORMAT_FEATURE_BLIT_SRC_BIT | VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT;
    return (fp.optimalTilingFeatures & want) == want;
}

// Records the blit in place of the dispatch; 0 when this is not the upscaler or the blit cannot be done (the shader
// then runs). The caller has already put a full barrier before it (vk_exec_barrier in op_dispatch) and puts one after.
static int mvk_upscale_blit(VkExec *ex, const GfxShader *cs) {
    static int on = -1;
    // On by default on MoltenVK only; DKB_MVK_UPSCALE_BLIT=1 turns it on elsewhere too (from evolis-game's low-spec
    // fork: a weak GPU runs the blit in place of the game's upscaler, trading its reconstruction for frame time).
    if (on < 0) on = cfg_is_set("DKB_MVK_UPSCALE_BLIT") ? cfg_bool("DKB_MVK_UPSCALE_BLIT") : vk_caps.moltenvk;
    // The hash is kept with the shader (gfx_shader_spirv_fnv): a cache of the last shader alone missed on nearly every
    // dispatch, as dispatches alternate between compute shaders, and hashing the whole SPIR-V each time took about 12%
    // of the replaying thread on an M4.
    if (!on || !mvk_upscale_match(ex, cs)) return 0;
    uint64_t hs = ex->tex[NVN_STAGE_CS][0], hd = ex->img[NVN_STAGE_CS][1];
    view_t vs, vd;
    int hvs = 0, hvd = 0;
    const VkTexImage *s = hs ? vk_texture_by_id(&ex->tex_pool, NVN_HANDLE_TEX(hs), &vs, &hvs) : NULL;
    const VkTexImage *t = hd ? vk_texture_by_id(&ex->tex_pool, NVN_HANDLE_TEX(hd), &vd, &hvd) : NULL;
    const char *why = !s || !t                                                     ? "its images do not resolve"
                    : s->samples > 1 || t->samples > 1                             ? "an image is multisampled"
                    : s->type != VK_IMAGE_TYPE_2D || t->type != VK_IMAGE_TYPE_2D ? "an image is not 2D"
                    : !(s->usage & VK_IMAGE_USAGE_TRANSFER_SRC_BIT) || !(t->usage & VK_IMAGE_USAGE_TRANSFER_DST_BIT)
                        ? "an image lacks transfer usage"
                    : !blit_ok(s->format, 0) || !blit_ok(t->format, 1) ? "the formats cannot be blitted linearly"
                                                                       : NULL;
    if (why) {
        static int warned;
        if (!warned++) rt_log("vk_exec: MoltenVK workaround: the upscaler runs as a shader: %s", why);
        return 0;
    }
    static int logged;
    if (!logged++)
        rt_log("vk_exec: MoltenVK workaround: the game's upscaler dispatches are linear blits (first %ux%u -> %ux%u, "
               "DKB_MVK_UPSCALE_BLIT=0 runs the shaders)", s->width, s->height, t->width, t->height);
    VkImageBlit bl = {.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
                      .dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}};
    bl.srcOffsets[1] = (VkOffset3D){(int32_t)s->width, (int32_t)s->height, 1};
    bl.dstOffsets[1] = (VkOffset3D){(int32_t)t->width, (int32_t)t->height, 1};
    vkCmdBlitImage(ex->cb, s->image, VK_IMAGE_LAYOUT_GENERAL, t->image, VK_IMAGE_LAYOUT_GENERAL, 1, &bl, VK_FILTER_LINEAR);
    return 1;
}

// The game's upscaler dispatch, for upscaler = dlss and fsr3 and for the HUD (note_upscaler): it is the upscaler when
// its hash is a known one (mvk_upscale_cs), or by its shape. The hashes move with the translator and with the host
// options the shaders are translated under (subgroup sizes, float64), so a build or a GPU the list was not made on never
// reached the replacement: on Linux with RADV the dispatch had two hashes the list lacks. The shape is what the frame
// dumps show of the upscaler and of no other dispatch: a shader that declares one texture, at slot 0, and one image, at
// slot 1 and written (the slots keep their binds from one dispatch to the next, so what is bound says nothing about a
// shader that does not read it: the particle and effect shaders run with the upscaler's images still bound), dispatched
// over more than a few workgroups, from a single-sampled 2D B10G11R11 texture of at least 256 pixels a side into a
// larger B10G11R11 image of the same aspect ratio (1280x720 or the dynamic 1397x786 into 1920x1080). The MoltenVK blit
// (mvk_upscale_blit) keeps to the hashes: it replaces the dispatch without the further checks DLSS and FSR 3.1 make.
// The declared slots and then the images are looked at before the hash, which only adds the listed shaders to the ones
// the images take: hashing a shader's SPIR-V (once per shader, gfx_shader_spirv_fnv) costs about a nanosecond a byte,
// and every new compute shader of a layer's first frame paid it here on the replay thread: 26 hashes, 5.3 ms, the
// longest 4.6 ms, in the Hilltop Layer's first frame (DKB_TRACE=perf, 3.2.0), none with this order. The line that
// names a shader the images took hashes it a frame later (seen_log).
static uint64_t spirv_hash(const GfxShader *cs) {
    uint64_t ph = perf_ph_begin();   // DKB_TRACE=perf: a part of the replay (perf.c ph_frame); cached after the first
    uint64_t h = gfx_shader_spirv_fnv(cs);
    perf_ph_end(PERF_PH_SPIRV_HASH, ph);
    return h;
}

// The shaders taken by their images (the first 4), logged by seen_log with their hash a frame later.
typedef struct { const GfxShader *cs; uint32_t aw, ah, bw, bh; int same; uint64_t caller; } TakenCs;
static TakenCs taken_cs[4];
static int ntaken_cs, nlogged_taken;

static int game_upscaler(VkExec *ex, const GfxShader *cs, const VkPipeInfo *info, const p_dispatch *d) {
    int ntex = 0, nimg = 0, fit = 1;
    for (uint32_t i = 0; info && i < info->n_bindings; i++) {
        const VkPipeBinding *bd = &info->bindings[i];
        if (!bd->res) continue;
        if (bd->kind == GFX_RES_TEX) ntex++, fit &= bd->res->slot == 0;
        if (bd->kind == GFX_RES_IMG) nimg++, fit &= bd->res->slot == 1 && (bd->res->flags & 4);   // 4: written
    }
    if (info && (!fit || ntex != 1 || nimg != 1)) return 0;
    // By its images first: a shader taken by them needs no hash (the hash list below only adds shaders).
    if (info && d && (int64_t)d->x * d->y >= 16 && d->z == 1) {
        uint64_t hs = ex->tex[NVN_STAGE_CS][0], hd = ex->img[NVN_STAGE_CS][1];
        view_t vs, vd;
        int hvs = 0, hvd = 0;
        const VkTexImage *a = hs ? vk_texture_by_id(&ex->tex_pool, NVN_HANDLE_TEX(hs), &vs, &hvs) : NULL;
        const VkTexImage *b = hd ? vk_texture_by_id(&ex->tex_pool, NVN_HANDLE_TEX(hd), &vd, &hvd) : NULL;
        // The output must be strictly larger: with equal sizes this shape (one B10G11R11 texture in, one written image
        // out, 256 or more wide) is also any same-size post-process compute pass, so it could not be told from the
        // upscaler. The one exception is native anti-aliasing (dkb_wide.c dkb_native_aa): the game's upscale step is
        // then made to run at full size, and that dispatch is known by the guest address that issues it, not by its
        // shape.
        int same = a && b && b->width == a->width && b->height == a->height && dkb_native_aa_issued_by(d->caller);
        double aspect = a && b ? (double)a->width / a->height - (double)b->width / b->height : 1.0;
        if (a && b && a->format == VK_FORMAT_B10G11R11_UFLOAT_PACK32 && b->format == a->format && a->samples <= 1 &&
            b->samples <= 1 && a->type == VK_IMAGE_TYPE_2D && b->type == VK_IMAGE_TYPE_2D && a->width >= 256 &&
            a->height >= 256 && (same || (b->width > a->width && b->height > a->height)) && aspect >= -0.02 &&
            aspect <= 0.02) {
            int i = 0;
            while (i < ntaken_cs && taken_cs[i].cs != cs) i++;
            if (i == ntaken_cs && ntaken_cs < 4)
                taken_cs[ntaken_cs++] = (TakenCs){cs, a->width, a->height, b->width, b->height, same, d->caller};
            return 1;
        }
    }
    return mvk_upscale_cs(spirv_hash(cs));
}

// upscaler = dlss (experimental): the same dispatch of the game's upscaler is replaced by NVIDIA DLSS on its input
// (texture slot 0) and output (image slot 1), whole images as above (vk_dlss.c). upscaler = fsr3 takes the same place
// with AMD FSR 3.1 (vk_fsr3.c). 0 when the upscaler is off or failed, or the images do not fit it: the shader then
// runs. NGX binds its own pipelines and descriptors into the command buffer (FSR 3.1 its own pushes), so the caller
// forgets the bound state (vk_exec_draw_new_cb) after it; -1 (it failed after it may have bound its own): the caller
// also binds the game's pipeline and resources again before its dispatch.
// The upscaler is matched by hash or shape (game_upscaler): with DLSS, FSR 3.1 or FSR 4 on, the compute shaders seen
// that were not it (the first 48 distinct) are listed, so a run that never reaches the upscaler shows which dispatch it
// missed. The line names a shader by the hash of its SPIR-V, which takes milliseconds for a large shader, and a layer's
// first frame meets dozens of new ones before its upscale: so a shader is noted at its dispatch with its image sizes,
// and seen_log, at the first dispatch of each frame, hashes and logs one noted shader. The replay thread only.
typedef struct { const GfxShader *cs; uint32_t aw, ah, bw, bh; int af, bf; } SeenCs;
static SeenCs seen_cs[48];
static int nseen_cs, nlogged_cs;

static void seen_note(VkExec *ex, const GfxShader *cs) {
    int i = 0;
    while (i < nseen_cs && seen_cs[i].cs != cs) i++;
    if (i < nseen_cs || nseen_cs == 48) return;
    uint64_t ds = ex->tex[NVN_STAGE_CS][0], dd = ex->img[NVN_STAGE_CS][1];
    view_t ws, wd;
    int hws = 0, hwd = 0;
    const VkTexImage *a = ds ? vk_texture_by_id(&ex->tex_pool, NVN_HANDLE_TEX(ds), &ws, &hws) : NULL;
    const VkTexImage *b = dd ? vk_texture_by_id(&ex->tex_pool, NVN_HANDLE_TEX(dd), &wd, &hwd) : NULL;
    seen_cs[nseen_cs++] = (SeenCs){cs, a ? a->width : 0, a ? a->height : 0, b ? b->width : 0, b ? b->height : 0,
                                   a ? (int)a->format : 0, b ? (int)b->format : 0};
}

static void seen_log(void) {
    static uint64_t last = UINT64_MAX;
    uint64_t f = __atomic_load_n(&gfx_counters.frames, __ATOMIC_RELAXED);
    if ((nlogged_cs == nseen_cs && nlogged_taken == ntaken_cs) || f == last) return;
    last = f;
    if (nlogged_taken < ntaken_cs) {   // the first few hashes taken by shape, for the list in mvk_upscale_cs
        const TakenCs *t = &taken_cs[nlogged_taken++];
        rt_log("upscaler: compute shader %016llx is taken for the game's upscaler by its images (%ux%u -> %ux%u%s, "
               "issued at %#llx)", (unsigned long long)spirv_hash(t->cs), t->aw, t->ah, t->bw, t->bh,
               t->same ? ": the same size, native anti-aliasing" : "", (unsigned long long)t->caller);
        return;
    }
    const SeenCs *s = &seen_cs[nlogged_cs++];
    rt_log("dlss: (DLSS, FSR 3.1 and FSR 4) compute shader %016llx is not the game's upscaler (tex0 %ux%u fmt %d, img1 %ux%u fmt %d)",
           (unsigned long long)spirv_hash(s->cs), s->aw, s->ah, s->af, s->bw, s->bh, s->bf);
}

static int dlss_upscale(VkExec *ex, const GfxShader *cs, const VkPipeInfo *info, const p_dispatch *d) {
    if (!vk_temporal_wanted()) return 0;
    if (!game_upscaler(ex, cs, info, d)) {
        seen_note(ex, cs);
        return 0;
    }
    uint64_t hs = ex->tex[NVN_STAGE_CS][0], hd = ex->img[NVN_STAGE_CS][1];
    view_t vs, vd;
    int hvs = 0, hvd = 0;
    const VkTexImage *s = hs ? vk_texture_by_id(&ex->tex_pool, NVN_HANDLE_TEX(hs), &vs, &hvs) : NULL;
    const VkTexImage *t = hd ? vk_texture_by_id(&ex->tex_pool, NVN_HANDLE_TEX(hd), &vd, &hvd) : NULL;
    if (!s || !t || s->samples > 1 || t->samples > 1 || s->type != VK_IMAGE_TYPE_2D || t->type != VK_IMAGE_TYPE_2D ||
        !(s->usage & VK_IMAGE_USAGE_SAMPLED_BIT) || !(t->usage & VK_IMAGE_USAGE_STORAGE_BIT)) {
        static int warned;
        if (!warned++) rt_log("dlss: the upscaler's images do not resolve to single-sampled 2D sampled and storage images: "
                              "the game's upscaler runs for them");
        return 0;
    }
    if (vk_fsr4_wanted()) return vk_fsr4_record(ex->cb, ex->fence, s, t);   // AMD FSR 4 (vk_fsr4.c)
    return vk_fsr3_wanted() ? vk_fsr3_record(ex->cb, ex->fence, s, t) : vk_dlss_record(ex->cb, ex->fence, s, t);
}

// Native anti-aliasing (dkb_wide.c dkb_native_aa) makes the game run its upscale step at full size so that DLSS,
// FSR 3.1 or FSR 4 can take it as anti-aliasing. When none of them did (DLSS without NVIDIA's library or on another
// GPU, FSR 4 without AMD's, or an upscaler that failed), the game's own shader must not run at that size: it samples
// the part its constants still give for the smaller 3D of a scaled scene and stretches it over the picture, so the
// scene came out zoomed toward its top left corner (issue #375). The 3D is already at the output size, so the dispatch
// becomes a copy of its input into its output, the picture the game shows when it skips the step. 1 when it recorded
// the copy.
static int native_aa_copy(VkExec *ex, const GfxShader *cs, const VkPipeInfo *info, const p_dispatch *d) {
    if (!dkb_native_aa_issued_by(d->caller) || !game_upscaler(ex, cs, info, d)) return 0;
    uint64_t hs = ex->tex[NVN_STAGE_CS][0], hd = ex->img[NVN_STAGE_CS][1];
    view_t vs, vd;
    int hvs = 0, hvd = 0;
    const VkTexImage *s = hs ? vk_texture_by_id(&ex->tex_pool, NVN_HANDLE_TEX(hs), &vs, &hvs) : NULL;
    const VkTexImage *t = hd ? vk_texture_by_id(&ex->tex_pool, NVN_HANDLE_TEX(hd), &vd, &hvd) : NULL;
    if (!s || !t || s->image == t->image || s->width != t->width || s->height != t->height || s->format != t->format)
        return 0;
    VkImageCopy rg = {.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
                      .dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, .extent = {s->width, s->height, 1}};
    vkCmdCopyImage(ex->cb, s->image, VK_IMAGE_LAYOUT_GENERAL, t->image, VK_IMAGE_LAYOUT_GENERAL, 1, &rg);
    static int told;
    if (!told++)
        rt_log("upscaler: native anti-aliasing has no upscaler to run it (%s): the game's full-size step is a copy of "
               "the %ux%u 3D instead", cfg_value("DKB_UPSCALER"), s->width, s->height);
    return 1;
}

// Tells the HUD (resolution.c res_note_upscaler) the sizes of every dispatch of the game's upscaler, whatever replaces
// it (blit, DLSS) or none: same slots as dlss_upscale, the input texture 0 and the output image 1.
static void note_upscaler(VkExec *ex, const GfxShader *cs, const VkPipeInfo *info, const p_dispatch *d) {
    if (!game_upscaler(ex, cs, info, d)) return;
    uint64_t hs = ex->tex[NVN_STAGE_CS][0], hd = ex->img[NVN_STAGE_CS][1];
    view_t vs, vd;
    int hvs = 0, hvd = 0;
    const VkTexImage *s = hs ? vk_texture_by_id(&ex->tex_pool, NVN_HANDLE_TEX(hs), &vs, &hvs) : NULL;
    const VkTexImage *t = hd ? vk_texture_by_id(&ex->tex_pool, NVN_HANDLE_TEX(hd), &vd, &hvd) : NULL;
    if (s && t) res_note_upscaler(s->width, s->height, t->width, t->height);
}

static void op_dispatch(VkExec *ex, const p_dispatch *d) {
    DrawCtx *const dc = DC_OF(ex);
    if (d->x <= 0 || d->y <= 0 || d->z <= 0) return;
    static int skip = -1;   // DKB_SKIP_COMPUTE=1: drop every direct dispatch (bisecting GPU faults)
    if (skip < 0) skip = getenv("DKB_SKIP_COMPUTE") != NULL;
    if (skip) return;
    if (!ex->prog) return warn_once(W_PROGRAM, "a dispatch without a bound program is skipped");
    if (skip_cs_listed(ex)) return;
    cb_res(ex);
    dummies_init();
    int present;
    const GfxShader *cs = shader_for(ex, NVN_STAGE_CS, &present, NULL, 0);   // synchronous: a skipped dispatch changes results
    if (!cs) return;
    const VkPipeInfo *info = NULL;
    VkPipeline p = vk_pipeline_compute(cs, &info);
    if (!p || !info) return warn_once(W_PIPELINE, "a compute pipeline could not be created: dispatches with it are skipped");
    // Ends the pass; earlier writes are visible to the shader. With DKB_CS_BARRIER=game a dispatch the game left
    // unordered gets none: its bindings below record only state (pipeline, descriptors, push constants); the mirror
    // syncs they ask for go into the part's prologue, and a depth twin's copies carry their own barriers (twin_update).
    vk_exec_dispatch_barrier(ex);
    // DLSS's one-time warm-up (vk_dlss.c vk_dlss_warm) records NGX's own work into the command buffer, so it goes before
    // the dispatch's binds, and the bound state is forgotten when it recorded. The replay thread's copy only: a
    // DKB_REPLAY_PAR helper translating a dispatch leaves it to the replay thread.
    if (!OFF_MAIN(dc) && vk_dlss_wanted() && vk_dlss_warm(ex->cb, ex->fence)) vk_exec_draw_new_cb(ex), ex->dirty = VK_EXEC_DIRTY_ALL;
    if (!OFF_MAIN(dc)) vk_temporal_idle_tick(ex->fence), seen_log();   // once a frame: an upscaler not chosen lets go (vk_dlss.c)
    bind_pipeline(ex, VK_PIPELINE_BIND_POINT_COMPUTE, p);
    dc->c0_dim[0] = (uint32_t)d->x, dc->c0_dim[1] = (uint32_t)d->y, dc->c0_dim[2] = (uint32_t)d->z;
    c0_lay_set(ex, cs);
    dc->twin_dispatch = 1;
    bind_resources(ex, info);
    dc->twin_dispatch = 0;
    note_upscaler(ex, cs, info, d);
    int blit = mvk_upscale_blit(ex, cs);
    int dlss = blit ? 0 : dlss_upscale(ex, cs, info, d);
    if (dlss) vk_exec_draw_new_cb(ex), ex->dirty = VK_EXEC_DIRTY_ALL;   // NGX left its own pipeline, descriptors and state
    if (dlss < 0) {                    // it failed: the game's upscaler runs on its own binds again
        bind_pipeline(ex, VK_PIPELINE_BIND_POINT_COMPUTE, p);
        dc->twin_dispatch = 1;
        bind_resources(ex, info);
        dc->twin_dispatch = 0;
        dlss = 0;
    }
    if (!blit && !dlss) blit = native_aa_copy(ex, cs, info, d);   // a transfer write, as the blit
    if (!blit && !dlss) vkCmdDispatch(ex->cb, (uint32_t)d->x, (uint32_t)d->y, (uint32_t)d->z);
    ex->recorded++;
    if (!blit && !dlss) vk_exec_note_dispatch(ex);   // only compute work since the barrier above
    // The blit is a transfer write, where what follows expects a compute-shader write: a full barrier makes it visible
    // to every later access (the one before it, vk_exec_barrier above, already covers the transfer reads). DLSS's
    // writes get the same.
    if (blit || dlss) vk_exec_barrier(ex);
    note_work(ex, 2, (uint64_t)d->x * (uint64_t)d->y * (uint64_t)d->z);
    if (vk_dump_armed) vk_dump_dispatch(ex, cs, p, info, d);
}

// DispatchComputeIndirect: vkCmdDispatchIndirect from the pool buffer. NVN 1 shaders read the group counts at c0+0x200,
// so they are copied there on the GPU before dispatch. That NVN 1 offset can hold declared roots or resource tables
// in NVN 2; leave its packed bank unchanged rather than overwrite it with the legacy copy.
static void op_dispatch_ind(VkExec *ex, const p_dispatch_ind *d) {
    DrawCtx *const dc = DC_OF(ex);
    if (!ex->prog) return warn_once(W_PROGRAM, "a dispatch without a bound program is skipped");
    VkMemSpan ip;
    if (!vk_mem_resolve(d->ind, sizeof(VkDispatchIndirectCommand), &ip) || ip.offset % 4)
        return warn_once(W_INDIRECT, "indirect dispatch arguments at %#llx are not backed or not aligned: skipped", (unsigned long long)d->ind);
    cb_res(ex);
    dummies_init();
    int present;
    const GfxShader *cs = shader_for(ex, NVN_STAGE_CS, &present, NULL, 0);
    if (!cs) return;
    const VkPipeInfo *info = NULL;
    VkPipeline p = vk_pipeline_compute(cs, &info);
    if (!p || !info) return warn_once(W_PIPELINE, "a compute pipeline could not be created: dispatches with it are skipped");
    vk_exec_barrier_cs(ex);   // its arguments may come from the dispatch before (DRAW_INDIRECT in the compute barrier)
    VK_MEM_USE(ip);
    if (!ip.buffer)   // a staged pool left unbacked (vk.h VK_MEM_USE)
        return warn_once(W_INDIRECT, "indirect dispatch arguments at %#llx are not backed or not aligned: skipped", (unsigned long long)d->ind);
    bind_pipeline(ex, VK_PIPELINE_BIND_POINT_COMPUTE, p);
    dc->c0_dim[0] = dc->c0_dim[1] = dc->c0_dim[2] = 0;
    c0_lay_set(ex, cs);
    dc->B.c0_valid[2] = 0;   // a fresh c0 range: the copy below must not change one an earlier dispatch reads
    dc->twin_dispatch = 1;
    bind_resources(ex, info);
    dc->twin_dispatch = 0;
    if (!dc->c0_lay && dc->B.c0_valid[2]) {   // the NVN 1 shader binds c0
        VkBufferCopy cp = {ip.offset, dc->B.c0_off[2] + 0x200, sizeof(VkDispatchIndirectCommand)};
        vkCmdCopyBuffer(ex->cb, ip.buffer, dc->B.c0_buf[2], 1, &cp);
        ex->recorded++;
        vk_exec_barrier(ex);
        dc->B.c0_valid[2] = 0;   // the range no longer holds B.c0[2]
    }
    vkCmdDispatchIndirect(ex->cb, ip.buffer, ip.offset);
    ex->recorded++;
    vk_exec_note_dispatch(ex);
    note_work(ex, 3, 0);
    vk_mem_count(ip.cls, VK_MUSE_IND, sizeof(VkDispatchIndirectCommand));
    VK_MEM_BOUND(ip);
    if (vk_dump_armed) vk_dump_dispatch(ex, cs, p, info, &(p_dispatch){0, 0, 0, d->caller});
}

static void op_update_ub(VkExec *ex, const p_update_ub *u) {
    DrawCtx *const dc = DC_OF(ex);
    if (!u->size) return;
    if (MG) MG->upd++;   // merge_note: no run crosses an update (its copy needs a barrier inside the pass)
    VkMemSpan sp;
    if (!vk_mem_resolve(u->dst, u->size, &sp)) return warn_once(W_UB, "UpdateUniformBuffer to %#llx is not backed: dropped", (unsigned long long)u->dst);
    cb_res(ex);
    vk_exec_barrier(ex);   // earlier draws finished with the old contents
    VkBuffer b;
    VkDeviceSize o;
    memcpy(scratch(ex, u->size, &b, &o), u->data, u->size);
    VK_MEM_PICK(sp);
    if (!sp.buffer)   // a staged pool left unbacked (vk.h VK_MEM_PICK)
        return warn_once(W_UB, "UpdateUniformBuffer to %#llx is not backed: dropped", (unsigned long long)u->dst);
    VkBufferCopy cp = {o, sp.offset, u->size};
    vkCmdCopyBuffer(ex->cb, b, sp.buffer, 1, &cp);
    vk_mem_gpu_wrote(&sp, u->size);
    vk_usnap_drop(u->dst, u->size);
    ex->recorded++;
    vk_mem_count(sp.cls, VK_MUSE_GPU_WRITE, u->size);
    note_written(ex, u->dst, u->size, sp.buffer);
    upd_note(ex, u);
}

// ---- bind ops

static void geometry_context_buffer_log(unsigned record, const char *name, const p_bind_buf *binding) {
    VkMemInspect view = {0};
    int backed = binding->addr && binding->size && vk_mem_inspect(binding->addr, binding->size, &view);
    rt_log("geometry_buffer_context: record=%u range=%s snapshot=passive requested=%llu full_range_backed_now=%d "
           "pool_kind=%u pool_flags=%#x class_before_mirror_pick=%d offset=%llu available=%llu "
           "mirror_state=%d mirror_present=%d shadow_storage=%d buffer_present=%d contents=unread descriptor=unobserved",
           record, name, (unsigned long long)binding->size, backed, view.pool_kind, view.pool_flags, view.cls,
           (unsigned long long)view.offset, (unsigned long long)view.avail,
           view.mirror_state, view.mirror_present, view.shadow_storage, view.buffer_present);
}

// Opt-in draw-ingress metadata only. Each recording thread has its own switch and cap (its init runs in steps);
// later draws are unobserved.
static void geometry_context_log(const VkExec *ex, uint32_t op, const void *payload) {
    if (!ex || (op != OP_DRAW && op != OP_DRAW_IDX && op != OP_DRAW_IDX_IND)) return;
    DrawCtx *const dc = DC_OF(ex);
    typeof(dc->GCL) *const g = &dc->GCL;   // each recording thread reads the switch and counts its records itself
    if (g->on < 0) {
        const char *e = getenv("DKB_GEOMETRY_CONTEXT"), *f = getenv("DKB_GEOMETRY_CONTEXT_ORIGIN");
        g->on = e && !strcmp(e, "1");
        if (g->on && f) {
            g->filtered = 1;
            if (f[0] == '0' && (f[1] == 'x' || f[1] == 'X')) f += 2;
            unsigned digits = 0;
            for (; *f; f++) {
                unsigned d = *f >= '0' && *f <= '9' ? (unsigned)(*f - '0') :
                             *f >= 'a' && *f <= 'f' ? (unsigned)(*f - 'a' + 10) :
                             *f >= 'A' && *f <= 'F' ? (unsigned)(*f - 'A' + 10) : 16;
                if (d == 16 || digits == 16) { g->on = 0; break; }
                g->filter = (g->filter << 4) | d;
                digits++;
            }
            if (!digits) g->on = 0;
            if (!g->on) rt_log("geometry_context: invalid origin filter; metadata logging disabled");
        }
    }
    if (!g->on || g->records == 12 || !payload) return;

    uint64_t origin[3] = {0};
    unsigned present = 0;
    int metadata = ex->prog && ex->prog->nstage <= 6;
    // Failed native lowering can leave a compact control: do not send it to the legacy-shaped stage getter.
    if (metadata)
        for (uint32_t i = 0; i < ex->prog->nstage; i++) {
            const uint8_t *ctl = ex->prog->sd[i].control;
            if (ctl && gfx_shader_is_nvn2(ctl)) { metadata = 0; break; }
        }
    if (metadata)
        for (int stage = 0; stage < 3; stage++) {
            const uint8_t *ctl, *code;
            uint32_t len;
            if (find_stage(dc, ex->prog, stage, &ctl, &code, &len)) {
                present |= 1u << stage;
                origin[stage] = nvn2_origin(code);   // pointer-to-origin lookup, no shader bytes read
            }
        }
    if (g->filtered && !((present & 1) && origin[0] == g->filter) &&
        !((present & 2) && origin[1] == g->filter) && !((present & 4) && origin[2] == g->filter)) return;

    const char *kind;
    int prim;
    char draw[256], viewport[192], attachments[512], bindings[384];
    if (op == OP_DRAW) {
        const p_draw *d = payload;
        kind = "direct", prim = d->prim;
        snprintf(draw, sizeof draw, "first=%d count=%d instances_raw=%d base_instance=%d",
                 d->first, d->count, d->instances, d->base_instance);
    } else if (op == OP_DRAW_IDX) {
        const p_draw_idx *d = payload;
        kind = "indexed", prim = d->prim;
        snprintf(draw, sizeof draw, "count=%d instances_raw=%d base_vertex=%d base_instance=%d index_type=%d index_addr=%#llx",
                 d->count, d->instances, d->base_vertex, d->base_instance, d->itype, (unsigned long long)d->ibuf);
    } else {
        const p_draw_idx_ind *d = payload;
        kind = "indexed_indirect", prim = d->prim;
        snprintf(draw, sizeof draw, "index_type=%d index_addr=%#llx indirect_addr=%#llx count=unknown instances=unknown",
                 d->itype, (unsigned long long)d->ibuf, (unsigned long long)d->ind);
    }
    if (ex->has_vp)
        snprintf(viewport, sizeof viewport, "has_vp=1 viewport0_stored=[%.9g,%.9g,%.9g,%.9g,%.9g,%.9g] depth_range=[%.9g,%.9g]",
                 ex->vp[0][0], ex->vp[0][1], ex->vp[0][2], ex->vp[0][3], ex->vp[0][4], ex->vp[0][5],
                 ex->depth_range[0], ex->depth_range[1]);
    else
        snprintf(viewport, sizeof viewport, "has_vp=0 viewport0_stored=unreported depth_range=[%.9g,%.9g]", ex->depth_range[0], ex->depth_range[1]);
    if (ex->rt_resolved) {
        size_t n = (size_t)snprintf(attachments, sizeof attachments, "attachments=resolved pass_noatt=%d pass_layers=%u layer_views=mip:base:count",
                                  ex->pass_noatt, ex->pass_layers);
        for (int i = 0; i < 8; i++)
            if (ex->color[i].image && n < sizeof attachments) {
                const VkExecTarget *t = &ex->color[i];
                n += (size_t)snprintf(attachments + n, sizeof attachments - n, " color%d=%u:%u:%u", i, t->level, t->base_layer, t->layers);
            }
        if (ex->depth.image && n < sizeof attachments)
            snprintf(attachments + n, sizeof attachments - n, " depth=%u:%u:%u", ex->depth.level, ex->depth.base_layer, ex->depth.layers);
    } else {
        snprintf(attachments, sizeof attachments, "attachments=unresolved pass_layers=unknown");
    }
    const p_bind_buf *s0 = &ex->ssbo[NVN_STAGE_GS][0], *s1 = &ex->ssbo[NVN_STAGE_GS][1], *u0 = &ex->ubo[NVN_STAGE_GS][0];
    snprintf(bindings, sizeof bindings, "gs_ranges=recorded_pod_unresolved gs_ssbo0=%#llx:%llu:%s gs_ssbo1=%#llx:%llu:%s gs_ubo0=%#llx:%llu:%s",
             (unsigned long long)s0->addr, (unsigned long long)s0->size, s0->addr && s0->size ? "range" : "empty_or_unset",
             (unsigned long long)s1->addr, (unsigned long long)s1->size, s1->addr && s1->size ? "range" : "empty_or_unset",
             (unsigned long long)u0->addr, (unsigned long long)u0->size, u0->addr && u0->size ? "range" : "empty_or_unset");
    rt_log("geometry_context: record=%u limit=12 kind=%s op=%u prim=%d %s fence=%llu program=%llu "
           "bound_stage_mask=%#x stage_metadata=%s present_stage_mask=%#x vs=%016llx gs=%016llx fs=%016llx "
           "render_disabled=%d render_cond_present=%d raster_discard=%u pass_active=%d %s %s %s "
           "clip_cull=untracked xfb=untracked guest_viewport_count=unknown guest_viewport_mask=unknown viewport0_update_provenance=untracked layer_routing=unknown",
           ++g->records, kind, op, prim, draw, (unsigned long long)ex->fence,
           ex->prog ? (unsigned long long)ex->prog->serial : 0ull, (unsigned)ex->prog_stages,
           metadata ? "available" : "unavailable", present,
           (unsigned long long)origin[0], (unsigned long long)origin[2], (unsigned long long)origin[1],
           ex->render_disabled, ex->has_render_cond, (unsigned)ex->pipe.raster_discard, ex->in_pass, viewport, attachments, bindings);
    geometry_context_buffer_log(g->records, "gs_ssbo0", s0);
    geometry_context_buffer_log(g->records, "gs_ssbo1", s1);
    geometry_context_buffer_log(g->records, "gs_ubo0", u0);
}

static int bind_handles(uint64_t *dst, int cap, const p_bind_handles *b) {
    if (b->stage < 0 || b->stage >= 6 || b->first < 0 || b->n < 0 || b->n > 32 || b->first + b->n > cap) {
        warn_once(W_BIND, "a bind of %d handles at %d of stage %d is out of range: ignored", b->n, b->first, b->stage);
        return 0;
    }
    memcpy(&dst[b->first], b->h, sizeof(uint64_t) * (size_t)b->n);
    return 1;
}

// Keep the bind cases below (program, state, vattr/vstream/vbuf, UBO/SSBO/tex/samp/img, push constants) in sync with
// par_bind_op (runtime/vk_exec.c), which mirrors them inline during slice collection; per-command-buffer dirty bits
// (such as B.vb_dirty / B.vstr_dirty) are cleared by par_flush -> vk_exec_draw_new_cb.
static void op_draw_impl(VkExec *ex, uint32_t op, const void *payload) {
    DrawCtx *const dc = DC_OF(ex);
    geometry_context_log(ex, op, payload);
    switch (op) {
    case OP_BIND_PROGRAM: {
        const p_bind_program *b = payload;
        ex->prog = b->prog, ex->prog_stages = b->stages;
        dc->bind_gen++;
        break;
    }
    case OP_BIND_STATE: {
        const p_bind_state *b = payload;
        blend_st bs;
        switch (b->kind) {
        case 0:
            memcpy(&bs, b->bytes, sizeof bs);
            if (bs.target < 8) ex->pipe.blend[bs.target] = bs, ex->pipe_serial++;
            break;
        case 1: memcpy(&ex->pipe.color, b->bytes, sizeof ex->pipe.color); ex->pipe_serial++; break;
        case 2: memcpy(&ex->pipe.chmask, b->bytes, sizeof ex->pipe.chmask); ex->pipe_serial++; break;
        case 3: memcpy(&ex->pipe.ms, b->bytes, sizeof ex->pipe.ms); ex->pipe_serial++; break;
        case 4: memcpy(&ex->pipe.poly, b->bytes, sizeof ex->pipe.poly); ex->pipe_serial++; break;
        case 5: memcpy(&ex->pipe.ds, b->bytes, sizeof ex->pipe.ds); ex->pipe_serial++; break;
        case 6: memcpy(&ex->point_size, b->bytes, sizeof ex->point_size); break;
        case 7: memcpy(&ex->pipe.alpha_ref, b->bytes, sizeof ex->pipe.alpha_ref); ex->pipe_serial++; break;
        }
        break;
    }
    case OP_BIND_VATTR: {
        const p_bind_vattr *b = payload;
        if (b->first < 0 || b->n < 0 || b->first + b->n > 16) break;
        memset(ex->pipe.vattr, 0, sizeof ex->pipe.vattr);   // MNG: the new list replaces the old one
        memcpy(&ex->pipe.vattr[b->first], b->st, sizeof(uint32_t) * (size_t)b->n);
        ex->pipe_serial++;
        break;
    }
    case OP_BIND_VSTREAM: {
        const p_bind_vstream *b = payload;
        if (b->first < 0 || b->n < 0 || b->first + b->n > 16) break;
        memset(ex->pipe.vstream, 0, sizeof ex->pipe.vstream);
        memcpy(&ex->pipe.vstream[b->first], b->st, sizeof(vs_st) * (size_t)b->n);
        dc->B.vstr_dirty = 0xFFFFu;
        ex->pipe_serial++;
        break;
    }
    case OP_BIND_VBUF: {
        const p_bind_vbuf *b = payload;
        if (b->first < 0 || b->n < 0 || b->first + b->n > 16) break;
        memcpy(&ex->vbuf[b->first], b->r, sizeof(NVNbufferRange) * (size_t)b->n);
        if (b->first + b->n > ex->vbuf_hi) ex->vbuf_hi = (uint8_t)(b->first + b->n);
        // vk_exec.c par_bind_op repeats these bind cases for slices without the dirty bits: safe because par_flush
        // ends in vk_exec_draw_new_cb, which clears dc->B (vb_valid = 0), so the next draw rebinds every slot.
        if (b->n) dc->B.vb_dirty |= (uint16_t)(((1u << b->n) - 1u) << b->first);
        break;
    }
    case OP_BIND_UBO: {
        const p_bind_buf *b = payload;
        if (b->stage >= 0 && b->stage < 6 && b->index >= 0 && b->index < 18) {
            ex->ubo[b->stage][b->index] = *b;
            if (b->stage < 3 && b->index + 1 > ex->ubo_hi[b->stage]) ex->ubo_hi[b->stage] = (uint8_t)(b->index + 1);
        }
        dc->bind_gen++;
        break;
    }
    case OP_PUSH_CONST: {
        const p_push_const *p = payload;
        if (p->table < 0 || p->table >= NVN2_ROOT_TABLES || (!p->compute && p->table != 0)) {
            static int warned;
            if (!warned++) rt_log("vk: push constants into root table %d dropped", p->table);
            break;
        }
        int k = p->compute != 0, w0 = p->offset / 4, n = p->bytes / 4;
        memcpy(&ex->push[k][p->table][w0], p->w, 4 * (size_t)n);
        ex->push_set[k][p->table] |= (n >= 64 ? ~0ull : ((1ull << n) - 1)) << w0;
        dc->bind_gen++;
        break;
    }
    case OP_BIND_SSBO: {
        const p_bind_buf *b = payload;
        if (b->stage >= 0 && b->stage < 6 && b->index >= 0 && b->index < 16) {
            ex->ssbo[b->stage][b->index] = *b;
            if (b->stage < 3 && b->index + 1 > ex->ssbo_hi[b->stage]) ex->ssbo_hi[b->stage] = (uint8_t)(b->index + 1);
            dc->ssbo_serial[b->stage]++;
        } else {   // past the table: dropped (NVN 2 binds more storage buffers per stage than NVN 1's 16)
            static uint64_t seen[6];
            if (b->stage >= 0 && b->stage < 6 && b->index >= 0 && b->index < 64 && !(seen[b->stage] >> b->index & 1))
                seen[b->stage] |= 1ull << b->index, rt_log("vk: storage buffer %d of stage %d dropped", b->index, b->stage);
        }
        dc->bind_gen++;
        break;
    }
    case OP_BIND_TEX: {
        const p_bind_handles *b = payload;
        if (bind_handles(b->stage >= 0 && b->stage < 6 ? ex->tex[b->stage] : NULL, 128, b) &&
            b->stage < 3 && b->first + b->n > ex->tex_hi[b->stage])
            ex->tex_hi[b->stage] = (uint8_t)(b->first + b->n);
        ex->tex_serial++;
        if (b->stage == NVN_STAGE_FS) ex->fs_tex_serial++;
        dc->bind_gen++;
        break;
    }
    case OP_BIND_SAMP: {
        const p_bind_handles *b = payload;
        if (bind_handles(b->stage >= 0 && b->stage < 6 ? ex->samp[b->stage] : NULL, 128, b) &&
            b->stage < 3 && b->first + b->n > ex->samp_hi[b->stage])
            ex->samp_hi[b->stage] = (uint8_t)(b->first + b->n);
        break;
    }
    case OP_BIND_IMG: {
        const p_bind_handles *b = payload;
        if (bind_handles(b->stage >= 0 && b->stage < 6 ? ex->img[b->stage] : NULL, 32, b) &&
            b->stage < 3 && b->first + b->n > ex->img_hi[b->stage])
            ex->img_hi[b->stage] = (uint8_t)(b->first + b->n);
        ex->tex_serial++;   // the shader memo's handle check (feedback_scan reads only textures: a rescan at most)
        dc->bind_gen++;
        break;
    }
    case OP_UPDATE_UB: op_update_ub(ex, payload); break;
    // DKB_OBJMV (vk_objmv.c) notes the replay thread's own draws here, in order; the draws of sliced passes, which the
    // helpers' copy records, were noted where vk_exec.c collected them.
    case OP_DRAW:
        if (!HELPER_COPY && __builtin_expect(vk_objmv_on, 0)) vk_objmv_draw(ex, op, payload);
        op_draw(ex, payload);
        break;
    case OP_DRAW_IDX:
        if (!HELPER_COPY && __builtin_expect(vk_objmv_on, 0)) vk_objmv_draw(ex, op, payload);
        op_draw_idx(ex, payload);
        break;
    case OP_DISPATCH: op_dispatch(ex, payload); break;
    case OP_DRAW_IDX_IND:
        if (!HELPER_COPY && __builtin_expect(vk_objmv_on, 0)) vk_objmv_draw(ex, op, payload);
        op_draw_idx_ind(ex, payload);
        break;
    case OP_DISPATCH_IND: op_dispatch_ind(ex, payload); break;
    default: rt_fatal("vk: op %s is not a draw op", nvn_op_name(op));
    }
}

void vk_exec_op_draw(VkExec *ex, uint32_t op, const void *payload) {
    if (ON_HELPER(ex)) {
        vk_exec_draw_h_op_draw(ex, op, payload);
        return;
    }
    DrawCtx *const dc = DC_OF(ex);
    if (!dp_on(dc)) {
        op_draw_impl(ex, op, payload);
        return;
    }
    uint64_t before = 0, after = 0, t0 = dp_now();
    for (int i = 0; i < DP_OPS; i++) before += dc->DP.ticks[i];
    op_draw_impl(ex, op, payload);
    uint64_t total = dp_now() - t0;
    for (int i = 0; i < DP_OPS; i++) after += dc->DP.ticks[i];
    uint64_t inside = after >= before ? after - before : 0;   // prepare_draw's sections (a window may have reset them)
    dc->DP.ticks[DP_OPS] += total > inside ? total - inside : 0;
    if (op < OP_COUNT_) dc->DP.op_n[op]++, dc->DP.op_tk[op] += total > inside ? total - inside : 0;
    dc->DP.ops++;
}

#if !HELPER_COPY
// vk_exec.c vk_exec_lookahead (issue 309): ex is a scratch copy of the replay state, moved on to a later op of the
// submission by its bind and state ops alone. A bind op goes to ex; a draw has its stages looked up and its pipeline
// entered as prepare_draw would key it, so a missing one queues its build (and a missing shader its translation)
// without waiting. Nothing is recorded and no draw is counted. The guess leaves out what only the replay at that draw
// knows (feedback, stand-ins, a native geometry stage: programs with one are left alone, a texture slot the replay has
// not resolved yet, which counts as empty); a wrong guess only builds a pipeline no draw asks for. No texture entry is
// created, resolved or checked (vk_texture_peek_by_id_locked). The copy shares draw_main's caches: its lookups enter
// only entries keyed by everything they depend on, and descriptor_state starts the replay context's descriptor memos
// anew at its next draw, since they were last made for another VkExec.
void vk_exec_draw_prefetch(VkExec *ex, uint32_t op, const void *payload) {
    DrawCtx *const dc = DC_OF(ex);
    int prim, restart = 0;
    switch (op) {
    case OP_BIND_PROGRAM: case OP_BIND_STATE: case OP_BIND_VATTR: case OP_BIND_VSTREAM: case OP_BIND_TEX: case OP_BIND_IMG:
        op_draw_impl(ex, op, payload);
        return;
    case OP_DRAW: {
        const p_draw *d = payload;
        if (d->count <= 0) return;
        prim = d->prim;
        break;
    }
    case OP_DRAW_IDX: {
        const p_draw_idx *d = payload;
        if (d->count <= 0 || d->itype < 0 || d->itype > 2) return;
        prim = d->prim, restart = restart_for(ex, d->prim, d->itype);
        break;
    }
    case OP_DRAW_IDX_IND: {
        const p_draw_idx_ind *d = payload;
        if (d->itype != NVN_INDEX_TYPE_UNSIGNED_SHORT && d->itype != NVN_INDEX_TYPE_UNSIGNED_INT) return;
        prim = d->prim, restart = restart_for(ex, d->prim, d->itype);
        break;
    }
    default: return;
    }
    const uint8_t *ctl, *code;
    uint32_t len;
    if (!ex->prog || find_stage(dc, ex->prog, NVN_STAGE_GS, &ctl, &code, &len)) return;
    int has_vs, has_fs, vw, fw;
    prefetching = 1;   // texture types from the slots' kept resolutions only (type_of_handle)
    const GfxShader *vs = shader_for(ex, NVN_STAGE_VS, &has_vs, &vw, 0);
    const GfxShader *fs = shader_for(ex, NVN_STAGE_FS, &has_fs, &fw, 0);
    prefetching = 0;
    if (!vs || vw || fw || (has_fs && !fs)) return;
    VkPipeState s = ex->pipe;
    s.vs = vs, s.fs = fs, s.gs = NULL;
    s.feedback = 0;
    s.prim = (uint8_t)prim;
    s.depth_minus_w = (uint8_t)(nvn_depth_minus_w() != 0);
    s.y_flip = 1;
    s.prim_restart = (uint8_t)(restart != 0);
    vk_pipeline_graphics_guess(&s);
}
#endif

// ---- DKB_DRAW_MERGE: a run of draws that differ only in c4, drawn as instances
//
// Bananza draws much of its scenery as runs of one indexed draw repeated with only uniform block c4 (256 bytes, an
// object's transform and parameters) rebound between the draws: in the Hilltop area about 17,000 draws a frame are in
// runs of 16 or more, and each costs the recording thread the descriptor work of a whole draw. On by default
// (DKB_DRAW_MERGE=0 turns it off): such a run becomes one instanced draw per MERGE_MAX draws: the run's c4 blocks are
// copied one after another into transient memory, and the vertex stage, and the fragment stage if it reads c4, are
// variants that read block gl_InstanceIndex of it (gfx_shader_instance_c4; the vertex stage hands the instance to the
// fragment stage). The instances are rasterized in order, so blending and depth see the draws as they were. "ab"
// alternates with the draw by draw replay in blocks (rt_ab).

DRAW_SHARED int draw_merge_mode_val DRAW_SHARED_INIT(-1);

static int draw_merge_mode(void) {
    int mode = __atomic_load_n(&draw_merge_mode_val, __ATOMIC_ACQUIRE);
    if (mode < 0) {
        mode = rt_knob("DRAW_MERGE", "1");
        __atomic_store_n(&draw_merge_mode_val, mode, __ATOMIC_RELEASE);
    }
    return mode;
}

// ops[0..n): the ops from an indexed draw on, in replay order (vk_exec.c walk, par_record). When they start a run of
// MERGE_MIN or more draws, this replays the run: the draws, either as one instanced draw (merge_pick took it) or one
// by one, and the binds between them, which leave ex as the ops one by one would. Returns the ops replayed, *draws
// the draws among them; 0: none (the caller replays ops[0] itself).
//
// A run: indexed draws with equal parameters (one instance, base instance 0, so the instance index is free to pick
// the block), between them only uniform block binds that rebind c4 of the vertex or fragment stage, with blocks of at
// most MERGE_BLOCK bytes, or that rebind another block to what it already is. A helper's part (whose draws the replay
// thread compares), a digest and an armed dump keep every draw.
int vk_exec_draw_merge(VkExec *ex, const op_hdr *const *ops, int n, int *draws) {
    if (ON_HELPER(ex)) return vk_exec_draw_h_merge(ex, ops, n, draws);
    DrawCtx *const dc = DC_OF(ex);
    *draws = 0;
    if (n < 2 * MERGE_MIN - 1 || ops[0]->op != OP_DRAW_IDX || ops[1]->op != OP_BIND_UBO) return 0;
    if (!RT_KNOB_ON(draw_merge_mode()) || IS_HELPER(dc) || dc->DIG.on || vk_dump_armed) return 0;
    const p_draw_idx *d0 = nvn_op_payload(ops[0]);
    if (d0->instances > 1 || d0->base_instance || d0->count <= 0) return 0;
    if (!__atomic_load_n(&LIM.ubo_max, __ATOMIC_ACQUIRE)) limits_init();
    int cap = LIM.ubo_max / MERGE_BLOCK < MERGE_MAX ? (int)(LIM.ubo_max / MERGE_BLOCK) : MERGE_MAX;
    p_bind_buf c4[2] = {ex->ubo[NVN_STAGE_VS][1], ex->ubo[NVN_STAGE_FS][1]};
    uint8_t c4_set[2] = {0, 0};
    int nd = 0, used = 0, fast = draw_fast_on();   // the run's draws, and the ops through its last draw
    for (int k = 0; k < n && nd < cap; k++) {
        const void *a = nvn_op_payload(ops[k]);
        if (ops[k]->op == OP_DRAW_IDX) {
            if (k) {
                if (fast) {
                    const p_draw_idx *dk = a;
                    if (dk->prim != d0->prim || dk->itype != d0->itype || dk->count != d0->count ||
                        dk->base_vertex != d0->base_vertex || dk->instances != d0->instances ||
                        dk->base_instance != d0->base_instance || dk->ibuf != d0->ibuf)
                        break;
                } else if (memcmp(a, d0, sizeof *d0)) {
                    break;
                }
            }
            if (c4[0].size > MERGE_BLOCK || c4[1].size > MERGE_BLOCK) break;
            for (int st = 0; st < 2; st++) dc->MR.addr[st][nd] = c4[st].addr, dc->MR.size[st][nd] = (uint32_t)c4[st].size;
            nd++, used = k + 1;
        } else if (ops[k]->op == OP_BIND_UBO) {
            const p_bind_buf *b = a;
            if (b->index == 1 && (b->stage == NVN_STAGE_VS || b->stage == NVN_STAGE_FS)) {
                c4[b->stage] = *b;
                c4_set[b->stage] = 1;
            } else if (b->stage < 0 || b->stage >= 6 || b->index < 0 || b->index >= 18) {
                break;
            } else if (fast) {
                const p_bind_buf *cur = &ex->ubo[b->stage][b->index];
                if (cur->stage != b->stage || cur->index != b->index || cur->addr != b->addr || cur->size != b->size) break;
            } else if (memcmp(b, &ex->ubo[b->stage][b->index], sizeof *b)) {
                break;
            }
        } else {
            break;
        }
    }
    if (nd < MERGE_MIN) return 0;
    dc->MR.want = 1, dc->MR.took = 0, dc->MR.n = nd;
    vk_exec_op_draw(ex, OP_DRAW_IDX, d0);
    int took = dc->MR.took;
    // DKB_OBJMV: op_draw_impl saw the run's first draw; drawn as instances, the others go by it unseen
    if (!HELPER_COPY && took && __builtin_expect(vk_objmv_on, 0))
        vk_objmv_merged(ex, d0, dc->MR.addr[NVN_STAGE_VS], dc->MR.size[NVN_STAGE_VS], nd);
    dc->MR.want = dc->MR.took = 0;
    dc->MR.c4[0].buffer = dc->MR.c4[1].buffer = VK_NULL_HANDLE;
    // Not taken: the rest one by one, here, so that the run is looked at once and not again from each of its draws.
    // Taken: every OP_BIND_UBO in the run either bound c4 (VS/FS index 1) or repeated ex->ubo verbatim; when the draw
    // profiler is off, writing only the final c4 values leaves ex identical without replaying up to 512 bind ops.
    if (took && fast && !dp_on(dc)) {
        for (int st = 0; st < 2; st++) {
            if (!c4_set[st]) continue;
            ex->ubo[st][1] = c4[st];
            if (2 > ex->ubo_hi[st]) ex->ubo_hi[st] = 2;
        }
        dc->bind_gen++;
    } else {
        for (int k = 1; k < used; k++)
            if (!took || ops[k]->op == OP_BIND_UBO) vk_exec_op_draw(ex, ops[k]->op, nvn_op_payload(ops[k]));
    }
    *draws = nd;
    return used;
}

#ifndef VK_EXEC_DRAW_HELPER
int vk_exec_draw_merge_on(void) { return RT_KNOB_ON(draw_merge_mode()); }
#endif

// ---- several translators over one submission (vk_spec.c)

// The VkExec this translator works on was replaced by another thread's (a helper starting a part from a copy of the
// replay thread's state, or the replay thread taking over where a helper's part ended): forget what was derived from
// the bind ops seen so far and what is bound on the command buffer. Every other memo compares the values it was made from.
void vk_exec_draw_rebase(VkExec *ex) {
    if (ON_HELPER(ex)) {
        vk_exec_draw_h_rebase(ex);
        return;
    }
    DrawCtx *const dc = DC_OF(ex);
    dc->bind_gen++;
    for (int i = 0; i < 6; i++) dc->ssbo_serial[i]++;
    dc->SM.valid = 0, dc->PM.valid = 0, dc->TR.info = NULL, dc->TW_MEMO.valid = 0;
    dc->fb_memo[0].sh = dc->fb_memo[1].sh = dc->fb_memo[2].sh = NULL;
    vk_exec_draw_new_cb(ex);
}

// ---- draw contexts (the helper threads, vk_spec.h)
// The draw path keeps the state a draw changes (its bindings, memos and caches, the command buffer's resources and the
// frame counters) in the DrawCtx that VkExec.draw points at: draw_main for the replay thread's VkExec, helper k's own
// for the copy of it that helper records its part from (vk_exec.c par_launch). A helper's context starts as a copy of
// the replay thread's, made by the replay thread while it records nothing, without what belongs to that thread alone
// (its per-submission resources, the descriptor-build lists, its counters) and without the caches keyed by its
// descriptor contexts.

#ifndef VK_EXEC_DRAW_HELPER   // made and kept by the replay thread
static DrawCtx *helper_ctx[VK_SPEC_HELPERS];   // made by vk_exec_draw_helper_begin, kept until vk_exec_draw_shutdown

// vk_exec.c state_reset, before the replay thread's first op. vk_c0_fill (vk_exec_probe.c) may come first: it reads only
// c0_lay and c0_push, which start at zero.
struct DrawCtx *vk_exec_draw_main(void) {
    static int ready;
    if (!ready) {
        ready = 1;
        draw_main.bind_gen = 1, draw_main.descriptor_serial = 1, draw_main.frame = &vk_exec_frame;
        draw_main.stagem_last = -1;
        draw_main.BS.on = draw_main.RS.on = draw_main.DP.on = draw_main.SM.on = draw_main.PM.on = -1;
        draw_main.skip_vs.n = draw_main.skip_fs.n = draw_main.skip_cs.n = -1, draw_main.GCL.on = -1;
    }
    return &draw_main;
}

// vk_exec.h: c0 of one stage with the replay thread's compute parameter layout (vk_exec_probe.c).
void vk_c0_fill(uint8_t bank[VK_C0_BYTES], int stage, const p_bind_buf ssbo[16], const p_bind_buf ubo[16],
                const uint32_t dispatch[3], uint32_t base_instance) {
    c0_fill(&draw_main, bank, stage, ssbo, ubo, dispatch, base_instance);
}

static DrawCtx *ctx_new(void) {
    dummies_init();
    if (!__atomic_load_n(&LIM.ubo_max, __ATOMIC_ACQUIRE)) limits_init();
    DrawCtx *c = malloc(sizeof *c);
    if (!c) rt_fatal("vk: out of memory");
    memcpy(c, &draw_main, sizeof *c);
    c->cur = NULL, c->cur_fence = 0;
    memset(&c->rs_lists, 0, sizeof c->rs_lists);
    c->rs_last = NULL, c->rs_last_l = NULL;
    memset(c->AC, 0, sizeof c->AC), memset(c->FM, 0, sizeof c->FM), memset(c->TD, 0, sizeof c->TD);   // keyed by this thread's contexts
    memset(&c->B, 0, sizeof c->B);
    memset(&c->BSF, 0, sizeof c->BSF), memset(&c->DIG, 0, sizeof c->DIG);
    c->pools_created = 0, c->pools_taken = 0;
    c->SM.valid = 0, c->PM.valid = 0, c->RS.info = NULL, c->DP.active = 0;
    c->stagem_last = -1, c->TW_MEMO.valid = 0;
    memset(c->fb_memo, 0, sizeof c->fb_memo);
    memset(&c->helper_frame, 0, sizeof c->helper_frame);
    c->frame = &c->helper_frame;
    c->GCL.records = 0;
    c->slice = 0;
    return c;
}

// The inline uniform updates the replay thread has noted, for ubo_ptr (only the entries in use are copied).
static void upd_copy(UpdList *to) {
    uint32_t n = draw_main.UPD.n < UPD_N ? draw_main.UPD.n : UPD_N;
    memcpy(to, &draw_main.UPD, offsetof(UpdList, u) + n * sizeof draw_main.UPD.u[0]);
}
static void upd_take(DrawCtx *c) { upd_copy(&c->UPD); }

// The inline uniform updates as of the start of a sliced pass, which its slices read (vk_exec_draw_slice_view): with
// the pass ends held back (vk_exec.c par_defer) the slices of a pass may still be recorded while the next pass is
// collected, and a copy into the recording threads' own contexts would change under them.
static UpdList upd_snap[VK_EXEC_UPD_SNAPS];

// Replay thread, before helper k is handed a part (it is idle). The helper's context is made the first time; it takes
// the inline uniform updates the replay thread has noted (only the entries in use are copied), for ubo_ptr. NULL: the
// replay thread has made no stand-ins yet, which a helper does not make.
struct DrawCtx *vk_exec_draw_helper_begin(int k) {
    if (!standins.ready) return NULL;
    if (!helper_ctx[k]) helper_ctx[k] = ctx_new();
    upd_take(helper_ctx[k]);
    return helper_ctx[k];
}

// Helper k's counters of its part: added to vk_exec_frame when the part is taken.
VkExecFrame *vk_exec_draw_helper_frame(int k) { return &helper_ctx[k]->helper_frame; }

// ---- the threads that record slices of parallel passes (vk_exec.c par_record)
// Recording thread k (0 the submitting thread, 1 and up the workers) records its slices with the helpers' copy of the
// translator and a context of its own, made from the replay thread's like a helper's. Each slice starts from a copy of
// the replay state (vk_exec_draw_rebase forgets what the context derived from the one before). The submitting thread
// makes and refreshes the contexts while no slice is recorded.
// Submitting thread, at the start of a sliced pass: contexts for threads 0 to threads-1 (made the first time), each
// with the inline uniform updates noted so far (no update op is collected into a sliced pass, so they hold for it).
// The spare descriptor pools grow with the threads that record: each takes pools of its own for every submission.
void vk_exec_draw_slices_begin(int threads, int snap) {
    if (threads > SLICE_THREADS) threads = SLICE_THREADS;
    int made = 0;
    for (int k = 0; k < threads; k++) {
        if (!slice_ctx[k]) {
            DrawCtx *c = slice_ctx[k] = ctx_new();
            c->slice = 1, made = 1;
            memset(c->DP.ticks, 0, sizeof c->DP.ticks), c->DP.draws = c->DP.ops = 0;   // its own profile (dp_log)
        }
    }
    if (snap >= 0) upd_copy(&upd_snap[snap]);
    if (!made) return;
    int n = SPARE_POOLS + 8 * (threads > 1 ? threads - 1 : 0);
    plat_mutex_lock(&spare_lock);
    spare_pools = n > SPARE_POOLS_MAX ? SPARE_POOLS_MAX : n;
    plat_mutex_unlock(&spare_lock);
}

struct DrawCtx *vk_exec_draw_slice_ctx(int k) { return k >= 0 && k < SLICE_THREADS ? slice_ctx[k] : NULL; }

void vk_exec_draw_slice_view(struct DrawCtx *c, int snap) { c->updv = &upd_snap[snap], c->twv = &twin_snap[snap]; }

// Submitting thread, every slice of the pass recorded: the slices' frame counters go to vk_exec_frame.
void vk_exec_draw_slices_end(int threads) {
    for (int k = 0; k < threads && k < SLICE_THREADS; k++) {
        if (!slice_ctx[k]) continue;
        VkExecFrame *f = &slice_ctx[k]->helper_frame;
        for (size_t j = 0; j < sizeof vk_exec_frame / sizeof(uint64_t); j++)
            ((uint64_t *)&vk_exec_frame)[j] += ((const uint64_t *)f)[j];
        memset(f, 0, sizeof *f);
    }
}

int vk_exec_draw_inline_ok(const VkExec *ex) { return !dp_on(DC_OF(ex)); }

void vk_exec_draw_binds_dirty(VkExec *ex) {
    DrawCtx *dc = DC_OF(ex);
    dc->bind_gen++;
    for (int i = 0; i < 6; i++) dc->ssbo_serial[i]++;
}

// vk_exec_draw_shutdown: what each helper's and slice thread's context kept goes, as the replay thread's does. Those
// threads are idle.
static void helpers_release(VkCtx *c) {
    for (int k = 0; k < VK_SPEC_HELPERS; k++) {
        if (!helper_ctx[k]) continue;
        kept_release(helper_ctx[k], c);
        free(helper_ctx[k]);
        helper_ctx[k] = NULL;
    }
    for (int k = 0; k < SLICE_THREADS; k++) {
        if (!slice_ctx[k]) continue;
        kept_release(slice_ctx[k], c);
        free(slice_ctx[k]);
        slice_ctx[k] = NULL;
    }
}
#endif
