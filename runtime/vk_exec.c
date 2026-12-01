// The op-stream replay core of the Vulkan back end: walks the command handles of
// one submission into its command buffer, keeps render targets and fixed-function state, opens and closes dynamic
// rendering passes and records clears and barriers. Draws, binds and dispatches go to vk_exec_op_draw
// (vk_exec_draw.c); copies, counters, events and conditional rendering to vk_exec_op_xfer (vk_exec_xfer.c). Images
// stay in VK_IMAGE_LAYOUT_GENERAL (vk_texture.c); full memory barriers order passes, clears and whatever those two
// record between them.
//
// The op loop (END / BEGIN / JUMP / CALL, which ops are pure state, the state defaults, render targets kept until they
// change, clears skipped while rendering is disabled) follows MacNativeGames
// games/totk/third_party/d2r_gfx/gfx/nvn/nvn_mtl.m:10588-10700, 7409-7460, 5449-5457
// (https://github.com/ly05010419/MacNativeGames @ b75be8cfa704df3701e86130c8ced268e79d6b11, MIT, Copyright (c) 2026
// jhaizhou). Pass begin and end (GENERAL-layout attachments, LOAD/STORE, render area from the smallest attachment, a
// full barrier before each pass), the scissor clip and attachment clears follow LAS Recomp
// runtime/nvn/vulkan/exec.c:855-1149, 3553-3778 (https://github.com/peiikai/LASRecomp @
// da35b83a9611d046a9a681aae668d7085954d37f, MIT, Copyright (c) 2026 Peiikai).
#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "cfg.h"
#include "host.h"
#include "nvn_api.h"
#include "nvn_tex.h"
#include "platform/platform.h"
#include "tex.h"
#include "vk.h"
#include "vk_exec.h"
#include "vk_objmv.h"
#include "vk_spec.h"

#define WEAK __attribute__((weak))
#define CALL_DEPTH 8

typedef struct {
    VkImage image;
    VkFormat format;
    VkImageViewType type;
    VkImageAspectFlags aspect;
    uint32_t level, base, layers;
    VkImageView view;
} ViewEnt;

static VkExec X;
static int x_ready;
static _Thread_local int x_here;   // this thread is inside vk_exec_record (vk_exec_inline_begin)

// Parallel passes: the state shared with the pass handlers (the rest is at the op loop).
#define PAR_MIN_DRAWS 256
#define PAR_SLICE_DRAWS 1024   // the largest slice
#define PAR_SLICE_MIN 48       // the smallest: below it a slice's fixed costs (a copy of X, cold memos) weigh too much
#define PAR_EXPECT 1024        // draws of each piece of a target set the last time (par_expect)
#define PAR_HIST 256
enum { PAR_WHY_UNSEEN, PAR_WHY_NONE, PAR_WHY_NEW, PAR_WHY_SMALL, PAR_WHY_BANNED, PAR_WHY_NOATT, PAR_WHY_QUERY, PAR_WHY_DUMP,
       PAR_WHY_NOPASS };
#define PAR_BAN_AFTER 8   // hazards after which a target set is not sliced again

// twin: the texture ids (of the pool the pass sampled them from) whose depth twins par_start copies before the pass
// begins (vk_exec_draw_twins_copy), learned from the slices that needed one (vk_exec_par_twin).
#define PAR_TWINS 4
typedef struct { uint64_t sig; uint32_t draws; uint8_t banned, ntwin; uint32_t twin[PAR_TWINS]; } ParHist;
typedef struct { int n; uint32_t id[PAR_TWINS]; } ParTwins;
// The depth twins the replay thread copied for an unsliced pass (vk_exec_draw.c twin_prepare), kept for its target
// set's history until the pass ends (vk_exec_pass_end): its next sliced pass copies them ahead, and its slices do not
// sample the colour image first (VUID-vkCmdDrawIndexed-None-06479).
static ParTwins par_seen;
static uint64_t par_seen_sig;
static ParHist par_hist[PAR_HIST];
static int par_mode = -1;                       // DKB_REPLAY_THREADS: 0 off, else the threads (stage A: 1)
static int par_threads(void);
static void par_settle_all(VkExec *ex);    // every pass end par_defer held back goes to the queue
static int par_settle_ready(VkExec *ex);   // the held pass ends whose slices are recorded go; 1 when none is held
static uint64_t par_t_collect, par_t_own, par_t_wait, par_t_exec;   // ns on the submitting thread (DKB_TRACE=perf)
static uint64_t par_wait_max, par_wait_long;   // the longest wait for the workers at a pass end, and waits over 200 us
// Pass ends held back (par_defer): the held passes oldest first, as slice ranges with their captured pass end.
#define PAR_DEFER_DEPTH 4
#define PAR_CAP_ROOM 4096   // capture words a pass end may take (vk_rec.c CAP_WORDS): the end, its query, BC copies
static int par_defer_mode = -1;
static struct { int s0, s1; ParTwins twin; uint64_t sig; uint32_t cap_lo, cap_hi, tag; } PDQ[PAR_DEFER_DEPTH];
// The write-back tag of the walk's GPU writes (vk_mem_wb_tag): it moves past each held pass end, and once the part is
// submitted, what is tagged up to the pass's own goes back (par_settle_front, DKB_WB_EARLY). A slice tags its writes
// with its pass's. It only grows, so a range the GPU writes again after its write-back carries a higher tag and is
// noted again (vk_memory.c vk_mem_gpu_wrote); a submission's end takes every range, whatever its tag.
static uint32_t wb_tag_walk;
static int pd_head, pd_n;
static volatile uint8_t pdone[1024];   // PAR_MAX_SLICES: each slice of the batch is recorded
// A slice is begun only once the slices of the passes before its own are recorded (par_ready): a slice changes the
// texture cache as its pass would (a new entry, a feedback target), which a held slice of an earlier pass must not see.
// pss0: each slice's pass's first slice; pw_prefix (pw_lock): the leading slices of the batch that are recorded. With
// nothing held a batch is one pass, whose slices all start at 0.
static uint16_t pss0[1024];
static int pw_prefix;
static uint64_t par_deferred, par_t_settle, par_pass_seq;
static uint64_t par_spills;   // pass ends par_spill made in place
static uint64_t par_barriers, par_t_barrier;   // the walk's waits for held slices (vk_exec_held_wait) and their ns
static int par_no_defer;   // the submission's last collection: nothing is left to overlap
static int par_unmerged;   // slices recorded whose contexts' frame counters wait for an idle moment
static void par_room(VkExec *ex);
static uint64_t par_usd[VK_EXEC_UPD_SNAPS];   // vk_usnap_drops at the start of the pass of each update snapshot
static uint64_t par_ttb[VK_EXEC_UPD_SNAPS];   // vk_texture_takebacks at the start of the pass of each update snapshot
static VkDlssJitterView par_jit[VK_EXEC_UPD_SNAPS];   // the upscaler's jitter for the pass of each update snapshot
static uint64_t par_t0;
static volatile int64_t par_rec[2][3];          // slices recorded by the submitting thread [0] and workers [1]: count, draws, ns
static volatile int64_t par_slow[2], par_slow_ns, par_slow_draws;   // slices over 1 ms by each, the longest and its draws
                        // the collection's start
static uint64_t par_unsliced[4];                // draws of unsliced passes: under 64, under 256, under 1024, more
static uint64_t par_restarts;                   // passes a clear opened that were opened again for slices
static uint64_t par_passes, par_slices, par_sliced_draws, par_skipped_oq;   // since the last perf line
static uint64_t par_end_op[OP_COUNT_ + 1];     // collections ended by each op (OP_COUNT_: the submission's end)
static uint64_t par_no[5];                      // big-pass draws left unsliced: 0 small or new targets, 1 banned,
                                                // 2 no attachment, 3 hazards in slices, 4 pass did not open
static _Thread_local int par_slice, par_hazard; // recording a slice; a slice dropped a pass or barrier call
static _Thread_local uint32_t par_tw[PAR_TWINS];  // the texture ids the slice being recorded needed a twin of
static _Thread_local int par_ntw;                 // (vk_exec_par_twin), and their count; PAR_TWINS + 1: more
static int par_restart;                         // par_start ends a pass a clear opened, to open it again for slices
static int pass_secondary;                      // the next vk_exec_pass_begin opens a pass of secondary command buffers
static int pass_tried, pass_sliced;             // the open pass: par_start looked at it; it has secondary contents
static int pass_why;                            // why par_start left the open pass alone (PAR_WHY_*), for the log
static uint32_t pass_draws;                     // draws of the open pass, for par_hist
static uint64_t pass_t0;                        // DKB_TRACE=perf: when the open pass began (perf_ph_unsliced)
// Pass-invariant state of a sliced pass, captured once in par_start and indexed by PC.supd[i] (VK_EXEC_UPD_SNAPS).
typedef struct {
    uint64_t fence, submitted_ticks;
    int in_pass, rt_resolved, render_disabled, has_render_cond;
    VkExecTarget color[8], depth;
    uint32_t pass_w, pass_h, pass_layers;
    int pass_noatt;
    VkFormat pass_color[8], pass_depth, pass_stencil;
    uint32_t pass_ncolor, pass_samples;
    VkImage fbl_img[9];
    VkImageAspectFlags fbl_aspect[9];
    int nfbl;
    uint32_t fbl_mask, pass_serial;
} ParPassSnap;

// Per-slice draw state (PC.snap[i]), holding only what graphics draws read and copied up to each high-water mark.
typedef struct {
    dpool_ref tex_pool, samp_pool;
    int has_vp, has_scissor;
    p_scissor scissor;
    float depth_range[2], point_size, blend_color[4];
    uint32_t st_vmask[2], st_wmask[2], st_ref[2];
    p_poly_offset poly_offset;
    p_prim_restart prim_restart;
    VkPipeState pipe;
    const prog_t *prog;
    int32_t prog_stages;
    uint64_t push_set0;
    uint8_t vp_hi, vbuf_hi, ubo_hi[3], ssbo_hi[3], tex_hi[3], samp_hi[3], img_hi[3];
    uint32_t push0[NVN2_ROOT_WORDS];
    float vp[16][6];
    NVNbufferRange vbuf[16];
    p_bind_buf ubo[3][18], ssbo[3][16];
    uint64_t tex[3][128], samp[3][128], img[3][32];
} ParSnap;

static ParPassSnap par_pass[VK_EXEC_UPD_SNAPS];

// The slices and ops of the passes collected since nothing was held back (a batch, par_room): indices run on from pass
// to pass while earlier passes' slices may still be recorded (par_defer).
#define PAR_MAX_SLICES 1024      // a pass with more draws than these hold keeps adding to its last slice
#define PAR_PASS_SLICES 256      // room a batch keeps for the next pass
#define PAR_MAX_OPS (1 << 20)    // collected ops of a batch; a full list ends the collection
static struct {
    int on;
    uint64_t sig;
    const op_hdr **ops;                          // the collected ops in order (PAR_MAX_OPS, never moved: workers read it)
    int nops;
    ParSnap *snap;                               // X's graphics draw state before each slice's first op (PAR_MAX_SLICES)
    int start[PAR_MAX_SLICES], end[PAR_MAX_SLICES];   // each slice's ops; end is set when the slice is published
    int nslices;
    int s0;                                      // the open pass's first slice
    int upd;                                     // its snapshot of the inline uniform updates (vk_exec_draw_slices_begin)
    uint8_t soq[PAR_MAX_SLICES];                 // each slice's pass: an occlusion query spans it (oq, oq_flags)
    uint8_t supd[PAR_MAX_SLICES];                // each slice's pass's snapshot
    uint8_t snote[PAR_MAX_SLICES];               // each slice's part is timed: the slice notes its work (par_record)
    uint32_t stag[PAR_MAX_SLICES];               // each slice's write-back tag (wb_tag_walk at its pass)
    VkQueryControlFlags soqf[PAR_MAX_SLICES];
    int draws, slice_draws, slice_size;
    int expect;                                  // draws this piece of the pass took the last time (par_expect)
    ParTwins twin;                               // the twins its set had learned when it began (par_outputs)
    int oq;                                      // an occlusion query spans the pass: the slices inherit it
    VkQueryControlFlags oq_flags;
    uint8_t dlss_done;                           // vk_dlss_scene_draw settled for this pass (captured or ineligible)
    uint8_t inline_binds;                        // 1: par_bind_op handles binds inline (0 when DKB_DRAW_PROFILE is on)
} PC;

// A recording thread's secondary command buffers: its own pool (pools are used by one thread at a time) and the ones whose
// submission completed (the completion thread adds them under lock).
typedef struct {
    VkCommandPool pool;
    PlatMutex lock;
    VkCommandBuffer *free;
    int nfree, cfree;
} ParPool;
typedef struct { ParPool *pp; VkCommandBuffer cb; } ParCb;
typedef struct { int n; ParCb cb[]; } ParDone;

static void *par_grow(void *p, int *cap, size_t size) {
    int c = *cap ? *cap * 2 : 64;
    void *q = realloc(p, (size_t)c * size);
    if (!q) rt_fatal("vk: out of memory");
    *cap = c;
    return q;
}

// The pass's targets as one number: the resolved images with their level and layers. Not the OP_SET_RT payload, whose
// bytes differ from frame to frame for the same targets (every pass of a run logged "targets not seen before" with it).
// The targets must be resolved (resolve_rt).
static uint64_t par_sig(const VkExec *ex) {
    uint64_t h = 0xcbf29ce484222325ull;
    for (uint32_t i = 0; i < 9; i++) {
        const VkExecTarget *t = i < 8 ? &ex->color[i] : &ex->depth;
        uint64_t v[2] = {0, 0};
        if ((i == 8 || i < ex->pass_ncolor) && t->image)
            v[0] = (uint64_t)(uintptr_t)t->image, v[1] = (uint64_t)t->level << 40 | (uint64_t)t->base_layer << 20 | t->layers;
        h = (h ^ v[0]) * 0x100000001b3ull;
        h = (h ^ v[1]) * 0x100000001b3ull;
    }
    return h | 1;
}

// The entry of target set sig, among 4 neighbours of its slot. add: a missing one takes a free neighbour, else the one
// with the fewest draws. Two of the busy area's big target sets fell on one slot of the first, direct-mapped table (their
// signatures differed in the high bits only) and evicted each other every frame, so neither was ever sliced.
static uint32_t par_hist_slot(uint64_t sig) { return (uint32_t)((sig ^ sig >> 29) * 0x9E3779B97F4A7C15ull >> 56) % PAR_HIST; }

// The draws a pass will take, for sizing its slices: a target set's passes in one submission are pieces (a counter op
// or a barrier ends one, the next opens the same targets again) of different sizes, so each piece by its place among
// the set's pieces in the submission keeps the draws it took the last time. par_hist keeps the largest piece only.
static struct { uint64_t key; uint32_t draws; } par_exp[PAR_EXPECT];
static struct { uint64_t sig; uint32_t n; } par_piece[64];   // pieces of each target set in this submission
static int npiece;

static uint64_t par_piece_key(uint64_t sig, int next) {   // next: count this piece (at its end)
    int i = 0;
    while (i < npiece && par_piece[i].sig != sig) i++;
    if (i == npiece) {
        if (npiece == 64) return sig;
        par_piece[npiece++] = (typeof(par_piece[0])){sig, 0};
    }
    uint64_t key = (sig ^ (uint64_t)par_piece[i].n * 0x9E3779B97F4A7C15ull) | 1;
    if (next) par_piece[i].n++;
    return key;
}

static uint32_t *par_expect(uint64_t key, int add) {
    typeof(par_exp[0]) *x = &par_exp[(key * 0x9E3779B97F4A7C15ull) >> 54];   // 10 bits: PAR_EXPECT
    if (x->key != key) {
        if (!add) return NULL;
        x->key = key, x->draws = 0;
    }
    return &x->draws;
}

static ParHist *par_find(uint64_t sig, int add) {
    uint32_t i0 = par_hist_slot(sig);
    ParHist *low = NULL;
    for (uint32_t k = 0; k < 4; k++) {
        ParHist *e = &par_hist[(i0 + k) % PAR_HIST];
        if (e->sig == sig) return e;
        if (!low || (!e->sig && low->sig) || (e->sig && low->sig && e->draws < low->draws)) low = e;
    }
    if (!add) return NULL;
    *low = (ParHist){.sig = sig};
    return low;
}


// ---- DKB_TRACE=gfx frame counters

VkExecFrame vk_exec_frame;
static struct { const uint8_t *mem; uint32_t w, h, fmt, n; } fw[64];   // textures written this frame
static int nfw;

// The counters of the calling thread: a helper thread keeps its own for the part it records (in its draw context), and
// they are added to vk_exec_frame when the part is taken (par_join).
#define FRAME (vk_spec_here ? vk_exec_draw_helper_frame(vk_spec_here - 1) : &vk_exec_frame)

uint64_t vk_exec_recording_fence(void) { return x_here || par_slice ? X.fence : vk_spec_helper() ? vk_spec_fence() : 0; }

void vk_exec_frame_written(const tex_t *t) {
    if (!(rt_trace & RT_TRACE_GFX) || !t) return;
    for (int i = 0; i < nfw; i++)
        if (fw[i].mem == t->mem) { fw[i].n++; return; }
    if (nfw == 64) return;
    fw[nfw].mem = t->mem, fw[nfw].w = t->d.width, fw[nfw].h = t->d.height, fw[nfw].fmt = (uint32_t)t->d.format;
    fw[nfw++].n = 1;
}

void vk_exec_frame_log(const tex_t *p, uint64_t frame) {
    if (!(rt_trace & RT_TRACE_GFX)) return;
    VkExecFrame *f = &vk_exec_frame;
    int hit = 0;
    char list[512] = "";
    size_t o = 0;
    for (int i = 0; i < nfw; i++) {
        if (p && fw[i].mem == p->mem) hit = 1;
        if (o < sizeof list - 48)
            o += (size_t)snprintf(list + o, sizeof list - o, " %p:%ux%u/%#x*%u", (const void *)fw[i].mem, fw[i].w,
                                  fw[i].h, fw[i].fmt, fw[i].n);
    }
    rt_log("frame %llu: submits %llu passes %llu draws %llu/%llu clears %llu copies %llu dispatches %llu; present %p "
           "%ux%u/%#x written %d; feedback draws %llu barriers %llu restarts %llu layouts %llu twin restarts %llu sliced %llu; compute barriers %llu; targets%s",
           (unsigned long long)frame, (unsigned long long)f->submits,
           (unsigned long long)f->passes, (unsigned long long)f->draws, (unsigned long long)f->draws_seen,
           (unsigned long long)f->clears, (unsigned long long)f->copies, (unsigned long long)f->dispatches,
           p ? (const void *)p->mem : NULL, p ? p->d.width : 0, p ? p->d.height : 0, p ? (uint32_t)p->d.format : 0,
           hit, (unsigned long long)f->fb_draws, (unsigned long long)f->fb_barriers, (unsigned long long)f->fb_restarts,
           (unsigned long long)f->fb_layouts, (unsigned long long)f->twin_restarts, (unsigned long long)f->twin_sliced,
           (unsigned long long)f->cs_barriers, list);
    memset(f, 0, sizeof *f);
    nfw = 0;
}

WEAK void vk_exec_op_draw(VkExec *ex, uint32_t op, const void *payload) {
    (void)ex, (void)payload;
    rt_fatal("vk: op %s is not replayed yet", nvn_op_name(op));
}

WEAK void vk_exec_draw_slices_begin(int threads, int snap) { (void)threads, (void)snap; }
WEAK void vk_exec_draw_slice_view(struct DrawCtx *c, int snap) { (void)c, (void)snap; }
WEAK struct DrawCtx *vk_exec_draw_slice_ctx(int k) { return (void)k, NULL; }
WEAK void vk_exec_draw_slices_end(int threads) { (void)threads; }
WEAK int vk_exec_draw_inline_ok(const VkExec *ex) { return (void)ex, 1; }
WEAK void vk_exec_draw_binds_dirty(VkExec *ex) { (void)ex; }
WEAK int vk_exec_oq_counting(void) { return 0; }
WEAK int vk_exec_oq_sliceable(void) { return 1; }
WEAK int vk_exec_oq_begin_outside(VkExec *ex, VkQueryControlFlags *flags, int *open) { return (void)ex, (void)flags, *open = 0, 0; }
WEAK void vk_exec_oq_pass_ended(VkExec *ex) { (void)ex; }

WEAK void vk_exec_op_xfer(VkExec *ex, uint32_t op, const void *payload) {
    (void)ex, (void)payload;
    rt_fatal("vk: op %s is not replayed yet", nvn_op_name(op));
}

enum { W_UNRENDERABLE, W_LEVEL, W_LAYER, W_VIEW_FORMAT, W_BLOCK_VIEW, W_BLOCK_LAYERS, W_CLEAR_TARGET, W_CLEAR_MASK, W_COUNT };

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

// NVN defaults of the replay state (nvn_mtl.m).
static void state_reset(VkExec *ex) {
    memset(ex, 0, sizeof *ex);
    ex->draw = vk_exec_draw_main();
    ex->st_vmask[0] = ex->st_vmask[1] = ex->st_wmask[0] = ex->st_wmask[1] = 0xff;
    ex->depth_range[1] = 1.0f;
    vk_pipe_state_defaults(&ex->pipe);
    ex->barrier_at = ex->cs_tail = ex->cs_barrier_at = -1, ex->game_barrier = 0;
}

// ---- render targets

static uint32_t level_extent(uint32_t v, uint32_t level) {
    v >>= level;
    return v ? v : 1;
}

// A view format other than the texture's is used when both map directly and have the same texel size (the image is
// created MUTABLE_FORMAT for colour formats). blocks: t is a BC texture with block_views, and the view an uncompressed
// format whose texel is one of its blocks.
static int view_format(const tex_t *t, const view_t *v, int blocks, VkFormat *out) {
    TexVkFormat a, b;
    int bw, bh, vbw, vbh;
    if (!tex_vk_format(t->d.format, &a) || a.vk != a.ideal || !tex_vk_format(v->format, &b) || b.vk != b.ideal ||
        b.depth || b.stencil)
        return 0;
    int bpb = nvn_fmt_bpb(t->d.format, &bw, &bh), vbpb = nvn_fmt_bpb(v->format, &vbw, &vbh);
    if (!bpb || bpb != vbpb || (!blocks && (bw != 1 || bh != 1)) || vbw != 1 || vbh != 1) return 0;
    VkFormatProperties fp;
    vkGetPhysicalDeviceFormatProperties(vk_ctx()->phys, b.vk, &fp);
    if (!(fp.optimalTilingFeatures & VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT)) return 0;
    *out = b.vk;
    return 1;
}

// ---- 3D BC render targets
// A 3D BC texture has no block views (vk_texture.c create_tex, DKB_BLOCK_VIEWS_3D): on RDNA2 cards such an image
// made BLOCK_TEXEL_VIEW_COMPATIBLE and 2D_ARRAY_COMPATIBLE took GPU writes past the end of its memory (issue #5). Draws
// into it through an uncompressed view of its blocks (agl's BC4 encoder fills 32x32x32 and 64x64x64 volumes and their
// levels at the logo) go to a stand-in: a 2D array of the blocks of one level in the view's format, one layer per
// depth plane. It starts with the level's content, so a pass that writes part of a plane keeps the rest, and each pass
// end copies the planes it drew into the level (a copy between a compressed and a size-compatible uncompressed format).
typedef struct { VkImage bc, img; VmaAllocation alloc; VkFormat fmt; uint32_t level, w, h, d; } BcStandIn;
#define BC_STANDINS 64   // one per level drawn: 6 volumes of up to 7 levels at the logo
static BcStandIn bcs[BC_STANDINS];
static int nbcs;
static PlatMutex bcs_lock = PLAT_MUTEX_INIT;   // the replay adds and reads; destroy_tex (any thread) removes

static void image_barrier(VkCommandBuffer cb, VkImage img, VkImageLayout from, uint32_t layers) {
    VkImageMemoryBarrier2 ib = {.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2, .srcStageMask = VK_PIPELINE_STAGE_2_NONE,
                                .dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                                .dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT,
                                .oldLayout = from, .newLayout = VK_IMAGE_LAYOUT_GENERAL,
                                .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED, .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                                .image = img, .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, layers}};
    VkDependencyInfo di = {.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .imageMemoryBarrierCount = 1, .pImageMemoryBarriers = &ib};
    vkCmdPipelineBarrier2(cb, &di);
}

static void memory_barrier(VkCommandBuffer cb, VkPipelineStageFlags2 src, VkAccessFlags2 sa, VkPipelineStageFlags2 dst,
                           VkAccessFlags2 da) {
    VkMemoryBarrier2 mb = {.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2, .srcStageMask = src, .srcAccessMask = sa,
                           .dstStageMask = dst, .dstAccessMask = da};
    VkDependencyInfo di = {.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .memoryBarrierCount = 1, .pMemoryBarriers = &mb};
    vkCmdPipelineBarrier2(cb, &di);
}

// The stand-in of level level of a 3D BC image for draws through view format fmt, made on first use; 0 when none can
// be made (logged). Replay thread.
static int bc_standin(const VkTexImage *img, uint32_t level, VkFormat fmt, BcStandIn *out) {
    static int warned;
    plat_mutex_lock(&bcs_lock);
    int full = nbcs == BC_STANDINS;
    for (int i = 0; i < nbcs; i++)
        if (bcs[i].bc == img->image && bcs[i].level == level && bcs[i].fmt == fmt) {
            *out = bcs[i];
            plat_mutex_unlock(&bcs_lock);
            return 1;
        }
    plat_mutex_unlock(&bcs_lock);
    if (vk_spec_helper()) return vk_spec_fail(VK_SPEC_TARGET), 0;   // made in the upload batch: the replay thread's
    if (full) {
        if (!warned++) rt_log("vk: more than %d 3D BC render targets: the others are left out", BC_STANDINS);
        return 0;
    }
    vk_spec_event();
    uint32_t lw = level_extent(img->width, level), lh = level_extent(img->height, level);
    BcStandIn s = {img->image, VK_NULL_HANDLE, NULL, fmt, level, (lw + 3) / 4, (lh + 3) / 4,
                   level_extent(img->depth, level)};
    VkImageCreateInfo ci = {.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, .imageType = VK_IMAGE_TYPE_2D, .format = fmt,
                            .extent = {s.w, s.h, 1}, .mipLevels = 1, .arrayLayers = s.d, .samples = VK_SAMPLE_COUNT_1_BIT,
                            .tiling = VK_IMAGE_TILING_OPTIMAL,
                            .usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                                     VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                            .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED};
    VmaAllocationCreateInfo ai = {.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE};
    if (vmaCreateImage(vk_ctx()->vma, &ci, &ai, &s.img, &s.alloc, NULL) != VK_SUCCESS) {
        if (!warned++) rt_log("vk: stand-in for a 3D BC render target could not be created: left out");
        return 0;
    }
    // In the upload batch, which goes to the queue before this part: GENERAL, then the texture's blocks.
    VkCommandBuffer cb = vk_upload_begin();
    image_barrier(cb, s.img, VK_IMAGE_LAYOUT_UNDEFINED, s.d);
    memory_barrier(cb, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_WRITE_BIT, VK_PIPELINE_STAGE_2_COPY_BIT,
                   VK_ACCESS_2_TRANSFER_READ_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT);
    VkImageCopy rg = {.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, level, 0, 1},
                      .dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, s.d},
                      .extent = {lw, lh, s.d}};   // texels of the compressed source
    vkCmdCopyImage(cb, img->image, VK_IMAGE_LAYOUT_GENERAL, s.img, VK_IMAGE_LAYOUT_GENERAL, 1, &rg);
    memory_barrier(cb, VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                   VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT);
    vk_upload_end();
    plat_mutex_lock(&bcs_lock);
    bcs[nbcs++] = s;
    plat_mutex_unlock(&bcs_lock);
    rt_log("vk: 3D BC render target %ux%ux%u level %u drawn through a %ux%u x %u stand-in (format %d)", img->width,
           img->height, img->depth, level, s.w, s.h, s.d, (int)fmt);
    *out = s;
    return 1;
}

// vk_exec_draw.c vk_exec_image_gone: the stand-in of a BC image that goes, freed once the GPU is done with it.
void vk_exec_bc_gone(VkImage image) {
    plat_mutex_lock(&bcs_lock);
    for (int i = 0; i < nbcs; i++)
        if (bcs[i].bc == image) {
            vk_defer_image(bcs[i].img, bcs[i].alloc);
            bcs[i--] = bcs[--nbcs];
        }
    plat_mutex_unlock(&bcs_lock);
}

// At a pass end: the planes the pass drew into a stand-in go to its texture.
static void bc_copy_back(VkExec *ex, const VkExecTarget *t) {
    plat_mutex_lock(&bcs_lock);
    for (int i = 0; i < nbcs; i++) {
        if (bcs[i].img != t->image) continue;
        memory_barrier(ex->cb, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_WRITE_BIT, VK_PIPELINE_STAGE_2_COPY_BIT,
                       VK_ACCESS_2_TRANSFER_READ_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT);
        VkImageCopy rg = {.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, t->base_layer, t->layers},
                          .dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, bcs[i].level, 0, 1},
                          .dstOffset = {0, 0, (int32_t)t->base_layer},
                          .extent = {bcs[i].w, bcs[i].h, t->layers}};   // texels of the uncompressed source
        vkCmdCopyImage(ex->cb, t->image, VK_IMAGE_LAYOUT_GENERAL, bcs[i].bc, VK_IMAGE_LAYOUT_GENERAL, 1, &rg);
        memory_barrier(ex->cb, VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                       VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT);
        ex->recorded++;
        break;
    }
    plat_mutex_unlock(&bcs_lock);
}

// A draw into a 3D BC image without block views through an uncompressed view of its blocks: the target is the
// image's stand-in (bc_standin). 1 when o is filled (target or left out), 0 for any other target.
static int bc_target(const tex_t *t, const view_t *v, int has_v, const VkTexImage *img, VkExecTarget *o) {
    int bw, bh;
    if (img->type != VK_IMAGE_TYPE_3D || img->block_views || !nvn_fmt_bpb(t->d.format, &bw, &bh) || bw != 4 || bh != 4)
        return 0;
    VkFormat fmt;
    BcStandIn s;
    uint32_t level = has_v && v->set_levels ? v->base_level : 0;
    if (level >= img->levels) {
        warn_once(W_LEVEL, "render target level %u of a %u-level texture: left out", level, img->levels);
        return 1;
    }
    if (!has_v || !v->set_format || !view_format(t, v, 1, &fmt) || !bc_standin(img, level, fmt, &s)) {
        warn_once(W_BLOCK_VIEW, "render target format %#x (%ux%u) through view format %#x: no block view, left out",
                  t->d.format, t->d.width, t->d.height, has_v && v->set_format ? v->format : 0);
        return 1;
    }
    uint32_t base = 0, layers = s.d;
    if (v->set_layers) {
        base = v->min_layer;
        layers = v->nlayers ? v->nlayers : (base < s.d ? s.d - base : 0);
    }
    if (base >= s.d || !layers) return 1;
    if (base + layers > s.d) layers = s.d - base;
    o->image = s.img;   // not img->image: view_of makes this command buffer's view of the stand-in
    o->img = img;
    o->format = fmt;
    o->view_type = layers > 1 ? VK_IMAGE_VIEW_TYPE_2D_ARRAY : VK_IMAGE_VIEW_TYPE_2D;
    o->aspect = VK_IMAGE_ASPECT_COLOR_BIT;
    o->level = 0, o->base_layer = base, o->layers = layers;
    o->width = s.w, o->height = s.h, o->samples = 1;
    o->nvn_format = v->format;
    return 1;
}

static void resolve_target(const tex_t *t, const view_t *v, int has_v, int depth_slot, VkExecTarget *o) {
    memset(o, 0, sizeof *o);
    o->tex = t;
    if (!t) return;
    const VkTexImage *img = vk_texture_get_target(t);
    // The helper thread makes no texture entry (vk_texture.c entry_of): its part is lost, and the target is not one
    // to report as unrenderable.
    if (!img && vk_spec_helper()) { vk_spec_fail(VK_SPEC_TARGET); return; }
    if (img && !depth_slot && bc_target(t, v, has_v, img, o)) return;   // a 3D BC image: its stand-in
    VkImageUsageFlags need = depth_slot ? VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT : VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
    int is3d = img && img->type == VK_IMAGE_TYPE_3D && !depth_slot;   // slices drawn through 2D views (2D_ARRAY_COMPATIBLE)
    if (!img || !(img->usage & need) || (img->type != VK_IMAGE_TYPE_2D && !is3d)) {
        warn_once(W_UNRENDERABLE, "render target format %#x target %d (%ux%u) is not renderable here: left out",
                  t->d.format, t->d.target, t->d.width, t->d.height);
        return;
    }
    uint32_t level = has_v && v->set_levels ? v->base_level : 0;
    if (level >= img->levels) {
        warn_once(W_LEVEL, "render target level %u of a %u-level texture: left out", level, img->levels);
        return;
    }
    // A 3D level's depth planes take the place of layers (Vulkan views them as the array layers of a 2D array view).
    uint32_t nlay = is3d ? level_extent(img->depth, level) : img->layers;
    uint32_t base = 0, layers = nlay;
    if (has_v && v->set_layers) {
        base = v->min_layer;
        layers = v->nlayers ? v->nlayers : (base < nlay ? nlay - base : 0);
    }
    if (base >= nlay || !layers) {
        warn_once(W_LAYER, "render target layer %u of a %u-layer texture: left out", base, nlay);
        return;
    }
    if (base + layers > nlay) layers = nlay - base;
    VkFormat fmt = img->format;
    int32_t nvn_fmt = t->d.format;
    int blocks = !depth_slot && img->block_views;
    if (blocks) {   // a BC texture takes draws only through an uncompressed view of its blocks
        if (!has_v || !v->set_format || !view_format(t, v, 1, &fmt)) {
            warn_once(W_BLOCK_VIEW, "render target format %#x (%ux%u) through view format %#x: no block view, left out",
                      t->d.format, t->d.width, t->d.height, has_v && v->set_format ? v->format : 0);
            return;
        }
        nvn_fmt = v->format;
        if (layers > 1) {   // an uncompressed view of a BC image has one layer (no maintenance6 here)
            warn_once(W_BLOCK_LAYERS, "render target format %#x: block view of %u layers, first layer only", t->d.format,
                      layers);
            layers = 1;
        }
    } else if (!depth_slot && has_v && v->set_format && v->format != t->d.format) {
        if (view_format(t, v, 0, &fmt)) nvn_fmt = v->format;
        else warn_once(W_VIEW_FORMAT, "render target view format %#x of a format %#x texture: texture format used",
                       v->format, t->d.format);
    }
    o->image = img->image;
    o->img = img;
    o->format = fmt;
    o->view_type = layers > 1 ? VK_IMAGE_VIEW_TYPE_2D_ARRAY : VK_IMAGE_VIEW_TYPE_2D;
    o->aspect = depth_slot ? img->aspect & (VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT)
                           : VK_IMAGE_ASPECT_COLOR_BIT;
    o->level = level, o->base_layer = base, o->layers = layers;
    o->is3d = (uint8_t)is3d;
    o->blocks = (uint8_t)blocks;
    o->width = level_extent(img->width, level), o->height = level_extent(img->height, level);
    if (blocks) o->width = (o->width + 3) / 4, o->height = (o->height + 3) / 4;   // the view's extent: 4x4 blocks
    o->samples = img->samples ? img->samples : 1;
    o->nvn_format = nvn_fmt;
    if (!o->aspect) o->image = VK_NULL_HANDLE;
}

/* The size of a pass without attachments: the far corner of viewport 0, else of the scissor, 1..16384, as
   MacNativeGames and nxnative size it. TotK draws a fragment shader that only writes a storage buffer into a 1x1
   viewport; a pass sized by the viewport's width alone puts an offset viewport outside the scissor, and the cave rock
   loses its ambient light. */
void vk_exec_noatt_dims(const VkExec *ex, uint32_t *w, uint32_t *h) {
    double x1 = 0, y1 = 0;
    if (ex->has_vp) {
        x1 = ceil(fmax(ex->vp[0][0], ex->vp[0][0] + ex->vp[0][2]));
        y1 = ceil(fmax(ex->vp[0][1], ex->vp[0][1] + ex->vp[0][3]));
    }
    if ((x1 < 1 || y1 < 1) && ex->has_scissor) x1 = (double)ex->scissor.x + ex->scissor.w, y1 = (double)ex->scissor.y + ex->scissor.h;
    *w = x1 < 1 ? 1 : x1 > 16384 ? 16384 : (uint32_t)x1;
    *h = y1 < 1 ? 1 : y1 > 16384 ? 16384 : (uint32_t)y1;
}

// Resolves ex->rt to this command buffer's images and derives the pass parameters and the pipeline's target formats.
// DKB_SHADOW_RATE and DKB_CUBEMAP_RATE (from evolis-game's low-spec fork), read once; negatives count as 0. on: either
// is above 1, the only case in which a pass can be left out (ex->skip_shadow), so with both off the replay does nothing
// new.
static struct { int shadow, cube, on; } pass_rates = {-1, -1, 0};
static void pass_rates_init(void) {
    if (pass_rates.shadow >= 0) return;
    int s = cfg_int("DKB_SHADOW_RATE"), c = cfg_int("DKB_CUBEMAP_RATE");
    pass_rates.cube = c > 0 ? c : 0, pass_rates.on = s > 1 || c > 1;
    __atomic_store_n(&pass_rates.shadow, s > 0 ? s : 0, __ATOMIC_RELEASE);
}

static void resolve_rt(VkExec *ex) {
    if (ex->rt_resolved) return;
    ex->rt_resolved = 1;
    const p_set_rt *r = &ex->rt;
    int n = r->n < 0 ? 0 : r->n > 8 ? 8 : r->n;
    uint32_t w = UINT32_MAX, h = UINT32_MAX, layers = UINT32_MAX, samples = 0;
    for (int i = 0; i < 8; i++) {
        VkExecTarget *t = &ex->color[i];
        resolve_target(i < n ? r->color[i] : NULL, &r->cview[i], i < n && r->has_cview[i], 0, t);
        ex->pass_color[i] = t->image ? t->format : VK_FORMAT_UNDEFINED;
        ex->pipe.color_fmt[i] = t->image ? t->nvn_format : 0;
        if (!t->image) continue;
        if (t->width < w) w = t->width;
        if (t->height < h) h = t->height;
        if (t->layers < layers) layers = t->layers;
        if (!samples) samples = t->samples;
    }
    VkExecTarget *d = &ex->depth;
    resolve_target(r->depth, &r->dview, r->has_dview, 1, d);
    ex->pass_depth = d->image && (d->aspect & VK_IMAGE_ASPECT_DEPTH_BIT) ? d->format : VK_FORMAT_UNDEFINED;
    ex->pass_stencil = d->image && (d->aspect & VK_IMAGE_ASPECT_STENCIL_BIT) ? d->format : VK_FORMAT_UNDEFINED;
    ex->pipe.depth_fmt = d->image ? d->nvn_format : 0;
    if (d->image) {
        if (d->width < w) w = d->width;
        if (d->height < h) h = d->height;
        if (d->layers < layers) layers = d->layers;
        if (!samples) samples = d->samples;
    }
    ex->pass_noatt = w == UINT32_MAX;
    if (ex->pass_noatt) {
        vk_exec_noatt_dims(ex, &w, &h);
        layers = 1;
        static int logged;
        if (logged < 8 && ex->has_vp && (ex->vp[0][0] != 0 || ex->vp[0][1] != 0 || ex->vp[0][2] != w || ex->vp[0][3] != h))
            logged++, rt_log("vk_exec: pass without attachments %ux%u for viewport %g,%g %gx%g", w, h, ex->vp[0][0],
                             ex->vp[0][1], ex->vp[0][2], ex->vp[0][3]);
    }
    ex->pass_w = w, ex->pass_h = h, ex->pass_layers = layers;
    ex->pass_ncolor = (uint32_t)n;
    ex->pass_samples = samples ? samples : 1;
    ex->pipe.samples = (uint8_t)ex->pass_samples;
    ex->pipe_serial++;
    // DKB_SHADOW_RATE=N (from evolis-game's low-spec fork): a square depth-only pass of 1024 or more is rendered one frame
    // in N and left out in between, so the shadow map keeps its last content; 0 or 1 renders every frame (the default).
    // Each depth image has its own phase (two, by address), so the maps do not all fall on one frame. Not before frame
    // 120, so every map is drawn once first. Left alone while a dump is armed, on the upload helper (it never makes
    // passes) and in a slice, which must agree with the pass the walk opened.
    pass_rates_init();
    const int shadow_rate = pass_rates.shadow, cube_rate = pass_rates.cube;
    int has_color = 0;
    for (int i = 0; i < n; i++)
        if (ex->color[i].image) { has_color = 1; break; }
    ex->skip_shadow = 0;
    if (!vk_dump_armed && !vk_spec_helper() && !par_slice && !ex->pass_noatt) {
        uint64_t f = __atomic_load_n(&gfx_counters.frames, __ATOMIC_RELAXED);
        if (shadow_rate > 1 && f >= 120 && !has_color && ex->pass_depth && ex->pass_w >= 1024 && ex->pass_w == ex->pass_h) {
            uint64_t slot = (((uintptr_t)ex->depth.image >> 6) + ex->depth.base_layer) & 1u;
            if (((f + slot) % (uint64_t)shadow_rate) != 0) ex->skip_shadow = 1;
        } else if (cube_rate > 1 && f >= 120 && n == 1 && ex->color[0].image && ex->color[0].img &&
                   ex->color[0].img->layers == 6 && ex->pass_w == 128 && ex->pass_h == 128 && ex->pass_depth) {
            // DKB_CUBEMAP_RATE=N (also from evolis-game's low-spec fork): the same for the 128x128 passes that draw a
            // dynamic cubemap's six faces, one frame in N (counted in steps of 6 frames, so the six faces of a
            // refresh stay together).
            if (((f / 6) % (uint64_t)cube_rate) != 0) ex->skip_shadow = 1;
        }
    }
}

void vk_exec_resolve_targets(VkExec *ex) { resolve_rt(ex); }

// The attachment view of a target. A registered texture's view lives as long as its image (vk_exec_target_view); any
// other image's view is made for this command buffer and freed at its fence.
static VkImageView view_of(VkExec *ex, const VkExecTarget *t) {
    if (t->img && t->img->image == t->image)
        return vk_exec_target_view(t->img, t->format, t->view_type, t->aspect, t->level, t->base_layer, t->layers, t->blocks);
    ViewEnt *v = ex->views;
    for (int i = 0; i < ex->nviews; i++)
        if (v[i].image == t->image && v[i].format == t->format && v[i].type == t->view_type && v[i].aspect == t->aspect &&
            v[i].level == t->level && v[i].base == t->base_layer && v[i].layers == t->layers)
            return v[i].view;
    VkImageViewCreateInfo ci = {.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, .image = t->image,
                                .viewType = t->view_type, .format = t->format,
                                .subresourceRange = {t->aspect, t->level, 1, t->base_layer, t->layers}};
    VkImageViewUsageCreateInfo use = {.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_USAGE_CREATE_INFO,
                                      .usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT};
    if (t->blocks) ci.pNext = &use;   // not the BC image's sampling and transfer usages
    VkImageView view;
    if (vkCreateImageView(vk_ctx()->device, &ci, NULL, &view) != VK_SUCCESS)
        rt_fatal("vk: render target view (format %d, %ux%u) could not be created", (int)t->format, t->width, t->height);
    if (ex->nviews == ex->cap_views) {
        ex->cap_views = ex->cap_views ? ex->cap_views * 2 : 16;
        ex->views = realloc(ex->views, sizeof(ViewEnt) * (size_t)ex->cap_views);
        if (!ex->views) rt_fatal("vk: out of memory");
        v = ex->views;
    }
    v[ex->nviews++] = (ViewEnt){t->image, t->format, t->view_type, t->aspect, t->level, t->base_layer, t->layers, view};
    return view;
}

typedef struct { int n; VkImageView v[]; } ViewList;

static void free_views(void *arg) {   // completion thread, once the submission that used them is done
    ViewList *l = arg;
    VkDevice dev = vk_ctx()->device;
    for (int i = 0; i < l->n; i++) vkDestroyImageView(dev, l->v[i], NULL);
    free(l);
}

// ---- target history
// The presented frame (gfx_counters.frames + 1; 0: never) each target subresource was last rendered into, and the one
// before. prepare_draw lets a draw into a target the previous frame did not render (a one-shot draw: a volume or LUT
// generated once) wait for its shaders and pipeline instead of skipping it. Per subresource, not per image: a volume
// may be generated a few slices per frame. Direct-mapped: a slot another subresource took reads as not rendered, so a
// collision makes a draw wait rather than skip.
typedef struct { VkImage image; uint32_t level, layer; uint64_t last, prev; } TargetFrames;
static TargetFrames tfr[1024];

static TargetFrames *tfr_slot(const VkExecTarget *t) {
    uint64_t h = ((uint64_t)(uintptr_t)t->image ^ (uint64_t)t->level << 56 ^ (uint64_t)t->base_layer << 40) *
                 0x9E3779B97F4A7C15ull;
    return &tfr[h >> 54];
}

static int tfr_match(const TargetFrames *e, const VkExecTarget *t) {
    return e->image == t->image && e->level == t->level && e->layer == t->base_layer;
}

static void tfr_note(const VkExecTarget *t, uint64_t stamp) {
    TargetFrames *e = tfr_slot(t);
    if (!tfr_match(e, t)) *e = (TargetFrames){t->image, t->level, t->base_layer, 0, 0};
    if (e->last != stamp) e->prev = e->last, e->last = stamp;
}

static int tfr_recent(const VkExecTarget *t, uint64_t stamp) {
    const TargetFrames *e = tfr_slot(t);
    return tfr_match(e, t) && (e->last == stamp ? e->prev : e->last) == stamp - 1;
}

// A target the GPU writes: a pass that ends (stamp: the frame, for the target history) or a whole-target clear (0).
// A helper thread's writes wait in a list of its own until the replay thread takes its part (par_join), which is their
// place in submission order; a target whose marking cannot wait (the texture would change hands,
// vk_texture_gpu_written_ready) costs the helper its part.
typedef struct { VkExecTarget t; uint64_t stamp; } ParWrite;
static struct { ParWrite *w; int n, cap; } PW[VK_SPEC_HELPERS];

static void target_written(const VkExecTarget *t, uint64_t stamp) {
    if (!vk_spec_helper()) {
        vk_texture_gpu_written(t->tex);
        if (stamp) tfr_note(t, stamp);
        return;
    }
    if (!vk_texture_gpu_written_ready(t->tex)) {
        vk_spec_fail(VK_SPEC_TARGET);
        return;
    }
    typeof(PW[0]) *pw = &PW[vk_spec_here - 1];
    if (pw->n == pw->cap) {
        pw->cap = pw->cap ? pw->cap * 2 : 64;
        pw->w = realloc(pw->w, sizeof *pw->w * (size_t)pw->cap);
        if (!pw->w) rt_fatal("vk: out of memory");
    }
    pw->w[pw->n++] = (ParWrite){*t, stamp};
}

int vk_exec_targets_recent(VkExec *ex, int any) {
    resolve_rt(ex);
    uint64_t stamp = __atomic_load_n(&gfx_counters.frames, __ATOMIC_RELAXED) + 1;
    int n = 0, recent = 0;
    for (int i = 0; i < 9; i++) {
        const VkExecTarget *t = i < 8 ? &ex->color[i] : &ex->depth;
        if (!t->image) continue;
        n++;
        if (tfr_recent(t, stamp)) recent++;
        else if (!any) return 0;
    }
    return any ? recent > 0 : n > 0;
}

// One line naming each target of the current pass: format, extent, layer and the two frames it was last rendered in
// (prepare_draw's pipeline wait log).
void vk_exec_targets_describe(VkExec *ex, char *buf, size_t cap) {
    resolve_rt(ex);
    size_t n = 0;
    buf[0] = 0;
    for (int i = 0; i < 9 && n < cap; i++) {
        const VkExecTarget *t = i < 8 ? &ex->color[i] : &ex->depth;
        if (!t->image) continue;
        const TargetFrames *e = tfr_slot(t);
        int m = tfr_match(e, t);
        int w = snprintf(buf + n, cap - n, "%s%c%d fmt %d %ux%u L%u seen %llu/%llu", n ? "; " : "", i < 8 ? 'c' : 'd',
                         i < 8 ? i : 0, (int)t->format, t->width, t->height, t->base_layer,
                         (unsigned long long)(m ? e->last : 0), (unsigned long long)(m ? e->prev : 0));
        if (w < 0) break;
        n += (size_t)w;
    }
    if (!n) snprintf(buf, cap, "no targets");
}

// ---- passes and barriers

static int has_image(const VkImage *list, int n, VkImage img) {
    for (int i = 0; i < n; i++)
        if (list[i] == img) return 1;
    return 0;
}

static VkImageMemoryBarrier2 layout_barrier(VkImage img, VkImageAspectFlags aspect, VkImageLayout from, VkImageLayout to) {
    return (VkImageMemoryBarrier2){.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
                                   .srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, .srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT,
                                   .dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                                   .dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT,
                                   .oldLayout = from, .newLayout = to, .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                                   .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED, .image = img,
                                   .subresourceRange = {aspect, 0, VK_REMAINING_MIP_LEVELS, 0, VK_REMAINING_ARRAY_LAYERS}};
}

// Full barrier. The images in the feedback layout become want[] (pass begin) or none (every other barrier): the others
// go back to GENERAL and the new ones leave it, in the same command.
static void barrier_to(VkExec *ex, const VkImage *want, const VkImageAspectFlags *wasp, int nwant) {
    vk_exec_pass_end(ex);
    VkImageMemoryBarrier2 ib[18];
    uint32_t n = 0;
    for (int i = 0; i < ex->nfbl; i++)
        if (!has_image(want, nwant, ex->fbl_img[i]))
            ib[n++] = layout_barrier(ex->fbl_img[i], ex->fbl_aspect[i], VK_IMAGE_LAYOUT_ATTACHMENT_FEEDBACK_LOOP_OPTIMAL_EXT,
                                     VK_IMAGE_LAYOUT_GENERAL);
    for (int i = 0; i < nwant; i++)
        if (!has_image(ex->fbl_img, ex->nfbl, want[i]))
            ib[n++] = layout_barrier(want[i], wasp[i], VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_ATTACHMENT_FEEDBACK_LOOP_OPTIMAL_EXT);
    for (int i = 0; i < nwant; i++) ex->fbl_img[i] = want[i], ex->fbl_aspect[i] = wasp[i];
    ex->nfbl = nwant;
    if (ex->barrier_at == ex->recorded && !n) return;
    FRAME->fb_layouts += n;
    VkMemoryBarrier2 mb = {.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
                           .srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                           .srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT,
                           .dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                           .dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT};
    VkDependencyInfo di = {.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .memoryBarrierCount = 1, .pMemoryBarriers = &mb,
                           .imageMemoryBarrierCount = n, .pImageMemoryBarriers = ib};
    vkCmdPipelineBarrier2(ex->cb, &di);
    ex->barrier_at = ++ex->recorded;
}

void vk_exec_barrier(VkExec *ex) { barrier_to(ex, NULL, NULL, 0); }

// Consecutive dispatches (DKB_CS_BARRIER). Every dispatch gets a full barrier before it by default (0), as before.
// While terrain breaks, the game's compute work is long runs of one-wave dispatches (RGP on an RX 9070 XT: one
// workgroup of 32 threads, about 22 us a wave, a compute pass of 3.7 ms), so with a barrier before each one compute
// unit works at a time. Each full barrier also flushed and invalidated the colour, depth, L2 and scalar caches.
// - 1: a dispatch, or a barrier of the game, that follows only compute work since the last barrier gets a barrier among
//   the compute and transfer stages (and the indirect argument read), which flushes no colour or depth cache; a later
//   pass, copy or clear still gets its own full barrier (barrier_to), which covers the dispatches too. Eglantine
//   narrows the barrier before a dispatch as well (yuzu-derived RasterizerVulkan::DispatchCompute). Measured: within
//   the run-to-run spread (GPU peaks while terrain broke 16.7 to 17.7 ms against 17.9 to 18.5 with 0).
// - game (experimental): such a dispatch gets no barrier at all unless the game asked for one since the dispatch
//   before (OP_BARRIER, VkExec.game_barrier). Maxwell runs consecutive compute launches without waiting for each other
//   unless a barrier orders them (docs/maxwell.md 1.9, DK3D: ordering is WaitForIdle), and the game's own barriers say
//   which of its dispatches depend on the one before; more than half of the runs' dispatches had none (13,677 of
//   22,130 in one stretch). GPU peaks while terrain broke went from 15.8 to 19.6 ms to 12.3 to 15.0 (background 9);
//   no visible difference in about ten minutes of play. Opt-in until it has been played longer.
// - ab switches 0 and 1 with the A/B blocks.
// The perf trace counts those dispatches by whether the game ordered them (perf: dispatches after compute work alone).
static int cs_mode = -1;   // 0 full barriers, 1 compute barriers, 2 the two in the A/B blocks, 3 game
static uint64_t cs_after_game, cs_after_none, cs_skipped;   // perf: dispatches after compute work
static int cs_barrier_on(void) {
    if (cs_mode < 0) {
        const char *e = cfg_get("DKB_CS_BARRIER");
        cs_mode = e && !strcmp(e, "game") ? 3 : rt_knob("CS_BARRIER", "0");
        static const char *const how[] = {"full barriers", "compute barriers", "compute or full barriers in the A/B blocks",
                                          "the game's barriers alone (experimental)"};
        static const char *const val[] = {"0", "1", "ab", "game"};
        rt_log("vk: consecutive dispatches are ordered by %s (DKB_CS_BARRIER=%s)", how[cs_mode], val[cs_mode]);
    }
    return cs_mode == 3 ? 1 : RT_KNOB_ON(cs_mode);
}

int vk_exec_dispatch_barrier(VkExec *ex) {
    int after_cs = !ex->in_pass && !ex->nfbl && ex->cs_tail == ex->recorded, asked = ex->game_barrier;
    ex->game_barrier = 0;
    if (after_cs) {
        if (asked) cs_after_game++;
        else cs_after_none++;
        if (!asked && cs_barrier_on() && cs_mode == 3) return cs_skipped++, 1;
    }
    vk_exec_barrier_cs(ex);
    return 0;
}

void vk_exec_barrier_cs(VkExec *ex) {
    if (ex->in_pass || ex->nfbl || ex->cs_tail != ex->recorded || !cs_barrier_on()) {
        barrier_to(ex, NULL, NULL, 0);
        return;
    }
    if (ex->cs_barrier_at == ex->recorded) return;   // one is there already
    const VkPipelineStageFlags2 stages = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT;
    VkMemoryBarrier2 mb = {.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
                           .srcStageMask = stages, .srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT,
                           .dstStageMask = stages | VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT,   // an indirect dispatch's arguments
                           .dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT};
    VkDependencyInfo di = {.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .memoryBarrierCount = 1, .pMemoryBarriers = &mb};
    vkCmdPipelineBarrier2(ex->cb, &di);
    ex->cs_barrier_at = ex->cs_tail = ++ex->recorded;
    FRAME->cs_barriers++;
}

void vk_exec_note_dispatch(VkExec *ex) { ex->cs_tail = ex->recorded; }

void vk_exec_pass_begin(VkExec *ex) {
    if (ex->in_pass) return;
    if (par_slice) { vk_exec_par_hazard(); return; }   // a slice cannot open a pass (parallel passes)
    resolve_rt(ex);
    if (ex->skip_shadow) return;
    // Learned targets (VkTexImage.fb_learned) are attached in the feedback layout
    VkImage want[9];
    VkImageAspectFlags wasp[9];
    int nwant = 0;
    uint32_t fbl = 0;
    for (uint32_t i = 0; i < 9; i++) {
        const VkExecTarget *t = i < 8 ? &ex->color[i] : &ex->depth;
        if ((i < 8 && i >= ex->pass_ncolor) || !t->image || !t->img || !vk_tex_fb_learned(t->img)) continue;
        fbl |= 1u << i;
        if (has_image(want, nwant, t->image)) continue;
        want[nwant] = t->image, wasp[nwant++] = i < 8 ? VK_IMAGE_ASPECT_COLOR_BIT : t->img->aspect;
    }
    barrier_to(ex, want, wasp, nwant);   // passes, clears, copies and dispatches see each other's results
    ex->fbl_mask = fbl;
    ex->fb_dirty = 0;
    ex->pass_serial++;
    VkRenderingAttachmentInfo ca[8], da = {0}, sa = {0};
    for (uint32_t i = 0; i < ex->pass_ncolor; i++) {
        const VkExecTarget *t = &ex->color[i];
        ca[i] = (VkRenderingAttachmentInfo){.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
        if (!t->image) continue;
        ca[i].imageView = view_of(ex, t);
        ca[i].imageLayout = fbl >> i & 1 ? VK_IMAGE_LAYOUT_ATTACHMENT_FEEDBACK_LOOP_OPTIMAL_EXT : VK_IMAGE_LAYOUT_GENERAL;
        ca[i].loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
        ca[i].storeOp = VK_ATTACHMENT_STORE_OP_STORE;    }
    const VkExecTarget *d = &ex->depth;
    if (d->image) {
        VkRenderingAttachmentInfo a = {.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO, .imageView = view_of(ex, d),
                                       .imageLayout = fbl >> 8 & 1 ? VK_IMAGE_LAYOUT_ATTACHMENT_FEEDBACK_LOOP_OPTIMAL_EXT
                                                                   : VK_IMAGE_LAYOUT_GENERAL,
                                       .loadOp = VK_ATTACHMENT_LOAD_OP_LOAD, .storeOp = VK_ATTACHMENT_STORE_OP_STORE};
        if (d->aspect & VK_IMAGE_ASPECT_DEPTH_BIT) da = a;
        if (d->aspect & VK_IMAGE_ASPECT_STENCIL_BIT) sa = a;
    }
    VkRenderingInfo ri = {.sType = VK_STRUCTURE_TYPE_RENDERING_INFO, .renderArea = {{0, 0}, {ex->pass_w, ex->pass_h}},
                          .layerCount = ex->pass_layers, .colorAttachmentCount = ex->pass_ncolor,
                          .pColorAttachments = ca,
                          .pDepthAttachment = ex->pass_depth ? &da : NULL,
                          .pStencilAttachment = ex->pass_stencil ? &sa : NULL,
                          .flags = pass_secondary ? VK_RENDERING_CONTENTS_SECONDARY_COMMAND_BUFFERS_BIT : 0};
    if (ex == &X) {   // DKB_PASS_GPU: the pass's size, attachments, formats and samples as its key
        const VkExecTarget *c0 = &ex->color[0];
        uint64_t cf = ex->pass_ncolor && c0->image ? (uint64_t)c0->format : 0;
        uint64_t df = d->image && (ex->pass_depth || ex->pass_stencil) ? (uint64_t)d->format : 0;
        if (cf > 1000) cf = 1000 + cf % 23;   // extension formats: a small distinct number
        if (df > 1000) df = 1000 + df % 23;
        vk_sync_mark(ex->cb, 1 | (uint64_t)(ex->pass_w & 0x3fff) << 1 | (uint64_t)(ex->pass_h & 0x3fff) << 15 |
                                 (uint64_t)(ex->pass_ncolor & 15) << 29 | (cf & 0x3ff) << 33 | (df & 0x3ff) << 43 |
                                 (uint64_t)(ex->pass_samples & 15) << 53);
    }
    vkCmdBeginRendering(ex->cb, &ri);
    // The replay thread's pass bookkeeping (par_start, vk_exec_pass_end): a helper's part opens passes of its own.
    if (ex == &X) {
        pass_draws = 0, pass_tried = 0, pass_sliced = pass_secondary, pass_why = PAR_WHY_UNSEEN;
        pass_t0 = rt_trace & RT_TRACE_PERF ? kern_now_ns() : 0;
    }
    FRAME->passes++;
    ex->recorded++;
    ex->in_pass = 1;
}

void vk_exec_pass_end(VkExec *ex) {
    if (!ex->in_pass) return;
    if (par_slice) { vk_exec_par_hazard(); return; }   // a slice cannot end the pass (parallel passes)
    // The draws this pass's targets take, for the next time (par_start). A pass with fewer draws lowers the count by an
    // eighth only: a big pass comes in several pieces when a counter op ends a collection, and its targets may also
    // take a small pass in the same frame.
    if (ex == &X && !ex->pass_noatt && !par_restart) {
        uint64_t sig = par_sig(ex);
        static int told;
        if (par_mode > 0 && !pass_sliced && pass_draws >= PAR_SLICE_DRAWS && (told < 24 || told % 1000 == 0 || !++told)) {
            static const char *const why[] = {"no direct draw reached par_start", "not refused", "targets not seen before",
                                              "targets drew little before", "banned", "no attachment", "queries",
                                              "a dump is armed", "the pass did not open again"};
            ParHist *h = par_find(sig, 0);
            told++;   // the first 24, then one in a thousand
            rt_log("vk: a pass of %u draws was not sliced: %s (targets %016llx, slot %u, kept count %u, slot holds %016llx)",
                   pass_draws, why[pass_why], (unsigned long long)sig, (unsigned)par_hist_slot(sig), h ? h->draws : 0,
                   (unsigned long long)par_hist[par_hist_slot(sig)].sig);
        }
        if (!pass_sliced && par_mode > 0)
            par_unsliced[pass_draws < 64 ? 0 : pass_draws < 256 ? 1 : pass_draws < 1024 ? 2 : 3] += pass_draws;
        // A layer's first frame draws into render targets made for it: their passes have no history, so all of them
        // are recorded here, unsliced (par_start, PAR_WHY_NEW). DKB_TRACE=perf adds up their time for a slow frame.
        if (pass_t0 && !pass_sliced && pass_why == PAR_WHY_NEW && pass_draws >= PAR_MIN_DRAWS)
            perf_ph_unsliced(kern_now_ns() - pass_t0, pass_draws);
        ParHist *e = par_find(sig, pass_draws >= PAR_MIN_DRAWS);
        if (e) e->draws = pass_draws >= e->draws ? pass_draws : e->draws - e->draws / 8;
        if (e && par_seen.n && par_seen_sig == sig) {   // twins its draws needed (vk_exec_par_twin_seen)
            for (int i = 0; i < par_seen.n; i++) {
                int j = 0;
                while (j < e->ntwin && e->twin[j] != par_seen.id[i]) j++;
                if (j == e->ntwin && e->ntwin < PAR_TWINS) e->twin[e->ntwin++] = par_seen.id[i];
            }
            par_seen.n = 0;
        }
        uint32_t *x = par_expect(par_piece_key(sig, 1), pass_draws >= PAR_MIN_DRAWS);
        if (x) *x = pass_draws;
    }
    vk_exec_oq_pass_end(ex);
    vkCmdEndRendering(ex->cb);
    if (ex == &X) vk_sync_mark(ex->cb, 0);
    ex->recorded++;
    ex->in_pass = 0;
    vk_exec_oq_pass_ended(ex);   // a sliced pass's query, begun before the pass
    for (int i = 0; i < ex->pass_ncolor && i < 8; i++)   // stand-ins of 3D BC targets go to their textures
        if (ex->color[i].image && ex->color[i].img && ex->color[i].img->image != ex->color[i].image)
            bc_copy_back(ex, &ex->color[i]);
    if (vk_dump_armed && !vk_spec_helper()) vk_dump_pass_end(ex);
    uint64_t stamp = __atomic_load_n(&gfx_counters.frames, __ATOMIC_RELAXED) + 1;
    for (int i = 0; i < 8; i++)
        if (ex->color[i].image) target_written(&ex->color[i], stamp);
    if (ex->depth.image) target_written(&ex->depth, stamp);
}

VkCommandBuffer vk_exec_inline_begin(int *reopen) {
    VkExec *ex = &X;
    *reopen = 0;
    if (par_slice) { vk_exec_par_hazard(); return VK_NULL_HANDLE; }   // not inside a slice (parallel passes)
    if (!x_here || !ex->cb) return VK_NULL_HANDLE;
    *reopen = ex->in_pass;
    vk_exec_barrier(ex);   // ends the pass; feedback-layout targets go back to GENERAL
    return ex->cb;
}

void vk_exec_inline_end(int reopen) {
    X.recorded++;
    if (reopen) vk_exec_pass_begin(&X);
}

typedef struct { VkBuffer b; VmaAllocation a; } InlineBuf;
static void free_inline_buf(void *arg) {   // completion thread
    InlineBuf *t = arg;
    vmaDestroyBuffer(vk_ctx()->vma, t->b, t->a);
    free(t);
}

VkBuffer vk_exec_inline_buffer(VkDeviceSize size) {
    InlineBuf *t = calloc(1, sizeof *t);
    VkBufferCreateInfo bi = {.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = size,
                             .usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                             .sharingMode = VK_SHARING_MODE_EXCLUSIVE};
    VmaAllocationCreateInfo ai = {.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE};
    if (!t || vmaCreateBuffer(vk_ctx()->vma, &bi, &ai, &t->b, &t->a, NULL) != VK_SUCCESS) { free(t); return VK_NULL_HANDLE; }
    vk_completion_add(X.fence, free_inline_buf, t);
    return t->b;
}

// Bananza ultrawide (runtime/dkb_wide.c, set dkbwide): the dkbwide UI sites divide the x row of every fresh UI
// projection by aspect / 16:9, so the 1920x1080 layout canvas lands in a 16:9 band centred on the display. ui2d scissor
// panes (HudStatus S_Scissor_00, which clips the Bananza badges next to the Bananergy ring) still get a pixel rectangle
// computed for a canvas that fills the whole width, so the clip lands outside the narrowed HUD: the selected badge
// inside the ring is clipped away and the badge row is cut. Apply the same mapping to a narrower scissor of a draw that
// covers the whole width of a display-shaped target (the UI pass, at output_res or at the 2/3 render3d size), so the clip follows the HUD. Full-width
// scissors, other targets and draws with a smaller viewport (the 3D scene, captures) keep the game's rectangle.
static void dkb_wide_ui_scissor(const VkExec *ex, int64_t *x0, int64_t *x1) {
    unsigned out[2];
    if (!dkb_wide_output(out) || out[0] * 9 <= out[1] * 16) return;
    int64_t w = ex->pass_w, h = ex->pass_h;
    if (*x0 <= 0 && *x1 >= w) return;   // full-width scissor: nothing to map
    // the HUD is drawn into the display-sized image or, with render3d (scene_res auto), into the 2/3 one
    // (2293x960 at 3440x1440): accept any target with the display's shape, at least half its width
    int64_t skew = w * (int64_t)out[1] - h * (int64_t)out[0];
    int same_size = w * 2 >= (int64_t)out[0] && (skew < 0 ? -skew : skew) <= (int64_t)out[0];
    // viewport spans the whole target width (the y row may be flipped, so only x and width are compared)
    int vp_full = !ex->has_vp ||
                  (fabs(fmin(ex->vp[0][0], ex->vp[0][0] + ex->vp[0][2])) < 0.5 && fabs(fabs(ex->vp[0][2]) - w) < 0.5);
    int apply = same_size && vp_full;
    if (!apply) return;
    double factor = ((double)out[0] / out[1]) / (16.0 / 9.0), cx = w * 0.5;
    *x0 = (int64_t)floor(cx + ((double)*x0 - cx) / factor);
    *x1 = (int64_t)ceil(cx + ((double)*x1 - cx) / factor);
    static int logged;
    if (!logged) logged = 1, rt_log("vk_exec: ultrawide UI scissor follows the narrowed HUD (factor %.4f)", factor);
}

VkRect2D vk_exec_scissor(const VkExec *ex) {
    int64_t w = ex->pass_w, h = ex->pass_h;
    if (!ex->has_scissor) return (VkRect2D){{0, 0}, {(uint32_t)w, (uint32_t)h}};
    int64_t x0 = ex->scissor.x, y0 = ex->scissor.y;
    int64_t x1 = x0 + ex->scissor.w, y1 = y0 + ex->scissor.h;
    dkb_wide_ui_scissor(ex, &x0, &x1);
    if (x0 < 0) x0 = 0;
    if (y0 < 0) y0 = 0;
    if (x1 > w) x1 = w;
    if (y1 > h) y1 = h;
    if (x1 <= x0 || y1 <= y0) return (VkRect2D){{0, 0}, {0, 0}};
    return (VkRect2D){{(int32_t)x0, (int32_t)y0}, {(uint32_t)(x1 - x0), (uint32_t)(y1 - y0)}};
}

// ---- clears

// Outside a pass, a clear of a whole target (no narrower scissor, the target as large as the render area) clears the
// image directly instead of opening a pass for it.
static int whole_target(const VkExec *ex, const VkExecTarget *t) {
    // vkCmdClear*Image addresses a 3D level whole, not one depth plane: slices of a 3D target clear in a pass; it
    // cannot clear a compressed image: views of BC blocks clear in a pass too
    if (ex->in_pass || t->is3d || t->blocks || t->width != ex->pass_w || t->height != ex->pass_h) return 0;
    if (!ex->has_scissor) return 1;
    const p_scissor *s = &ex->scissor;
    return s->x <= 0 && s->y <= 0 && (int64_t)s->x + s->w >= t->width && (int64_t)s->y + s->h >= t->height;
}

static void clear_attachment(VkExec *ex, const VkClearAttachment *a) {
    vk_exec_pass_begin(ex);
    if (!ex->in_pass) return;   // a pass left out (skip_shadow) opens nothing, so there is nothing to clear
    VkClearRect cr = {vk_exec_scissor(ex), 0, ex->pass_layers};
    if (!cr.rect.extent.width || !cr.rect.extent.height) return;
    vkCmdClearAttachments(ex->cb, 1, a, 1, &cr);
    ex->recorded++;
    ex->fb_dirty |= a->aspectMask & VK_IMAGE_ASPECT_COLOR_BIT ? 1u << a->colorAttachment : 0x100u;
}

static void clear_color(VkExec *ex, const p_clear_color *c) {
    FRAME->clears++;
    if (ex->render_disabled) return;
    resolve_rt(ex);
    if (ex->skip_shadow) return;
    int i = c->index;
    if (i < 0 || i >= (int)ex->pass_ncolor || !ex->color[i].image) {
        warn_once(W_CLEAR_TARGET, "colour clear of target %d, which is not bound or not renderable: skipped", i);
        return;
    }
    uint32_t mask = (uint32_t)c->mask & 0xf;
    if (!mask) return;
    if (mask != 0xf) {   // vkCmdClearAttachments ignores write masks; a masked clear needs a draw (vk_exec_draw.c)
        warn_once(W_CLEAR_MASK, "colour clear with channel mask %#x is not replayed: skipped", mask);
        return;
    }
    const VkExecTarget *t = &ex->color[i];
    VkClearColorValue cv;
    memcpy(cv.float32, c->rgba, sizeof cv.float32);   // integer targets: the payload's bits as the front end stored them
    if (whole_target(ex, t)) {
        vk_exec_barrier(ex);
        VkImageSubresourceRange r = {VK_IMAGE_ASPECT_COLOR_BIT, t->level, 1, t->base_layer, t->layers};
        vkCmdClearColorImage(ex->cb, t->image, VK_IMAGE_LAYOUT_GENERAL, &cv, 1, &r);
        ex->recorded++;
        target_written(t, 0);
        return;
    }
    VkClearAttachment a = {.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT, .colorAttachment = (uint32_t)i};
    a.clearValue.color = cv;
    clear_attachment(ex, &a);
}

static void clear_ds(VkExec *ex, const p_clear_ds *c) {
    if (ex->render_disabled) return;
    resolve_rt(ex);
    if (ex->skip_shadow) return;
    const VkExecTarget *t = &ex->depth;
    if (!t->image) return;
    VkImageAspectFlags asp = 0;
    if (c->depth_mask && (t->aspect & VK_IMAGE_ASPECT_DEPTH_BIT)) asp |= VK_IMAGE_ASPECT_DEPTH_BIT;
    uint32_t sm = (uint32_t)c->stencil_mask & 0xff;
    if (sm && (t->aspect & VK_IMAGE_ASPECT_STENCIL_BIT)) {
        if (sm == 0xff) asp |= VK_IMAGE_ASPECT_STENCIL_BIT;
        else {
            VkRect2D scissor = vk_exec_scissor(ex);
            if (scissor.extent.width && scissor.extent.height) {
                // Passes of its own and a reset of what is bound: not in a part of the helper thread.
                if (vk_spec_helper()) {
                    vk_spec_fail(VK_SPEC_OP);
                    return;
                }
                vk_spec_event();
                // ClearAttachments ignores the write mask. Draw into each layer with ALWAYS/REPLACE instead,
                // preserving the depth plane and the stencil bits outside sm. A separate pass also excludes the
                // clear's fragments from the game's occlusion queries and avoids touching its colour targets.
                vk_exec_barrier(ex);
                VkExecTarget layer = *t;
                layer.layers = 1;
                layer.view_type = VK_IMAGE_VIEW_TYPE_2D;
                for (uint32_t i = 0; i < t->layers; i++) {
                    layer.base_layer = t->base_layer + i;
                    vk_clear_stencil_masked(ex->cb, t->format, t->samples, t->aspect, view_of(ex, &layer),
                                             ex->pass_w, ex->pass_h, scissor, sm, (uint32_t)c->stencil);
                    ex->recorded += 9;
                    vk_exec_frame.passes++;
                }
                vk_texture_gpu_written(t->tex);
                vk_exec_draw_new_cb(ex);
                ex->dirty = VK_EXEC_DIRTY_ALL;
                vk_exec_barrier(ex);
            }
        }
    }
    if (!asp) return;
    float d = c->depth < 0.0f ? 0.0f : c->depth > 1.0f ? 1.0f : c->depth;
    VkClearDepthStencilValue v = {d, (uint32_t)c->stencil & 0xff};
    if (whole_target(ex, t)) {
        vk_exec_barrier(ex);
        VkImageSubresourceRange r = {asp, t->level, 1, t->base_layer, t->layers};
        vkCmdClearDepthStencilImage(ex->cb, t->image, VK_IMAGE_LAYOUT_GENERAL, &v, 1, &r);
        ex->recorded++;
        target_written(t, 0);
        return;
    }
    VkClearAttachment a = {.aspectMask = asp};
    a.clearValue.depthStencil = v;
    clear_attachment(ex, &a);
}

// ---- the op loop

static void set_rt(VkExec *ex, const p_set_rt *r) {
    if (!memcmp(&ex->rt, r, sizeof *r)) return;   // the same targets again: the pass goes on
    vk_exec_pass_end(ex);
    ex->rt = *r;
    ex->rt_resolved = 0;
    ex->skip_shadow = 0;
}

// ---- command buffer parts
// NVN starts the GPU as soon as commands are submitted; one Vulkan command buffer per submission starts it only after
// the whole replay. Between passes, once DKB_SPLIT_DRAWS (64; 0 off) draws and dispatches were recorded since the
// last part, the part goes to the queue (vk_sync_split) and the replay continues in a new command buffer. Only
// command-buffer state is lost there (bindings and dynamic state: vk_exec_draw_new_cb, ex->dirty); barriers, layouts and
// queries are not: a barrier's first scope is everything earlier in submission order, image layouts belong to the image,
// and occlusion queries end with their pass. Fences, completion callbacks and reports stay per submission: only the last
// part signals the value. nxnative commits every 64 draws between passes; MacNativeGames after 30, then every 40.
// A part also spans at least DKB_SPLIT_US (1000) of replay time: a split costs about 40 us of the render thread
// (the wait for the recorder, a command buffer, the mirror prologue; vkQueueSubmit2, as much again, is the recorder's
// with DKB_REC_SUBMIT, vk_rec.c rec_submit), and a fight frame of 2,000 draws made 15 parts on the 7900X;
// a millisecond of recording is a fraction of a millisecond of GPU work, so the GPU still starts early.
static int split_n = -1, split_draws, part_start;
static int par_no_split;   // DKB_REPLAY_PAR=check: the draws being compared stay in one command buffer, as the helper's
static uint64_t split_ns, part_t0;
static uint64_t n_parts, n_subs;

static void maybe_split(VkExec *ex) {
    if (split_n < 0) {
        split_n = cfg_int("DKB_SPLIT_DRAWS");
        if (split_n < 0) split_n = 0;
        int us = cfg_int("DKB_SPLIT_US");
        // With the replay recorded on several threads (DKB_REPLAY_THREADS above 1) the default is 300 us: in the
        // hills region on eight threads, parts of at least 300 us gave 47-49 fps against 43-47 with 1000 us and 45-47
        // with none, since the GPU starts sooner on the big passes the game waits for within the frame.
        if (!cfg_is_set("DKB_SPLIT_US") && par_threads() > 1) us = 300;
        split_ns = us > 0 ? (uint64_t)us * 1000 : 0;
        rt_log("vk: replay command buffer split every %d draws between passes, parts of at least %d us%s", split_n,
               us > 0 ? us : 0, split_n ? "" : " (off)");
    }
    if (!split_n || ex->in_pass || split_draws < split_n || par_no_split) return;
    if (split_ns && kern_now_ns() - part_t0 < split_ns) return;   // split_draws stays: the next draw asks again
    if (!par_settle_ready(ex)) return;   // a held part goes first, once its slices are recorded; the next op asks again
    split_draws = 0;
    if (ex->recorded == part_start) return;
    ex->cb = vk_sync_split();
    vk_mem_wb_tag(++wb_tag_walk);   // the walk's writes from here on are in later parts
    part_start = ex->recorded;
    part_t0 = kern_now_ns();
    ex->dirty = VK_EXEC_DIRTY_ALL;
    vk_exec_draw_new_cb(ex);
    n_parts++;
}

// An ordered read of the GPU-visible backing at this replay position. In particular, imported guest bytes can be
// older than their shadow or VRAM mirror. Read through the same resolver/pick path as a buffer copy, never the VA.
int vk_exec_read_buffer(VkExec *ex, uint64_t addr, uint64_t size, void *out) {
    if (!x_here || ex != &X || !ex->cb || !out || !addr || !size || size > (8ull << 20) ||
        addr > UINT64_MAX - size || (addr & 3) || (size & 3)) return 0;
    VkMemSpan source;
    if (!vk_mem_resolve(addr, size, &source) || source.avail < size || (source.offset & 3)) return 0;
    // Choose an existing mirror; a read does not create a new one, except for a staged pool (vk_memory.c staged
    // mirror), whose span has no buffer before VK_MEM_PICK gives it the mirror.
    VK_MEM_PICK(source);
    if (!source.buffer) return 0;
    VkCtx *c = vk_ctx();
    VkBuffer buffer = VK_NULL_HANDLE;
    VmaAllocation allocation = NULL;
    VmaAllocationInfo mapped = {0};
    VkBufferCreateInfo bi = {.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = size,
                             .usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT, .sharingMode = VK_SHARING_MODE_EXCLUSIVE};
    VmaAllocationCreateInfo ai = {.usage = VMA_MEMORY_USAGE_AUTO_PREFER_HOST,
        .flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT};
    if (vmaCreateBuffer(c->vma, &bi, &ai, &buffer, &allocation, &mapped) != VK_SUCCESS) return 0;
    if (!mapped.pMappedData) { vmaDestroyBuffer(c->vma, buffer, allocation); return 0; }
    vk_exec_barrier(ex);   // end rendering and order all earlier writes before the transfer
    VkBufferCopy copy = {.srcOffset = source.offset, .dstOffset = 0, .size = size};
    vkCmdCopyBuffer(ex->cb, source.buffer, buffer, 1, &copy);
    VkBufferMemoryBarrier2 host = {.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2,
        .srcStageMask = VK_PIPELINE_STAGE_2_COPY_BIT, .srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT,
        .dstStageMask = VK_PIPELINE_STAGE_2_HOST_BIT, .dstAccessMask = VK_ACCESS_2_HOST_READ_BIT,
        .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED, .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .buffer = buffer, .offset = 0, .size = size};
    VkDependencyInfo di = {.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
                           .bufferMemoryBarrierCount = 1, .pBufferMemoryBarriers = &host};
    vkCmdPipelineBarrier2(ex->cb, &di);
    ex->recorded += 2;
    vk_mem_count(source.cls, VK_MUSE_COPY_SRC, size);
    VK_MEM_BOUND(source);
    par_settle_all(ex);   // the held parts belong to the prefix
    ex->cb = vk_sync_split_wait();   // this prefix, not ex->fence (only the final part signals that value)
    vk_mem_wb_tag(++wb_tag_walk);   // the walk's writes from here on are in later parts
    split_draws = 0;
    part_start = ex->recorded;
    part_t0 = kern_now_ns();
    ex->barrier_at = ex->cs_tail = ex->cs_barrier_at = -1, ex->game_barrier = 0;
    ex->dirty = VK_EXEC_DIRTY_ALL;
    vk_exec_draw_new_cb(ex);
    n_parts++;
    VkResult result = vmaInvalidateAllocation(c->vma, allocation, 0, size);
    if (result == VK_SUCCESS) memcpy(out, mapped.pMappedData, (size_t)size);
    // split_wait is fatal on submission/wait failure, so this allocation is never freed while the copy is in flight.
    vmaDestroyBuffer(c->vma, buffer, allocation);
    return result == VK_SUCCESS;
}

static uint64_t draws_total;   // draws and dispatches walked since the start (vk_exec_draws_total)

uint64_t vk_exec_draws_total(void) { return draws_total; }

// The ops that only store fixed-function state for the draws after them. 0: op is not one of them.
static int state_op(VkExec *ex, uint32_t op, const void *a) {
    switch (op) {
    case OP_VIEWPORTS: {
        const p_viewports *v = a;
        for (int i = 0; i < v->n && v->first + i < 16; i++)
            if (v->first + i >= 0) {
                int idx = v->first + i;
                memcpy(ex->vp[idx], v->v[i], sizeof ex->vp[0]);
                if (idx + 1 > ex->vp_hi) ex->vp_hi = (uint8_t)(idx + 1);
            }
        ex->has_vp = 1;
        ex->dirty |= VK_EXEC_DIRTY_VIEWPORT;
        break;
    }
    case OP_SCISSOR:
        ex->scissor = *(const p_scissor *)a;
        ex->has_scissor = 1;
        ex->dirty |= VK_EXEC_DIRTY_SCISSOR;
        break;
    case OP_DEPTH_RANGE: {
        const p_depth_range *r = a;
        ex->depth_range[0] = r->n, ex->depth_range[1] = r->f;
        ex->dirty |= VK_EXEC_DIRTY_VIEWPORT;
        break;
    }
    case OP_STENCIL: {
        const p_stencil *s = a;
        for (int f = 0; f < 2; f++) {
            if (!(s->face & (1 << f))) continue;
            if (s->which == 0) ex->st_vmask[f] = (uint32_t)s->value_mask;
            else if (s->which == 1) ex->st_wmask[f] = (uint32_t)s->mask;
            else ex->st_ref[f] = (uint32_t)s->ref;
        }
        ex->dirty |= VK_EXEC_DIRTY_STENCIL;
        break;
    }
    case OP_POLY_OFFSET:
        ex->poly_offset = *(const p_poly_offset *)a;
        ex->dirty |= VK_EXEC_DIRTY_DEPTH_BIAS;
        break;
    case OP_BLEND_COLOR:
        memcpy(ex->blend_color, ((const p_blend_color *)a)->rgba, sizeof ex->blend_color);
        ex->dirty |= VK_EXEC_DIRTY_BLEND_CONST;
        break;
    case OP_DEPTH_CLAMP: ex->pipe.depth_clamp = ((const p_flag *)a)->value != 0; ex->pipe_serial++; break;
    case OP_RASTER_DISCARD: ex->pipe.raster_discard = ((const p_flag *)a)->value != 0; ex->pipe_serial++; break;
    case OP_PRIM_RESTART: ex->prim_restart = *(const p_prim_restart *)a; break;
    case OP_COPY_STRIDE: ex->copy_stride = ((const p_copy_stride *)a)->stride; break;
    case OP_SET_TEX_POOL: ex->tex_pool = ((const p_set_pool *)a)->pool, ex->tex_serial++, ex->fs_tex_serial++; break;
    case OP_SET_SAMP_POOL: ex->samp_pool = ((const p_set_pool *)a)->pool, ex->tex_serial++, ex->fs_tex_serial++; break;
    default: return 0;
    }
    return 1;
}

static void views_to_fence(VkExec *ex, uint64_t fence) {   // the views made for a command buffer go when it is done
    if (!ex->nviews) return;
    ViewList *l = malloc(sizeof *l + sizeof(VkImageView) * (size_t)ex->nviews);
    if (!l) rt_fatal("vk: out of memory");
    l->n = ex->nviews;
    for (int i = 0; i < ex->nviews; i++) l->v[i] = ((ViewEnt *)ex->views)[i].view;
    vk_completion_add(fence, free_views, l);
    ex->nviews = 0;
}

// ---- a run shared with the helper threads (vk_spec.h, DKB_REPLAY_PAR)
// A run is a stretch of the op stream made of state, binds, clears and draws only: nothing in it reads back what the
// GPU wrote, signals the guest or changes the order of GPU writes into guest memory. At the start of a run the replay
// thread looks ahead to its end (par_scan) and picks the draws it leaves to the helpers (par_plan): those from a cut
// to an end, cut into one consecutive part for each helper. It launches the helpers (par_launch) and goes on
// translating up to the cut. Each helper first walks the ops before its part for their state alone, which gives it
// the replay state the replay thread will have where the part begins, then translates its part into a command buffer
// of its own (par_job). At the cut the replay thread ends its pass, waits for the first helper and checks that what
// that helper assumed held (par_join): then its own part goes to the queue, the helper's behind it, and the replay
// goes on after the helper's part with the helper's state. That is where the next helper's part begins, and it is met
// the same way. A part that did not hold is dropped, and the replay thread walks its draws as if no helper had run, up
// to the next part, which can still be taken.
//
// What a helper cannot do it does not do (vk_spec_fail): it never writes memory the guest reads, uploads a texture or
// makes an image, a texture entry or a stand-in. What a dropped part leaves behind is what the replay thread would
// have made at the same draws (vk_spec.h lists it): image views in the caches both threads use, a missing pipeline
// entered into the cache with its build queued, the freshness marks of textures found unchanged, and mirror syncs
// made a little earlier than their first use. The replay thread notes, draw by draw, the two things that decide where the
// parts can lie (par_watch): where it changed what a helper part reads (texture entries, mirrors, uniform snapshots:
// no such change may fall between the launch and the end of the last part) and where it did what a helper gives up
// for (none of that inside a part). A scene does the same things at the same draws frame after frame, so one frame
// plans the next, and a part that fails is walked by the replay thread, which then knows why.
#define PAR_RUN_MAX 8192   // draws of one run; a longer run goes on as the next one
#define PAR_RUN_MIN 160    // draws a run needs before a part is considered
#define PAR_PART_MIN 48    // draws a helper part needs to pay for its launch and join
#define PAR_GUARD 8        // draws left between a part and a draw it cannot hold: draws shift a little between frames
#define PAR_SLOTS 32       // runs that are remembered
#define PAR_SPAN 160       // k helpers take parts where PAR_SPAN * k * k draws lie between the launch and the end of
                           // the parts (par_count): two from 640, three from 1,440, four from 2,560. With a part
                           // for every 160 draws a scene whose runs have 800 to 1,100 draws lost 1.9 ms a frame
#define PAR_PACE 2.0f      // draws the replay thread translates while a helper translates one, to start from: a
                           // helper's draws cost more, it makes its Vulkan calls itself (the replay thread's go
                           // through the recorder, vk_rec.c)

// What is known about one run. gen and ev have a bit per draw: bit i is set when, between its looks before draw
// i - 1 and before draw i (bit n: after the last draw), the replay thread changed what a helper part reads (gen) or did
// what a helper does not do (ev). The bits of the draws a taken part held stay clear: the helper found neither.
typedef struct {
    uint64_t key;                // the render targets the run draws to (par_rt_key)
    uint64_t seen;               // the recording it was last met in
    uint32_t n;                  // its draws
    uint32_t ks;                 // the helpers share was learned with (par_count); 0: not yet
    float share;                 // the replay thread's share of the draws between the launch and the end of the parts
    uint32_t k;                  // the parts w is for
    float w[VK_SPEC_HELPERS];    // each part's share of the helpers' draws
    uint32_t fails, wait;        // runs in a row without a part taken; recordings to sit out before the next try
    uint32_t l, y;               // the last plan: launched after l draws, the parts end at draw y; y 0: no part
    uint32_t c[VK_SPEC_HELPERS]; // the draw each of its k parts begins at
    uint32_t tried, taken;       // parts since the last log, with the sums below
    uint64_t busy_ns, state_ns, early_ns, wait_ns;
    uint8_t gen[PAR_RUN_MAX / 8 + 1], ev[PAR_RUN_MAX / 8 + 1];
} ParSlot;
static ParSlot par_slots[PAR_SLOTS];

// One part of the run being walked: part i is translated by helper i (vk_spec.h), with draw context i.
typedef struct {
    const op_hdr *cut, *hend;           // its first op, and the op after its last (the next part's first)
    uint32_t c, y;                      // its draws: c to y
    int out;                            // launched and not met yet
    int taken;                          // met and taken
    uint64_t busy_ns, state_ns, t_done; // helper: time spent on the part, on the state before it, and when it ended
    int64_t lag_ns;                     // from the replay thread's wait for the part to its end; negative: ended before
    VkExec H, S;                        // the helper's replay state, and what it started its part from
} ParPart;

enum { PS_SCAN, PS_LAUNCH, PS_JOIN, PS_END, PS_CHECK };
static struct {
    const op_hdr *next;                 // the op par_step acts at; NULL: none in this recording
    int state;                          // what it does there
    uint64_t rec;                       // recordings that looked for runs
    ParSlot *slot;                      // the run being walked; NULL: not a long one
    const op_hdr *from;                 // where the helpers are launched
    const op_hdr *stop, *after;         // end of the run, start of the next scan
    uint32_t n, l, k;                   // draws of the run; the plan: launched after l draws, k parts
    uint32_t ji, ci;                    // the part met next (PS_JOIN); the part being compared (PS_CHECK)
    uint32_t ord;                       // draws of the run the replay thread reached or left to the helpers
    uint64_t g;                         // par_watch: the generations and the events at its last look
    uint32_t e;
    int live;                           // parts that are out
    uint32_t ntaken;                    // parts of this run taken so far
    int planned;                        // every part of the plan was launched: the plan learns from this run
    uint64_t world, mirror, usnap;      // the generations at the launch
    VkExecFrame chk_frame;              // DKB_REPLAY_PAR=check: this thread's counters where the part begins
    uint64_t chk_parts, chk_bad;        // parts compared, and those that differed
    uint64_t chk_word[VK_EXEC_DIG_W];   // by the first word of the digest that differed
    const op_hdr *draws[PAR_RUN_MAX];   // the run's draw ops
    ParPart part[VK_SPEC_HELPERS];
} P;

// 1: an op of a run, 2: a draw. Everything else ends the run.
static int par_run_op(uint32_t op) {
    switch (op) {
    case OP_DRAW: case OP_DRAW_IDX: case OP_DRAW_IDX_IND: return 2;
    case OP_BEGIN: case OP_VIEWPORTS: case OP_SCISSOR: case OP_DEPTH_RANGE: case OP_STENCIL: case OP_POLY_OFFSET:
    case OP_BLEND_COLOR: case OP_DEPTH_CLAMP: case OP_RASTER_DISCARD: case OP_PRIM_RESTART: case OP_COPY_STRIDE:
    case OP_SET_TEX_POOL: case OP_SET_SAMP_POOL: case OP_SET_RT: case OP_CLEAR_COLOR: case OP_CLEAR_DS:
    case OP_BIND_PROGRAM: case OP_BIND_STATE: case OP_BIND_VATTR: case OP_BIND_VSTREAM: case OP_BIND_VBUF:
    case OP_BIND_UBO: case OP_BIND_SSBO: case OP_BIND_TEX: case OP_BIND_SAMP: case OP_BIND_IMG: case OP_PUSH_CONST:
    case OP_BARRIER: case OP_WAIT_SYNC: return 1;
    default: return 0;
    }
}

static uint64_t par_gens(void) { return vk_spec_world() + vk_mem_mirror_gen() + vk_usnap_gen(); }

static void par_bit(uint8_t *b, uint32_t i, int on) {
    if (on) b[i >> 3] |= (uint8_t)(1u << (i & 7));
    else b[i >> 3] &= (uint8_t)~(1u << (i & 7));
}

static int par_bit_at(const uint8_t *b, uint32_t i) { return b[i >> 3] >> (i & 7) & 1; }

// Before each draw of a long run the replay thread translates: what happened since the last look.
static void par_watch(void) {
    ParSlot *s = P.slot;
    uint64_t g = par_gens();
    uint32_t e = vk_spec_events();
    par_bit(s->gen, P.ord, g != P.g);
    par_bit(s->ev, P.ord, e != P.e);
    if (g != P.g && P.live)   // the parts that are out are lost: their helpers stop at their next op
        vk_spec_fail(vk_spec_world() != P.world ? VK_SPEC_WORLD : vk_mem_mirror_gen() != P.mirror ? VK_SPEC_MIRROR : VK_SPEC_USNAP);
    P.g = g, P.e = e;
    P.ord++;
}

// Helper thread, with its draw context in place: the ops from h up to end. state_only: only what they leave in the replay
// state (the ops the replay thread and the helpers before translate meanwhile); otherwise recorded into ex->cb. Stops
// at the first op after the part was given up.
static void par_walk(VkExec *ex, const op_hdr *h, const op_hdr *end, int state_only) {
    VkExecFrame *fr = FRAME;
    while (h != end && !vk_spec_failed()) {
        const void *a = nvn_op_payload(h);
        switch (h->op) {
        case OP_BEGIN: case OP_WAIT_SYNC: break;
        case OP_JUMP: h = (const op_hdr *)(uintptr_t)((const p_jump *)a)->target; continue;
        case OP_SET_RT:
            if (!state_only) set_rt(ex, a);
            else if (memcmp(&ex->rt, a, sizeof ex->rt)) ex->rt = *(const p_set_rt *)a, ex->rt_resolved = 0;
            break;
        case OP_CLEAR_COLOR:
            if (!state_only) clear_color(ex, a);
            break;
        case OP_CLEAR_DS:
            if (!state_only) clear_ds(ex, a);
            break;
        case OP_BARRIER:
            if (!state_only) vk_exec_barrier(ex);
            break;
        case OP_DRAW: case OP_DRAW_IDX: case OP_DRAW_IDX_IND:
            if (state_only || ex->skip_shadow) break;
            fr->draws_seen++;
            vk_exec_draw_digest_draw(ex);
            // fall through
        case OP_BIND_PROGRAM: case OP_BIND_STATE: case OP_BIND_VATTR: case OP_BIND_VSTREAM: case OP_BIND_VBUF:
        case OP_BIND_UBO: case OP_BIND_SSBO: case OP_BIND_TEX: case OP_BIND_SAMP: case OP_BIND_IMG: case OP_PUSH_CONST:
            vk_exec_op_draw(ex, h->op, a);
            break;
        default:
            if (!state_op(ex, h->op, a)) vk_spec_fail(VK_SPEC_OP);   // par_scan lets no other op into a run
        }
        h = nvn_op_next(h);
    }
}

// Helper thread: its part. The command buffer is ended whatever happens: it is begun again for a later part.
static void par_job(void *arg) {
    ParPart *p = arg;
    uint64_t t0 = kern_now_ns();
    VkExec *ex = &p->H;
    vk_exec_draw_rebase(ex);   // what the helper's context derived from its previous part's state goes
    par_walk(ex, P.from, p->cut, 1);
    // The command buffer starts as the replay thread's do (record_impl); every image is in GENERAL: the part before
    // ends with a full barrier, the replay thread's (par_join) or a helper's (below).
    ex->recorded = 0, ex->in_pass = 0, ex->dirty = VK_EXEC_DIRTY_ALL, ex->rt_resolved = 0, ex->barrier_at = ex->cs_tail = ex->cs_barrier_at = -1, ex->game_barrier = 0;
    ex->nfbl = 0, ex->fbl_mask = 0, ex->fb_dirty = 0, ex->fb_fs = NULL;
    memcpy(&p->S, ex, sizeof p->S);
    p->state_ns = kern_now_ns() - t0;
    VkCommandBufferBeginInfo bi = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
                                   .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT};
    vkBeginCommandBuffer(ex->cb, &bi);
    if (vk_spec_checking()) vk_exec_draw_digest_begin(ex);
    par_walk(ex, p->cut, p->hend, 0);
    vk_exec_pass_end(ex);
    vk_exec_barrier(ex);   // the part behind begins after a full barrier, as after the replay thread's own parts
    vkEndCommandBuffer(ex->cb);
    p->t_done = kern_now_ns();
    p->busy_ns = p->t_done - t0;
}

// The launch conditions that can change during a run are asked here; record_impl asked the others. Every helper of
// the plan is launched from the same point: what it reads may not change from here to the end of its part.
static void par_launch(VkExec *ex) {
    P.state = PS_END, P.next = P.stop;
    // A helper part records no occlusion query, dump copy or breadcrumb.
    if (!vk_exec_oq_idle() || vk_dump_armed || vk_crumb_bind_on() || vk_checkpoints_on()) return;
    P.world = vk_spec_world(), P.mirror = vk_mem_mirror_gen(), P.usnap = vk_usnap_gen();
    uint32_t k = 0;
    for (; k < P.k; k++) {
        ParPart *p = &P.part[k];
        VkCommandBuffer cb = vk_spec_cb((int)k, ex->fence);
        if (!cb) break;
        struct DrawCtx *draw = vk_exec_draw_helper_begin((int)k);
        if (!draw) {
            vk_spec_cb_drop((int)k);
            break;
        }
        void *views = p->H.views;   // the helper's own list of views, kept from part to part
        int cap = p->H.cap_views;
        memcpy(&p->H, ex, sizeof p->H);
        p->H.cb = cb, p->H.in_pass = 0, p->H.views = views, p->H.nviews = 0, p->H.cap_views = cap, p->H.draw = draw;
        PW[k].n = 0;
        memset(vk_exec_draw_helper_frame((int)k), 0, sizeof(VkExecFrame));
        p->busy_ns = p->state_ns = 0;
        p->out = 1, p->taken = 0;
        vk_dlss_part_begin((int)k);
        vk_spec_launch((int)k, par_job, p, ex->fence);
    }
    if (!k) return;
    // A helper without a command buffer or stand-ins leaves its part and the ones behind it to the replay thread.
    P.planned = k == P.k;
    P.k = k, P.live = (int)k, P.ji = 0, P.ntaken = 0;
    P.slot->tried += k;
    P.state = PS_JOIN, P.next = P.part[0].cut;
}

// The targets by their storage: Bananza initializes its target textures anew every frame, so neither the address of
// the object nor its serial says which target it is.
static uint64_t par_rt_key(uint64_t k, const p_set_rt *r) {
    k = (k ^ (uint64_t)(uint32_t)r->n) * 0x9E3779B97F4A7C15ull;
    for (int i = 0; i < r->n && i < 8; i++) k = (k ^ (r->color[i] ? (uintptr_t)r->color[i]->mem : 0)) * 0x9E3779B97F4A7C15ull;
    return (k ^ (r->depth ? (uintptr_t)r->depth->mem : 0)) * 0x9E3779B97F4A7C15ull;
}

// The remembered run this one is: the same targets and nearly the same number of draws, and not met yet in this
// recording. A run met for the first time takes the place of the one that was not met for the longest.
static ParSlot *par_slot(uint64_t key, uint32_t n) {
    ParSlot *s = NULL, *old = &par_slots[0];
    uint32_t best = n / 8 + 1;
    for (int i = 0; i < PAR_SLOTS; i++) {
        ParSlot *t = &par_slots[i];
        if (t->seen < old->seen) old = t;
        if (!t->n || t->key != key || t->seen == P.rec) continue;
        uint32_t d = t->n > n ? t->n - n : n - t->n;
        if (d < best) best = d, s = t;
    }
    if (!s) {
        s = old;
        memset(s, 0, sizeof *s);
        s->key = key;
    }
    s->n = n, s->seen = P.rec;
    return s;
}

// The helpers that the draws between a launch and the end of the parts are worth. A further part saves less than the
// one before it and costs as much: a join, a submission and a pass of its own. So k parts take PAR_SPAN * k * k draws.
static uint32_t par_count(uint32_t span) {
    uint32_t k = 1, max = (uint32_t)vk_spec_count();
    while (k < max && span >= PAR_SPAN * (k + 1) * (k + 1)) k++;
    return k;
}

// The draws of a run of n draws that are left to the helpers, where that saves the most: draws c to y, the helpers
// launched after l draws. Returns the helpers the draws from l to y are worth (par_count), 0: no part. Between the
// launch and the end of the parts nothing a helper reads may change (gen clear from l to y), and the parts hold
// nothing a helper gives up for (ev clear from c to y). The replay thread should reach the cut when the helpers end,
// so it takes its share of the draws between l and y, or more where the parts have to begin later.
static uint32_t par_plan(const ParSlot *s, uint32_t n, uint32_t *pl, uint32_t *pc, uint32_t *py) {
    uint32_t best = 0, bk = 0;
    uint32_t lg = 0;   // the helper cannot be launched before this many draws: a gen bit lies right below
    uint32_t x = 0;    // both bits are clear from here on
    for (uint32_t i = 0; i <= n + 1; i++) {
        int g = i <= n && par_bit_at(s->gen, i), e = i <= n && par_bit_at(s->ev, i);
        if (i <= n && !g && !e) continue;
        // Bits x to i - 1 are clear. A part may end at the end of the run, or a guard below a set bit.
        uint32_t y = i > n ? n : i > PAR_GUARD ? i - 1 - PAR_GUARD : 0;
        uint32_t l = lg ? lg + PAR_GUARD : 0, lo = x ? x + PAR_GUARD : 0;
        if (y > l && y > lo) {
            uint32_t k = par_count(y - l);
            float share = k == s->ks ? s->share : PAR_PACE / ((float)k + PAR_PACE);
            uint32_t c = l + (uint32_t)ceilf((float)(y - l) * share);
            if (c < lo) c = lo;
            if (c <= l) c = l + 1;
            if (c < y && y - c >= PAR_PART_MIN && y - c > best) best = y - c, bk = k, *pl = l, *pc = c, *py = y;
        }
        x = i + 1;
        if (g) lg = i + 1;
    }
    return bk;
}

// At the first op of a run: its extent and draws, and whether and where the helpers take parts of it.
static void par_scan(VkExec *ex, const op_hdr *h) {
    uint32_t n = 0;
    int kind;
    const op_hdr *p = h;
    uint64_t key = par_rt_key(1, &ex->rt);
    for (;;) {
        if (p->size < sizeof *p || (p->size & 7) || p->op >= OP_COUNT_) {   // walk reports it when it gets there
            P.next = NULL;
            return;
        }
        if (p->op == OP_JUMP) {
            p = (const op_hdr *)(uintptr_t)((const p_jump *)nvn_op_payload(p))->target;
            continue;
        }
        if (!(kind = par_run_op(p->op)) || (kind == 2 && n == PAR_RUN_MAX)) break;
        if (kind == 2) P.draws[n++] = p;
        else if (p->op == OP_SET_RT) key = par_rt_key(key, nvn_op_payload(p));
        p = nvn_op_next(p);
    }
    P.stop = p;
    P.after = kind ? p : p->op == OP_END ? NULL : nvn_op_next(p);   // a run cut short by its length goes on at p
    P.slot = NULL;
    P.state = PS_SCAN, P.next = P.after;
    if (n < PAR_RUN_MIN) return;
    ParSlot *s = par_slot(key, n);
    P.slot = s, P.n = n, P.ord = 0;
    P.g = par_gens(), P.e = vk_spec_events();
    P.state = PS_END, P.next = P.stop;
    s->y = 0;
    if (s->wait) {
        s->wait--;
        return;
    }
    uint32_t c, y, ks = par_plan(s, n, &P.l, &c, &y);
    if (!ks) return;
    if (ks != s->ks) s->ks = ks, s->share = PAR_PACE / ((float)ks + PAR_PACE);
    uint32_t k = ks;
    while (k > 1 && y - c < k * PAR_PART_MIN) k--;
    if (k != s->k) {
        s->k = k;
        for (uint32_t i = 0; i < k; i++) s->w[i] = 1.0f / (float)k;
    }
    // The helpers' draws by each part's share, every part long enough to pay for itself.
    float upto = 0;
    uint32_t at = c;
    for (uint32_t i = 0; i < k; i++) {
        ParPart *p = &P.part[i];
        upto += s->w[i];
        uint32_t end = c + (uint32_t)((float)(y - c) * upto + 0.5f), max = y - (k - 1 - i) * PAR_PART_MIN;
        if (i == k - 1 || end > max) end = max;
        if (end < at + PAR_PART_MIN) end = at + PAR_PART_MIN;
        p->c = s->c[i] = at, p->y = end;
        p->cut = nvn_op_next(P.draws[at - 1]);
        p->hend = end == n ? P.stop : nvn_op_next(P.draws[end - 1]);
        at = end;
    }
    P.k = k;
    s->l = P.l, s->y = y;
    if (!P.l) {
        P.from = h;
        par_launch(ex);
    } else {
        P.from = nvn_op_next(P.draws[P.l - 1]);
        P.state = PS_LAUNCH, P.next = P.from;
    }
}

// 1: the op-determined replay state of a and b is the same: the render targets, the fixed-function state, the state
// objects and every binding. What draws and passes derive from it (shaders, formats, resolved targets) is left out.
static int par_same(const VkExec *a, const VkExec *b) {
#define PAR_SAME(from, to) \
    !memcmp((const char *)a + offsetof(VkExec, from), (const char *)b + offsetof(VkExec, from), \
            offsetof(VkExec, to) - offsetof(VkExec, from))
    return !memcmp(&a->rt, &b->rt, sizeof a->rt) && PAR_SAME(vp, pipe) && a->pipe.depth_clamp == b->pipe.depth_clamp &&
           a->pipe.raster_discard == b->pipe.raster_discard && PAR_SAME(pipe.blend, pipe.gs) &&
           !memcmp(&a->pipe.alpha_ref, &b->pipe.alpha_ref, sizeof a->pipe.alpha_ref) && PAR_SAME(prog, views);
#undef PAR_SAME
}

// The last part of a run was met. A run without a part taken counts towards sitting the next recordings out. A run
// with every part taken moves the plan: the replay thread should reach the cut when the helpers end, and the helpers
// should all end together, but the draws of a run do not cost the same.
static void par_learn(void) {
    ParSlot *s = P.slot;
    if (!P.ntaken) {
        s->fails++;
        // What the replay thread notes on the draws it now walks itself moves the next parts (par_watch); a reason it
        // cannot see (a pipeline still building) is waited out.
        s->wait = s->fails < 3 ? 0 : s->fails < 9 ? 1u << (s->fails - 3) : 64;
        return;
    }
    s->fails = 0;
    if (P.ntaken != P.k || !P.planned || P.k != s->k || vk_spec_checking()) return;
    uint32_t k = P.k, draws = P.part[k - 1].y - P.part[0].c;
    double busy = 0, done = 0;
    int64_t off = INT64_MIN;   // how long this thread waited for the helper it waited longest for; negative: the
                               // time every helper stood idle before this thread came for its part
    for (uint32_t i = 0; i < k; i++) {
        const ParPart *p = &P.part[i];
        busy += (double)(p->busy_ns - p->state_ns);
        done += (double)(int64_t)(p->t_done - P.part[0].t_done) / (double)k;
        if (p->lag_ns > off) off = p->lag_ns;
    }
    // The cut moves by the draws that would have made up for the wait or the idle time. A draw of the parts cost a
    // helper b, and this thread would have spent a little less on it; a draw this thread takes over comes off all k
    // parts.
    double b = busy / (double)draws;
    if (b > 0) {
        s->share += 0.4f * (float)((double)off / ((0.8 + 1.0 / (double)k) * b) / (double)(P.part[k - 1].y - P.l));
        // The fewest draws this thread keeps: with several helpers it is the one the others wait for.
        s->share = s->share < 0.05f ? 0.05f : s->share > 0.95f ? 0.95f : s->share;
    }
    // A part whose helper ended after the others gets fewer of the helpers' draws, one that ended before them more.
    float sum = 0;
    for (uint32_t i = 0; i < k; i++) {
        const ParPart *p = &P.part[i];
        double t = (double)(p->busy_ns - p->state_ns), late = (double)(int64_t)(p->t_done - P.part[0].t_done) - done;
        double f = t > 0 ? 1.0 - 0.5 * late / t : 1.0;
        s->w[i] *= (float)(f < 0.5 ? 0.5 : f > 1.5 ? 1.5 : f);
        sum += s->w[i];
    }
    for (uint32_t i = 0; i < k; i++) s->w[i] /= sum;
}

// At a part's first op: the part is taken, and the replay goes on at its end (returned), which is where the next
// part begins; or it is dropped and the replay goes on here.
static const op_hdr *par_join(VkExec *ex, const op_hdr *h) {
    ParSlot *s = P.slot;
    uint32_t i = P.ji;
    ParPart *p = &P.part[i];
    const VkExecFrame *hf = vk_exec_draw_helper_frame((int)i);
    int last = i + 1 == P.k;
    if (last) P.state = PS_END, P.next = P.stop;
    else P.ji = i + 1, P.next = P.part[i + 1].cut;   // PS_JOIN again
    // Straight from the part before, which was taken: this thread's command buffer is new and holds nothing, so
    // there is no pass to end and no part of its own to send first.
    int behind = i && P.part[i - 1].taken && ex->recorded == part_start;
    if (!behind && !vk_spec_part_failed((int)i)) {   // a part that is lost already does not cost the replay thread its open pass
        vk_exec_pass_end(ex);
        vk_exec_barrier(ex);
    }
    uint64_t t_wait = kern_now_ns();
    int why = vk_spec_join((int)i);
    uint64_t wait_ns = kern_now_ns() - t_wait;
    p->out = 0, P.live--;
    // What the helper read while it translated: unchanged since the launch, the end of this thread's pass included.
    if (!why) {
        why = vk_spec_world() != P.world ? VK_SPEC_WORLD : vk_mem_mirror_gen() != P.mirror ? VK_SPEC_MIRROR :
              vk_usnap_gen() != P.usnap ? VK_SPEC_USNAP : !par_same(ex, &p->S) ? VK_SPEC_STATE : VK_SPEC_NONE;
    }
    views_to_fence(&p->H, ex->fence);
    vk_spec_note(why, p->y - p->c, wait_ns, p->busy_ns);
    s->busy_ns += p->busy_ns, s->state_ns += p->state_ns, s->wait_ns += wait_ns;
    if (p->t_done < t_wait) s->early_ns += t_wait - p->t_done;
    p->lag_ns = (int64_t)(p->t_done - t_wait);
    if (!why) P.ntaken++;
    if (last) par_learn();
    if (why) {
        vk_spec_cb_drop((int)i);
        PW[i].n = 0;
        return h;
    }
    if (vk_spec_checking()) {
        // The helper's part is dropped and this thread translates the same draws from the same start: nothing bound
        // on the command buffer, no memo of the state, no barrier to rely on. par_check compares at the end.
        vk_spec_cb_drop((int)i);
        PW[i].n = 0;
        ex->dirty = VK_EXEC_DIRTY_ALL, ex->rt_resolved = 0, ex->barrier_at = ex->cs_tail = ex->cs_barrier_at = -1, ex->game_barrier = 0;
        ex->nfbl = 0, ex->fbl_mask = 0, ex->fb_dirty = 0, ex->fb_fs = NULL;
        vk_exec_draw_rebase(ex);
        P.chk_frame = vk_exec_frame;
        vk_exec_draw_digest_begin(ex);
        par_no_split = 1;
        P.ci = i;
        P.state = PS_CHECK, P.next = p->hend;
        return h;
    }
    // This thread's part if it recorded one, then the helper's, then a new command buffer for what follows.
    if (!behind) ex->cb = vk_sync_split(), vk_mem_wb_tag(++wb_tag_walk), n_parts++;
    vk_sync_split_insert(p->H.cb);
    vk_mem_wb_tag(++wb_tag_walk);
    n_parts++;
    for (int j = 0; j < PW[i].n; j++) {
        vk_texture_gpu_written_late(PW[i].w[j].t.tex);
        if (PW[i].w[j].stamp) tfr_note(&PW[i].w[j].t, PW[i].w[j].stamp);
    }
    PW[i].n = 0;
    vk_dlss_part_taken((int)i);
    for (size_t j = 0; j < sizeof vk_exec_frame / sizeof(uint64_t); j++)
        ((uint64_t *)&vk_exec_frame)[j] += ((const uint64_t *)hf)[j];
    draws_total += hf->draws_seen;   // walk did not see the part's draws (a part holds no dispatch)
    // The replay state after the part is the helper's: everything from the render targets to the bindings. The command
    // buffer is new, the targets are resolved again, and no memo of this thread's translator knows the state.
    uint32_t tex_serial = (ex->tex_serial > p->H.tex_serial ? ex->tex_serial : p->H.tex_serial) + 1;
    uint32_t fs_tex_serial = (ex->fs_tex_serial > p->H.fs_tex_serial ? ex->fs_tex_serial : p->H.fs_tex_serial) + 1;
    uint32_t pipe_serial = (ex->pipe_serial > p->H.pipe_serial ? ex->pipe_serial : p->H.pipe_serial) + 1;
    uint32_t pass_serial = (ex->pass_serial > p->H.pass_serial ? ex->pass_serial : p->H.pass_serial) + 1;
    memcpy((char *)ex + offsetof(VkExec, rt), (const char *)&p->H + offsetof(VkExec, rt),
           offsetof(VkExec, views) - offsetof(VkExec, rt));
    ex->in_pass = 0, ex->dirty = VK_EXEC_DIRTY_ALL, ex->rt_resolved = 0;
    ex->nfbl = 0, ex->fbl_mask = 0, ex->fb_dirty = 0, ex->fb_fs = NULL;
    ex->tex_serial = tex_serial, ex->fs_tex_serial = fs_tex_serial, ex->pipe_serial = pipe_serial, ex->pass_serial = pass_serial;
    vk_exec_draw_rebase(ex);
    split_draws = 0;
    part_start = ex->recorded;
    part_t0 = kern_now_ns();
    p->taken = 1;
    s->taken++;
    // The helper's draws are behind this thread: par_watch looks again from here.
    P.ord = p->y == P.n ? P.n + 1 : p->y;
    P.g = par_gens(), P.e = vk_spec_events();
    return p->hend;
}

// DKB_REPLAY_PAR=check, at the end of a part its helper and this thread translated: the same draws bound and
// recorded the same, and left the same replay state.
static void par_check(VkExec *ex) {
    const ParPart *p = &P.part[P.ci];
    const uint64_t *a, *b;
    vk_exec_pass_end(ex);   // as the helper ends its part (par_job)
    vk_exec_barrier(ex);
    uint32_t na = vk_exec_draw_digest_end(ex, &a), nb = vk_exec_draw_digest_end(&p->H, &b), at = 0;
    const VkExecFrame *f = &vk_exec_frame, *f0 = &P.chk_frame, *hf = vk_exec_draw_helper_frame((int)P.ci);
    static const char *const word[VK_EXEC_DIG_W] = {
        "the image views a draw binds", "the samplers a draw binds", "the image layouts a draw binds",
        "the uniform buffer ranges a draw binds", "the uniform buffers a draw binds",
        "the uniform bytes a translator filled in for a draw", "the storage buffer ranges a draw binds",
        "the storage buffers a draw binds", "the pipeline or the dynamic state of a draw",
        "the vertex or index buffers of a draw", "the commands a draw records"};
    const char *bad = na != nb ? "the number of draws" : NULL;
    for (uint32_t i = 0; !bad && i < na * VK_EXEC_DIG_W; i++)
        if (a[i] != b[i]) bad = word[i % VK_EXEC_DIG_W], at = i / VK_EXEC_DIG_W, P.chk_word[i % VK_EXEC_DIG_W]++;
    if (!bad && !par_same(ex, &p->H)) bad = "the replay state after the part";
    if (!bad && memcmp(&ex->pipe, &p->H.pipe, sizeof ex->pipe)) bad = "the pipeline state after the part";
    if (!bad && (f->draws - f0->draws != hf->draws || f->passes - f0->passes != hf->passes ||
                 f->clears - f0->clears != hf->clears || f->fb_draws - f0->fb_draws != hf->fb_draws ||
                 f->fb_barriers - f0->fb_barriers != hf->fb_barriers || f->fb_restarts - f0->fb_restarts != hf->fb_restarts))
        bad = "the draws, passes, clears or feedback barriers recorded";
    P.chk_parts++;
    if (bad && P.chk_bad++ < 16)
        rt_log("vk_spec: check: helper %u's part of draws %u to %u of a run of %u differs in %s (draw %u of the part; "
               "draws %llu and %llu, passes %llu and %llu)",
               P.ci + 1, p->c, p->y, P.n, bad, at, (unsigned long long)(f->draws - f0->draws),
               (unsigned long long)hf->draws, (unsigned long long)(f->passes - f0->passes),
               (unsigned long long)hf->passes);
    par_no_split = 0;
    if (P.ci + 1 == P.k) P.state = PS_END, P.next = P.stop;
    else P.state = PS_JOIN, P.next = P.part[P.ci + 1].cut;   // par_join set P.ji to that part
}

// At the end of a long run: the ops after the last draw, if this thread walked them.
static void par_end(void) {
    ParSlot *s = P.slot;
    if (s && P.ord == P.n) {
        par_bit(s->gen, P.n, par_gens() != P.g);
        par_bit(s->ev, P.n, vk_spec_events() != P.e);
    }
    P.slot = NULL;
    P.state = PS_SCAN, P.next = P.after;
}

// The replay thread reached P.next. Returns the op to go on at: h, or the end of a part that was taken.
static const op_hdr *par_step(VkExec *ex, const op_hdr *h) {
    switch (P.state) {
    case PS_SCAN: par_scan(ex, h); break;
    case PS_LAUNCH: par_launch(ex); break;
    case PS_JOIN: return par_join(ex, h);
    case PS_CHECK: par_check(ex); break;
    default: par_end(); break;
    }
    return h;
}

// The recording is over: no part is out in a well-formed stream, where the replay thread always reaches the cut.
static void par_close(VkExec *ex) {
    P.next = NULL, P.slot = NULL;
    par_no_split = 0;
    if (!P.live) return;
    vk_spec_fail(VK_SPEC_CANCEL);
    for (int i = 0; i < VK_SPEC_HELPERS; i++) {
        ParPart *p = &P.part[i];
        if (!p->out) continue;
        vk_spec_note(vk_spec_join(i), 0, 0, p->busy_ns);
        p->out = 0;
        views_to_fence(&p->H, ex->fence);
        vk_spec_cb_drop(i);
        PW[i].n = 0;
    }
    P.live = 0;
}

static void par_log(void) {
    static uint64_t since;
    vk_spec_log();
    if (vk_spec_checking())
        rt_log("perf: helper check: %llu parts compared, %llu differ (first in image views %llu, samplers %llu, "
               "image layouts %llu, uniform ranges %llu, uniform buffers %llu, uniform bytes %llu, storage ranges %llu, "
               "storage buffers %llu, pipeline and state %llu, vertex and index buffers %llu, commands %llu)",
               (unsigned long long)P.chk_parts, (unsigned long long)P.chk_bad, (unsigned long long)P.chk_word[0],
               (unsigned long long)P.chk_word[1], (unsigned long long)P.chk_word[2], (unsigned long long)P.chk_word[3],
               (unsigned long long)P.chk_word[4], (unsigned long long)P.chk_word[5], (unsigned long long)P.chk_word[6],
               (unsigned long long)P.chk_word[7], (unsigned long long)P.chk_word[8], (unsigned long long)P.chk_word[9],
               (unsigned long long)P.chk_word[10]);
    for (int i = 0; i < PAR_SLOTS; i++) {
        ParSlot *s = &par_slots[i];
        if (!s->n || s->seen <= since) continue;
        uint32_t ne = 0, ng = 0, e0 = 0, e1 = 0, g0 = 0, g1 = 0;
        for (uint32_t j = 0; j <= s->n; j++) {
            if (par_bit_at(s->ev, j)) e1 = j, e0 = ne++ ? e0 : j;
            if (par_bit_at(s->gen, j)) g1 = j, g0 = ng++ ? g0 : j;
        }
        double t = s->tried ? 1e3 * (double)s->tried : 1;
        char at[64] = "";
        for (uint32_t j = 0, o = 0; s->y && j < s->k && o < sizeof at - 12; j++)
            o += (uint32_t)snprintf(at + o, sizeof at - o, "%s%u", j ? ", " : "", s->c[j]);
        rt_log("perf: helper run of %u draws: parts from draws %s to %u launched after %u, replay share %.2f; %u of %u "
               "taken, helper %.0f us (%.0f on the state before) and %.0f us early, replay waited %.0f us a part; no "
               "part taken in a row %u; helpers cannot hold %u draws (%u to %u), their reads change at %u (%u to %u)",
               s->n, s->y ? at : "none", s->y, s->l, s->share, s->taken, s->tried, (double)s->busy_ns / t,
               (double)s->state_ns / t, (double)s->early_ns / t, (double)s->wait_ns / t, s->fails, ne, e0, e1, ng, g0, g1);
        s->tried = s->taken = 0;
        s->busy_ns = s->state_ns = s->early_ns = s->wait_ns = 0;
    }
    since = P.rec;
}

// ---- parallel passes (DKB_REPLAY_THREADS=N, off by default; docs/parallel-replay.md)
// A render pass whose targets drew at least PAR_MIN_DRAWS draws the last time is recorded in slices. From its first
// direct draw the walk collects the pass's state, bind and draw ops instead of replaying them: it applies the state and
// bind ops to X and starts a slice with a copy of X every PC.slice_size draws (48-1024, shrinking towards the pass's expected end: par_size). A complete slice is published to the
// workers, which replay its ops from its copy into a secondary command buffer while the walk collects on. At the first
// op of another kind (or the end of the submission) the submitting thread records the slices still untaken, waits for
// the others, and the primary executes all of them in order inside the pass, which began with
// VK_RENDERING_CONTENTS_SECONDARY_COMMAND_BUFFERS_BIT; the pass then ends.
// A slice that would end, begin or restart the pass, or record an inline texture command, drops the call and marks a
// hazard: a target set is left unsliced after PAR_BAN_AFTER of those, and at once after a draw that stores over a
// uniform snapshot copy, which makes later bindings depend on the draw order (vk_exec_par_order_hazard).
static int par_collecting(void) { return PC.on; }
void vk_exec_par_hazard(void) { if (!par_hazard) par_hazard = 1; }
void vk_exec_par_order_hazard(void) { if (par_hazard < 2) par_hazard = 2; }
void vk_exec_par_twin_seen(VkExec *ex, uint32_t id) {
    if (!par_mode || ex != &X) return;
    uint64_t sig = par_sig(ex);
    if (sig != par_seen_sig) par_seen.n = 0, par_seen_sig = sig;
    for (int i = 0; i < par_seen.n; i++)
        if (par_seen.id[i] == id) return;
    if (par_seen.n < PAR_TWINS) par_seen.id[par_seen.n++] = id;
}

void vk_exec_par_twin(uint32_t id) {
    for (int i = 0; i < par_ntw && i < PAR_TWINS; i++)
        if (par_tw[i] == id) return;
    if (par_ntw < PAR_TWINS) par_tw[par_ntw++] = id;
    else par_ntw = PAR_TWINS + 1;
}

static void par_done(void *arg) {   // completion thread: the secondaries of a finished submission can be reused
    ParDone *d = arg;
    for (int i = 0; i < d->n; i++) {
        ParPool *pp = d->cb[i].pp;
        plat_mutex_lock(&pp->lock);
        if (pp->nfree == pp->cfree) pp->free = par_grow(pp->free, &pp->cfree, sizeof *pp->free);
        pp->free[pp->nfree++] = d->cb[i].cb;
        plat_mutex_unlock(&pp->lock);
    }
    free(d);
}

static VkCommandBuffer par_secondary(ParPool *pp) {   // on the thread that owns pp
    VkCtx *c = vk_ctx();
    VkCommandBuffer cb = VK_NULL_HANDLE;
    plat_mutex_lock(&pp->lock);
    if (pp->nfree) cb = pp->free[--pp->nfree];
    plat_mutex_unlock(&pp->lock);
    if (cb) {
        vkResetCommandBuffer(cb, 0);
        return cb;
    }
    if (!pp->pool) {
        VkCommandPoolCreateInfo pi = {.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
                                      .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
                                      .queueFamilyIndex = c->gfx_family};
        if (vkCreateCommandPool(c->device, &pi, NULL, &pp->pool) != VK_SUCCESS) rt_fatal("vk: secondary command pool failed");
    }
    VkCommandBufferAllocateInfo ai = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, .commandPool = pp->pool,
                                      .level = VK_COMMAND_BUFFER_LEVEL_SECONDARY, .commandBufferCount = 1};
    if (vkAllocateCommandBuffers(c->device, &ai, &cb) != VK_SUCCESS) rt_fatal("vk: secondary command buffer failed");
    return cb;
}

static void par_pass_take(ParPassSnap *p, const VkExec *ex) {
    p->fence = ex->fence, p->submitted_ticks = ex->submitted_ticks;
    p->in_pass = ex->in_pass, p->rt_resolved = ex->rt_resolved;
    p->render_disabled = ex->render_disabled, p->has_render_cond = ex->has_render_cond;
    memcpy(p->color, ex->color, sizeof p->color);
    p->depth = ex->depth;
    p->pass_w = ex->pass_w, p->pass_h = ex->pass_h, p->pass_layers = ex->pass_layers;
    p->pass_noatt = ex->pass_noatt;
    memcpy(p->pass_color, ex->pass_color, sizeof p->pass_color);
    p->pass_depth = ex->pass_depth, p->pass_stencil = ex->pass_stencil;
    p->pass_ncolor = ex->pass_ncolor, p->pass_samples = ex->pass_samples;
    memcpy(p->fbl_img, ex->fbl_img, sizeof p->fbl_img);
    memcpy(p->fbl_aspect, ex->fbl_aspect, sizeof p->fbl_aspect);
    p->nfbl = ex->nfbl, p->fbl_mask = ex->fbl_mask, p->pass_serial = ex->pass_serial;
}

static void par_pass_load(VkExec *w, const ParPassSnap *p) {
    w->fence = p->fence, w->submitted_ticks = p->submitted_ticks;
    w->in_pass = p->in_pass, w->rt_resolved = p->rt_resolved;
    w->render_disabled = p->render_disabled, w->has_render_cond = p->has_render_cond;
    memcpy(w->color, p->color, sizeof w->color);
    w->depth = p->depth;
    w->pass_w = p->pass_w, w->pass_h = p->pass_h, w->pass_layers = p->pass_layers;
    w->pass_noatt = p->pass_noatt;
    memcpy(w->pass_color, p->pass_color, sizeof w->pass_color);
    w->pass_depth = p->pass_depth, w->pass_stencil = p->pass_stencil;
    w->pass_ncolor = p->pass_ncolor, w->pass_samples = p->pass_samples;
    memcpy(w->fbl_img, p->fbl_img, sizeof w->fbl_img);
    memcpy(w->fbl_aspect, p->fbl_aspect, sizeof w->fbl_aspect);
    w->nfbl = p->nfbl, w->fbl_mask = p->fbl_mask, w->pass_serial = p->pass_serial;
}

#define PAR_SLICE_LOAD(dst, src, dhi, shi) do { \
    uint8_t n_ = (shi), old_ = (dhi); \
    if (n_) memcpy((dst), (src), (size_t)n_ * sizeof (dst)[0]); \
    if (old_ > n_) memset((dst) + n_, 0, (size_t)(old_ - n_) * sizeof (dst)[0]); \
    (dhi) = n_; \
} while (0)

static void par_snap_take(ParSnap *s, const VkExec *ex) {
    s->tex_pool = ex->tex_pool, s->samp_pool = ex->samp_pool;
    s->has_vp = ex->has_vp, s->has_scissor = ex->has_scissor;
    s->scissor = ex->scissor;
    memcpy(s->depth_range, ex->depth_range, sizeof s->depth_range);
    s->point_size = ex->point_size;
    memcpy(s->blend_color, ex->blend_color, sizeof s->blend_color);
    memcpy(s->st_vmask, ex->st_vmask, sizeof s->st_vmask);
    memcpy(s->st_wmask, ex->st_wmask, sizeof s->st_wmask);
    memcpy(s->st_ref, ex->st_ref, sizeof s->st_ref);
    s->poly_offset = ex->poly_offset;
    s->prim_restart = ex->prim_restart;
    s->pipe = ex->pipe;
    s->prog = ex->prog, s->prog_stages = ex->prog_stages;
    s->push_set0 = ex->push_set[0][0];
    if (s->push_set0) memcpy(s->push0, ex->push[0][0], sizeof s->push0);
    s->vp_hi = ex->vp_hi;
    if (s->vp_hi) memcpy(s->vp, ex->vp, (size_t)s->vp_hi * sizeof s->vp[0]);
    s->vbuf_hi = ex->vbuf_hi;
    if (s->vbuf_hi) memcpy(s->vbuf, ex->vbuf, (size_t)s->vbuf_hi * sizeof s->vbuf[0]);
    for (int st = 0; st < 3; st++) {
        s->ubo_hi[st] = ex->ubo_hi[st];
        if (s->ubo_hi[st]) memcpy(s->ubo[st], ex->ubo[st], (size_t)s->ubo_hi[st] * sizeof s->ubo[0][0]);
        s->ssbo_hi[st] = ex->ssbo_hi[st];
        if (s->ssbo_hi[st]) memcpy(s->ssbo[st], ex->ssbo[st], (size_t)s->ssbo_hi[st] * sizeof s->ssbo[0][0]);
        s->tex_hi[st] = ex->tex_hi[st];
        if (s->tex_hi[st]) memcpy(s->tex[st], ex->tex[st], (size_t)s->tex_hi[st] * sizeof s->tex[0][0]);
        s->samp_hi[st] = ex->samp_hi[st];
        if (s->samp_hi[st]) memcpy(s->samp[st], ex->samp[st], (size_t)s->samp_hi[st] * sizeof s->samp[0][0]);
        s->img_hi[st] = ex->img_hi[st];
        if (s->img_hi[st]) memcpy(s->img[st], ex->img[st], (size_t)s->img_hi[st] * sizeof s->img[0][0]);
    }
}

static void par_snap_load(VkExec *w, const ParSnap *s) {
    w->tex_pool = s->tex_pool, w->samp_pool = s->samp_pool;
    w->has_vp = s->has_vp, w->has_scissor = s->has_scissor;
    w->scissor = s->scissor;
    memcpy(w->depth_range, s->depth_range, sizeof w->depth_range);
    w->point_size = s->point_size;
    memcpy(w->blend_color, s->blend_color, sizeof w->blend_color);
    memcpy(w->st_vmask, s->st_vmask, sizeof w->st_vmask);
    memcpy(w->st_wmask, s->st_wmask, sizeof w->st_wmask);
    memcpy(w->st_ref, s->st_ref, sizeof w->st_ref);
    w->poly_offset = s->poly_offset;
    w->prim_restart = s->prim_restart;
    w->pipe = s->pipe;
    w->prog = s->prog, w->prog_stages = s->prog_stages;
    w->push_set[0][0] = s->push_set0;
    if (s->push_set0) memcpy(w->push[0][0], s->push0, sizeof s->push0);
    PAR_SLICE_LOAD(w->vp, s->vp, w->vp_hi, s->vp_hi);
    PAR_SLICE_LOAD(w->vbuf, s->vbuf, w->vbuf_hi, s->vbuf_hi);
    for (int st = 0; st < 3; st++) {
        PAR_SLICE_LOAD(w->ubo[st], s->ubo[st], w->ubo_hi[st], s->ubo_hi[st]);
        PAR_SLICE_LOAD(w->ssbo[st], s->ssbo[st], w->ssbo_hi[st], s->ssbo_hi[st]);
        PAR_SLICE_LOAD(w->tex[st], s->tex[st], w->tex_hi[st], s->tex_hi[st]);
        PAR_SLICE_LOAD(w->samp[st], s->samp[st], w->samp_hi[st], s->samp_hi[st]);
        PAR_SLICE_LOAD(w->img[st], s->img[st], w->img_hi[st], s->img_hi[st]);
    }
}

// Inherits the open pass: its attachment formats as vkCmdBeginRendering saw them (a slot without a view: UNDEFINED).
static void par_begin_secondary(const ParPassSnap *ex, VkCommandBuffer cb, int oq, VkQueryControlFlags oq_flags) {
    VkFormat color[8];
    for (uint32_t i = 0; i < ex->pass_ncolor && i < 8; i++) color[i] = ex->color[i].image ? ex->pass_color[i] : VK_FORMAT_UNDEFINED;
    const VkExecTarget *d = &ex->depth;
    VkCommandBufferInheritanceRenderingInfo ir = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_INHERITANCE_RENDERING_INFO,
        .colorAttachmentCount = ex->pass_ncolor, .pColorAttachmentFormats = color,
        .depthAttachmentFormat = d->image && (d->aspect & VK_IMAGE_ASPECT_DEPTH_BIT) ? ex->pass_depth : VK_FORMAT_UNDEFINED,
        .stencilAttachmentFormat = d->image && (d->aspect & VK_IMAGE_ASPECT_STENCIL_BIT) ? ex->pass_stencil : VK_FORMAT_UNDEFINED,
        .rasterizationSamples = (VkSampleCountFlagBits)(ex->pass_samples ? ex->pass_samples : 1)};
    VkCommandBufferInheritanceInfo ii = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_INHERITANCE_INFO, .pNext = &ir,
                                         .occlusionQueryEnable = oq ? VK_TRUE : VK_FALSE,
                                         .queryFlags = oq ? oq_flags : 0};
    VkCommandBufferBeginInfo bi = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
                                   .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT |
                                            VK_COMMAND_BUFFER_USAGE_RENDER_PASS_CONTINUE_BIT,
                                   .pInheritanceInfo = &ii};
    if (vkBeginCommandBuffer(cb, &bi) != VK_SUCCESS) rt_fatal("vk: secondary command buffer begin failed");
}

static void resolve_rt(VkExec *ex);
static void par_publish(void);
static int par_size(void);
static void par_start_workers(void);
static void par_wake_workers(void);
static int par_nworkers;

// At a draw outside a pass: 1 when the pass it opens is sliced (the pass is then open, with secondary contents).
// DKB_REPLAY_THREADS (0: off), read once. Unset, it is 6 when the process may run on 12 or more logical processors, 4
// on 6 to 11, 3 on 4 and 5 and 0 below that. On 6 and 4 (a Ryzen 7 5700X held to its first 6 or 4 logical processors,
// RTX 5060 Ti, the layer -200 recording at 1920x1080, 60 fps limit), 3 threads cut the first minute's frames over 50 ms
// from 155 to 169 to 15 to 17 (6) and from 148 to 203 to 47 (4), at 43 against 40 fps and 41 against 38; 2 threads
// gave nothing and 4 on 6 matched 3 there. In the 1.0.0 tutorial cave (same machine and settings, three runs each,
// interleaved) 4 threads on 6 held 58.6 to 58.8 fps against 55.7 to 56.3 with 3, so 6 and 7 take 4; on 4, 4 threads
// gave 49.8 against 49.3, within the spread, and 0, 1 and 2 gave 37.6, 37.7 and 46.2, so 4 and 5 keep 3. Above that: in the layer -101 scene (RTX 5060 Ti, 1920x1080, 60 fps limit) 4 threads gave 57.0 and
// 57.2 fps and 63 to 77 frames over 25 ms a minute, against 52.7 and 53.6 fps and 177 to 226 frames without
// (docs/dkb-lowend.md). On 16 (Ryzen 7 9800X3D, RTX 5090) the Hilltop Layer of Surf Hills (3.2.0, 28,500 draws a frame)
// replayed in 12.4 ms a frame with 6 against 14.9 with 4 (45 to 47 fps against 42), the route's Lake Level in 5.9 to 6.0
// against 6.5 to 7.0, and 8 threads gave no more than 6.
// AMD's proprietary driver takes the same rule. It was left out while sliced passes had been measured on NVIDIA only
// and the driver lost the device with the recorder thread (vk_rec.c rec_begin, off there by default since). On a Ryzen
// 7 7700 (16) with an RX 9070 XT (Windows, driver 26.10 and 26.11) sliced passes ran over many sessions of free play
// and the Hilltop hills with 5 to 8 threads, without device loss or glitch. In the hills (3.2.0, about 24,000 to 27,000
// draws a frame), 5 threads replayed a frame about 2% slower than 6 to 8, which were even within the runs' spread, and
// 6 had the deepest drops (worst 60-frame windows 42 to 46 fps against 50 to 54 with 7 or 8). Players then ran other
// discrete cards on the same driver without device loss: an RX 7900 XTX with 4 threads (41 to 54.5 fps at 4K, issue
// #141), an RX 6650 XT with 4 (58.9 fps over 33 minutes, #141) and an RX 7800 XT with 8 (30 to 45 minutes, a steady 60
// in Sublayer 200, #418). So every discrete AMD GPU on the proprietary driver takes the default (vk_caps.amd_slices).
// Integrated AMD GPUs stay at 0: a Radeon 610M (issue #84) and a Radeon 890M in a ROG Xbox Ally X (Adrenalin 26.10.1,
// issue #155) lost the device with them. Discrete GPUs on RADV take the default too: set by hand, an RX 6800 XT
// (Mesa 26.3.1) went from 67.0 to 77.5 fps with 4 threads (#479), an RX 9070 XT (Mesa, 3.2.0 Hilltop Layer) from 30 to
// 39 fps with 4 (#570), and an RX 7900 XTX (Mesa 26.2.7) ran the #577 tests with 4, all without device loss. AMDVLK
// and integrated GPUs on any driver (the Steam Deck among them) stay at 0.
static int par_threads(void) {
    if (par_mode < 0) {
        const char *e = cfg_get("DKB_REPLAY_THREADS");
        uint32_t cpus = plat_cpu_usable();
        par_mode = e && *e ? atoi(e) : vk_caps.amd && !vk_caps.amd_slices ? 0 : cpus >= 12 ? 6 : cpus >= 6 ? 4 : cpus >= 4 ? 3 : 0;
        if (par_mode < 0) par_mode = 0;
        if (par_mode) rt_log("vk: passes of %d or more draws are recorded in slices of up to %d draws into secondary command buffers "
                             "(DKB_REPLAY_THREADS=%d%s: recorded by that many threads)", PAR_MIN_DRAWS, PAR_SLICE_DRAWS, par_mode,
                             e && *e ? "" : ", the default");
    }
    return par_mode;
}

static int par_start(VkExec *ex) {
    par_threads();
    // An open pass (a clear opened it) can still be sliced: it is ended and opened again below. One look per pass.
    // Disabled rendering does not matter: the slices skip their draws as the walk would.
    if (!par_mode || ex != &X || (ex->in_pass && pass_tried)) return 0;
    par_settle_ready(ex);
    pass_tried = 1, pass_why = PAR_WHY_NONE;
    // DLSS is not a reason to stay unsliced: the collection notes the scene from the collected draws on this thread
    // (par_take), and the slices only read the jitter.
    if (vk_dump_armed) {   // the dump follows draws one by one, on one thread
        static int told;
        if (!told++) rt_log("vk: DKB_DUMP is armed: passes are not sliced while it dumps");
        return pass_why = PAR_WHY_DUMP, 0;
    }
    resolve_rt(ex);
    if (ex->skip_shadow) return pass_why = PAR_WHY_NOATT, 0;   // a pass left out is not sliced
    uint64_t sig = par_sig(ex);
    ParHist *e = par_find(sig, 0);
    if (!e) return pass_why = PAR_WHY_NEW, par_no[0]++, 0;
    if (e->draws < PAR_MIN_DRAWS) return pass_why = PAR_WHY_SMALL, par_no[0]++, 0;
    if (e->banned >= PAR_BAN_AFTER) return pass_why = PAR_WHY_BANNED, par_no[1]++, 0;
    if (ex->pass_noatt) return pass_why = PAR_WHY_NOATT, par_no[2]++, 0;
    // Before the restart below: a device that cannot inherit queries must not lose the open pass for nothing.
    if (!vk_exec_oq_sliceable()) return pass_why = PAR_WHY_QUERY, pass_tried = 1, par_skipped_oq++, 0;
    if (ex->in_pass) {
        par_restart = 1;
        vk_exec_pass_end(ex);
        par_restart = 0;
        par_restarts++;
    }
    // The depth twins this target set's slices needed before: copied now, outside the pass, since a slice cannot end
    // the pass to copy them (vk_exec_draw.c twin_prepare). The pass's slices read them from its snapshot below. An id
    // whose texture no longer needs a twin is dropped. One that still does stays while the set samples it or not: up
    // to PAR_TWINS are copied for every sliced pass of the set, and a set past that many misses the others until it is
    // left unsliced. If the pass does not open below (queries, no pass), the copies were made for nothing, which only
    // costs their time.
    uint32_t gone = 0;
    int twins = e->ntwin ? vk_exec_draw_twins_copy(ex, e->twin, e->ntwin, &gone) : 0;
    if (gone) {
        int k = 0;
        for (int i = 0; i < e->ntwin; i++)
            if (!(gone >> i & 1)) e->twin[k++] = e->twin[i];
        e->ntwin = (uint8_t)k;
    }
    ParTwins known = {e->ntwin};
    memcpy(known.id, e->twin, sizeof known.id);
    VkQueryControlFlags qf = 0;
    int qopen = 0, q = vk_exec_oq_begin_outside(ex, &qf, &qopen);
    if (q < 0) return pass_why = PAR_WHY_QUERY, pass_tried = 1, par_skipped_oq++, 0;
    pass_secondary = 1;
    vk_exec_pass_begin(ex);
    pass_secondary = 0;
    pass_tried = 1;
    if (!ex->in_pass) return pass_why = PAR_WHY_NOPASS, par_no[4]++, vk_exec_oq_pass_ended(ex), 0;
    PC.oq = qopen, PC.oq_flags = qf;
    if (!PC.ops) {
        PC.ops = malloc(sizeof *PC.ops * PAR_MAX_OPS), PC.snap = malloc(sizeof *PC.snap * PAR_MAX_SLICES);
        if (!PC.ops || !PC.snap) rt_fatal("vk: out of memory");
    }
    if (par_mode > 1 && par_nworkers < par_mode - 1) {
        uint64_t ph = perf_ph_begin_cpu();   // DKB_TRACE=perf: a part of the replay (perf.c ph_frame)
        par_start_workers();
        perf_ph_end(PERF_PH_SLICE_START, ph);
    }
    par_room(ex);
    PC.s0 = PC.nslices;
    PC.upd = (int)(par_pass_seq++ % VK_EXEC_UPD_SNAPS);
    par_pass_take(&par_pass[PC.upd], ex);
    par_usd[PC.upd] = vk_usnap_drops();   // the uniform copies as of the pass's start (vk_usnap_view)
    par_ttb[PC.upd] = vk_texture_takebacks();   // non-waiting render-target takebacks before this pass (vk_texture_view)
    vk_dlss_jitter_take(ex->depth.image, &par_jit[PC.upd]);   // its draws' jitter, before the evaluation moves it
    vk_exec_draw_slices_begin(par_nworkers + 1, PC.upd);   // the pass's slices read the inline uniform updates noted so far
    vk_exec_draw_twins_snap(ex, PC.upd, twins);            // and the depth twins copied above
    uint32_t *x = par_expect(par_piece_key(sig, 0), 0);
    PC.expect = (int)(x && *x ? *x : e->draws);
    PC.on = 1, PC.sig = sig, PC.draws = 0, PC.twin = known;
    PC.dlss_done = 0, PC.inline_binds = (uint8_t)vk_exec_draw_inline_ok(ex);
    PC.slice_size = PC.slice_draws = par_size();   // the first draw starts a slice
    par_t0 = kern_now_ns();
    par_wake_workers();   // they spin while the pass is collected
    return 1;
}

static void par_op(VkExec *ex, uint32_t op, const void *a) {   // replay of one collected op
    switch (op) {
    case OP_VIEWPORTS: case OP_SCISSOR: case OP_DEPTH_RANGE: case OP_STENCIL: case OP_POLY_OFFSET:
    case OP_BLEND_COLOR: case OP_DEPTH_CLAMP: case OP_RASTER_DISCARD: case OP_PRIM_RESTART:
    case OP_COPY_STRIDE: case OP_SET_TEX_POOL: case OP_SET_SAMP_POOL:
        state_op(ex, op, a);
        break;
    default: vk_exec_op_draw(ex, op, a); break;
    }
}

// The op h while collecting: 1 when it was taken (state and bind ops applied to ex, draws only kept), 0 when it ends
// the collection.
// The size of the slice that starts now: a share of the draws the pass has left by its expected count, so the slices
// shrink towards the end and the last one, which the submitting thread records after the collection while the workers
// finish theirs, is short. With slices of a third of the pass per thread, the submitting thread recorded the last slice
// of each of the busy area's 13 sliced passes a frame, 4.6 ms a frame, and waited 1.4 ms more for the workers.
static int par_size(void) {
    if (par_mode <= 1) return PAR_SLICE_DRAWS;
    int size = (PC.expect - PC.draws) / par_mode;
    return size < PAR_SLICE_MIN ? PAR_SLICE_MIN : size > PAR_SLICE_DRAWS ? PAR_SLICE_DRAWS : size;
}

// DKB_PAR_INDIRECT (on by default): indexed indirect draws are collected into slices like the others. 0: the first
// one ends the collection, and the rest of its pass is recorded on the replay thread, as before; ab alternates the two
// with the A/B blocks. Read on the replay thread only (par_take).
static int par_indirect(void) {
    static int mode = -1;
    if (mode < 0) mode = rt_knob("PAR_INDIRECT", "1");
    return RT_KNOB_ON(mode);
}

// Inline bind handler during slice collection (par_take): avoids cross-TU vk_exec_op_draw calls on the collecting walk.
// Out-of-range binds fall back to vk_exec_op_draw so its one-shot warnings run unchanged; ex->tex_serial, bind_gen and
// ssbo_serial are bumped once when collection ends (par_flush).
static inline void par_bind_op(VkExec *ex, uint32_t op, const void *a) {
    switch (op) {
    case OP_BIND_PROGRAM: {
        const p_bind_program *b = a;
        ex->prog = b->prog, ex->prog_stages = b->stages;
        return;
    }
    case OP_BIND_STATE: {
        const p_bind_state *b = a;
        blend_st bs;
        switch (b->kind) {
        case 0:
            memcpy(&bs, b->bytes, sizeof bs);
            if (bs.target < 8) ex->pipe.blend[bs.target] = bs;
            return;
        case 1: memcpy(&ex->pipe.color, b->bytes, sizeof ex->pipe.color); return;
        case 2: memcpy(&ex->pipe.chmask, b->bytes, sizeof ex->pipe.chmask); return;
        case 3: memcpy(&ex->pipe.ms, b->bytes, sizeof ex->pipe.ms); return;
        case 4: memcpy(&ex->pipe.poly, b->bytes, sizeof ex->pipe.poly); return;
        case 5: memcpy(&ex->pipe.ds, b->bytes, sizeof ex->pipe.ds); return;
        case 6: memcpy(&ex->point_size, b->bytes, sizeof ex->point_size); return;
        case 7: memcpy(&ex->pipe.alpha_ref, b->bytes, sizeof ex->pipe.alpha_ref); return;
        }
        return;
    }
    case OP_BIND_VATTR: {
        const p_bind_vattr *b = a;
        if (b->first < 0 || b->n < 0 || b->first + b->n > 16) return;
        memset(ex->pipe.vattr, 0, sizeof ex->pipe.vattr);
        memcpy(&ex->pipe.vattr[b->first], b->st, sizeof(uint32_t) * (size_t)b->n);
        return;
    }
    case OP_BIND_VSTREAM: {
        const p_bind_vstream *b = a;
        if (b->first < 0 || b->n < 0 || b->first + b->n > 16) return;
        memset(ex->pipe.vstream, 0, sizeof ex->pipe.vstream);
        memcpy(&ex->pipe.vstream[b->first], b->st, sizeof(vs_st) * (size_t)b->n);
        return;
    }
    case OP_BIND_VBUF: {
        const p_bind_vbuf *b = a;
        if (b->first < 0 || b->n < 0 || b->first + b->n > 16) return;
        memcpy(&ex->vbuf[b->first], b->r, sizeof(NVNbufferRange) * (size_t)b->n);
        if (b->first + b->n > ex->vbuf_hi) ex->vbuf_hi = (uint8_t)(b->first + b->n);
        return;
    }
    case OP_BIND_UBO: {
        const p_bind_buf *b = a;
        if (b->stage >= 0 && b->stage < 6 && b->index >= 0 && b->index < 18) {
            ex->ubo[b->stage][b->index] = *b;
            if (b->stage < 3 && b->index + 1 > ex->ubo_hi[b->stage]) ex->ubo_hi[b->stage] = (uint8_t)(b->index + 1);
        }
        return;
    }
    case OP_BIND_SSBO: {
        const p_bind_buf *b = a;
        if (b->stage >= 0 && b->stage < 6 && b->index >= 0 && b->index < 16) {
            ex->ssbo[b->stage][b->index] = *b;
            if (b->stage < 3 && b->index + 1 > ex->ssbo_hi[b->stage]) ex->ssbo_hi[b->stage] = (uint8_t)(b->index + 1);
            return;
        }
        break;
    }
    case OP_BIND_TEX: {
        const p_bind_handles *b = a;
        if (b->stage >= 0 && b->stage < 6 && b->first >= 0 && b->n >= 0 && b->n <= 32 && b->first + b->n <= 128) {
            memcpy(&ex->tex[b->stage][b->first], b->h, sizeof(uint64_t) * (size_t)b->n);
            if (b->stage < 3 && b->first + b->n > ex->tex_hi[b->stage]) ex->tex_hi[b->stage] = (uint8_t)(b->first + b->n);
            return;
        }
        break;
    }
    case OP_BIND_SAMP: {
        const p_bind_handles *b = a;
        if (b->stage >= 0 && b->stage < 6 && b->first >= 0 && b->n >= 0 && b->n <= 32 && b->first + b->n <= 128) {
            memcpy(&ex->samp[b->stage][b->first], b->h, sizeof(uint64_t) * (size_t)b->n);
            if (b->stage < 3 && b->first + b->n > ex->samp_hi[b->stage]) ex->samp_hi[b->stage] = (uint8_t)(b->first + b->n);
            return;
        }
        break;
    }
    case OP_BIND_IMG: {
        const p_bind_handles *b = a;
        if (b->stage >= 0 && b->stage < 6 && b->first >= 0 && b->n >= 0 && b->n <= 32 && b->first + b->n <= 32) {
            memcpy(&ex->img[b->stage][b->first], b->h, sizeof(uint64_t) * (size_t)b->n);
            if (b->stage < 3 && b->first + b->n > ex->img_hi[b->stage]) ex->img_hi[b->stage] = (uint8_t)(b->first + b->n);
            return;
        }
        break;
    }
    case OP_PUSH_CONST: {
        const p_push_const *p = a;
        if (p->table >= 0 && p->table < NVN2_ROOT_TABLES && (p->compute || p->table == 0)) {
            int k = p->compute != 0, w0 = p->offset / 4, n = p->bytes / 4;
            memcpy(&ex->push[k][p->table][w0], p->w, 4 * (size_t)n);
            ex->push_set[k][p->table] |= (n >= 64 ? ~0ull : ((1ull << n) - 1)) << w0;
            return;
        }
        break;
    }
    }
    vk_exec_op_draw(ex, op, a);
}

static int par_take(VkExec *ex, const op_hdr *h, const void *a) {
    // A dump armed during the collection ends it: the dump follows draws one by one, on this thread.
    if (PC.nops == PAR_MAX_OPS || vk_dump_armed) return 0;
    switch (h->op) {
    case OP_SET_RT:
        return !memcmp(&ex->rt, a, sizeof ex->rt);   // the same targets again: the pass goes on
    case OP_WAIT_SYNC:
        return 1;                                     // waited for before the replay (walk)
    case OP_VIEWPORTS: case OP_SCISSOR: case OP_DEPTH_RANGE: case OP_STENCIL: case OP_POLY_OFFSET:
    case OP_BLEND_COLOR: case OP_DEPTH_CLAMP: case OP_RASTER_DISCARD: case OP_PRIM_RESTART:
    case OP_COPY_STRIDE: case OP_SET_TEX_POOL: case OP_SET_SAMP_POOL:
        state_op(ex, h->op, a);
        break;
    case OP_BIND_PROGRAM: case OP_BIND_STATE: case OP_BIND_VATTR: case OP_BIND_VSTREAM: case OP_BIND_VBUF:
    case OP_BIND_UBO: case OP_BIND_SSBO: case OP_BIND_TEX: case OP_BIND_SAMP: case OP_BIND_IMG: case OP_PUSH_CONST:
        if (PC.inline_binds) par_bind_op(ex, h->op, a);
        else vk_exec_op_draw(ex, h->op, a);   // binds only change ex
        break;
    // Indirect draws too: the GPU reads their arguments when the secondaries run, in the pass's order, as it would from
    // the primary. A dispatch or copy that wrote them came before the pass, whose opening on the primary records a full
    // barrier (vk_exec_pass_begin, barrier_to); a barrier inside the pass ends the collection. Before they were taken,
    // the first one ended the collection and the rest of its pass was recorded on this thread: in Canyon Layer about
    // 1,900 draws a frame, 92% of them indirect, at 2.1 us each (DKB_DRAW_PROFILE, 6 threads). DKB_PAR_INDIRECT=0
    // (par_indirect) brings that back.
    case OP_DRAW: case OP_DRAW_IDX: case OP_DRAW_IDX_IND:
        if (h->op == OP_DRAW_IDX_IND && !par_indirect()) return 0;
        if (PC.slice_draws >= PC.slice_size && PC.nslices < PAR_MAX_SLICES) {
            // A new slice starts at this draw, from ex as it is now; the one before is complete and goes to the workers.
            if (PC.nslices > PC.s0) par_publish();
            int i = PC.nslices++;
            par_snap_take(&PC.snap[i], ex);
            PC.start[i] = PC.nops;
            PC.soq[i] = (uint8_t)PC.oq, PC.soqf[i] = PC.oq_flags, PC.supd[i] = (uint8_t)PC.upd;
            PC.snote[i] = (uint8_t)vk_sync_noting();
            PC.stag[i] = wb_tag_walk;
            pss0[i] = (uint16_t)PC.s0;
            __atomic_store_n(&pdone[i], 0, __ATOMIC_RELAXED);
            PC.slice_draws = 0;
            PC.slice_size = par_size();
        }
        PC.slice_draws++, PC.draws++;
        vk_exec_frame.draws_seen++;
        // DLSS takes the scene's depth and camera from the first scene draw of a pass, in draw order. The slices are
        // recorded at once, so the collection notes it here from ex, which has the draw's targets and binds: a draw
        // the slice later skips (a pipeline still building) may note it, with the same targets and camera.
        if (!PC.dlss_done && ex->depth.image && vk_temporal_wanted())
            PC.dlss_done = (uint8_t)vk_dlss_scene_draw(ex);
        // DKB_OBJMV notes the slices' draws here, in draw order
        if (__builtin_expect(vk_objmv_on, 0)) vk_objmv_draw(ex, h->op, a);
        break;
    default:
        return 0;
    }
    PC.ops[PC.nops++] = h;
    return 1;
}

// What recording one slice left: its command buffer, and what the primary's state takes from the slice's copy.
typedef struct {
    ParCb cb;
    uint32_t fb_dirty;
    int recorded, hazard;
    ViewEnt *views;      // views the slice made (freed with the submission)
    int nviews;
    VkSyncNote *note;    // what the slice drew, for DKB_PERF_SLOW_GPU_MS (par_notes), NULL when its part is untimed
    int ntw;             // the texture ids its draws needed a depth twin of that the pass had none of (par_tw)
    uint32_t tw[PAR_TWINS];
} ParOut;

static ParOut par_out[PAR_MAX_SLICES];

// Records slice i into a secondary command buffer of pp, from the slice's copy of the replay state, into w.
static void par_rec_note(int worker, int i, uint64_t ns) {   // DKB_TRACE=perf: who recorded slice i, and how long
    int end = PC.end[i], draws = 0;
    for (int k = PC.start[i]; k < end; k++) draws += par_run_op(PC.ops[k]->op) == 2;
    plat_add64(&par_rec[worker][0], 1), plat_add64(&par_rec[worker][1], draws), plat_add64(&par_rec[worker][2], (int64_t)ns);
    // Slices that took over 1 ms, and the longest with its draws: a slice of a few hundred draws that takes milliseconds
    // stalled (a lock another thread held, a driver call, the thread descheduled), and the pass end waits for it.
    if (ns > 1000000) {
        plat_add64(&par_slow[worker], 1);
        int64_t m = __atomic_load_n(&par_slow_ns, __ATOMIC_RELAXED);
        while ((int64_t)ns > m && !__atomic_compare_exchange_n(&par_slow_ns, &m, (int64_t)ns, 0, __ATOMIC_RELAXED, __ATOMIC_RELAXED)) {}
        if ((int64_t)ns >= m) __atomic_store_n(&par_slow_draws, draws, __ATOMIC_RELAXED);
    }
}

static void par_record(int i, ParPool *pp, VkExec *w, struct DrawCtx *dc) {
    VkCommandBuffer cb = par_secondary(pp);
    const ParPassSnap *ps = &par_pass[PC.supd[i]];
    par_begin_secondary(ps, cb, PC.soq[i], PC.soqf[i]);
    par_pass_load(w, ps);
    par_snap_load(w, &PC.snap[i]);
    w->draw = dc;   // this thread's slice context: vk_exec_op_draw takes the helpers' copy of the translator
    w->cb = cb, w->recorded = 0, w->dirty = VK_EXEC_DIRTY_ALL;
    // Feedback targets: what earlier slices wrote is not known here, so every attachment counts as written and the
    // slice's first draw that samples one records its by-region barrier (vk_exec_draw.c feedback_barrier).
    w->fb_dirty = 0x1ff;
    w->views = NULL, w->nviews = 0, w->cap_views = 0;   // the slice's own; merged into the primary's after
    w->barrier_at = w->cs_tail = w->cs_barrier_at = -1, w->game_barrier = 0;
    w->fb_fs = NULL, w->fb_serial = w->fb_pass = w->fb_sampled = 0, w->tex_serial = 0, w->fs_tex_serial = 0, w->pipe_serial = 0;
    vk_exec_draw_rebase(w);   // the context's memos and bindings were made from another slice's copy of the state
    vk_exec_draw_slice_view(dc, PC.supd[i]);
    vk_usnap_view(par_usd[PC.supd[i]] + 1);   // the drops made before the pass began
    vk_texture_view(par_ttb[PC.supd[i]] + 1);   // hide non-waiting takebacks made after the pass began
    vk_dlss_jitter_view(&par_jit[PC.supd[i]]);   // the jitter as of the pass's start (vk_dlss.c vk_dlss_jitter_take)
    par_slice = 1, par_hazard = 0, par_ntw = 0;
    VkSyncNote *note = vk_sync_slice_note_begin(PC.snote[i]);   // not the part's note, which the replay keeps writing
    vk_mem_count_quiet(1), vk_usnap_quiet(1);
    uint32_t tag = vk_mem_wb_tag(PC.stag[i]);
    int merge = vk_exec_draw_merge_on();   // DKB_DRAW_MERGE: runs of draws that differ only in c4 go as instances
    const op_hdr **const ops = PC.ops;
    for (int k = PC.start[i], end = PC.end[i]; k < end; k++) {
        if (k + 4 < end) __builtin_prefetch(ops[k + 4], 0, 0);
        int draws, used = merge && ops[k]->op == OP_DRAW_IDX ? vk_exec_draw_merge(w, ops + k, end - k, &draws) : 0;
        if (used) k += used - 1;   // the collection counted the run's draws (par_take)
        else par_op(w, ops[k]->op, nvn_op_payload(ops[k]));
    }
    vk_mem_wb_tag(tag);
    par_slice = 0;
    vk_sync_slice_note_end();
    vk_mem_count_quiet(0), vk_usnap_quiet(0), vk_usnap_view(0), vk_texture_view(0);
    vk_dlss_jitter_view(NULL);
    if (vkEndCommandBuffer(cb) != VK_SUCCESS) rt_fatal("vk: secondary command buffer end failed");
    par_out[i] = (ParOut){{pp, cb}, w->fb_dirty, w->recorded, par_hazard, w->views, w->nviews, note, par_ntw};
    memcpy(par_out[i].tw, par_tw, sizeof par_tw);
}

// ---- workers (DKB_REPLAY_THREADS=N: N-1 of them; the submitting thread records slices too)
#define PAR_MAX_WORKERS 15
typedef struct {
    PlatThread *t;
    int k;               // its slice context (vk_exec_draw_slice_ctx): 1 + its number; the submitting thread's is 0
    ParPool pp;
    VkExec w;
} ParWorker;
static ParWorker *par_workers[PAR_MAX_WORKERS];
static int par_nworkers;
// The slices of the pass being collected, under pw_lock: published (complete, their ops fixed), taken and recorded.
// The walk publishes a slice when the next one starts, so the workers record while it still collects.
static PlatMutex pw_lock = PLAT_MUTEX_INIT;
static PlatCond pw_go, pw_idle;
static int pw_conds;
static int pw_pub, pw_next, pw_done;
// A collection is under way (par_start to the end of par_flush): idle workers spin instead of sleeping on pw_go. A
// profile on six threads had the workers asleep 83% of the time: a pass is collected in about 0.1 ms, quicker than a
// sleeping thread wakes up, so the submitting thread had taken most slices itself by the time they ran.
static volatile int pw_active;
static ParPool par_main_pool;
static VkExec par_main_w;

static void par_publish(void) {   // the last slice made is complete
    plat_mutex_lock(&pw_lock);
    PC.end[PC.nslices - 1] = PC.nops;
    __atomic_store_n(&pw_pub, PC.nslices, __ATOMIC_RELEASE);
    if (par_nworkers && !__atomic_load_n(&pw_active, __ATOMIC_RELAXED)) plat_cond_broadcast(&pw_go);
    plat_mutex_unlock(&pw_lock);
}

static void par_wake_workers(void) {
    if (!par_nworkers) return;
    plat_mutex_lock(&pw_lock);
    __atomic_store_n(&pw_active, 1, __ATOMIC_RELEASE);
    plat_cond_broadcast(&pw_go);
    plat_mutex_unlock(&pw_lock);
}

static int par_ready(int i) { return pss0[i] <= pw_prefix; }   // pw_lock

static void par_slice_done(int i) {   // pw_lock
    __atomic_store_n(&pdone[i], 1, __ATOMIC_RELEASE);
    pw_done++;
    while (pw_prefix < pw_next && pdone[pw_prefix]) pw_prefix++;
    plat_cond_broadcast(&pw_idle);   // the walk waits for slices (par_wait_range, vk_exec_held_wait), workers for a pass
}

static void par_worker(void *arg) {
    ParWorker *pw = arg;
    struct DrawCtx *dc = vk_exec_draw_slice_ctx(pw->k);
    plat_mutex_lock(&pw_lock);
    for (;;) {
        while (pw_next >= pw_pub || !par_ready(pw_next)) {
            if (pw_next < pw_pub) {   // an earlier pass's slices are still being recorded
                plat_cond_wait(&pw_idle, &pw_lock);
                continue;
            }
            if (!__atomic_load_n(&pw_active, __ATOMIC_ACQUIRE)) {
                plat_cond_wait(&pw_go, &pw_lock);
                continue;
            }
            plat_mutex_unlock(&pw_lock);
            while (__atomic_load_n(&pw_active, __ATOMIC_ACQUIRE) &&
                   __atomic_load_n(&pw_next, __ATOMIC_RELAXED) >= __atomic_load_n(&pw_pub, __ATOMIC_RELAXED))
                plat_pause();
            plat_mutex_lock(&pw_lock);
        }
        int i = pw_next++;
        plat_mutex_unlock(&pw_lock);
        uint64_t t = kern_now_ns();
        int ph = perf_ph_worker_begin();   // DKB_TRACE=perf: the workers' parts (perf.c ph_frame)
        par_record(i, &pw->pp, &pw->w, dc);
        perf_ph_worker_end(ph);
        par_rec_note(1, i, kern_now_ns() - t);
        plat_mutex_lock(&pw_lock);
        par_slice_done(i);
    }
}

static void par_start_workers(void) {
    int want = par_mode - 1;
    if (want > PAR_MAX_WORKERS) want = PAR_MAX_WORKERS;
    if (par_nworkers >= want) return;
    if (!pw_conds) plat_cond_init(&pw_go), plat_cond_init(&pw_idle), pw_conds = 1;
    while (par_nworkers < want) {
        ParWorker *pw = calloc(1, sizeof *pw);
        if (!pw) rt_fatal("vk: out of memory");
        pw->k = par_nworkers + 1;
        vk_exec_draw_slices_begin(pw->k + 1, -1);   // its context, made here (no snapshot: a held pass may read them)
        vk_mem_threads();                       // from now on the mirrors are shared: mirror_lock is taken
        if (!(pw->t = plat_thread_new_ex(par_worker, pw, "replay slices", 0))) {
            rt_log("vk: a replay slice worker could not start: %d of %d run", par_nworkers, want);
            free(pw);
            par_mode = par_nworkers + 1;
            return;
        }
        par_workers[par_nworkers++] = pw;
    }
    rt_log("vk: %d replay slice workers started", par_nworkers);
}

// Pass ends that do not wait for their slices (par_defer, below).
static int par_defer_ok(const VkExec *ex);
static void par_defer(VkExec *ex);
static void par_wait_range(int s0, int s1, uint64_t t1);
static int par_outputs(VkExec *ex, int s0, int s1, int held, uint64_t sig, const ParTwins *known, ParDone **done_out,
                       VkCommandBuffer **cbs_out);
static void par_hazards(int hazard, uint64_t sig);
static void par_notes(int s0, int s1, int front);

static void par_flush(VkExec *ex) {
    if (!ex) {   // DKB_TRACE=perf (record_impl): what was sliced since the last line
        rt_log("perf: dispatches after compute work alone: %llu with a barrier of the game before them, %llu without one; "
               "%llu recorded with no barrier (DKB_CS_BARRIER=game)",
               (unsigned long long)cs_after_game, (unsigned long long)cs_after_none, (unsigned long long)cs_skipped);
        cs_after_game = cs_after_none = cs_skipped = 0;
        if (par_mode > 0)
            rt_log("perf: sliced passes %llu with %llu slices and %llu draws; %llu passes not sliced for want of "
                   "inherited queries", (unsigned long long)par_passes, (unsigned long long)par_slices,
                   (unsigned long long)par_sliced_draws, (unsigned long long)par_skipped_oq);
        if (par_mode > 0) {
            char line[400];
            size_t o = 0;
            line[0] = 0;
            for (uint32_t i = 0; i <= OP_COUNT_ && o < sizeof line - 48; i++)
                if (par_end_op[i])
                    o += (size_t)snprintf(line + o, sizeof line - o, " %s %llu", i < OP_COUNT_ ? nvn_op_name(i) : "submission-end",
                                          (unsigned long long)par_end_op[i]);
            rt_log("perf: collections ended by:%s; draws that opened an unsliced pass: small or new targets %llu, banned %llu, "
                   "no attachment %llu, hazards in slices %llu, pass not opened %llu; passes opened again after a clear %llu", line, (unsigned long long)par_no[0],
                   (unsigned long long)par_no[1], (unsigned long long)par_no[2], (unsigned long long)par_no[3],
                   (unsigned long long)par_no[4], (unsigned long long)par_restarts);
        }
        if (par_mode > 0)
            rt_log("perf: sliced passes on the submitting thread: collecting %.1f ms, own slices %.1f ms, waiting for workers "
                   "%.1f ms (longest %.0f us, %llu over 200 us), executing %.1f ms; %llu pass ends held back, settled in %.1f ms, "
                   "%llu waits for held slices in %.1f ms, %llu spilled; draws of unsliced passes: under 64 %llu, 64-255 %llu, 256-1023 %llu, "
                   "1024 and more %llu", par_t_collect / 1e6, par_t_own / 1e6, par_t_wait / 1e6, par_wait_max / 1e3,
                   (unsigned long long)par_wait_long, par_t_exec / 1e6, (unsigned long long)par_deferred, par_t_settle / 1e6,
                   (unsigned long long)par_barriers, par_t_barrier / 1e6, (unsigned long long)par_spills,
                   (unsigned long long)par_unsliced[0], (unsigned long long)par_unsliced[1],
                   (unsigned long long)par_unsliced[2], (unsigned long long)par_unsliced[3]);
        if (par_mode > 0) {
            int64_t r[2][3];
            for (int k = 0; k < 2; k++)
                for (int j = 0; j < 3; j++) r[k][j] = plat_xchg64(&par_rec[k][j], 0);
            int64_t s0 = plat_xchg64(&par_slow[0], 0), s1 = plat_xchg64(&par_slow[1], 0);
            int64_t sn = plat_xchg64(&par_slow_ns, 0), sd = plat_xchg64(&par_slow_draws, 0);
            rt_log("perf: slices recorded by the submitting thread %lld (%lld draws, %.2f us a draw), by the workers %lld "
                   "(%lld draws, %.2f us a draw); over 1 ms: %lld by the submitting thread, %lld by the workers, the longest "
                   "%.0f us for %lld draws", (long long)r[0][0], (long long)r[0][1],
                   r[0][1] ? r[0][2] / 1e3 / (double)r[0][1] : 0.0, (long long)r[1][0], (long long)r[1][1],
                   r[1][1] ? r[1][2] / 1e3 / (double)r[1][1] : 0.0, (long long)s0, (long long)s1, sn / 1e3, (long long)sd);
        }
        par_t_collect = par_t_own = par_t_wait = par_t_exec = par_t_settle = 0, par_deferred = 0;
        par_barriers = par_t_barrier = 0, par_spills = 0;
        par_wait_max = par_wait_long = 0;
        memset(par_unsliced, 0, sizeof par_unsliced);
        par_restarts = 0;
        memset(par_end_op, 0, sizeof par_end_op), memset(par_no, 0, sizeof par_no);
        par_passes = par_slices = par_sliced_draws = par_skipped_oq = 0;
        return;
    }
    if (!PC.on) return;
    PC.on = 0;
    ex->tex_serial++, ex->fs_tex_serial++, ex->pipe_serial++;
    vk_exec_draw_binds_dirty(ex);
    par_passes++, par_slices += (uint64_t)PC.nslices, par_sliced_draws += (uint64_t)PC.draws;
    uint64_t t1 = kern_now_ns();
    par_t_collect += t1 - par_t0;
    if (PC.nslices) par_publish();
    if (par_defer_ok(ex)) {
        par_defer(ex);
        return;
    }
    par_wait_range(PC.s0, PC.nslices, t1);
    ParDone *done;
    VkCommandBuffer *cbs;
    int hazard = par_outputs(ex, PC.s0, PC.nslices, 0, PC.sig, &PC.twin, &done, &cbs);
    par_notes(PC.s0, PC.nslices, 0);
    uint64_t t3 = kern_now_ns();
    rec_drain();   // the recorder has made every earlier call into the primary
    if (PC.nslices > PC.s0) vkCmdExecuteCommands(ex->cb, (uint32_t)(PC.nslices - PC.s0), cbs);
    free(cbs);
    ex->recorded++;
    vk_completion_add(ex->fence, par_done, done);
    par_t_exec += kern_now_ns() - t3;
    vk_exec_draw_new_cb(ex);   // the primary's bindings are undefined after vkCmdExecuteCommands
    ex->dirty = VK_EXEC_DIRTY_ALL;
    vk_exec_pass_end(ex);         // a pass of secondary command buffers takes nothing else
    // The sliced draws count towards the next command buffer split (maybe_split), which the walk asks for after this
    // op: the GPU can start on a big pass while the rest of the submission is replayed. Collected draws skipped the
    // walk's count, so a submission of big sliced passes went to the queue in one or two parts, and the game, which
    // waits for the GPU within the frame, waited for the whole replay and then the whole GPU work.
    split_draws += PC.draws;
    par_hazards(hazard, PC.sig);
}

// ---- a pass end that does not wait for its slices (DKB_PAR_DEFER)
// Waiting for the slices at the end of a sliced pass, the submitting thread recorded the slices left over itself and
// then waited for the workers: about 2.4 ms of a 10.7 ms frame on the route's Lake Level (3.2.0, 4 threads), on the
// frame's critical path. With DKB_PAR_DEFER (on by default; 0 waits as before) the pass end is held back instead: its calls (the query end, the end of
// rendering, the BC stand-ins' copies) are captured (vk_rec.c rec_capture_begin), the part that holds the pass is left
// open (vk_sync_split_defer), and the walk goes on in a new part while the workers record. par_settle waits for them
// later, makes vkCmdExecuteCommands and the captured calls into the open part, and submits it ahead of the new one.
//
// 358db4d tried this with the recorder thread waiting for the slices before vkCmdExecuteCommands, and hung: the
// submitting thread may wait for the recorder (a drain, a full ring, a split) while it holds a lock a worker needs, and
// the recorder waited for that worker. Here the recorder never waits for a worker, and the submitting thread waits for
// the workers only in par_settle, which runs between ops of the walk, holding no lock but sub_lock, which no worker
// takes. par_settle runs before anything that needs the held part on the queue or the slices' state: the next sliced
// pass (par_start), a split (maybe_split, vk_exec_read_buffer's ordered read) and the end of the submission.
// The slices record from copies of the replay state (PC.snap), and read the inline uniform updates and the uniform
// copies as of their pass's start (vk_exec_draw_slices_begin, vk_usnap_view). What else they read keeps changing while
// the walk goes on, and the walk runs whole unsliced passes meanwhile (236,000 indexed draws and 121,000 dispatches on
// the route with one pass end held): it makes textures for new targets, marks textures GPU-written, learns feedback
// targets. A slice that met those changes sampled a target its pass did not see, and with four pass ends held models
// flickered black in Lake Level (3.2.0). So the walk waits for the held slices before any such change: the texture
// cache's barrier (vk_texture.c hold_barrier) before it creates, takes back or re-describes an entry, marks one
// GPU-written for the first time or uploads, and vk_texture_hold_barrier before a feedback target is learned
// (vk_exec_draw.c feedback_prepare) and before a pool gets its mirror (vk_memory.c vk_mem_use). Those are the changes
// the helper threads' parts are dropped for (vk_spec.h); the others the walk makes are append-only (views, pipelines,
// the write-back ranges) or come back the same whichever thread makes them first. The barrier waits inside the op that
// makes the change, with the texture lock let go and every lock a slice takes free, so the workers finish.
// On the route most held passes end before such a change: of 50-85 ms of walk work a second done while slices of a
// held pass were still recording, 32-63 ms came before the walk's first change.
static int par_defer_ok(const VkExec *ex) {
    if (par_defer_mode < 0) {
        par_defer_mode = rt_knob("PAR_DEFER", "1");
        rt_log("vk: the end of a sliced pass %s for its slices (DKB_PAR_DEFER=%s)",
               par_defer_mode == 2 ? "does not wait in the B blocks" : par_defer_mode ? "does not wait" : "waits",
               par_defer_mode == 2 ? "ab" : par_defer_mode ? "1" : "0");
    }
    // The pass end's calls are captured as packets: from the recorder's part, or, without the recorder (DKB_VK_RECORDER=0,
    // the default on AMD's proprietary driver), from the part this thread records itself (rec_capture_alone), which it
    // then also makes them into and ends (vk_sync_split_finish). A split leaves the part open; the replay thread of the
    // DKB_REPLAY_PAR check keeps everything in one command buffer. par_room left a place in PDQ before the pass was
    // collected.
    return RT_KNOB_ON(par_defer_mode) && !par_no_defer && PC.nslices > PC.s0 && par_nworkers && ex == &X && !par_no_split &&
           split_n > 0 && !vk_dump_armed && pd_n < PAR_DEFER_DEPTH && (rec_owns(ex->cb) || rec_capture_alone(ex->cb)) &&
           rec_capture_room(PAR_CAP_ROOM);
}

// vk_rec.c, inside the pass end par_defer captures: a call it cannot hold (one without a packet, or a full capture).
// The pass end is made in place, as without the deferral: the slices are waited for (a held earlier pass's as well,
// vk_texture_hold_barrier, which lets a texture lock the walk holds go), and then their execution and the calls captured
// so far go into the part, before the call that spilled. The spill waits for the workers from inside a vk_rec.c call
// and lets go of the texture lock only, so a call that can spill must not be made under any other lock a worker
// takes while it records a slice (a pool's mirror lock, vk_memory.c cmd_lock): the workers would never finish.
static typeof(PDQ[0]) *pd_cur;   // the pass end par_defer is capturing
static int pd_spilled;
static void par_spill(void) {
    typeof(PDQ[0]) *d = pd_cur;
    d->cap_hi = rec_capture_end();
    vk_texture_hold_barrier();
    uint64_t t0 = kern_now_ns();
    par_wait_range(d->s0, d->s1, t0);
    ParDone *done;
    VkCommandBuffer *cbs;
    int hazard = par_outputs(&X, d->s0, d->s1, 1, d->sig, &d->twin, &done, &cbs);
    par_notes(d->s0, d->s1, 0);
    rec_drain();
    if (d->s1 > d->s0) vkCmdExecuteCommands(X.cb, (uint32_t)(d->s1 - d->s0), cbs);
    rec_capture_play(X.cb, d->cap_lo, d->cap_hi);
    free(cbs);
    vk_completion_add(X.fence, par_done, done);
    par_hazards(hazard, d->sig);
    pd_spilled = 1, par_spills++;
}

static void par_defer(VkExec *ex) {
    __atomic_store_n(&pw_active, 0, __ATOMIC_RELEASE);   // every slice is published: idle workers sleep once none is left
    typeof(PDQ[0]) *d = &PDQ[(pd_head + pd_n++) % PAR_DEFER_DEPTH];
    d->s0 = PC.s0, d->s1 = PC.nslices, d->sig = PC.sig, d->tag = wb_tag_walk, d->twin = PC.twin;
    rec_capture_spill(par_spill);
    pd_cur = d, pd_spilled = 0;
    d->cap_lo = rec_capture_begin_for(ex->cb);
    ex->recorded++;   // the part holds the pass's vkCmdExecuteCommands
    vk_exec_draw_new_cb(ex);
    ex->dirty = VK_EXEC_DIRTY_ALL;
    vk_exec_pass_end(ex);
    pd_cur = NULL;
    if (pd_spilled) {   // made in place (par_spill): nothing is held, and the walk goes on in this part
        pd_n--;
        split_draws += PC.draws;
        return;
    }
    d->cap_hi = rec_capture_end();
    vk_mem_wb_tag(++wb_tag_walk);   // the walk's writes from here on are in later parts
    ex->cb = vk_sync_split_defer(d->tag);
    part_start = ex->recorded;
    part_t0 = kern_now_ns();
    split_draws = 0;
    vk_exec_draw_new_cb(ex);
    n_parts++, par_deferred++;
}

static int par_range_done(int s0, int s1) {
    for (int i = s0; i < s1; i++)
        if (!__atomic_load_n(&pdone[i], __ATOMIC_ACQUIRE)) return 0;
    return 1;
}

int vk_exec_held_pending(void) {
    if (!x_here || par_slice || !pd_n) return 0;
    for (int j = 0; j < pd_n; j++) {
        const typeof(PDQ[0]) *d = &PDQ[(pd_head + j) % PAR_DEFER_DEPTH];
        if (!par_range_done(d->s0, d->s1)) return 1;
    }
    return 0;
}

// The workers take the held slices that are left (par_defer published them all) and signal pw_idle after each. The
// walk records none here: it is inside an op, with that op's state on its stack.
void vk_exec_held_wait(void) {
    if (!vk_exec_held_pending()) return;
    uint64_t t0 = kern_now_ns();
    int warned = 0;
    plat_mutex_lock(&pw_lock);
    while (vk_exec_held_pending()) {
        plat_cond_wait(&pw_idle, &pw_lock);
        if (!warned && kern_now_ns() - t0 > 1000000000ull)
            warned = 1, rt_log("vk: the walk has waited 1 s for the slices of a held pass end (%d held)", pd_n);
    }
    plat_mutex_unlock(&pw_lock);
    par_barriers++, par_t_barrier += kern_now_ns() - t0;
}

typedef struct { int n; VkCommandBuffer *cbs; uint32_t cap_lo, cap_hi; } ParTail;
static void par_tail(VkCommandBuffer cb, void *arg) {   // vk_sync_split_finish: into the held part, the recorder idle
    const ParTail *t = arg;
    if (t->n) vkCmdExecuteCommands(cb, (uint32_t)t->n, t->cbs);   // not the recorder's part: made here
    rec_capture_play(cb, t->cap_lo, t->cap_hi);
}

// The oldest held pass end goes to the queue: wait (else only when its slices are recorded, 1 when it went).
static int par_settle_front(VkExec *ex, int wait) {
    typeof(PDQ[0]) d = PDQ[pd_head];
    if (!wait && !par_range_done(d.s0, d.s1)) return 0;
    uint64_t t0 = kern_now_ns();
    par_wait_range(d.s0, d.s1, t0);
    ParDone *done;
    VkCommandBuffer *cbs;
    int hazard = par_outputs(ex, d.s0, d.s1, 1, d.sig, &d.twin, &done, &cbs);
    par_notes(d.s0, d.s1, 1);
    ParTail t = {d.s1 - d.s0, cbs, d.cap_lo, d.cap_hi};
    vk_sync_split_finish(par_tail, &t);
    // The GPU writes of this part and the ones before it go back right after it, while the walk records the next ones.
    int min = vk_mem_wb_early_min();
    if (min) vk_mem_mirror_wb_held(ex->fence, d.tag, (uint64_t)min << 10);
    free(cbs);
    vk_completion_add(ex->fence, par_done, done);
    pd_head = (pd_head + 1) % PAR_DEFER_DEPTH, pd_n--;
    par_hazards(hazard, d.sig);
    par_t_settle += kern_now_ns() - t0;
    return 1;
}

static int par_settle_ready(VkExec *ex) {
    while (pd_n && par_settle_front(ex, 0)) {}
    return !pd_n;
}

static void par_settle_all(VkExec *ex) {
    while (pd_n) par_settle_front(ex, 1);
}

// par_start, before a pass is collected: a place in PDQ for its end, room in the batch for its slices and ops, and a
// new batch when nothing is held (no slice is being recorded then).
static void par_room(VkExec *ex) {
    static int depth;
    // DKB_PAR_DEFER_DEPTH: pass ends held at most (1 to PAR_DEFER_DEPTH), 2 by default. Within one run (DKB_AB), the
    // route's Lake Level took 7.8% less time a frame with the pass ends held at 2 and 6 to 8% at 4; the Hilltop Layer of
    // Surf Hills (3.2.0, 28,500 draws a frame) 0.7% less at 2 but 9 to 10% more at 4, where the GPU got the frame's
    // work too late for the replay's gain (its wait for the GPU went from 4.1 to 6.1 ms a frame).
    if (!depth) {
        const char *e = cfg_get("DKB_PAR_DEFER_DEPTH");
        depth = e && *e ? atoi(e) : 2;
        if (depth < 1 || depth > PAR_DEFER_DEPTH) depth = 2;
    }
    while (pd_n >= depth) par_settle_front(ex, 1);
    if (pd_n && (PC.nslices + PAR_PASS_SLICES > PAR_MAX_SLICES || PC.nops > PAR_MAX_OPS / 2)) par_settle_all(ex);
    if (pd_n) return;
    if (par_unmerged) vk_exec_draw_slices_end(par_nworkers + 1), par_unmerged = 0;
    plat_mutex_lock(&pw_lock);
    pw_pub = pw_next = pw_done = pw_prefix = 0;
    plat_mutex_unlock(&pw_lock);
    PC.nslices = PC.nops = 0;
    rec_capture_reset();
}

// The slices [s0, s1) are recorded: the ones not taken yet here (with any earlier one), then the workers' are waited for.
static void par_wait_range(int s0, int s1, uint64_t t1) {
    plat_mutex_lock(&pw_lock);
    while (pw_next < s1) {   // the submitting thread records slices too
        if (!par_ready(pw_next)) {
            plat_cond_wait(&pw_idle, &pw_lock);
            continue;
        }
        int i = pw_next++;
        plat_mutex_unlock(&pw_lock);
        uint64_t t = kern_now_ns();
        par_record(i, &par_main_pool, &par_main_w, vk_exec_draw_slice_ctx(0));
        par_rec_note(0, i, kern_now_ns() - t);
        plat_mutex_lock(&pw_lock);
        par_slice_done(i);
    }
    uint64_t ph = perf_ph_begin();   // DKB_TRACE=perf: a part of the replay (perf.c ph_frame)
    uint64_t t2 = kern_now_ns();
    while (!par_range_done(s0, s1)) plat_cond_wait(&pw_idle, &pw_lock);
    uint64_t t3 = kern_now_ns();
    perf_ph_end(PERF_PH_SLICE_WAIT, ph);
    par_t_own += t2 - t1, par_t_wait += t3 - t2;
    if (t3 - t2 > par_wait_max) par_wait_max = t3 - t2;
    par_wait_long += t3 - t2 > 200000;
    __atomic_store_n(&pw_active, 0, __ATOMIC_RELEASE);
    plat_mutex_unlock(&pw_lock);
}

// Slices [s0, s1) recorded: their command buffers (*cbs, freed by the caller; *done, for the completion), their views
// into the submission's, and the worst hazard they met. The texture ids whose depth twins they lacked go to the target
// set's history (sig), for par_start to copy from the next such pass on. An id the set had learned when the pass began
// (known: par_start copied it), or one past PAR_TWINS, is a hazard (1): the copy failed or the set needs more
// twins than are copied, and the draw sampled the colour image, so a set that keeps missing them is left unsliced
// (par_hazards). An id learned after the pass began, by another slice of it or by a held pass of the same set, is not:
// each id would otherwise cost the slices that missed it before par_start could copy it. held: the pass has ended already, so what the primary's pass
// state takes from the slices no longer matters. The recording contexts' frame counters go to vk_exec_frame once no
// slice is being recorded.
static int par_outputs(VkExec *ex, int s0, int s1, int held, uint64_t sig, const ParTwins *known, ParDone **done_out,
                       VkCommandBuffer **cbs_out) {
    par_unmerged = 1;
    if (!held && !pd_n) vk_exec_draw_slices_end(par_nworkers + 1), par_unmerged = 0;
    int n = s1 - s0;
    ParDone *done = malloc(sizeof *done + sizeof(ParCb) * (size_t)n);
    VkCommandBuffer *cbs = malloc(sizeof *cbs * (size_t)(n ? n : 1));
    if (!done || !cbs) rt_fatal("vk: out of memory");
    done->n = 0;
    int hazard = 0;
    for (int i = s0; i < s1; i++) {
        ParOut *o = &par_out[i];
        done->cb[done->n++] = o->cb;
        cbs[i - s0] = o->cb.cb;
        if (!held) ex->fb_dirty |= o->fb_dirty, ex->recorded += o->recorded;
        if (o->hazard > hazard) hazard = o->hazard;
        if (o->ntw) {
            ParHist *e = par_find(sig, 1);
            int miss = o->ntw > PAR_TWINS;
            for (int k = 0; k < o->ntw && k < PAR_TWINS; k++) {
                int j = 0, copied = 0;
                for (int m = 0; m < known->n; m++) copied |= known->id[m] == o->tw[k];
                while (j < e->ntwin && e->twin[j] != o->tw[k]) j++;
                if (copied) miss = 1;
                else if (j < e->ntwin) continue;   // learned since the pass began
                else if (e->ntwin < PAR_TWINS) {
                    e->twin[e->ntwin++] = o->tw[k];
                    static int told;
                    if (told++ < 8)
                        rt_log("vk: a sliced pass samples texture %u through a depth twin: copied before its targets' next "
                               "sliced pass", o->tw[k]);
                } else miss = 1;
            }
            if (miss && !hazard) hazard = 1;
        }
        for (int k = 0; k < o->nviews; k++) {   // the slice's views go with the submission like the primary's
            if (ex->nviews == ex->cap_views) ex->views = par_grow(ex->views, &ex->cap_views, sizeof(ViewEnt));
            ((ViewEnt *)ex->views)[ex->nviews++] = o->views[k];
        }
        free(o->views);
    }
    *done_out = done, *cbs_out = cbs;
    return hazard;
}

// Slices [s0, s1) recorded: their notes go to the part that executes them, in slice order (vk_sync_note_merge). front:
// the oldest held part (par_settle_front), else the part being recorded (par_flush, and par_spill, which ends the pass
// in place).
static void par_notes(int s0, int s1, int front) {
    for (int i = s0; i < s1; i++) vk_sync_note_merge(par_out[i].note, front), par_out[i].note = NULL;
}

static void par_hazards(int hazard, uint64_t sig) {
    if (!hazard) return;
    ParHist *e = par_find(sig, 1);
    // A feedback target learned inside a slice is one: its pass restart was dropped, and the next pass attaches
    // the target in the feedback layout, so a few hazards are expected; a set that keeps having them is left alone.
    par_no[3]++;
    if (hazard >= 2 && e->banned < PAR_BAN_AFTER) {
        // A draw of a slice stored into a range a uniform snapshot copy covers: which later bindings take the copy
        // follows the draw order, which slices recorded at once do not keep.
        e->banned = PAR_BAN_AFTER;
        rt_log("vk: a draw of a sliced pass stores over a uniform snapshot copy: those targets are not sliced again");
    } else if (e->banned < 255 && ++e->banned == PAR_BAN_AFTER)
        rt_log("vk: a sliced pass needed a pass or barrier change inside a slice %d times: those targets are not sliced again",
               PAR_BAN_AFTER);
}

// DKB_DRAW_MERGE in a pass that is not sliced: the run of draws at *hp, when vk_exec_draw_merge replays it, with the
// walk's counts of its draws; *hp then is the op after it. Only in a pass par_start has looked at, so that no draw of
// the run would have started a sliced pass, and without helper parts or their comparison, whose ranges are counted
// in draws (par_watch). The ops looked at are those the run can hold: indexed draws and uniform block binds, up to the
// first draw whose arguments differ from the first one's, which ends any run. A run also ends at an OP_CALL record and at the end of a
// called recording (DKB_CALL_REF), so identical draws in two called recordings are not merged into one run. Without that bound, a stretch of
// different draws with only uniform binds between them would be gathered again from each of its draws.
#define MERGE_OPS 2048
static int merge_walk(VkExec *ex, const op_hdr **hp) {
    static const op_hdr *ops[MERGE_OPS];
    if (ex != &X || P.next || P.slot || par_no_split || (par_mode && !(ex->in_pass && pass_tried)) || !vk_exec_draw_merge_on())
        return 0;
    const op_hdr *h = *hp;
    const p_draw_idx *d0 = nvn_op_payload(h);
    int n = 0;
    while (n < MERGE_OPS && h->size >= sizeof *h && !(h->size & 7) && (h->op == OP_DRAW_IDX || h->op == OP_BIND_UBO)) {
        if (n && h->op == OP_DRAW_IDX && memcmp(nvn_op_payload(h), d0, sizeof *d0)) break;
        ops[n++] = h, h = nvn_op_next(h);
    }
    int draws, used = vk_exec_draw_merge(ex, ops, n, &draws);
    if (!used) return 0;
    vk_exec_frame.draws_seen += (uint64_t)draws, split_draws += draws, draws_total += draws;
    if (ex->in_pass) pass_draws += draws;
    if (pd_n) par_settle_ready(ex);   // as walk does after every op, so a held part does not wait out the run
    if (split_draws >= split_n) maybe_split(ex);
    *hp = nvn_op_next(ops[used - 1]);
    return 1;
}

// ---- one-shot lookahead (issue 309; vk_exec.h vk_exec_lookahead)
// On a first run a burst of passes into targets the game renders once (probes, captures) met about 120 pipelines no
// draw had asked for. Each one-shot draw waits for its own (prepare_draw), so they were built one after the other while
// the pool sat idle, 60 to 230 ms each: a 10 s frame. Before such a wait the next draws of the submission have their
// pipelines queued, so the pool builds them while the replay waits. The walk follows jumps, calls and the
// submission's later command buffers, and stops after LOOKAHEAD_DRAWS draws, LOOKAHEAD_OPS ops or LOOKAHEAD_NS (the
// replay waits meanwhile, and a stage not translated yet is read from the disk cache); it looks again once
// the replay passed the draws it covered. A render target change sets the formats of the key from the textures and
// views, as resolve_rt would derive them for a plain colour or depth target (la_set_rt). DKB_LOOKAHEAD=0 turns it off.
#define LOOKAHEAD_DRAWS 256
#define LOOKAHEAD_OPS 16384
#define LOOKAHEAD_NS 20000000   // only a one-shot wait looks ahead, and it waits 60-90 ms for its own cold build: 3 ms
                                // covered 9 draws of a burst and left the first cold stall at 4.1 s against 3.0 s
static _Thread_local const op_hdr *walk_at;              // the op walk replays on the replay thread's context X
static _Thread_local const op_hdr *walk_ret[CALL_DEPTH];  // where the calls walk is inside return to
static _Thread_local int walk_depth;                     // walk_at's call depth
static const uint64_t *la_handles;                       // the submission's command buffers, and the one walk is in
static int la_n, la_i;
static uint64_t la_fence, la_until;                      // the last lookahead's submission, and draws_total where it ended

static void la_set_rt(VkExec *s, const p_set_rt *r) {
    int n = r->n < 0 ? 0 : r->n > 8 ? 8 : r->n, samples = 0;
    for (int i = 0; i < 8; i++) {
        const tex_t *t = i < n ? r->color[i] : NULL;
        s->pipe.color_fmt[i] = !t ? 0 : r->has_cview[i] && r->cview[i].set_format ? r->cview[i].format : t->d.format;
        if (t && !samples) samples = t->d.samples;
    }
    s->pipe.depth_fmt = r->depth ? r->depth->d.format : 0;
    if (r->depth && !samples) samples = r->depth->d.samples;
    s->pipe.samples = (uint8_t)(samples > 1 ? samples : 1);
    s->pipe_serial++;
    s->rt = *r, s->rt_resolved = 0;
}

void vk_exec_lookahead(VkExec *ex) {
    static int mode = -1;
    if (mode < 0) mode = rt_knob("LOOKAHEAD", "1");
    if (!RT_KNOB_ON(mode) || ex != &X || !x_here || !walk_at || !vk_pipeline_async_on()) return;
    if (ex->fence == la_fence && draws_total < la_until) return;   // these draws were looked at already
    static VkExec S;   // the replay thread's only (ex == &X)
    memcpy(&S, ex, sizeof S);
    uint64_t t0 = kern_now_ns();
    const op_hdr *ret[CALL_DEPTH];
    int depth = walk_depth, hi = la_i;
    memcpy(ret, walk_ret, sizeof ret);
    uint32_t draws = 0;
    const op_hdr *h = nvn_op_next(walk_at);
    for (int n = 0; n < LOOKAHEAD_OPS && draws < LOOKAHEAD_DRAWS; n++) {
        if (!(n & 15) && n && kern_now_ns() - t0 > LOOKAHEAD_NS) break;
        if (h->size < sizeof *h || (h->size & 7) || h->op >= OP_COUNT_) break;
        const void *a = nvn_op_payload(h);
        switch (h->op) {
        case OP_END:
            if (depth) h = ret[--depth];
            else if (la_handles && ++hi < la_n && la_handles[hi]) h = nvn_op_first(la_handles[hi]);
            else n = LOOKAHEAD_OPS;
            continue;
        case OP_JUMP: h = (const op_hdr *)(uintptr_t)((const p_jump *)a)->target; continue;
        case OP_CALL:
            if (depth >= CALL_DEPTH) break;
            ret[depth++] = nvn_op_next(h);
            h = nvn_op_first(((const p_jump *)a)->target);
            continue;
        case OP_SET_RT: la_set_rt(&S, a); break;
        case OP_DRAW: case OP_DRAW_IDX: case OP_DRAW_IDX_IND: draws++;   // fall through
        case OP_BIND_PROGRAM: case OP_BIND_STATE: case OP_BIND_VATTR: case OP_BIND_VSTREAM: case OP_BIND_TEX: case OP_BIND_IMG:
            vk_exec_draw_prefetch(&S, h->op, a);
            break;
        default: state_op(&S, h->op, a);   // fixed-function and pool state; other ops leave the key alone
        }
        h = nvn_op_next(h);
    }
    la_fence = ex->fence, la_until = draws_total + draws;
    static uint32_t looks;
    if (draws && (++looks <= 8 || !(looks & 63))) {   // the first ones, then every 64th
        uint64_t queued, used;
        vk_pipeline_guess_counts(&queued, &used);
        rt_log("vk_exec: one-shot lookahead %u: the pipelines of the next %u draws looked up in %.2f ms; so far %llu "
               "pipelines queued ahead, %llu of them asked for by a draw since", looks, draws,
               (kern_now_ns() - t0) / 1e6, (unsigned long long)queued, (unsigned long long)used);
    }
}

static void walk(VkExec *ex, const op_hdr *h, int depth);
static _Thread_local int par_skip_start;   // stop op after a mid-OP_CALL flush in par_collect_walk: replay it unsliced, as walk() does

// DKB_PAR_COLLECT_WALK (on by default): iterative single-switch collection loop (par_collect_walk) handles OP_BEGIN,
// OP_JUMP, OP_CALL and binds without recursing walk() on every call. 0 falls back to walk() + par_take() for bisecting;
// ab alternates the two with the A/B blocks. Read on the replay thread only.
static int par_collect_walk_on(void) {
    static int mode = -1;
    if (mode < 0) mode = rt_knob("PAR_COLLECT_WALK", "1");
    return RT_KNOB_ON(mode);
}

static inline void apply_vattr_inline(uint32_t dst[16], const p_bind_vattr *b) {
    if (b->first == 0 && b->n == 16) {
        memcpy(dst, b->st, sizeof(uint32_t) * 16u);
    } else {
        memset(dst, 0, sizeof(uint32_t) * 16u);
        if (b->n) memcpy(&dst[b->first], b->st, sizeof(uint32_t) * (size_t)b->n);
    }
}

static inline void apply_vstream_inline(vs_st dst[16], const p_bind_vstream *b) {
    if (b->first == 0 && b->n == 16) {
        memcpy(dst, b->st, sizeof(vs_st) * 16u);
    } else {
        memset(dst, 0, sizeof(vs_st) * 16u);
        if (b->n) memcpy(&dst[b->first], b->st, sizeof(vs_st) * (size_t)b->n);
    }
}

// Iterative single-switch collection loop while PC.on && !P.next (DKB_PAR_COLLECT_WALK, default 1): handles OP_BEGIN,
// OP_JUMP and OP_CALL in-loop using a local return stack instead of recursing walk() on every call, fuses hot bind ops
// directly into one switch, keeps collection counters in registers, defers full-replacement OP_BIND_VATTR/OP_BIND_VSTREAM
// by pointer until slice boundary or exit, avoids variable-length memcpy calls for common counts, and prefetches
// sibling OP_CALL targets 6 ops ahead. Returns the op at which collection stopped (at d0: *resumed = 0, PC.on == 1 if
// OP_END else flushed; when stopped mid-OP_CALL with depth > d0: flushes, unwinds remaining callee ops via walk(), and
// returns the next op at d0 with *resumed = 1).
static const op_hdr *par_collect_walk(VkExec *ex, const op_hdr *h, int d0, int *resumed) {
    int depth = d0, nops = PC.nops;
    int slice_draws = PC.slice_draws, slice_size = PC.slice_size, draws = PC.draws;
    uint8_t dlss_done = PC.dlss_done;
    const uint8_t inline_binds = PC.inline_binds;
    const op_hdr **const ops = PC.ops;
    const p_bind_vattr *last_vattr = NULL;
    const p_bind_vstream *last_vstream = NULL;
    const op_hdr *ret[CALL_DEPTH];
    const op_hdr *pf[CALL_DEPTH];
    pf[d0] = NULL;
    for (;;) {
        uint32_t sz = h->size, op = h->op;
        if (__builtin_expect(sz < sizeof *h || (sz & 7) || op >= OP_COUNT_, 0))
            rt_fatal("vk: corrupt command record at %p: op %u size %u", (const void *)h, op, sz);
        const void *a = (const uint8_t *)h + sizeof *h;
        switch (op) {
        case OP_BEGIN:
            h = (const op_hdr *)((const uint8_t *)h + sz);
            continue;
        case OP_JUMP:
            pf[depth] = NULL;
            h = (const op_hdr *)(uintptr_t)((const p_jump *)a)->target;
            continue;
        case OP_CALL: {
            if (__builtin_expect(depth >= CALL_DEPTH, 0)) rt_fatal("vk: command buffer calls nested deeper than %d", CALL_DEPTH);
            const op_hdr *next = (const op_hdr *)((const uint8_t *)h + sz);
            // Prefetch consecutive sibling OP_CALL targets up to 6 ops ahead in this recording buffer.
            const op_hdr *q = pf[depth];
            if (!q || q < next) {
                q = next;
                for (int k = 0; k < 6 && q->op == OP_CALL && q->size >= sizeof *q + sizeof(p_jump); k++) {
                    uint64_t t = ((const p_jump *)((const uint8_t *)q + sizeof *q))->target;
                    if (t) __builtin_prefetch(nvn_op_first(t), 0, 0);
                    q = (const op_hdr *)((const uint8_t *)q + q->size);
                }
                pf[depth] = q;
            } else if (q->op == OP_CALL && q->size >= sizeof *q + sizeof(p_jump)) {
                uint64_t t = ((const p_jump *)((const uint8_t *)q + sizeof *q))->target;
                if (t) __builtin_prefetch(nvn_op_first(t), 0, 0);
                pf[depth] = (const op_hdr *)((const uint8_t *)q + q->size);
            }
            ret[depth++] = next;
            if (depth < CALL_DEPTH) pf[depth] = NULL;
            h = nvn_op_first(((const p_jump *)a)->target);
            continue;
        }
        case OP_END:
            if (depth > d0) {
                h = ret[--depth];
                continue;
            }
            if (last_vattr) apply_vattr_inline(ex->pipe.vattr, last_vattr);
            if (last_vstream) apply_vstream_inline(ex->pipe.vstream, last_vstream);
            PC.nops = nops, PC.slice_draws = slice_draws, PC.slice_size = slice_size, PC.draws = draws;
            PC.dlss_done = dlss_done;
            if (ex == &X) walk_at = h, walk_depth = d0;
            *resumed = 0;
            return h;
        case OP_SET_RT:
            if (nops < PAR_MAX_OPS && !vk_dump_armed && !memcmp(&ex->rt, a, sizeof ex->rt)) {
                h = (const op_hdr *)((const uint8_t *)h + sz);
                continue;
            }
            goto stop;
        case OP_WAIT_SYNC:
            if (nops < PAR_MAX_OPS && !vk_dump_armed) {
                h = (const op_hdr *)((const uint8_t *)h + sz);
                continue;
            }
            goto stop;
        case OP_BIND_UBO:
            if (__builtin_expect(nops == PAR_MAX_OPS || vk_dump_armed, 0)) goto stop;
            if (__builtin_expect(inline_binds, 1)) {
                const p_bind_buf *b = a;
                if (__builtin_expect((unsigned)b->stage < 6u && (unsigned)b->index < 18u, 1)) {
                    ex->ubo[b->stage][b->index] = *b;
                    if (b->stage < 3 && b->index + 1 > ex->ubo_hi[b->stage]) ex->ubo_hi[b->stage] = (uint8_t)(b->index + 1);
                }
            } else {
                vk_exec_op_draw(ex, op, a);
            }
            ops[nops++] = h;
            h = (const op_hdr *)((const uint8_t *)h + sz);
            continue;
        case OP_BIND_SSBO:
            if (__builtin_expect(nops == PAR_MAX_OPS || vk_dump_armed, 0)) goto stop;
            if (__builtin_expect(inline_binds, 1)) {
                const p_bind_buf *b = a;
                if (__builtin_expect((unsigned)b->stage < 6u && (unsigned)b->index < 16u, 1)) {
                    ex->ssbo[b->stage][b->index] = *b;
                    if (b->stage < 3 && b->index + 1 > ex->ssbo_hi[b->stage]) ex->ssbo_hi[b->stage] = (uint8_t)(b->index + 1);
                } else {
                    vk_exec_op_draw(ex, op, a);
                }
            } else {
                vk_exec_op_draw(ex, op, a);
            }
            ops[nops++] = h;
            h = (const op_hdr *)((const uint8_t *)h + sz);
            continue;
        case OP_BIND_TEX:
            if (__builtin_expect(nops == PAR_MAX_OPS || vk_dump_armed, 0)) goto stop;
            if (__builtin_expect(inline_binds, 1)) {
                const p_bind_handles *b = a;
                int st = b->stage, first = b->first, n = b->n;
                if (__builtin_expect((unsigned)st < 6u && (unsigned)first <= 128u && (unsigned)n <= 32u && first + n <= 128, 1)) {
                    uint64_t *dst = &ex->tex[st][first];
                    const uint64_t *src = b->h;
                    if (n == 1) dst[0] = src[0];
                    else if (n == 2) dst[0] = src[0], dst[1] = src[1];
                    else if (n == 3) dst[0] = src[0], dst[1] = src[1], dst[2] = src[2];
                    else if (n == 4) dst[0] = src[0], dst[1] = src[1], dst[2] = src[2], dst[3] = src[3];
                    else if (n > 4) memcpy(dst, src, sizeof(uint64_t) * (size_t)n);
                    if (st < 3 && first + n > ex->tex_hi[st]) ex->tex_hi[st] = (uint8_t)(first + n);
                } else {
                    vk_exec_op_draw(ex, op, a);
                }
            } else {
                vk_exec_op_draw(ex, op, a);
            }
            ops[nops++] = h;
            h = (const op_hdr *)((const uint8_t *)h + sz);
            continue;
        case OP_BIND_SAMP:
            if (__builtin_expect(nops == PAR_MAX_OPS || vk_dump_armed, 0)) goto stop;
            if (__builtin_expect(inline_binds, 1)) {
                const p_bind_handles *b = a;
                int st = b->stage, first = b->first, n = b->n;
                if (__builtin_expect((unsigned)st < 6u && (unsigned)first <= 128u && (unsigned)n <= 32u && first + n <= 128, 1)) {
                    uint64_t *dst = &ex->samp[st][first];
                    const uint64_t *src = b->h;
                    if (n == 1) dst[0] = src[0];
                    else if (n == 2) dst[0] = src[0], dst[1] = src[1];
                    else if (n == 3) dst[0] = src[0], dst[1] = src[1], dst[2] = src[2];
                    else if (n == 4) dst[0] = src[0], dst[1] = src[1], dst[2] = src[2], dst[3] = src[3];
                    else if (n > 4) memcpy(dst, src, sizeof(uint64_t) * (size_t)n);
                    if (st < 3 && first + n > ex->samp_hi[st]) ex->samp_hi[st] = (uint8_t)(first + n);
                } else {
                    vk_exec_op_draw(ex, op, a);
                }
            } else {
                vk_exec_op_draw(ex, op, a);
            }
            ops[nops++] = h;
            h = (const op_hdr *)((const uint8_t *)h + sz);
            continue;
        case OP_BIND_VBUF:
            if (__builtin_expect(nops == PAR_MAX_OPS || vk_dump_armed, 0)) goto stop;
            if (__builtin_expect(inline_binds, 1)) {
                const p_bind_vbuf *b = a;
                int first = b->first, n = b->n;
                if (__builtin_expect((unsigned)first <= 16u && (unsigned)n <= 16u - (unsigned)first, 1)) {
                    NVNbufferRange *dst = &ex->vbuf[first];
                    const NVNbufferRange *src = b->r;
                    if (n == 1) dst[0] = src[0];
                    else if (n == 2) dst[0] = src[0], dst[1] = src[1];
                    else if (n == 3) dst[0] = src[0], dst[1] = src[1], dst[2] = src[2];
                    else if (n == 4) dst[0] = src[0], dst[1] = src[1], dst[2] = src[2], dst[3] = src[3];
                    else if (n > 4) memcpy(dst, src, sizeof(NVNbufferRange) * (size_t)n);
                    if (first + n > ex->vbuf_hi) ex->vbuf_hi = (uint8_t)(first + n);
                }
            } else {
                vk_exec_op_draw(ex, op, a);
            }
            ops[nops++] = h;
            h = (const op_hdr *)((const uint8_t *)h + sz);
            continue;
        case OP_BIND_PROGRAM:
            if (__builtin_expect(nops == PAR_MAX_OPS || vk_dump_armed, 0)) goto stop;
            if (__builtin_expect(inline_binds, 1)) {
                const p_bind_program *b = a;
                ex->prog = b->prog, ex->prog_stages = b->stages;
            } else {
                vk_exec_op_draw(ex, op, a);
            }
            ops[nops++] = h;
            h = (const op_hdr *)((const uint8_t *)h + sz);
            continue;
        case OP_BIND_STATE:
            if (__builtin_expect(nops == PAR_MAX_OPS || vk_dump_armed, 0)) goto stop;
            if (__builtin_expect(inline_binds, 1)) {
                const p_bind_state *b = a;
                blend_st bs;
                switch (b->kind) {
                case 0:
                    memcpy(&bs, b->bytes, sizeof bs);
                    if (bs.target < 8) ex->pipe.blend[bs.target] = bs;
                    break;
                case 1: memcpy(&ex->pipe.color, b->bytes, sizeof ex->pipe.color); break;
                case 2: memcpy(&ex->pipe.chmask, b->bytes, sizeof ex->pipe.chmask); break;
                case 3: memcpy(&ex->pipe.ms, b->bytes, sizeof ex->pipe.ms); break;
                case 4: memcpy(&ex->pipe.poly, b->bytes, sizeof ex->pipe.poly); break;
                case 5: memcpy(&ex->pipe.ds, b->bytes, sizeof ex->pipe.ds); break;
                case 6: memcpy(&ex->point_size, b->bytes, sizeof ex->point_size); break;
                case 7: memcpy(&ex->pipe.alpha_ref, b->bytes, sizeof ex->pipe.alpha_ref); break;
                }
            } else {
                vk_exec_op_draw(ex, op, a);
            }
            ops[nops++] = h;
            h = (const op_hdr *)((const uint8_t *)h + sz);
            continue;
        case OP_BIND_VATTR:
            if (__builtin_expect(nops == PAR_MAX_OPS || vk_dump_armed, 0)) goto stop;
            if (__builtin_expect(inline_binds, 1)) {
                const p_bind_vattr *b = a;
                if (__builtin_expect((unsigned)b->first <= 16u && (unsigned)b->n <= 16u - (unsigned)b->first, 1))
                    last_vattr = b;
            } else {
                vk_exec_op_draw(ex, op, a);
            }
            ops[nops++] = h;
            h = (const op_hdr *)((const uint8_t *)h + sz);
            continue;
        case OP_BIND_VSTREAM:
            if (__builtin_expect(nops == PAR_MAX_OPS || vk_dump_armed, 0)) goto stop;
            if (__builtin_expect(inline_binds, 1)) {
                const p_bind_vstream *b = a;
                if (__builtin_expect((unsigned)b->first <= 16u && (unsigned)b->n <= 16u - (unsigned)b->first, 1))
                    last_vstream = b;
            } else {
                vk_exec_op_draw(ex, op, a);
            }
            ops[nops++] = h;
            h = (const op_hdr *)((const uint8_t *)h + sz);
            continue;
        case OP_BIND_IMG: case OP_PUSH_CONST:
            if (__builtin_expect(nops == PAR_MAX_OPS || vk_dump_armed, 0)) goto stop;
            if (__builtin_expect(inline_binds, 1)) par_bind_op(ex, op, a);
            else vk_exec_op_draw(ex, op, a);
            ops[nops++] = h;
            h = (const op_hdr *)((const uint8_t *)h + sz);
            continue;
        case OP_VIEWPORTS: case OP_SCISSOR: case OP_DEPTH_RANGE: case OP_STENCIL: case OP_POLY_OFFSET:
        case OP_BLEND_COLOR: case OP_DEPTH_CLAMP: case OP_RASTER_DISCARD: case OP_PRIM_RESTART:
        case OP_COPY_STRIDE: case OP_SET_TEX_POOL: case OP_SET_SAMP_POOL:
            if (__builtin_expect(nops == PAR_MAX_OPS || vk_dump_armed, 0)) goto stop;
            state_op(ex, op, a);
            ops[nops++] = h;
            h = (const op_hdr *)((const uint8_t *)h + sz);
            continue;
        case OP_DRAW: case OP_DRAW_IDX: case OP_DRAW_IDX_IND:
            if (__builtin_expect(nops == PAR_MAX_OPS || vk_dump_armed || (op == OP_DRAW_IDX_IND && !par_indirect()), 0)) goto stop;
            if (__builtin_expect(slice_draws >= slice_size && PC.nslices < PAR_MAX_SLICES, 0)) {
                if (last_vattr) apply_vattr_inline(ex->pipe.vattr, last_vattr), last_vattr = NULL;
                if (last_vstream) apply_vstream_inline(ex->pipe.vstream, last_vstream), last_vstream = NULL;
                PC.nops = nops, PC.draws = draws;
                if (PC.nslices > PC.s0) par_publish();
                int i = PC.nslices++;
                par_snap_take(&PC.snap[i], ex);
                PC.start[i] = nops;
                PC.soq[i] = (uint8_t)PC.oq, PC.soqf[i] = PC.oq_flags, PC.supd[i] = (uint8_t)PC.upd;
                PC.snote[i] = (uint8_t)vk_sync_noting();
                PC.stag[i] = wb_tag_walk;
                pss0[i] = (uint16_t)PC.s0;
                __atomic_store_n(&pdone[i], 0, __ATOMIC_RELAXED);
                slice_draws = 0;
                slice_size = par_size();
            }
            slice_draws++, draws++;
            vk_exec_frame.draws_seen++;
            draws_total++, pass_draws++;
            if (__builtin_expect(!dlss_done && ex->depth.image && vk_temporal_wanted(), 0))
                dlss_done = (uint8_t)vk_dlss_scene_draw(ex);
            if (__builtin_expect(vk_objmv_on, 0)) {   // as in par_take
                // The motion pass reads the draw's vertex attributes (vk_objmv.c geo_note, skin_note): the binds held
                // back above are made now rather than at the slice's end, which leaves ex the same afterwards
                if (vk_objmv_mode >= VK_OBJMV_MODE_VECTORS) {
                    if (last_vattr) apply_vattr_inline(ex->pipe.vattr, last_vattr), last_vattr = NULL;
                    if (last_vstream) apply_vstream_inline(ex->pipe.vstream, last_vstream), last_vstream = NULL;
                }
                vk_objmv_draw(ex, op, a);
            }
            ops[nops++] = h;
            h = (const op_hdr *)((const uint8_t *)h + sz);
            continue;
        default:
            goto stop;
        }
    }
stop:
    if (last_vattr) apply_vattr_inline(ex->pipe.vattr, last_vattr);
    if (last_vstream) apply_vstream_inline(ex->pipe.vstream, last_vstream);
    PC.nops = nops, PC.slice_draws = slice_draws, PC.slice_size = slice_size, PC.draws = draws;
    PC.dlss_done = dlss_done;
    par_end_op[h->op]++;
    par_flush(ex);
    if (depth == d0) {
        if (ex == &X) walk_at = h, walk_depth = d0;
        *resumed = 0;
        return h;
    }
    if (ex == &X) {
        for (int k = d0; k < depth; k++) walk_ret[k] = ret[k];
        walk_at = h, walk_depth = depth;
    }
    par_skip_start = 1;
    while (depth > d0) {
        walk(ex, h, depth);
        if (pd_n) par_settle_ready(ex);
        if (split_draws >= split_n) maybe_split(ex);
        h = ret[--depth];
    }
    *resumed = 1;
    return h;
}

static void walk(VkExec *ex, const op_hdr *h, int depth) {
    for (;;) {
        while (h == P.next && !depth) h = par_step(ex, h);
        if (ex == &X) walk_at = h, walk_depth = depth;
        if (h->size < sizeof *h || (h->size & 7) || h->op >= OP_COUNT_)
            rt_fatal("vk: corrupt command record at %p: op %u size %u", (const void *)h, h->op, h->size);
        const void *a = nvn_op_payload(h);
        int skip_par = par_skip_start;
        par_skip_start = 0;
        if (PC.on && !P.next && par_collect_walk_on() && h->op != OP_END) {
            int res = 0;
            h = par_collect_walk(ex, h, depth, &res);
            if (res) continue;
            a = nvn_op_payload(h);
        } else if (h->op != OP_END && h->op != OP_BEGIN && h->op != OP_JUMP && h->op != OP_CALL) {
            if (PC.on) {
                if (par_take(ex, h, a)) {
                    if (par_run_op(h->op) == 2) draws_total++, pass_draws++;
                    h = nvn_op_next(h);
                    continue;
                }
                par_end_op[h->op]++;
                par_flush(ex);
            } else if (!skip_par && par_run_op(h->op) == 2 && par_start(ex)) {
                if (!P.next && par_collect_walk_on()) {
                    int res = 0;
                    h = par_collect_walk(ex, h, depth, &res);
                    if (res) continue;
                    a = nvn_op_payload(h);
                } else if (par_take(ex, h, a)) {
                    draws_total++, pass_draws++;
                    h = nvn_op_next(h);
                    continue;
                } else {
                    par_end_op[h->op]++;
                    par_flush(ex);
                }
            }
        }
        if (ex == &X && !ex->in_pass)   // DKB_PASS_GPU: the GPU work of ops outside passes, by op
            switch (h->op) {
            case OP_CLEAR_COLOR: case OP_CLEAR_DS: case OP_DISPATCH: case OP_DISPATCH_IND: case OP_COPY_B2B: case OP_COPY_B2T:
            case OP_COPY_T2B: case OP_COPY_T2T: case OP_CLEAR_TEX: case OP_CLEAR_BUF:
                vk_sync_mark(ex->cb, 2 | (h->op == OP_DISPATCH || h->op == OP_DISPATCH_IND ? 251 : (uint64_t)h->op) << 2);
            default: break;
            }
        switch (h->op) {
        case OP_END: return;
        case OP_BEGIN: break;
        case OP_JUMP: h = (const op_hdr *)(uintptr_t)((const p_jump *)a)->target; continue;
        case OP_CALL:
            if (depth >= CALL_DEPTH) rt_fatal("vk: command buffer calls nested deeper than %d", CALL_DEPTH);
            if (ex == &X) walk_ret[depth] = nvn_op_next(h);
            walk(ex, nvn_op_first(((const p_jump *)a)->target), depth + 1);
            break;
        case OP_SET_RT: set_rt(ex, a); break;
        case OP_CLEAR_COLOR: clear_color(ex, a); break;
        case OP_CLEAR_DS: clear_ds(ex, a); break;
        case OP_BARRIER: vk_exec_barrier_cs(ex), ex->game_barrier = 1; break;   // between dispatches, a compute barrier
        case OP_WAIT_SYNC: break;   // submit preparation waited before any replay/snapshot; source may be gone
        case OP_DRAW: case OP_DRAW_IDX: case OP_DISPATCH: case OP_UPDATE_UB: case OP_DRAW_IDX_IND: case OP_DISPATCH_IND:
            if ((pass_rates_init(), pass_rates.on) && h->op != OP_DISPATCH && h->op != OP_DISPATCH_IND && h->op != OP_UPDATE_UB) {
                resolve_rt(ex);
                if (ex->skip_shadow) break;   // a pass left out this frame: its draws are not counted or recorded
            }
            if (h->op == OP_DRAW_IDX && merge_walk(ex, &h)) continue;
            if (h->op == OP_DRAW || h->op == OP_DRAW_IDX || h->op == OP_DRAW_IDX_IND) {
                vk_exec_frame.draws_seen++, split_draws++;
                if (P.slot) par_watch();
                if (par_no_split) vk_exec_draw_digest_draw(ex);
            }
            if (h->op == OP_DISPATCH || h->op == OP_DISPATCH_IND) vk_exec_frame.dispatches++, split_draws++;
            draws_total += h->op != OP_UPDATE_UB;

        case OP_BIND_PROGRAM: case OP_BIND_STATE: case OP_BIND_VATTR: case OP_BIND_VSTREAM: case OP_BIND_VBUF:
        case OP_BIND_UBO: case OP_BIND_SSBO: case OP_BIND_TEX: case OP_BIND_SAMP: case OP_BIND_IMG: case OP_PUSH_CONST:
            vk_exec_op_draw(ex, h->op, a);
            break;
        case OP_COPY_B2B: case OP_COPY_B2T: case OP_COPY_T2B: case OP_COPY_T2T: case OP_CLEAR_TEX:
            if (h->op != OP_CLEAR_TEX) vk_exec_frame.copies++;
            if (vk_dump_armed) vk_dump_copy(ex, h->op, a);
            // fall through
        case OP_SIGNAL_EVENT: case OP_REPORT_COUNTER: case OP_RESET_COUNTER: case OP_RENDER_ENABLE: case OP_RENDER_COND:
        case OP_CLEAR_BUF:
            vk_exec_op_xfer(ex, h->op, a);
            break;
        default:
            if (!state_op(ex, h->op, a)) rt_fatal("vk: op %s has no replay handler", nvn_op_name(h->op));
        }
        if ((h->op == OP_DRAW || h->op == OP_DRAW_IDX || h->op == OP_DRAW_IDX_IND) && ex->in_pass) pass_draws++;
        // A held part goes to the queue as soon as its slices are recorded, not only at the next sliced pass or split:
        // the GPU waits for it meanwhile.
        if (pd_n) par_settle_ready(ex);
        if (split_draws >= split_n) maybe_split(ex);
        h = nvn_op_next(h);
    }
}

static int record_impl(VkCommandBuffer cb, const uint64_t *handles, int n, uint64_t fence, uint64_t submitted_ticks,
                       VkExecWorkFn work, void *context) {
    VkExec *ex = &X;
    if (!x_ready) state_reset(ex), vk_dump_init(), vk_objmv_init(), x_ready = 1;
    ex->cb = cb;
    ex->fence = fence;
    ex->submitted_ticks = submitted_ticks;
    ex->recorded = 0;
    ex->in_pass = 0;
    ex->dirty = VK_EXEC_DIRTY_ALL;
    ex->rt_resolved = 0;   // images may have changed since the last command buffer
    ex->nviews = 0;
    ex->barrier_at = ex->cs_tail = ex->cs_barrier_at = -1, ex->game_barrier = 0;
    ex->nfbl = 0;   // the previous command buffer ended with a full barrier: every image is in GENERAL
    vk_exec_frame.submits++;
    split_draws = part_start = 0;
    part_t0 = kern_now_ns();
    npiece = 0;   // par_piece_key counts the pieces of each target set per submission
    x_here = 1;
    int memory = n || work;
    // Shadow storage notes every GPU write at record time, in order: no helper there.
    // Sliced passes and helper runs both record a submission's draws on other threads, from other copies of the
    // draw path's state: with DKB_REPLAY_THREADS set, the helpers of DKB_REPLAY_PAR take no run.
    int par = !work && vk_spec_on() && !vk_mem_shadow_on() && !par_threads();
    // DKB_OBJMV (vk_objmv.c vk_objmv_submit), on every path, the work callbacks' too: it forgets the camera hash before
    // this submission's snapshot copies, and the store and the mirror of the object blocks run only with a temporal
    // upscaler. A part recorded by a helper has its draws seen out of order: the frame is left out.
    const int objmv = vk_objmv_on && vk_objmv_submit(!par, fence);
    if (memory) {
        wb_tag_walk = 0;
        vk_mem_wb_tag(0);
        // Cached copies of the c4 blocks for draw merge; for DKB_OBJMV also of the camera, object and palette blocks
        // its store reads (vk_usnap.c cpu_reads)
        vk_usnap_cpu_reads(!n ? 0 : objmv ? 2 : vk_exec_draw_merge_on());
        vk_mem_mirror_begin();
        vk_usnap_begin(handles, n, fence);
    }
    P.next = NULL;
    if (work) work(ex, context);
    else {
        if (vk_spec_on() && par_mode > 0) {
            static int told;
            if (!told++) rt_log("vk: passes are recorded on several threads (DKB_REPLAY_THREADS): the helper threads of DKB_REPLAY_PAR take no run");
        }
        P.rec += par;
        for (int i = 0; i < n; i++) {
            if (!handles[i]) rt_fatal("vk: command handle %d of a submission is null", i);
            const op_hdr *first = nvn_op_first(handles[i]);
            if (par) P.state = PS_SCAN, P.next = first;
            la_handles = handles, la_n = n, la_i = i;
            walk(ex, first, 0);
        }
        par_close(ex);
        walk_at = NULL, la_handles = NULL;   // the ops may go with the submission
    }
    if (par_collecting()) par_end_op[OP_COUNT_]++;
    par_settle_all(ex);   // ahead of the collection still open, which goes into the last part
    par_no_defer = 1;
    par_flush(ex);
    par_no_defer = 0;
    if (par_unmerged) vk_exec_draw_slices_end(par_nworkers + 1), par_unmerged = 0;   // no slice is recorded now
    vk_exec_pass_end(ex);
    x_here = 0;
    if (ex->recorded) vk_exec_barrier(ex);   // later submissions see this one's writes
    if (memory) {   // VRAM mirror bytes the GPU wrote go back to guest memory
        uint64_t ph = perf_ph_begin_cpu();   // DKB_TRACE=perf: a part of the replay (perf.c ph_frame)
        ex->recorded += vk_mem_mirror_end(ex->cb, fence);
        perf_ph_end(PERF_PH_MIRROR_END, ph);
        vk_usnap_end(fence);
    }
    views_to_fence(ex, fence);
    ex->cb = VK_NULL_HANDLE;
    if (memory) n_subs++;
    if ((rt_trace & RT_TRACE_PERF) && n_subs >= 240) {
        rt_log("perf: replay command buffer parts per submission %.2f", (double)(n_subs + n_parts) / (double)n_subs);
        par_flush(NULL);   // its perf line
        n_subs = n_parts = 0;
        par_log();
    }
    return ex->recorded - part_start;   // what the last part holds
}

int vk_exec_record(VkCommandBuffer cb, const uint64_t *handles, int n, uint64_t fence, uint64_t submitted_ticks) {
    return record_impl(cb, handles, n, fence, submitted_ticks, NULL, NULL);
}

int vk_exec_record_work(VkCommandBuffer cb, uint64_t fence, uint64_t submitted_ticks, VkExecWorkFn work, void *context) {
    if (!work) rt_fatal("vk: work recording without a callback");
    return record_impl(cb, NULL, 0, fence, submitted_ticks, work, context);
}
