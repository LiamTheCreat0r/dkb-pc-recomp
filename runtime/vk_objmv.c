// DKB_OBJMV (issue #580): for every scene draw of a rigid mesh or a terrain chunk, the transform its object had in the
// previous frame, for per-object motion vectors. The temporal upscalers get vectors from the camera alone (vk_dlss.c,
// shaders/dlss_mv.comp), so what moves by itself smears; the game has no velocity pass, and by the time the main pass
// is replayed it has already written the next frame's object blocks over the ones of the frame before (measured on
// frame captures: 1 to 4 % of the blocks that changed still held last frame's bytes). So the replay keeps them. This
// file is the store and its lookup; vk_objmv_pass.c draws the rigid and terrain draws again with them, into the motion
// vectors. DKB_OBJMV=1 turns the store on alone, 2 and up the pass too (vk_objmv.h, the modes); 0 (the default), every
// hook is one test of vk_objmv_on.
//
// Scene draws. A draw into a pass with a single-sampled depth target and a colour target whose vertex stage reads the
// camera block (c3, 0x980 bytes, vk_dlss.c CAM_BLOCK), as vk_dlss.c vk_dlss_scene_draw finds the scene. Which uniform
// slots the vertex stage reads comes from the pipeline's reflection, noted per program where vk_exec_draw.c
// prepare_draw finds the pipeline (vk_objmv_note_info): a program's very first draw is not classified yet.
//
// Kinds (objmv_classify), from the vertex stage's slots and the bound block sizes alone: the object block is the lowest
// slot from c4 on that the stage reads and whose bound block is 256 bytes, and its rows 0-2 are the 3x4 row-major world
// matrix. In c7 it is a terrain chunk (whose shader also reads larger shared blocks in c4 to c6), in c4 to c6 a rigid
// mesh (some read a shared 0x1e0-byte c4 and their own block in c6, some only c5). Any other draw keeps nothing
// (VK_OBJMV_OTHER): a skinned mesh, for one, reads its bones from a palette in c4 and keeps the camera's motion. On two
// frame captures of the scene with Donkey Kong and Pauline, this rule and an offline rule checked against the shaders'
// SPIR-V gave the same kind to 833,505 of the 833,506 draws that read the camera; the other was a program's first draw.
//
// Pairing. A uniform block's address never repeats on the next frame (the game alternates between two copies), so the
// key is what the vertex fetch draws: index buffer, index count (left out for indirect draws), base vertex, the
// vertex and fragment stage code (one lowered buffer per NVN 2 stage, nvn2_lower.cpp), and the depth target's size and
// colour target count (so that a probe or half-size pass drawing the same mesh does not shift the ranks of the main
// pass). The k-th draw of a key in a frame is paired with the k-th of that key in the frame before; a pair whose
// position (the matrix's translation column) moved more than JUMP is rejected. That catches instances of one mesh that
// changed places in the draw order, which the game does even with the camera still; such a draw then has no partner (it
// keeps the camera's motion) rather than another instance's. Each frame keeps its keys in a list in order of first
// appearance, with a small hash table of slots over it (KeyEnt, KeySlot): a draw probes its own frame's table once (a
// miss leaves the free slot the new key goes into), and a key new in the frame is looked for in the previous frame's
// list where the last one was found, in its table only when that fails. No lookup reads a record.
//
// Order. The rank must follow the game's draw order whichever thread records a draw. All hooks run on the replay
// thread, in the walk's order: where vk_exec.c collects the draws of a sliced pass (par_take, par_collect_walk; the
// slices are recorded on other threads later), where vk_exec_draw.c op_draw_impl replays a draw itself, and for draws
// 1..n-1 of a run vk_exec_draw_merge drew as instances. A frame is the stretch of replayed draws between two presents
// (gfx_counters.frames, which DKB_REPLAY_ASYNC advances on the replay thread too). The helper threads of
// DKB_REPLAY_PAR translate parts that the replay thread skips, so a frame with such a submission is left out.
//
// Data. The bytes are the uniform snapshot's (vk_usnap.c), as of the submit call, which is what the draw binds: the
// game rewrites its blocks soon after submitting. With the store on, the snapshot also keeps the regions holding the
// blocks read here in cached host memory (vk_usnap_cpu_reads 2, nvn_api.h nvn_ubo_obj_binding): its arena is uncached
// for the CPU. Kept per draw: rows 0-2 (48 bytes) of its object block. Two frames are kept, in chunks that never move,
// so the bytes the lookup hands out stay valid until the replay starts the next frame.
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "cfg.h"
#include "host.h"
#include "nvn_api.h"
#include "platform/platform.h"
#include "vk.h"
#include "vk_exec.h"
#include "vk_objmv.h"

int vk_objmv_on, vk_objmv_mode, vk_objmv_ab;

// The blocks read here, by slot and size: nvn_api.h nvn_ubo_obj_binding flags the bindings of these (c3, c4 to c17 in
// objmv_classify) so that the snapshot mirrors them, and changes with them.
#define CAM_BLOCK 0x980u       // c3, the camera block (vk_dlss.c CAM_BLOCK)
#define OBJ_BLOCK 0x100u       // a rigid mesh's or terrain chunk's own block
#define ROWS 48u               // rows 0-2 of it: a 3x4 row-major matrix
// Largest position change accepted between the two frames of a pair, in world units. In two scenes (Donkey Kong and
// Pauline; a level with about 2,900 rigid draws a frame), with the camera still and moving, the pairs this store made
// that a pairing from frame captures also made moved by at most 0.69; the partners its ranks gave that were another
// instance of the mesh were 1.35 to 274 apart, but for one at 0.42. In two more levels the few rigid draws that moved
// more than 1 a frame did so by 2 to 430 units, objects put elsewhere (pooled, most likely) as often as fast ones.
// 1 allows 30 units a second at 30 fps; faster motion keeps the camera's vector.
#define JUMP 1.0f
#define SUMMARY_FRAMES 1800

// ---- what the vertex stage of a program reads (vk_objmv_note_info), by program serial (nvn_api_obj.c gives a new
// one whenever a program's shaders are set)
//
// A program's serial never comes back once its shaders change or it is gone, so its entry is dead from then on, and
// a level brings 600 to 1,200 programs (measured in three levels): the table would fill after some tens of level
// loads, and from then on new programs would keep the camera's vectors. So every lookup notes the frame (used), and a
// program whose probe window is full takes the entry in it that has gone unused longest, if that is PROG_STALE frames
// or more (a level unloaded long ago). The entry is marked PROG_BUSY while it is cleared, then given the new serial,
// so a thread looking up the old program misses it and one looking up the new one finds it with no PE_INFO yet, as on
// a first claim. A program still in use is never taken; one that returns after PROG_STALE idle frames is learnt again.
// DKB_OBJMV_PROGS=n (a test tool, a power of two from 256 to PROGS) uses only the first n entries, so one run fills it.

#define PROGS (1u << 15)
#define PROG_PROBE 64
#define PROG_STALE 3600u            // frames unused before an entry may be taken for another program
#define PROG_BUSY UINT64_MAX        // the serial of an entry being cleared for another program
enum { PE_CODES = 1, PE_INFO = 2 };
typedef struct {
    uint64_t serial;        // 0: free
    uint64_t used;          // gfx_counters.frames at its last lookup
    uint64_t vs, fs;        // the vertex and fragment stage code (PE_CODES)
    uint32_t ubo;           // bit s: c[s] is read by the vertex stage (PE_INFO)
    uint32_t state;
} ProgEnt;
static ProgEnt progs[PROGS];
static uint32_t progs_mask = PROGS - 1;   // DKB_OBJMV_PROGS
static int progs_full;
static uint32_t progs_used;   // entries claimed
static uint64_t progs_taken;  // entries taken again from programs unused for PROG_STALE frames

static uint64_t prog_frame(void) { return __atomic_load_n(&gfx_counters.frames, __ATOMIC_RELAXED); }

// The frame of the entry's last lookup, written once a frame at most (the threads share the entries).
static void prog_touch(ProgEnt *e) {
    const uint64_t f = prog_frame();
    if (__atomic_load_n(&e->used, __ATOMIC_RELAXED) != f) __atomic_store_n(&e->used, f, __ATOMIC_RELAXED);
}

static uint64_t mix(uint64_t h, uint64_t w) {
    h ^= w * 0x9e3779b97f4a7c15ull;
    h = (h << 31 | h >> 33) * 0xbf58476d1ce4e5b9ull;
    return h ^ (h >> 29);
}

static void stage_codes(const prog_t *p, uint64_t *vs, uint64_t *fs) {
    *vs = *fs = 0;
    for (uint32_t i = 0; i < p->nstage && i < 6; i++) {   // as vk_exec_draw.c find_stage_scan finds a stage
        const uint8_t *c = p->sd[i].control;
        if (!c || !p->sd[i].data) continue;
        uint32_t st;
        memcpy(&st, c + 0x714, 4);
        if (st == NVN_SHADER_STAGE_VERTEX && !*vs) *vs = p->sd[i].data;
        if (st == NVN_SHADER_STAGE_FRAGMENT && !*fs) *fs = p->sd[i].data;
    }
}

// The entry e, whose serial this thread has set (from 0 or from PROG_BUSY), gets program p's codes.
static ProgEnt *prog_fill(ProgEnt *e, const prog_t *p) {
    prog_touch(e);
    stage_codes(p, &e->vs, &e->fs);
    __atomic_or_fetch(&e->state, PE_CODES, __ATOMIC_RELEASE);
    return e;
}

// Any thread. Entries are claimed by their serial; when a program's probe window is full, the entry in it unused for
// PROG_STALE frames or more, the longest so, is taken for it (see above). A window full of programs in use stops
// learning that program (logged once).
static ProgEnt *prog_ent(const prog_t *p) {
    uint64_t s = p ? p->serial : 0;
    if (!s || s == PROG_BUSY) return NULL;
    const uint32_t mask = progs_mask;
    uint32_t i = (uint32_t)mix(0, s) & mask;
    ProgEnt *stale = NULL;
    uint64_t stale_used = UINT64_MAX;
    for (int k = 0; k < PROG_PROBE; k++, i = (i + 1) & mask) {
        ProgEnt *e = &progs[i];
        uint64_t q = __atomic_load_n(&e->serial, __ATOMIC_ACQUIRE);
        if (q == s) return prog_touch(e), e;
        if (q) {
            const uint64_t u = __atomic_load_n(&e->used, __ATOMIC_RELAXED);
            if (q != PROG_BUSY && u < stale_used) stale = e, stale_used = u;
            continue;
        }
        if (!__atomic_compare_exchange_n(&e->serial, &q, s, 0, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) {
            if (q == s) return prog_touch(e), e;
            continue;
        }
        __atomic_add_fetch(&progs_used, 1, __ATOMIC_RELAXED);
        return prog_fill(e, p);
    }
    if (stale && stale_used + PROG_STALE <= prog_frame()) {
        uint64_t q = __atomic_load_n(&stale->serial, __ATOMIC_ACQUIRE);
        if (q && q != PROG_BUSY && q != s &&
            __atomic_compare_exchange_n(&stale->serial, &q, PROG_BUSY, 0, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) {
            __atomic_store_n(&stale->state, 0, __ATOMIC_RELEASE);
            stale->vs = stale->fs = 0, stale->ubo = 0;
            __atomic_store_n(&stale->serial, s, __ATOMIC_RELEASE);
            __atomic_add_fetch(&progs_taken, 1, __ATOMIC_RELAXED);
            return prog_fill(stale, p);
        }
    }
    if (!__atomic_exchange_n(&progs_full, 1, __ATOMIC_RELAXED))
        rt_log("objmv: the program table is full where a program looked: its draws are not classified (logged once)");
    return NULL;
}

// Every recording thread calls it at every draw it prepares: after the first, one compare with the thread's last entry
// (runs of draws share a program) or one probe of the table.
void vk_objmv_note_info(const prog_t *prog, const VkPipeInfo *info) {
    static _Thread_local ProgEnt *last;
    // Both loads are acquire: prog_ent's stale takeover clears state and then stores the new program's serial, so a
    // thread whose last is that entry can match the new serial while PE_INFO is still clear. Then it takes the slow
    // path, which sets PE_INFO.
    if (last && prog && __atomic_load_n(&last->serial, __ATOMIC_ACQUIRE) == prog->serial &&
        (__atomic_load_n(&last->state, __ATOMIC_ACQUIRE) & PE_INFO)) {
        prog_touch(last);
        return;
    }
    ProgEnt *e = info ? prog_ent(prog) : NULL;
    if (!e) return;
    if (__atomic_load_n(&e->state, __ATOMIC_ACQUIRE) & PE_INFO) {
        last = e;
        return;
    }
    uint32_t ubo = 0;
    for (uint32_t b = 0; b < info->n_bindings; b++) {
        const VkPipeBinding *bd = &info->bindings[b];
        if (bd->res && bd->stage == GFX_STAGE_VS && bd->kind == GFX_RES_UBO && bd->res->slot >= 0 && bd->res->slot < 32)
            ubo |= 1u << bd->res->slot;
    }
    e->ubo = ubo;
    __atomic_or_fetch(&e->state, PE_INFO, __ATOMIC_RELEASE);
    last = e;
}

// ---- the two frames

#define REC_SHIFT 12
#define REC_CHUNK (1u << REC_SHIFT)
#define REC_CHUNKS 64             // 262,144 scene draws a frame
#define BYTE_CHUNK (256u << 10)
#define BYTE_CHUNKS 64            // 16 MiB kept a frame
#define FRAME_TARGETS 16          // depth targets whose draws a frame counts as it goes (TargetCount)
#define TGI_NONE 0xffu            // Rec.tgi of a draw into a target past them

// A draw's key (see Pairing above), as the key table's entries hold it.
typedef struct {
    uint64_t ibuf, vs, fs;           // index buffer (0: none), vertex and fragment stage code
    uint64_t target;                 // the depth target's width << 32 | height << 8 | colour target count
    int32_t count, base;             // index or vertex count (-1: an indirect draw), base vertex (first vertex)
} Key;

typedef struct {
    // What the pairing reads of a partner in the previous frame (note) comes first, in 32 bytes, which note prefetches:
    // the chunks are 64-byte aligned, so with a record size that is a multiple of 32 (192 bytes) they are one line
    const float *m;                  // the kept bytes (size of them), NULL: none
    float pos[3];
    uint32_t next;                   // the next draw of the key in the frame
    uint32_t size;
    uint8_t kind, slot, status;
    uint8_t lost;                    // 1: the snapshot lacked the block; 2: the frame's byte store was full
    uint8_t merged;                  // drawn as an instance of a merged run (vk_objmv_merged)
    uint8_t tgi;                     // its depth target's counts in Frame.tc; TGI_NONE: none (frame_count walks)
    uint32_t partner;                // the previous frame's draw of the key and rank
    uint32_t rank;
    uint64_t ibuf, vs, fs, target;   // the key's parts that vk_objmv_key and frame_count read
    uint64_t addr;
    VkObjmvGeo g;                    // mode 2 and up (geo_note); g.ok 0 otherwise
} Rec;

// A frame's keys are a list in order of first appearance (KeyEnt, 64 bytes, written one after another) and a hash table
// of 8-byte slots over it (KeySlot, cleared as the frame begins: 64 KiB at 8,192 slots). A probe reads slots until an
// empty one, and a list entry only where a slot's tag matches: the table a frame probes is an eighth of what 64-byte
// entries would take. The list holds the key itself, so no probe reads a record.
typedef struct {
    Key k;
    uint64_t h;                      // key_hash of k
    uint32_t first, last, n;         // the key's draws in this frame
    uint32_t cursor;                 // the previous frame's next draw of the key not paired yet
} KeyEnt;

typedef struct {
    uint32_t tag;                    // key_tag of the key's hash; 0: a free slot
    uint32_t idx;                    // the key's entry in Frame.keys
} KeySlot;

// A frame's draws into one depth target (Rec.target), counted as note finishes each draw and as vk_objmv_merged marks
// it, so that frame_count adds up the targets instead of walking every record.
typedef struct {
    uint64_t target;
    uint32_t draws, merged;
    uint32_t st[8];                  // by status (VK_OBJMV_PAIRED..)
} TargetCount;

typedef struct {
    uint64_t frame;                  // gfx_counters.frames + 1 while its draws were replayed; 0: none
    uint32_t nrec;
    Rec *rc[REC_CHUNKS];
    uint8_t *bc[BYTE_CHUNKS];
    uint32_t nbc, boff;              // byte chunks used, bytes used of the last one
    uint64_t kept;                   // bytes kept
    KeySlot *slots;                  // the key table (scap slots, a power of two)
    KeyEnt *keys;                    // its keys, kn of kcap entries
    uint32_t scap, kcap, kn;
    uint32_t rp;                     // the running position in the previous frame's keys (key_prev)
    int bad;                         // draws of it were translated where the replay thread does not see them
    int timed;                       // the store's time is taken in it (vk_objmv_draw)
    // Its draws as counted so far: by depth target in order of first appearance (more than FRAME_TARGETS: tc_full,
    // and frame_count walks the records), by kind, and by Rec.lost
    TargetCount tc[FRAME_TARGETS];
    uint32_t ntc, tc_full;
    uint32_t kinds[5], lost[3];
} Frame;
static Frame fr[2];
static int fi;                       // fr[fi]: the frame being replayed; fr[fi ^ 1]: the one before
static uint32_t last_id = VK_OBJMV_NONE;
static int sub_ordered = 1;
static int sub_live;                 // a temporal upscaler takes the vectors: the store notes this submission's draws
static uint64_t sub_fence;           // the value the submission being replayed signals

static Rec *rec_at(const Frame *f, uint32_t id) { return &f->rc[id >> REC_SHIFT][id & (REC_CHUNK - 1)]; }

static const float *keep_bytes(Frame *f, const void *src, uint32_t n) {
    if (f->nbc && f->boff + n <= BYTE_CHUNK) {
        uint8_t *d = f->bc[f->nbc - 1] + f->boff;
        f->boff += (n + 15) & ~15u, f->kept += n;
        return memcpy(d, src, n);
    }
    if (f->nbc == BYTE_CHUNKS) return NULL;
    if (!f->bc[f->nbc] && !(f->bc[f->nbc] = plat_aligned_alloc(BYTE_CHUNK, 64))) return NULL;
    f->nbc++, f->boff = 0;
    return keep_bytes(f, src, n);
}

static uint64_t key_hash(const Key *k) {
    return mix(mix(mix(mix(mix(mix(1, k->ibuf), (uint64_t)(uint32_t)k->count), (uint64_t)(uint32_t)k->base), k->vs),
                   k->fs), k->target);
}

static int key_same(const Key *a, const Key *b) {
    return a->ibuf == b->ibuf && a->count == b->count && a->base == b->base && a->vs == b->vs && a->fs == b->fs &&
           a->target == b->target;
}

// The slot tag of hash h: its upper half, which the slot's place (its lower bits) does not use; never 0, which marks a
// free slot.
static uint32_t key_tag(uint64_t h) {
    const uint32_t t = (uint32_t)(h >> 32);
    return t ? t : 1;
}

static uint32_t key_slot(const Frame *f, uint64_t h) { return (uint32_t)h & (f->scap - 1); }

// The entry of key k (hash h) among frame f's keys, or NULL. With empty: where a key that is not there goes, the free
// slot the probe stopped at (NULL: f has no table yet), for key_add.
static KeyEnt *key_find(const Frame *f, uint64_t h, const Key *k, KeySlot **empty) {
    if (empty) *empty = NULL;
    if (!f->scap) return NULL;
    const uint32_t tag = key_tag(h);
    for (uint32_t i = key_slot(f, h);; i = (i + 1) & (f->scap - 1)) {
        KeySlot *s = &f->slots[i];
        if (!s->tag) {
            if (empty) *empty = s;
            return NULL;
        }
        if (s->tag == tag) {
            KeyEnt *e = &f->keys[s->idx];
            if (e->h == h && key_same(&e->k, k)) return e;
        }
    }
}

// A new key of frame f, at the end of its keys and in the free slot s that key_find left. A table that has to grow
// first takes every key in again and is probed again for a slot. The key list grows by itself, and its entries move
// then: no KeyEnt pointer of frame f is kept across a key_add.
static KeyEnt *key_add(Frame *f, uint64_t h, const Key *k, KeySlot *s) {
    if (2 * (f->kn + 1) > f->scap) {
        const uint32_t cap = f->scap ? 2 * f->scap : 4096;
        KeySlot *t = plat_aligned_alloc((size_t)cap * sizeof *t, 64);
        if (!t) return NULL;
        memset(t, 0, (size_t)cap * sizeof *t);
        for (uint32_t j = 0; j < f->kn; j++) {
            uint32_t i = (uint32_t)f->keys[j].h & (cap - 1);
            while (t[i].tag) i = (i + 1) & (cap - 1);
            t[i] = (KeySlot){key_tag(f->keys[j].h), j};
        }
        plat_aligned_free(f->slots);
        f->slots = t, f->scap = cap;
        s = NULL;
    }
    if (f->kn == f->kcap) {
        const uint32_t cap = f->kcap ? 2 * f->kcap : 4096;
        KeyEnt *t = plat_aligned_alloc((size_t)cap * sizeof *t, 64);
        if (!t) return NULL;
        if (f->kn) memcpy(t, f->keys, (size_t)f->kn * sizeof *t);
        plat_aligned_free(f->keys);
        f->keys = t, f->kcap = cap;
    }
    if (!s) {
        uint32_t i = key_slot(f, h);
        while (f->slots[i].tag) i = (i + 1) & (f->scap - 1);
        s = &f->slots[i];
    }
    s->tag = key_tag(h), s->idx = f->kn;
    KeyEnt *e = &f->keys[f->kn++];
    e->k = *k, e->h = h;
    return e;
}

// The previous frame p's entry of key k (hash h), for a key new in frame f, or NULL. The frames draw their keys in
// nearly the same order, so p's keys are tried first at f's running position (f->rp, the entry after the last one
// found), which reads them one after another; else p's table, and the position goes on from the key found there.
// Each key is once in a frame's list, so both find the same entry. The entry the next new key will be compared with is
// fetched now.
static const KeyEnt *key_prev(Frame *f, const Frame *p, uint64_t h, const Key *k) {
    const KeyEnt *e = f->rp < p->kn ? &p->keys[f->rp] : NULL;
    if (!e || e->h != h || !key_same(&e->k, k)) {
        e = key_find(p, h, k, NULL);
        if (!e) return NULL;
    }
    f->rp = (uint32_t)(e - p->keys) + 1;
    if (f->rp < p->kn) __builtin_prefetch(&p->keys[f->rp]);
    return e;
}

// ---- the summary (every SUMMARY_FRAMES frames, and the run's at exit)

// Counted once a frame is complete (frame_count), apart for the draws into depth targets of the size of the frame's
// largest one (the scene's own passes) and into smaller ones (probes and reduced-size passes, which may draw other
// parts of the scene from frame to frame).
typedef struct {
    uint64_t frames, chained;        // frames with scene draws; of them, right after one
    uint64_t kind[5], no_snap, overflow;
    uint64_t draws[2], st[2][8];     // [0] the largest target, [1] smaller ones
    uint64_t merged[2];              // of the draws, those vk_objmv_merged noted
    uint64_t kept;                   // bytes kept, summed over the frames
    uint64_t ticks;                  // time in the replay thread's hooks, in the frames that take it (Frame.timed)
    uint64_t timed;                  // of the frames, those
} Stats;
static Stats win, run;
static uint64_t win_from, run_from;  // the window's and the run's first scene frame
static uint64_t cal_ticks, cal_ns;   // both clocks at the first scene frame, to turn ticks into time
static uint64_t scene_target;        // the largest depth target of the last complete frame (Rec.target's form)
// The store's hooks are timed in one frame of TIMED_FRAMES only, on average (frame_for decides it as a frame begins,
// the summary divides by the frames timed): two time stamps at each of about 3,000 calls a frame add about a tenth to
// what they measure. Which frames is decided from a hash of the frame number, not every TIMED_FRAMES-th one: the
// game's frames are not all alike, and a fixed stride that shares a period with what it does times the same phase of
// it for the whole run, so that one run reads high and the next low; hashed frame numbers follow no period.
#define TIMED_FRAMES 8u              // a power of two: frame_for masks the hash with it
static int timing;                   // fr[fi].timed: vk_objmv_draw and vk_objmv_merged take their time stamps

static uint64_t ticks_now(void) {    // the time stamp counter, as vk_exec_draw.c dp_now: one read per hook
#if defined(__x86_64__) || defined(_M_X64)
    return __builtin_ia32_rdtsc();
#else
    return kern_now_ns();
#endif
}

static double ns_per_tick(void) {
    uint64_t t = ticks_now(), n = kern_now_ns();
    return cal_ticks && t > cal_ticks ? (double)(n - cal_ns) / (double)(t - cal_ticks) : 0;
}

static void stats_add(Stats *a, const Stats *b) {
    const uint64_t *s = (const uint64_t *)b;
    uint64_t *d = (uint64_t *)a;
    for (size_t i = 0; i < sizeof *a / sizeof *d; i++) d[i] += s[i];
}

static void stats_log(const Stats *s, const char *what, uint64_t frames) {
    if (!s->frames) return;
    double fn = (double)s->frames, pct[2];
    for (int t = 0; t < 2; t++) {   // of the draws with bytes kept, in frames after one
        const uint64_t *st = s->st[t];
        uint64_t base = st[VK_OBJMV_PAIRED] + st[VK_OBJMV_JUMPED] + st[VK_OBJMV_MISMATCH] + st[VK_OBJMV_NEW];
        pct[t] = base ? 100.0 * (double)st[VK_OBJMV_PAIRED] / (double)base : 0;
    }
    const uint64_t *a = s->st[0], *b = s->st[1];
    rt_log("objmv: %s %llu frames, %llu with scene draws, %llu of them after one; per frame %.0f scene draws (rigid "
           "%.1f, terrain %.1f, other %.1f, program not known yet %.2f, block not in the snapshot %.2f); into depth "
           "targets of the scene's size (%ux%u) %.1f draws (%.1f in merged runs): last frame's transform found for "
           "%.1f (%.2f%%), rejected by the position check %.2f, of another kind or slot %.2f, none found %.2f; into "
           "smaller targets %.1f draws (%.1f in merged runs): found %.1f (%.2f%%), rejected %.2f, none found %.2f; "
           "kept %.1f KiB (%.1f for two frames); the store took %.3f ms a frame (timed in one frame of %u)",
           what, (unsigned long long)frames, (unsigned long long)s->frames, (unsigned long long)s->chained,
           (double)(s->draws[0] + s->draws[1]) / fn, s->kind[VK_OBJMV_RIGID] / fn, s->kind[VK_OBJMV_TERRAIN] / fn,
           s->kind[VK_OBJMV_OTHER] / fn, s->kind[VK_OBJMV_UNKNOWN] / fn, s->no_snap / fn,
           (unsigned)(scene_target >> 32), (unsigned)(scene_target >> 8 & 0xffffff), s->draws[0] / fn,
           s->merged[0] / fn, a[VK_OBJMV_PAIRED] / fn, pct[0], a[VK_OBJMV_JUMPED] / fn, a[VK_OBJMV_MISMATCH] / fn,
           a[VK_OBJMV_NEW] / fn, s->draws[1] / fn, s->merged[1] / fn, b[VK_OBJMV_PAIRED] / fn, pct[1],
           (b[VK_OBJMV_JUMPED] + b[VK_OBJMV_MISMATCH]) / fn, b[VK_OBJMV_NEW] / fn, (double)s->kept / fn / 1024,
           2.0 * (double)s->kept / fn / 1024,
           s->timed ? (double)s->ticks * ns_per_tick() / (double)s->timed / 1e6 : 0, TIMED_FRAMES);
    if (s->overflow) rt_log("objmv: %llu draws found the frame's store full", (unsigned long long)s->overflow);
    rt_log("objmv: program table: %u of %u entries claimed, %llu taken again from programs unused for %u frames",
           __atomic_load_n(&progs_used, __ATOMIC_RELAXED), progs_mask + 1,
           (unsigned long long)__atomic_load_n(&progs_taken, __ATOMIC_RELAXED), PROG_STALE);
}

// The last complete frame's depth targets (Rec.target: size and colour target count), its draws into each and how
// many of them found their partner; the summary lists them, so that the draws without one can be placed.
#define TARGETS 8
static struct { uint64_t target; uint32_t draws, paired; } tg[TARGETS];
static int ntg;

static void window_close(uint64_t f) {
    if (!cal_ticks) cal_ticks = ticks_now(), cal_ns = kern_now_ns(), run_from = f;
    if (win_from) {
        stats_log(&win, "the last", f - win_from);
        char line[512];
        size_t o = 0;
        for (int i = 0; i < ntg && o < sizeof line - 64; i++)
            o += (size_t)snprintf(line + o, sizeof line - o, "%s %ux%u with %u colour targets: %u draws, %u found",
                                  i ? ";" : "", (unsigned)(tg[i].target >> 32),
                                  (unsigned)(tg[i].target >> 8 & 0xffffff), (unsigned)(tg[i].target & 0xff),
                                  tg[i].draws, tg[i].paired);
        if (ntg) rt_log("objmv: the last frame's depth targets:%s", line);
    }
    stats_add(&run, &win);
    memset(&win, 0, sizeof win);
    win_from = f;
}

static uint64_t target_area(uint64_t t) { return (t >> 32) * (t >> 8 & 0xffffff); }

// frame_count from the records themselves, for a frame with more depth targets than Frame.tc holds.
static void frame_walk(const Frame *c) {
    uint64_t big = 0;
    for (uint32_t i = 0; i < c->nrec; i++) {
        const Rec *r = rec_at(c, i);
        if (target_area(r->target) > target_area(big)) big = r->target;
    }
    scene_target = big;
    ntg = 0;
    for (uint32_t i = 0; i < c->nrec; i++) {
        const Rec *r = rec_at(c, i);
        int t = r->target >> 8 != big >> 8;   // by size: the passes with fewer colour targets too
        win.draws[t]++, win.st[t][r->status]++, win.kind[r->kind]++, win.merged[t] += r->merged;
        win.no_snap += r->lost == 1, win.overflow += r->lost == 2;
        int k = 0;
        while (k < ntg && tg[k].target != r->target) k++;
        if (k == ntg && ntg < TARGETS) tg[ntg++] = (typeof(tg[0])){r->target, 0, 0};
        if (k < ntg) tg[k].draws++, tg[k].paired += r->status == VK_OBJMV_PAIRED;
    }
}

// A complete frame's draws into the window's counts, from its counts by depth target. Those are in order of first
// appearance, so the largest target (the first of the largest area, as in frame_walk) and the summary's first TARGETS
// targets are those a walk over the records finds.
static void frame_count(const Frame *c) {
    const Frame *p = &fr[fi ^ 1];
    win.frames++, win.kept += c->kept, win.timed += (uint64_t)c->timed;
    win.chained += p->frame && p->frame + 1 == c->frame && !p->bad;
    if (c->tc_full) {
        frame_walk(c);
        return;
    }
    uint64_t big = 0;
    for (uint32_t i = 0; i < c->ntc; i++)
        if (target_area(c->tc[i].target) > target_area(big)) big = c->tc[i].target;
    scene_target = big;
    ntg = 0;
    for (uint32_t i = 0; i < c->ntc; i++) {
        const TargetCount *n = &c->tc[i];
        int t = n->target >> 8 != big >> 8;   // by size: the passes with fewer colour targets too
        win.draws[t] += n->draws, win.merged[t] += n->merged;
        for (int s = 0; s < 8; s++) win.st[t][s] += n->st[s];
        if (ntg < TARGETS) tg[ntg++] = (typeof(tg[0])){n->target, n->draws, n->st[VK_OBJMV_PAIRED]};
    }
    for (int k = 0; k < 5; k++) win.kind[k] += c->kinds[k];
    win.no_snap += c->lost[1], win.overflow += c->lost[2];
}

// The replay thread: the frame of a draw replayed now. A new frame makes the one being replayed the previous one.
static Frame *frame_for(uint64_t f) {
    Frame *c = &fr[fi];
    if (c->frame == f) return c;
    if (c->frame) frame_count(c);
    if (!win_from || f - win_from >= SUMMARY_FRAMES) window_close(f);
    fi ^= 1;
    c = &fr[fi];
    c->frame = f, c->nrec = 0, c->nbc = 0, c->boff = 0, c->kept = 0, c->kn = 0, c->rp = 0, c->bad = 0;
    if (c->scap) memset(c->slots, 0, (size_t)c->scap * sizeof *c->slots);
    c->timed = timing = (mix(0, f) & (TIMED_FRAMES - 1)) == 0;
    c->ntc = c->tc_full = 0;
    memset(c->kinds, 0, sizeof c->kinds), memset(c->lost, 0, sizeof c->lost);
    return c;
}

// Draw r of frame f into f's counts (note, once its status is set).
static void frame_add(Frame *f, Rec *r) {
    uint32_t i = 0;
    while (i < f->ntc && f->tc[i].target != r->target) i++;
    if (i == f->ntc) {
        if (f->ntc == FRAME_TARGETS) f->tc_full = 1, i = TGI_NONE;
        else f->tc[f->ntc++] = (TargetCount){.target = r->target};
    }
    r->tgi = (uint8_t)i;
    if (i != TGI_NONE) f->tc[i].draws++, f->tc[i].st[r->status]++;
    f->kinds[r->kind]++, f->lost[r->lost]++;
}

// ---- classification and the draw

// The vertex stage's bank s (c[s]) as the draw binds it; c4 from (c4a, c4s) for a merged run's draw.
static void bank(const VkExec *ex, int s, int c4o, uint64_t c4a, uint64_t c4s, uint64_t *addr, uint64_t *size) {
    if (s == 4 && c4o) {
        *addr = c4a, *size = c4s;
        return;
    }
    const p_bind_buf *b = &ex->ubo[NVN_SHADER_STAGE_VERTEX][s - 3];
    int bound = s - 3 < ex->ubo_hi[NVN_SHADER_STAGE_VERTEX] && b->addr;
    *addr = bound ? b->addr : 0, *size = bound ? b->size : 0;
}

// The kind of a draw whose vertex stage reads the uniform slots ubo, and its object block; 0: not a scene draw (it
// does not read the camera block).
static int objmv_classify(const VkExec *ex, uint32_t ubo, int c4o, uint64_t c4a, uint64_t c4s, uint8_t *slot,
                          uint64_t *addr, uint32_t *size) {
    if (!(ubo >> 3 & 1)) return 0;
    uint64_t a, n;
    for (int s = 4; s < 18; s++) {
        if (!(ubo >> s & 1)) continue;
        bank(ex, s, c4o, c4a, c4s, &a, &n);
        if (a && n == OBJ_BLOCK) {
            *slot = (uint8_t)s, *addr = a, *size = ROWS;   // rows 0-2
            return s == 7 ? VK_OBJMV_TERRAIN : VK_OBJMV_RIGID;
        }
    }
    return VK_OBJMV_OTHER;
}

// The last camera hash geo_note took and the snapshot bytes it took it of. vk_usnap.c usnap_begin writes a
// submission's copies before its walk and nothing writes them until the next submission's (a GPU write over a block
// drops the copy, so that vk_usnap_bytes no longer hands it out, and leaves its bytes), so within one submission the
// same pointer has the same bytes and the same hash. vk_objmv_submit, which vk_exec.c record_impl calls before the
// snapshot copies of each submission, on every path (the work callbacks' too), forgets it: the next copies may reuse
// the memory.
static const float *cam_vp;
static uint64_t cam_hash;

// What the motion pass needs to draw the draw again, from ex as of the draw (vk_objmv.h VkObjmvGeo). g->ok stays 0,
// and the draw keeps the camera's motion, for: a draw without depth test (the replay jitters only the draws that test
// depth, vk_exec_draw.c record_fixed, and its pixels need not be in the scene depth); a position stream read per
// instance, or instanced draws (one transform per draw is all the store keeps); byte indices (the replay widens them
// into a scratch copy that is gone by the pass); and primitives other than triangle lists and strips.
static void geo_note(const VkExec *ex, uint32_t op, const void *payload, VkObjmvGeo *g) {
    va_st va;
    memcpy(&va, &ex->pipe.vattr[0], sizeof va);
    if (!va.fmt || va.stream >= 16 || !ex->pipe.ds.dt || !ex->rt.depth) return;
    const vs_st *vs = &ex->pipe.vstream[va.stream];
    const NVNbufferRange *r = &ex->vbuf[va.stream];
    if (!r->address || vs->divisor || (r->size && r->size <= va.offset)) return;
    int prim;
    if (op == OP_DRAW) {
        const p_draw *d = payload;
        prim = d->prim, g->count = d->count, g->base = d->first, g->inst = d->instances, g->binst = d->base_instance;
    } else if (op == OP_DRAW_IDX) {
        const p_draw_idx *d = payload;
        prim = d->prim, g->itype = (uint8_t)d->itype, g->ibuf = d->ibuf, g->count = d->count, g->base = d->base_vertex;
        g->inst = d->instances, g->binst = d->base_instance;
    } else {
        const p_draw_idx_ind *d = payload;
        prim = d->prim, g->itype = (uint8_t)d->itype, g->ibuf = d->ibuf, g->ind = d->ind;
    }
    if (prim != NVN_DRAW_PRIMITIVE_TRIANGLES && prim != NVN_DRAW_PRIMITIVE_TRIANGLE_STRIP) return;
    if (g->inst > 1 || (op != OP_DRAW && g->itype != NVN_INDEX_TYPE_UNSIGNED_SHORT &&
                        g->itype != NVN_INDEX_TYPE_UNSIGNED_INT))
        return;
    g->op = (uint8_t)op, g->prim = (uint8_t)prim, g->vfmt = (uint8_t)va.fmt;
    g->vaddr = r->address + va.offset, g->vsize = r->size ? (uint32_t)(r->size - va.offset) : 0;
    g->vstride = vs->stride;
    g->zaddr = (uint64_t)(uintptr_t)ex->rt.depth->mem;
    uint32_t lv = ex->rt.has_dview ? ex->rt.dview.base_level : 0;
    g->zw = ex->rt.depth->d.width >> lv, g->zh = ex->rt.depth->d.height >> lv;
    if (ex->has_vp) memcpy(g->vp, ex->vp[0], sizeof g->vp);
    else g->vp[0] = g->vp[1] = 0, g->vp[2] = (float)ex->pass_w, g->vp[3] = (float)ex->pass_h;
    g->dr[0] = ex->depth_range[0], g->dr[1] = ex->depth_range[1];
    g->restart = op != OP_DRAW && ex->prim_restart.enable &&
                 ex->prim_restart.index == (g->itype == NVN_INDEX_TYPE_UNSIGNED_SHORT ? 0xffffu : 0xffffffffu);
    // The camera it was drawn with: the pass draws with the scene's (vk_dlss.c S.cam) and takes only draws of that one.
    // Runs of draws share it: the hash is kept with the snapshot pointer it was taken from (cam_vp)
    const float *vp = vk_usnap_bytes(ex->ubo[NVN_SHADER_STAGE_VERTEX][0].addr + 48, 64);
    if (!vp) return;
    if (vp != cam_vp) cam_vp = vp, cam_hash = vk_objmv_cam_hash(vp);
    g->cam = cam_hash;
    g->ok = 1;
}

uint64_t vk_objmv_cam_hash(const float vp[16]) {
    uint64_t h = 1;
    for (int i = 0; i < 16; i++) {
        uint32_t w;
        memcpy(&w, &vp[i], 4);
        h = mix(h, w);
    }
    return h;
}

// Rows 0-2 of a block (vk_objmv.h VkObjmvXform: a 3x4 row-major matrix, 12 floats) hold no NaN and no infinity, read
// from the exponent bits so that no compiler flag folds the test away. The pass multiplies them (vk_objmv_pass.c mvp).
static int rows_finite(const float *m) {
    for (int i = 0; i < 12; i++) {
        uint32_t w;
        memcpy(&w, &m[i], 4);
        if ((w & 0x7f800000u) == 0x7f800000u) return 0;
    }
    return 1;
}

static uint32_t note(const VkExec *ex, uint32_t op, const void *payload, int c4o, uint64_t c4a, uint64_t c4s) {
    // A scene pass, and the camera block bound at c3 (ubo[vertex][0]); what the shader reads comes below. The fields of
    // ex first, the depth target's sample count (behind a pointer) last.
    const p_set_rt *rt = &ex->rt;
    const p_bind_buf *cam = &ex->ubo[NVN_SHADER_STAGE_VERTEX][0];
    if (cam->size != CAM_BLOCK || !cam->addr || !ex->ubo_hi[NVN_SHADER_STAGE_VERTEX] || !rt->depth || rt->n < 1 ||
        !rt->color[0] || rt->depth->d.samples > 1)
        return VK_OBJMV_NONE;
    // Runs of draws share a program: the last entry first (the table is 1.3 MiB, a cache miss a draw otherwise)
    static ProgEnt *pe_last;
    ProgEnt *pe = pe_last && ex->prog && __atomic_load_n(&pe_last->serial, __ATOMIC_ACQUIRE) == ex->prog->serial
                      ? pe_last
                      : (pe_last = prog_ent(ex->prog));
    if (!pe) return VK_OBJMV_NONE;
    prog_touch(pe);   // (prog_ent touched it too when it looked it up: once a frame either way)
    uint32_t st = __atomic_load_n(&pe->state, __ATOMIC_ACQUIRE);
    uint8_t slot = 0;
    uint64_t addr = 0;
    uint32_t size = 0;
    int kind = VK_OBJMV_UNKNOWN;
    if (st & PE_INFO && !(kind = objmv_classify(ex, pe->ubo, c4o, c4a, c4s, &slot, &addr, &size))) return VK_OBJMV_NONE;
    Frame *f = frame_for(__atomic_load_n(&gfx_counters.frames, __ATOMIC_RELAXED) + 1);
    if (!sub_ordered) f->bad = 1;
    if (f->bad) return VK_OBJMV_NONE;
    uint32_t id = f->nrec;
    if (id >= REC_CHUNK * REC_CHUNKS || (!f->rc[id >> REC_SHIFT] &&
                                         !(f->rc[id >> REC_SHIFT] = plat_aligned_alloc(REC_CHUNK * sizeof(Rec), 64)))) {
        win.overflow++;
        return VK_OBJMV_NONE;
    }
    // The key, and its rank among the frame's draws of the key and the previous frame's draw of the same rank first:
    // that draw (the partner) is a record of the previous frame, no longer in cache, and is fetched while this draw's
    // record, geometry and bytes are noted
    Key k;
    if (op == OP_DRAW) {
        const p_draw *d = payload;
        k.ibuf = 0, k.count = d->count, k.base = d->first;
    } else if (op == OP_DRAW_IDX) {
        const p_draw_idx *d = payload;
        k.ibuf = d->ibuf, k.count = d->count, k.base = d->base_vertex;
    } else {
        const p_draw_idx_ind *d = payload;
        k.ibuf = d->ibuf, k.count = -1, k.base = 0;
    }
    if (st & PE_CODES) k.vs = pe->vs, k.fs = pe->fs;
    else stage_codes(ex->prog, &k.vs, &k.fs);
    uint32_t w = rt->depth->d.width, h = rt->depth->d.height, lv = rt->has_dview ? rt->dview.base_level : 0;
    k.target = (uint64_t)(w >> lv) << 32 | (uint64_t)(h >> lv) << 8 | (uint64_t)(uint8_t)rt->n;
    const uint64_t hk = key_hash(&k);
    const Frame *p = &fr[fi ^ 1];
    const int prev_ok = p->frame + 1 == f->frame && !p->bad;   // the previous frame's draws can be partners
    KeySlot *empty;
    KeyEnt *ke = key_find(f, hk, &k, &empty);
    if (ke) {
        rec_at(f, ke->last)->next = id;
    } else {
        if (!(ke = key_add(f, hk, &k, empty))) {
            win.overflow++;
            return VK_OBJMV_NONE;
        }
        const KeyEnt *pk = prev_ok ? key_prev(f, p, hk, &k) : NULL;
        ke->first = id, ke->n = 0, ke->cursor = pk ? pk->first : VK_OBJMV_NONE;
    }
    ke->last = id;
    const uint32_t rank = ke->n++;
    const int chained = p->frame && prev_ok;
    if (chained && ke->cursor != VK_OBJMV_NONE) __builtin_prefetch(rec_at(p, ke->cursor));
    Rec *r = rec_at(f, id);
    memset(r, 0, sizeof *r);
    r->ibuf = k.ibuf, r->vs = k.vs, r->fs = k.fs, r->target = k.target;
    r->kind = (uint8_t)kind, r->slot = slot, r->addr = addr, r->size = size;
    r->next = r->partner = VK_OBJMV_NONE, r->rank = rank;
    if (vk_objmv_mode >= VK_OBJMV_MODE_VECTORS && (kind == VK_OBJMV_RIGID || kind == VK_OBJMV_TERRAIN))
        geo_note(ex, op, payload, &r->g);
    f->nrec++;
    // The bytes the draw binds: the snapshot's (size is ROWS whenever it is not 0; objmv_classify alone sets it). A
    // block with a NaN or an infinity in its rows is not kept, so no pair is made of it on either side and the draw
    // keeps the camera's motion.
    if (size) {
        static int told;   // note runs on the replay thread only, as pe_last assumes
        const float *src = vk_usnap_bytes(addr, size);
        const int finite = src && rows_finite(src);
        if (finite) r->m = keep_bytes(f, src, size);
        r->lost = !src ? 1 : finite && !r->m ? 2 : 0;
        if (src && !finite && !told) {
            told = 1;
            rt_log("objmv: a draw's object matrix holds a NaN or an infinity: such draws keep the camera's motion "
                   "(logged once)");
        }
    }
    if (r->m)
        for (int i = 0; i < 3; i++) r->pos[i] = r->m[4 * i + 3];
    if (!chained) {
        r->status = VK_OBJMV_NO_PREV;
    } else if (ke->cursor == VK_OBJMV_NONE) {
        r->status = VK_OBJMV_NEW;
    } else {
        const Rec *q = rec_at(p, ke->cursor);
        r->partner = ke->cursor;
        ke->cursor = q->next;
        if (!r->m) {
            r->status = VK_OBJMV_NO_DATA;
        } else if (!q->m || q->kind != r->kind || q->size != r->size || q->slot != r->slot) {
            r->status = VK_OBJMV_MISMATCH;
        } else {
            float d2 = 0;
            for (int i = 0; i < 3; i++) d2 += (r->pos[i] - q->pos[i]) * (r->pos[i] - q->pos[i]);
            r->status = d2 <= JUMP * JUMP ? VK_OBJMV_PAIRED : VK_OBJMV_JUMPED;   // a NaN is rejected too
        }
    }
    if (!r->m && r->status != VK_OBJMV_NO_PREV) r->status = VK_OBJMV_NO_DATA;
    frame_add(f, r);
    return id;
}

uint32_t vk_objmv_draw(const VkExec *ex, uint32_t op, const void *payload) {
    if (!sub_live) return last_id = VK_OBJMV_NONE;
    if (!timing) return last_id = note(ex, op, payload, 0, 0, 0);
    uint64_t t0 = ticks_now();
    last_id = note(ex, op, payload, 0, 0, 0);
    win.ticks += ticks_now() - t0;
    return last_id;
}

// Marks draw id of the frame being replayed as drawn in a merged run, and counts it into its target's counts once.
static void mark_merged(uint32_t id) {
    Frame *f = &fr[fi];
    if (id >= f->nrec) return;
    Rec *r = rec_at(f, id);
    if (!r->merged && r->tgi != TGI_NONE) f->tc[r->tgi].merged++;
    r->merged = 1;
}

static void merged_run(const VkExec *ex, const p_draw_idx *d, const uint64_t *addr, const uint32_t *size, int n) {
    // last_id: the run's first draw, which op_draw_impl noted just before
    if (last_id != VK_OBJMV_NONE) mark_merged(last_id);
    for (int k = 1; k < n; k++) {
        last_id = note(ex, OP_DRAW_IDX, d, 1, addr[k], size[k]);
        if (last_id != VK_OBJMV_NONE) mark_merged(last_id);
    }
}

void vk_objmv_merged(const VkExec *ex, const p_draw_idx *d, const uint64_t *addr, const uint32_t *size, int n) {
    if (!sub_live) return;
    if (!timing) {
        merged_run(ex, d, addr, size, n);
        return;
    }
    uint64_t t0 = ticks_now();
    merged_run(ex, d, addr, size, n);
    win.ticks += ticks_now() - t0;
}

int vk_objmv_submit(int ordered, uint64_t fence) {
    static int told;
    sub_ordered = ordered, sub_fence = fence, cam_vp = NULL;
    sub_live = vk_temporal_wanted();
    if (!sub_live && !told) {
        told = 1;
        rt_log("objmv: no temporal upscaler (upscaler = dlss, fsr3 or fsr4) takes the motion vectors: the store notes "
               "no draw until one does (logged once)");
    }
    return sub_live;
}

uint64_t vk_objmv_fence(void) { return sub_fence; }

uint32_t vk_objmv_frame_draws(uint64_t frame) {
    const Frame *f = &fr[fi];
    return vk_objmv_on && f->frame == frame && !f->bad ? f->nrec : 0;
}

const VkObjmvGeo *vk_objmv_geo(uint32_t id) {
    const Frame *f = &fr[fi];
    if (!vk_objmv_on || id >= f->nrec) return NULL;
    const Rec *r = rec_at(f, id);
    return r->g.ok ? &r->g : NULL;
}

void vk_objmv_key(uint32_t id, uint64_t *ibuf, uint64_t *vs, uint64_t *fs) {
    const Frame *f = &fr[fi];
    *ibuf = *vs = *fs = 0;
    if (!vk_objmv_on || id >= f->nrec) return;
    const Rec *r = rec_at(f, id);
    *ibuf = r->ibuf, *vs = r->vs, *fs = r->fs;
}

uint32_t vk_objmv_last(void) { return last_id; }

int vk_objmv_get(uint32_t id, VkObjmvDraw *out) {
    const Frame *f = &fr[fi];
    if (!vk_objmv_on || id >= f->nrec) return 0;
    const Rec *r = rec_at(f, id);
    memset(out, 0, sizeof *out);
    out->kind = r->kind, out->status = r->status, out->rank = r->rank;
    out->now = (VkObjmvXform){r->addr, r->m, r->m ? r->size : 0, r->slot};
    if (r->partner != VK_OBJMV_NONE && (r->status == VK_OBJMV_PAIRED || r->status == VK_OBJMV_JUMPED)) {
        const Rec *q = rec_at(&fr[fi ^ 1], r->partner);
        out->prev = (VkObjmvXform){q->addr, q->m, q->size, q->slot};
    }
    return 1;
}

int vk_objmv_prev(uint32_t id, VkObjmvXform *now, VkObjmvXform *prev) {
    VkObjmvDraw d;
    if (!vk_objmv_get(id, &d) || d.status != VK_OBJMV_PAIRED) return 0;
    *now = d.now, *prev = d.prev;
    return 1;
}

// DKB_OBJMV: 0 to 4 (vk_objmv.h) or ab (mode 2, the pass in the B blocks of DKB_AB only), -1 for anything else (off).
// Read once for the run by whichever asks first, the recording threads for their first uniform list (nvn_ubo_obj_on,
// the snapshot's RNG_OBJ flags) or the replay's first submission (vk_objmv_init), so that both go by the same value.
static int objmv_setting(int *ab) {
    static int got;   // (mode + 2) | ab << 8; 0: not read yet
    int g = __atomic_load_n(&got, __ATOMIC_ACQUIRE);
    if (!g) {
        const char *v = cfg_value("DKB_OBJMV");
        int a = !strcmp(v, "ab");
        int m = a ? VK_OBJMV_MODE_VECTORS : v[0] >= '0' && v[0] <= '4' && !v[1] ? v[0] - '0' : -1;
        int want = (m + 2) | a << 8;
        g = __atomic_compare_exchange_n(&got, &g, want, 0, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE) ? want : g;
    }
    *ab = g >> 8;
    return (g & 0xff) - 2;
}

// nvn_api.h: the recording threads flag the blocks the store reads (RNG_OBJ) only while it is on.
int nvn_ubo_obj_on(void) {
    int ab;
    return objmv_setting(&ab) > 0;
}

void vk_objmv_init(void) {
    static int done;
    if (done++) return;
    const char *v = cfg_value("DKB_OBJMV");   // as read for the log; the mode is the one objmv_setting read first
    int ab, m = objmv_setting(&ab);
    if (m < 0) {
        rt_log("objmv: DKB_OBJMV=%s is not 0, 1, 2, 3, 4 or ab: off", v);
        m = 0;
    }
    vk_objmv_mode = m, vk_objmv_on = m != 0, vk_objmv_ab = ab;
    if (!vk_objmv_on) return;
    const char *np = cfg_get("DKB_OBJMV_PROGS");   // a test tool: a smaller program table (see the table above)
    const long n = np ? strtol(np, NULL, 10) : 0;
    if (n >= 256 && n <= (long)PROGS && !(n & (n - 1))) {
        progs_mask = (uint32_t)n - 1;
        rt_log("objmv: the program table uses %ld of its %u entries (DKB_OBJMV_PROGS)", n, PROGS);
    }
    static const char *const what[] = {"", "the store alone", "the rigid and terrain draws that moved drawn into the "
                                       "motion vectors", "as 2, and the motion vectors shown in place of the picture",
                                       "every rigid and terrain draw with a partner drawn into the motion vectors "
                                       "(the consistency test), shown in place of the picture"};
    rt_log("objmv: keeping the object transform of each rigid and terrain scene draw for one frame (DKB_OBJMV=%s, "
           "%s%s)", v, what[m], ab ? ", in the B blocks of DKB_AB only" : "");
}

void vk_objmv_exit_log(void) {
    static int done;
    if (!vk_objmv_on || done++) return;
    Stats t = run;   // read while the replay may still note a draw: a log line, not a measurement to the draw
    stats_add(&t, &win);
    uint64_t now = __atomic_load_n(&gfx_counters.frames, __ATOMIC_RELAXED) + 1;
    stats_log(&t, "run total from the first scene frame:", run_from && now > run_from ? now - run_from : 0);
    if (vk_objmv_mode >= VK_OBJMV_MODE_VECTORS) vk_objmv_pass_log("run total");
}
