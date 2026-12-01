// DKB_OBJMV (issue #580): for every scene draw of a rigid mesh, a terrain chunk or a skinned mesh, the transform its
// object had in the previous frame (a skinned mesh's: its bone palette), for per-object motion vectors. The temporal
// upscalers get vectors from the camera alone (vk_dlss.c, shaders/dlss_mv.comp), so what moves by itself smears; the
// game has no velocity pass, and by the time the main pass is replayed it has already written the next frame's object
// blocks over the ones of the frame before (measured on frame captures: 1 to 4 % of the blocks that changed still held
// last frame's bytes). So the replay keeps them. This file is the store and its lookup; vk_objmv_pass.c draws the
// rigid, terrain and skinned draws again with them, into the motion vectors. DKB_OBJMV=1 turns the store on alone, 2
// and up the pass too (vk_objmv.h, the modes); 0 (the default), every hook is one test of vk_objmv_on.
//
// Scene draws. A draw into a pass with a single-sampled depth target and a colour target whose vertex stage reads the
// camera block (c3, 0x980 bytes, vk_dlss.c CAM_BLOCK), as vk_dlss.c vk_dlss_scene_draw finds the scene. Which uniform
// slots the vertex stage reads comes from the pipeline's reflection, noted per program where vk_exec_draw.c
// prepare_draw finds the pipeline (vk_objmv_note_info): a program's very first draw is not classified yet.
//
// Kinds (objmv_classify), from the vertex stage's slots and the bound block sizes alone:
// - the object block is the lowest slot from c4 on that the stage reads and whose bound block is 256 bytes, and its
//   rows 0-2 are the 3x4 row-major world matrix. In c7 it is a terrain chunk (whose shader also reads larger shared
//   blocks in c4 to c6), in c4 to c6 a rigid mesh (some read a shared 0x1e0-byte c4 and their own block in c6, some
//   only c5);
// - else, a c4 the stage reads whose size is a whole number of 48-byte 3x4 matrices up to 8 KiB is a palette of
//   world-space bone matrices: a skinned mesh;
// - else nothing is kept (VK_OBJMV_OTHER).
// On two frame captures of the scene with Donkey Kong and Pauline, this rule and an offline rule checked against the
// shaders' SPIR-V gave the same kind to 833,505 of the 833,506 draws that read the camera; the other was a program's
// first draw. (That was measured before the palette rule above: a draw that reads only a shared c4 of 0x1e0 bytes is
// counted as skinned in mode 1 now, although skin_note refuses it from mode 2 on.)
//
// Pairing. A uniform block's address never repeats on the next frame (the game alternates between two copies), so the
// key is what the vertex fetch draws: index buffer, index count (left out for indirect draws), base vertex, the
// vertex and fragment stage code (one lowered buffer per NVN 2 stage, nvn2_lower.cpp), and the depth target's size and
// colour target count (so that a probe or half-size pass drawing the same mesh does not shift the ranks of the main
// pass). The k-th draw of a key in a frame is paired with the k-th of that key in the frame before; a pair whose
// position (rows: the matrix's translation column; palettes: the mean of the bones' translations) moved more than JUMP
// is rejected. That catches instances of one mesh that changed places in the draw order, which the game does even with
// the camera still; such a draw then has no partner (it keeps the camera's motion) rather than another instance's. A
// skinned mesh moves faster than that, and gets a second look (nearest): the draw of its key in the previous frame
// nearest to it within a limit becomes its partner. No draw of the previous frame is the partner of two draws of a
// frame (skin_pair). Each frame keeps its keys in a list in order of first appearance, with a small hash table of slots
// over it (KeyEnt, KeySlot): a draw probes its own frame's table once (a miss leaves the free slot the new key goes
// into), and a key new in the frame is looked for in the previous frame's list where the last one was found, in its
// table only when that fails. No lookup reads a record.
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
// for the CPU. Kept per draw: rows 0-2 (48 bytes) of a rigid mesh's or terrain chunk's object block, the whole palette
// of a skinned mesh (one copy per palette, submission and frame: keep_palette). Two frames are kept, in chunks that
// never move, so the bytes the lookup hands out stay valid until the replay starts the next frame.
//
// Skinned draws, from mode 2 on: which attributes hold the bone indices and weights and how many influences the vertex
// shader reads (skin_note, from the shader's SPIR-V and the draw's vertex formats), and whether the position stream
// moves between two buffers from frame to frame (the faces' morph targets, which the CPU rewrites every frame), whose
// last frame the pass keeps on the GPU (vk_objmv_pass.c, the history).
#include <math.h>
#include <stddef.h>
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
// objmv_classify, the c4 palettes too) so that the snapshot mirrors them, and changes with them.
#define CAM_BLOCK 0x980u       // c3, the camera block (vk_dlss.c CAM_BLOCK)
#define OBJ_BLOCK 0x100u       // a rigid mesh's or terrain chunk's own block
#define ROWS 48u               // rows 0-2 of it: a 3x4 row-major matrix
#define BONE 48u               // a palette's bone: a 3x4 row-major matrix too
#define PALETTE_MAX 0x2000u    // the largest palette kept (the largest measured: 0x1b00, 144 bones)
// Largest position change accepted between the two frames of a pair, in world units. In two scenes (Donkey Kong and
// Pauline; a level with about 2,900 rigid draws a frame), with the camera still and moving, the pairs this store made
// that a pairing from frame captures also made moved by at most 0.69 (rigid; skinned 0.25); the partners its ranks gave
// that were another instance of the mesh were 1.35 to 274 apart, but for one at 0.42. In two more levels the few rigid
// draws that moved more than 1 a frame did so by 2 to 430 units, objects put elsewhere (pooled, most likely) as often
// as fast ones. 1 allows 30 units a second at 30 fps; faster motion keeps the camera's vector.
#define JUMP 1.0f
// Skinned meshes move faster than that. In a walk through the Canyon (the pairs' distances measured with DKB_OBJMV=4)
// a palette whose key had one draw in each frame moved up to 2.4 units a frame (Donkey Kong's body; 2.2 and 2.0 for two
// palettes whose bones lie within 0.05 to 0.2 of their mean), and those that moved 5 units or more were teleports or
// another instance; where a key had several draws, the partners of another instance lay at least 10.6 spreads away (the
// RMS distance of the bones from their mean), the right ones at most 3.5. So a palette that moved more than JUMP from
// its partner by rank gets a second look (nearest): with one draw of its key in the last frame and none before it in
// this one, that draw is its partner up to JUMP_MAX away (taken back if a second draw of the key follows in the frame);
// otherwise the nearest draw of the key in the last frame within SPREAD_JUMP spreads (at least JUMP, at most JUMP_MAX)
// is. Rigid draws keep JUMP: the few that moved more did so by 2 to 430 units, objects moved elsewhere (pooled, most
// likely) as often as fast ones.
#define SPREAD_JUMP 4.0f
#define JUMP_MAX 4.0f
#define NEAREST_MAX 256        // draws of the key looked at for the nearest one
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
    // From mode 2 on, for a vertex stage that reads c3 and c4 (PE_INFO; spv_scan): bit 4 * L + c, component c of the
    // input at Location L is read; c4dyn, how many reads of c4 take their offset from a value computed in the shader.
    uint64_t comp;
    uint32_t c4dyn;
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
            stale->vs = stale->fs = 0, stale->ubo = 0, stale->comp = 0, stale->c4dyn = 0;
            __atomic_store_n(&stale->serial, s, __ATOMIC_RELEASE);
            __atomic_add_fetch(&progs_taken, 1, __ATOMIC_RELAXED);
            return prog_fill(stale, p);
        }
    }
    if (!__atomic_exchange_n(&progs_full, 1, __ATOMIC_RELAXED))
        rt_log("objmv: the program table is full where a program looked: its draws are not classified (logged once)");
    return NULL;
}

// What a skinned mesh's vertex stage reads, from its SPIR-V (the shader translator's output for the lowered NVN 2
// code): the components of each vertex input Location it reads, and how many of its reads of c4 take the offset from a
// value the shader computed. The translator declares every input Location as its own four-component variable and reads
// it one component at a time (an access chain with a constant index), and names the vertex stage's constant bank n
// "vp_c<n>". A skinning shader reads one 3x4 matrix of the palette per influence, 12 floats at index * 48 + row, so its
// c4 reads at computed offsets are 12 times its influences: 84 in Donkey Kong's head shader (7 influences, bone
// indices from Locations 6 and 7, weights from 4 and 5), 60 (5) and 96 (8) in two others disassembled for issue #580.
// Once per program, at its first prepared draw.
static void spv_scan(const GfxShader *s, uint64_t *comp, uint32_t *c4dyn) {
    *comp = 0, *c4dyn = 0;
    uint64_t nw = 0;
    const uint32_t *w = s ? gfx_shader_spirv(s, &nw) : NULL;
    if (!w || nw < 5 || w[0] != 0x07230203u || !w[3] || w[3] > (1u << 22)) return;
    uint32_t bound = w[3], c4 = 0;
    // per id: 1 + the Location of an Input variable (0: none); constants: 1 + the value (0: not a constant)
    uint8_t *loc = calloc(bound, 1), *input = calloc(bound, 1);
    uint32_t *cval = calloc(bound, sizeof *cval);
    if (!loc || !input || !cval) goto done;
    for (uint64_t i = 5; i < nw;) {
        uint32_t op = w[i] & 0xffffu, wc = w[i] >> 16;
        if (!wc || i + wc > nw) break;
        const uint32_t *a = w + i + 1;
        if (op == 5 && wc >= 3 && a[0] < bound && !strncmp((const char *)&a[1], "vp_c4", 4 * (wc - 2)))   // OpName
            c4 = a[0];
        else if (op == 71 && wc >= 4 && a[0] < bound && a[1] == 30 && a[2] < 16)   // OpDecorate .. Location
            loc[a[0]] = (uint8_t)(a[2] + 1);
        else if (op == 59 && wc >= 4 && a[1] < bound && a[2] == 1)   // OpVariable, StorageClass Input
            input[a[1]] = 1;
        else if (op == 43 && wc >= 4 && a[1] < bound && a[2] < 0xffffffffu)   // OpConstant (32 bits)
            cval[a[1]] = a[2] + 1;
        else if ((op == 65 || op == 66) && wc >= 5 && a[2] < bound) {   // OpAccessChain, OpInBoundsAccessChain
            uint32_t base = a[2];
            if (input[base] && loc[base]) {
                uint32_t ix = a[3] < bound ? cval[a[3]] : 0;
                *comp |= (ix && ix <= 4 ? 1ull << (ix - 1) : 15ull) << (4 * (loc[base] - 1));
            } else if (c4 && base == c4) {
                int dyn = 0;
                for (uint32_t k = 4; k < wc - 1; k++) dyn |= a[k] >= bound || !cval[a[k]];
                *c4dyn += (uint32_t)dyn;
            }
        } else if (op == 61 && wc >= 4 && a[2] < bound && input[a[2]] && loc[a[2]]) {   // OpLoad of a whole input
            *comp |= 15ull << (4 * (loc[a[2]] - 1));
        }
        i += wc;
    }
done:
    free(loc), free(input), free(cval);
}

// Every recording thread calls it at every draw it prepares: after the first, one compare with the thread's last entry
// (runs of draws share a program) or one probe of the table.
void vk_objmv_note_info(const prog_t *prog, const VkPipeInfo *info, const GfxShader *vs) {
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
    // A stage that reads the camera and c4 may skin (objmv_classify). The scan goes into locals and is stored with
    // ubo, ahead of PE_INFO that publishes it: another thread may have set PE_INFO for this entry already, and two
    // threads that both scan store the same values.
    uint64_t comp = 0;
    uint32_t c4dyn = 0;
    if (vk_objmv_mode >= VK_OBJMV_MODE_VECTORS && (ubo >> 3 & 1) && (ubo >> 4 & 1)) spv_scan(vs, &comp, &c4dyn);
    e->comp = comp, e->c4dyn = c4dyn;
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
#define KINDS (VK_OBJMV_SKINNED + 1)   // Rec.kind's values, VK_OBJMV_RIGID.. (0: none)
#define SK_SHIFT 8
#define SK_CHUNK (1u << SK_SHIFT)
#define SK_CHUNKS 64              // 16,384 skinned layouts a frame (Frame.sc)

// A draw's key (see Pairing above), as the key table's entries hold it.
typedef struct {
    uint64_t ibuf, vs, fs;           // index buffer (0: none), vertex and fragment stage code
    uint64_t target;                 // the depth target's width << 32 | height << 8 | colour target count
    int32_t count, base;             // index or vertex count (-1: an indirect draw), base vertex (first vertex)
} Key;

// Rec.flags
#define REC_MOVING 1u   // skinned: its position stream is at another address than its partner's
                        // (vk_objmv_moving_partner)
#define REC_TAKEN 2u    // a skinned draw of the next frame has it as its partner (skin_pair): set while that frame is
                        // noted, so a record's own frame never sees it

typedef struct {
    // What the pairing reads of a partner in the previous frame (note) comes first, in 32 bytes, which note prefetches:
    // the chunks are 64-byte aligned and the record size a multiple of 64 (192 bytes), so they are one line, and so are
    // the bytes after them up to 64, where the shared-partner rule marks a partner (flags)
    const float *m;                  // the kept bytes (size of them), NULL: none
    float pos[3];
    uint32_t next;                   // the next draw of the key in the frame
    uint32_t size;
    uint8_t kind, slot, status;
    uint8_t lost;                    // 1: the snapshot lacked the block; 2: the frame's byte store was full
    uint8_t merged;                  // drawn as an instance of a merged run (vk_objmv_merged)
    uint8_t tgi;                     // its depth target's counts in Frame.tc; TGI_NONE: none (frame_count walks)
    uint8_t skv;                     // skinned, mode 2 on: 1 + the bone rule's verdict (skin_note, SK_*); 0: not asked
    uint8_t flags;                   // REC_MOVING, REC_TAKEN
    uint32_t partner;                // the previous frame's draw of the key and rank (skinned: or the nearest one)
    uint32_t rank;
    uint32_t sk;                     // skinned and taken by the bone rule: its attributes in Frame.sc; VK_OBJMV_NONE
    uint64_t ibuf, vs, fs, target;   // the key's parts that vk_objmv_key and frame_count read
    uint64_t addr;
    VkObjmvGeo g;                    // mode 2 and up (geo_note); g.ok 0 otherwise
} Rec;
_Static_assert(sizeof(Rec) == 192 && offsetof(Rec, merged) == 32 && offsetof(Rec, flags) < 64,
               "a record is three cache lines, the pairing's fields in the first");

// A frame's keys are a list in order of first appearance (KeyEnt, 64 bytes, written one after another) and a hash table
// of 8-byte slots over it (KeySlot, cleared as the frame begins: 64 KiB at 8,192 slots). A probe reads slots until an
// empty one, and a list entry only where a slot's tag matches: the table a frame probes is an eighth of what 64-byte
// entries would take. The list holds the key itself, so no probe reads a record; a slot's tag and the key decide, and
// a table that grows hashes its keys again (key_add), so the entry need not hold the hash.
typedef struct {
    Key k;
    uint32_t first, last, n;         // the key's draws in this frame
    uint32_t cursor;                 // the previous frame's next draw of the key not paired yet
    uint32_t pfirst;                 // the previous frame's first draw of the key, where nearest starts
    uint8_t pone;                    // the previous frame had one draw of the key (nearest's one-draw limit)
    uint8_t back;                    // its first draw is paired by the one-draw limit: taken back if a second one comes
    uint16_t free_prev;              // unclaimed previous draws of keys within the nearest-search bound
} KeyEnt;
_Static_assert(sizeof(KeyEnt) == 64, "a key entry is one cache line");

typedef struct {
    uint32_t tag;                    // key_tag of the key's hash; 0: a free slot
    uint32_t idx;                    // the key's entry in Frame.keys
} KeySlot;

// A frame's draws into one depth target (Rec.target), counted as note finishes each draw and as vk_objmv_merged marks
// it, so that frame_count adds up the targets instead of walking every record.
// The bone rule's verdicts on skinned draws (skin_note), counted per frame in the summary
enum { SK_TAKEN, SK_NOGEO, SK_NOINDEX, SK_LAYOUT, SK_WEIGHTS, SK_LOADS, SK_RANGE, SK_FULL, SK_N };
static const char *const sk_what[SK_N] = {"taken", "not drawable (as rigid draws)", "no integer attribute read",
                                          "index components not from x", "weights not where the rule expects them",
                                          "palette reads not 12 per influence", "an attribute not bound per vertex",
                                          "the frame's array of skinned draws full"};

typedef struct {
    uint64_t target;
    uint32_t draws, merged;
    uint32_t st[8];                  // by status (VK_OBJMV_PAIRED..)
    uint32_t skin[SK_N];             // skinned, mode 2 on: by the bone rule's verdict (Rec.skv)
    uint32_t moving;                 // of them, REC_MOVING
} TargetCount;

typedef struct {
    uint64_t frame;                  // gfx_counters.frames + 1 while its draws were replayed; 0: none
    uint32_t nrec, pass_draws;       // draws already visible to the motion pass keep their partners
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
    uint32_t kinds[KINDS], lost[3];
    uint32_t shared;                 // its skinned draws whose pairing the shared-partner rule changed (skin_pair)
    VkObjmvSkin *sc[SK_CHUNKS];      // the bone attributes of its skinned draws (Rec.sk), nsk of them
    uint32_t nsk;
} Frame;
static Frame fr[2];
static int fi;                       // fr[fi]: the frame being replayed; fr[fi ^ 1]: the one before
static uint32_t last_id = VK_OBJMV_NONE;
static int sub_ordered = 1;
static int sub_live;                 // a temporal upscaler takes the vectors: the store notes this submission's draws
static uint64_t sub_fence;           // the value the submission being replayed signals
static uint32_t pal_gen = 1;         // the palette table's entries of this submission and frame (keep_palette)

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

// The palettes already kept in this submission and frame, so that the draws of one skeleton keep one copy. A later
// submission may bind the same range with other bytes, and a GPU write in between takes the snapshot's copy away
// (vk_usnap_drops), so both are part of the entry; a new frame starts again, as a copy lives in its frame's chunks.
// Entries of another pal_gen are free. A full probe keeps another copy of the same bytes.
#define PALS 256
#define PAL_PROBE 8
static struct { uint64_t addr, drops; const float *m; uint32_t size, gen; } pals[PALS];

static const float *keep_palette(Frame *f, uint64_t addr, uint32_t size, const void *src) {
    const uint64_t drops = vk_usnap_drops();
    uint32_t i = (uint32_t)mix(addr, size) & (PALS - 1);
    for (int k = 0; k < PAL_PROBE; k++, i = (i + 1) & (PALS - 1)) {
        if (pals[i].gen != pal_gen) {
            const float *m = keep_bytes(f, src, size);
            if (m) pals[i].addr = addr, pals[i].size = size, pals[i].drops = drops, pals[i].m = m;
            if (m) pals[i].gen = pal_gen;
            return m;
        }
        if (pals[i].addr == addr && pals[i].size == size && pals[i].drops == drops) return pals[i].m;
    }
    return keep_bytes(f, src, size);
}

static void pal_next(void) {   // a new submission or frame: the table's entries are free
    if (!++pal_gen) pal_gen = 1;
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
        if (s->tag == tag && key_same(&f->keys[s->idx].k, k)) return &f->keys[s->idx];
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
            const uint64_t hj = key_hash(&f->keys[j].k);
            uint32_t i = (uint32_t)hj & (cap - 1);
            while (t[i].tag) i = (i + 1) & (cap - 1);
            t[i] = (KeySlot){key_tag(hj), j};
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
    e->k = *k;
    return e;
}

// The previous frame p's entry of key k (hash h), for a key new in frame f, or NULL. The frames draw their keys in
// nearly the same order, so p's keys are tried first at f's running position (f->rp, the entry after the last one
// found), which reads them one after another; else p's table, and the position goes on from the key found there.
// Each key is once in a frame's list, so both find the same entry. The entry the next new key will be compared with is
// fetched now.
static const KeyEnt *key_prev(Frame *f, const Frame *p, uint64_t h, const Key *k) {
    const KeyEnt *e = f->rp < p->kn ? &p->keys[f->rp] : NULL;
    if (!e || !key_same(&e->k, k)) {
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
    uint64_t kind[KINDS], no_snap, overflow;
    uint64_t draws[2], st[2][8];     // [0] the largest target, [1] smaller ones
    uint64_t merged[2];              // of the draws, those vk_objmv_merged noted
    uint64_t kept;                   // bytes kept, summed over the frames
    uint64_t ticks;                  // time in the replay thread's hooks, in the frames that take it (Frame.timed)
    uint64_t timed;                  // of the frames, those
    uint64_t skin[SK_N];             // skinned draws into targets of the scene's size by the bone rule's verdict (SK_*)
    uint64_t moving;                 // of them, with a position stream at another address than the partner's
    uint64_t shared;                 // skinned draws whose pairing the shared-partner rule changed (Frame.shared)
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
           "%.1f, terrain %.1f, skinned %.1f, other %.1f, program not known yet %.2f, block not in the snapshot %.2f); "
           "into depth targets of the scene's size (%ux%u) %.1f draws (%.1f in merged runs): last frame's transform "
           "found for %.1f (%.2f%%), rejected by the position check %.2f, of another kind or slot %.2f, none found "
           "%.2f; into smaller targets %.1f draws (%.1f in merged runs): found %.1f (%.2f%%), rejected %.2f, none "
           "found %.2f; kept %.1f KiB (%.1f for two frames); the store took %.3f ms a frame (timed in one frame of %u)",
           what, (unsigned long long)frames, (unsigned long long)s->frames, (unsigned long long)s->chained,
           (double)(s->draws[0] + s->draws[1]) / fn, s->kind[VK_OBJMV_RIGID] / fn, s->kind[VK_OBJMV_TERRAIN] / fn,
           s->kind[VK_OBJMV_SKINNED] / fn, s->kind[VK_OBJMV_OTHER] / fn, s->kind[VK_OBJMV_UNKNOWN] / fn,
           s->no_snap / fn,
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
    if (vk_objmv_mode < VK_OBJMV_MODE_VECTORS) return;
    const uint64_t *k = s->skin;
    rt_log("objmv: %s %llu frames, skinned draws into targets of the scene's size per frame, by the bone rule "
           "(skin_note): %.1f %s, %.2f %s, %.2f %s, %.2f %s, %.2f %s, %.2f %s, %.2f %s, %.2f %s; %.1f with a position "
           "stream at another address than in the last frame (morph targets); %llu skinned draws (%.3f a frame) not "
           "paired with the draw another draw of the frame had as its partner already (the shared-partner rule)",
           what, (unsigned long long)frames, k[SK_TAKEN] / fn, sk_what[SK_TAKEN], k[SK_NOGEO] / fn, sk_what[SK_NOGEO],
           k[SK_NOINDEX] / fn, sk_what[SK_NOINDEX], k[SK_LAYOUT] / fn, sk_what[SK_LAYOUT], k[SK_WEIGHTS] / fn,
           sk_what[SK_WEIGHTS], k[SK_LOADS] / fn, sk_what[SK_LOADS], k[SK_RANGE] / fn, sk_what[SK_RANGE],
           k[SK_FULL] / fn, sk_what[SK_FULL], s->moving / fn, (unsigned long long)s->shared, s->shared / fn);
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
        if (r->skv && !t) win.skin[r->skv - 1]++, win.moving += (r->flags & REC_MOVING) != 0;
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
    win.shared += c->shared;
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
        if (!t) {
            for (int s = 0; s < SK_N; s++) win.skin[s] += n->skin[s];
            win.moving += n->moving;
        }
        if (ntg < TARGETS) tg[ntg++] = (typeof(tg[0])){n->target, n->draws, n->st[VK_OBJMV_PAIRED]};
    }
    for (int k = 0; k < KINDS; k++) win.kind[k] += c->kinds[k];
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
    c->shared = 0, c->nsk = 0, c->pass_draws = 0;
    pal_next();   // the palettes kept so far are in the frame that ends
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
    if (i != TGI_NONE) {
        TargetCount *n = &f->tc[i];
        n->draws++, n->st[r->status]++;
        if (r->skv) n->skin[r->skv - 1]++, n->moving += (r->flags & REC_MOVING) != 0;
    }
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
    if (ubo >> 4 & 1) {
        bank(ex, 4, c4o, c4a, c4s, &a, &n);
        if (a && n >= BONE && n <= PALETTE_MAX && n % BONE == 0) {
            *slot = 4, *addr = a, *size = (uint32_t)n;
            return VK_OBJMV_SKINNED;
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
    g->op = (uint8_t)op, g->prim = (uint8_t)prim, g->vfmt = (uint8_t)va.fmt, g->dw = (uint8_t)ex->pipe.ds.dw;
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

// The n floats at m hold no NaN and no infinity, read from the exponent bits so that no compiler flag folds the test
// away: a rigid or terrain block's rows 0-2 (vk_objmv.h VkObjmvXform, 12 floats) or a skinned draw's palette (12 a
// bone), which the pass multiplies (vk_objmv_pass.c mvp, objmv_skin.vert). No early exit, so that the loop vectorizes.
static int floats_finite(const float *m, uint32_t n) {
    uint32_t bad = 0;
    for (uint32_t i = 0; i < n; i++) {
        uint32_t w;
        memcpy(&w, &m[i], 4);
        bad |= (w & 0x7f800000u) == 0x7f800000u;
    }
    return !bad;
}

// ---- skinned draws

static uint32_t attr_fmt(const VkExec *ex, int l) {   // the NVN format of vertex attribute l, 0: none
    va_st va;
    memcpy(&va, &ex->pipe.vattr[l], sizeof va);
    return va.fmt;
}

// Vertex attribute l as the draw binds it: its NVN format, its stream's address plus the attribute's offset, the bytes
// of the stream's range from there (0: to the end of its backing) and the stride. 0: none, or read per instance.
static int attr_range(const VkExec *ex, int l, uint8_t *fmt, uint64_t *addr, uint32_t *size, uint32_t *stride) {
    va_st va;
    memcpy(&va, &ex->pipe.vattr[l], sizeof va);
    if (!va.fmt || va.stream >= 16) return 0;
    const vs_st *vs = &ex->pipe.vstream[va.stream];
    const NVNbufferRange *r = &ex->vbuf[va.stream];
    if (!r->address || vs->divisor || (r->size && r->size <= va.offset)) return 0;
    *fmt = (uint8_t)va.fmt, *addr = r->address + va.offset, *size = r->size ? (uint32_t)(r->size - va.offset) : 0;
    *stride = vs->stride;
    return 1;
}

// Each layout the rule meets, once in the log: the Locations and components read, their formats, the verdict.
static void skin_log(const VkExec *ex, const ProgEnt *pe, int verdict, int nb) {
    static uint64_t seen[64];
    static int nseen;
    uint64_t h = mix(mix(pe->comp, pe->c4dyn), (uint64_t)verdict);
    for (int l = 1; l < 16; l++) h = mix(h, pe->comp >> (4 * l) & 15 ? attr_fmt(ex, l) : 0);
    for (int i = 0; i < nseen; i++)
        if (seen[i] == h) return;
    if (nseen == 64) return;
    seen[nseen++] = h;
    char line[400];
    size_t o = 0;
    for (int l = 1; l < 16 && o < sizeof line - 40; l++) {
        uint32_t m = pe->comp >> (4 * l) & 15;
        if (!m) continue;
        int type = GFX_TYPE_FLOAT;
        uint32_t f = attr_fmt(ex, l);
        if (f) vk_vertex_format((int)f, &type);
        o += (size_t)snprintf(line + o, sizeof line - o, " %d:%s%s%s%s fmt 0x%02x %s", l, m & 1 ? "x" : "",
                              m & 2 ? "y" : "", m & 4 ? "z" : "", m & 8 ? "w" : "", f,
                              !f ? "unbound" : type == GFX_TYPE_FLOAT ? "float" : "int");
    }
    rt_log("objmv: skinned vertex layout (program serial %llu): Locations read%s; %u palette reads at computed "
           "offsets; %s%s%d influences", (unsigned long long)pe->serial, o ? line : " none", pe->c4dyn,
           sk_what[verdict], verdict == SK_TAKEN ? ", " : ", the draw keeps the camera's motion; ", nb);
}

// The bone rule, from what the vertex stage reads (ProgEnt.comp and .c4dyn, spv_scan) and the draw's vertex formats:
// - the bone indices are the attributes the shader reads at Locations 1 to 15 that the draw binds with an integer
//   format, at most two, read from component x on (and the first one whole when there are two): influence k is
//   component k % 4 of the (k / 4)-th of them, so there are as many influences as components read;
// - each one's weights are at its Location minus 2, read in the same components, in a float or normalized format; one
//   influence may have no weight attribute at all (weight 1);
// - and the shader reads 12 floats of c4 at a computed offset per influence (one 3x4 matrix each).
// All three must agree, or the draw keeps the camera's motion. In this game the indices are at Locations 6 and 7 and
// the weights at 4 and 5 (the shaders disassembled for issue #580, and the three counts above, which come from
// different places). A weight past the shader's count is never read (vertices whose data has one were found), so the
// count must be the shader's and not the vertex data's.
//
// The rule's verdict depends on nothing but ProgEnt.comp, ProgEnt.c4dyn and the formats of the Locations comp reads
// (an unread Location's format is never looked at), so it is kept by exactly those in a small table (SkinRule); a draw
// whose layout is there takes it from there. Whether the attributes are bound per vertex (SK_RANGE) depends on the
// draw's streams, and skin_note asks it every time.
#define SKIN_RULES 128
typedef struct {
    uint64_t comp, fmt[2];           // the key: ProgEnt.comp; the formats of Locations 1-8 and 9-15 read, a byte each
    uint32_t c4dyn;
    uint8_t used;
    uint8_t verdict;                 // SK_TAKEN, or what the rule refused
    uint8_t na, nb, wone, loc[2];    // index attributes, influences, no weights; the index attributes' Locations
    uint8_t logged;                  // bit v: skin_log has seen verdict v of this layout
} SkinRule;
static SkinRule skin_rules[SKIN_RULES];

static void skin_rule(const VkExec *ex, const ProgEnt *pe, SkinRule *e) {
    int na = 0, nb = 0, verdict = SK_TAKEN;
    uint32_t m[2] = {0, 0};
    e->wone = 0;
    for (int l = 1; l < 16; l++) {
        uint32_t c = pe->comp >> (4 * l) & 15;
        uint32_t f = attr_fmt(ex, l);
        int type = GFX_TYPE_FLOAT;
        if (!c || !f) continue;
        vk_vertex_format((int)f, &type);
        if (type == GFX_TYPE_FLOAT) continue;
        if (na == 2 || (c != 1 && c != 3 && c != 7 && c != 15) || (na == 1 && m[0] != 15)) {
            verdict = SK_LAYOUT;
            break;
        }
        e->loc[na] = (uint8_t)l, m[na++] = c, nb += __builtin_popcount(c);
    }
    if (verdict == SK_TAKEN && !na) verdict = SK_NOINDEX;
    for (int k = 0; k < na && verdict == SK_TAKEN; k++) {
        int wl = e->loc[k] - 2;
        uint32_t c = wl >= 1 ? (uint32_t)(pe->comp >> (4 * wl) & 15) : 0, f = wl >= 1 ? attr_fmt(ex, wl) : 0;
        int type = GFX_TYPE_UINT;
        if (f) vk_vertex_format((int)f, &type);
        if (!c && nb == 1) e->wone = 1;
        else if (c != m[k] || !f || type != GFX_TYPE_FLOAT) verdict = SK_WEIGHTS;
    }
    if (verdict == SK_TAKEN && pe->c4dyn != 12u * (uint32_t)nb) verdict = SK_LOADS;
    e->verdict = (uint8_t)verdict, e->na = (uint8_t)na, e->nb = (uint8_t)nb;
}

// A skinned draw's bone attributes into a new entry of frame f's side array: its index there, VK_OBJMV_NONE when full.
static uint32_t skin_add(Frame *f, VkObjmvSkin **out) {
    const uint32_t i = f->nsk;
    if (i >= SK_CHUNK * SK_CHUNKS ||
        (!f->sc[i >> SK_SHIFT] && !(f->sc[i >> SK_SHIFT] = plat_aligned_alloc(SK_CHUNK * sizeof(VkObjmvSkin), 64))))
        return VK_OBJMV_NONE;
    f->nsk++;
    *out = &f->sc[i >> SK_SHIFT][i & (SK_CHUNK - 1)];
    return i;
}

// A skinned draw r of frame f (kind VK_OBJMV_SKINNED: a palette of 3x4 bone matrices in c4), whose geometry geo_note
// noted as for a rigid draw: the bone rule's verdict, and for a draw it takes, g.nb and its attributes (Rec.sk).
static int skin_note(const VkExec *ex, const ProgEnt *pe, Frame *f, Rec *r) {
    VkObjmvGeo *g = &r->g;
    if (!g->ok) return SK_NOGEO;
    g->ok = 0;
    uint64_t fmt[2] = {0, 0};
    for (int l = 1; l < 16; l++)
        if (pe->comp >> (4 * l) & 15) fmt[(l - 1) >> 3] |= (uint64_t)attr_fmt(ex, l) << (8 * ((l - 1) & 7));
    SkinRule *e = &skin_rules[mix(mix(mix(pe->comp, pe->c4dyn), fmt[0]), fmt[1]) & (SKIN_RULES - 1)];
    if (!e->used || e->comp != pe->comp || e->c4dyn != pe->c4dyn || e->fmt[0] != fmt[0] || e->fmt[1] != fmt[1]) {
        e->comp = pe->comp, e->c4dyn = pe->c4dyn, e->fmt[0] = fmt[0], e->fmt[1] = fmt[1], e->used = 1, e->logged = 0;
        skin_rule(ex, pe, e);
    }
    int verdict = e->verdict;
    VkObjmvSkin s = {.wone = e->wone, .na = e->na};
    for (int k = 0; k < e->na && verdict == SK_TAKEN; k++) {
        if (!attr_range(ex, e->loc[k], &s.ifmt[k], &s.iaddr[k], &s.isize[k], &s.istride[k]) ||
            (!e->wone && !attr_range(ex, e->loc[k] - 2, &s.wfmt[k], &s.waddr[k], &s.wsize[k], &s.wstride[k])))
            verdict = SK_RANGE;
    }
    if (!(e->logged >> verdict & 1)) e->logged |= (uint8_t)(1u << verdict), skin_log(ex, pe, verdict, e->nb);
    if (verdict != SK_TAKEN) return verdict;
    VkObjmvSkin *d;
    if ((r->sk = skin_add(f, &d)) == VK_OBJMV_NONE) {
        win.overflow++;
        return SK_FULL;
    }
    *d = s;
    g->nb = e->nb, g->ok = 1;
    return SK_TAKEN;
}

static float dist2(const float a[3], const float b[3]) {
    return (a[0] - b[0]) * (a[0] - b[0]) + (a[1] - b[1]) * (a[1] - b[1]) + (a[2] - b[2]) * (a[2] - b[2]);
}

// A palette whose partner by rank is out of reach (status VK_OBJMV_JUMPED): the draw of its key in the last frame p
// within the limit that SPREAD_JUMP describes, the nearest one that no draw of this frame has as its partner yet
// (REC_TAKEN), becomes its partner. That pairs a character that moved fast, and an instance of a mesh whose rank
// changed with the right draw. With the one-draw limit (one draw of the key in the last frame, this the first in this
// one) the key is marked (KeyEnt.back), so that a second draw of the key in the frame takes the pair back (take_back).
// A draw past the previous ranks gets a partner only when exactly one free palette lies within JUMP.
// Returns 1 when the marks changed the result: the nearest draw, marked or not, is another one.
static int nearest(const Frame *p, KeyEnt *ke, Rec *r, uint32_t rank) {
    const int one = ke->pone && rank == 0;
    const int extra = r->status == VK_OBJMV_NEW;
    float lim = JUMP_MAX;
    const uint32_t nb = r->size / BONE;
    if (extra) {
        lim = JUMP;   // there is no partner by rank to corroborate a fast move
    } else if (!one && nb) {
        double s = 0;
        for (uint32_t b = 0; b < nb; b++)
            for (int k = 0; k < 3; k++) {
                double u = (double)r->m[12 * b + 4 * k + 3] - r->pos[k];
                s += u * u;
            }
        lim = fmaxf(JUMP, fminf(JUMP_MAX, SPREAD_JUMP * (float)sqrt(s / nb)));
    } else if (!one) {
        lim = JUMP;
    }
    float bd = lim, ad = lim;
    uint32_t best = VK_OBJMV_NONE, any = VK_OBJMV_NONE, n = 0;
    for (uint32_t j = ke->pfirst; j != VK_OBJMV_NONE && n < NEAREST_MAX; j = rec_at(p, j)->next, n++) {
        const Rec *q = rec_at(p, j);
        if (!q->m || q->kind != r->kind || q->size != r->size || q->slot != r->slot) continue;
        const float d2 = dist2(r->pos, q->pos);
        if (extra) {
            if (!(d2 <= JUMP * JUMP)) continue;
            if (best != VK_OBJMV_NONE && !(q->flags & REC_TAKEN)) return 0;
        }
        const float d = sqrtf(d2);
        if (d <= ad) ad = d, any = j;
        if (!(q->flags & REC_TAKEN) && d <= bd) bd = d, best = j;
    }
    if (best != VK_OBJMV_NONE) {
        r->partner = best, r->status = VK_OBJMV_PAIRED;
        if (one) ke->back = 1;
    }
    return best != any;
}

// The pairing of skinned draw r of frame f. Where it has a partner by rank in p, note checked its palette and position.
// A partner by rank that an earlier draw took is out of reach. Each successful match reserves the previous draw for
// the rest of this frame. Frame.shared counts the draws whose result changed because another draw had claimed a partner.
static void skin_pair(Frame *f, const Frame *p, KeyEnt *ke, Rec *r, uint32_t rank) {
    int changed = 0;
    if (r->status == VK_OBJMV_PAIRED && rec_at(p, r->partner)->flags & REC_TAKEN)
        r->status = VK_OBJMV_JUMPED, changed = 1;
    if (r->status == VK_OBJMV_JUMPED || r->status == VK_OBJMV_NEW) changed |= nearest(p, ke, r, rank);
    if (r->status == VK_OBJMV_PAIRED) {
        rec_at(p, r->partner)->flags |= REC_TAKEN;
        if (ke->free_prev) ke->free_prev--;
    }
    f->shared += (uint32_t)changed;
}

// A second draw of key ke in frame f: the first one's pair by the one-draw limit no longer holds (nearest). Reject
// it in its target's counts too, and release the previous draw so another draw can match it.
static void take_back(Frame *f, const Frame *p, KeyEnt *ke) {
    ke->back = 0;
    if (ke->first < f->pass_draws) return;   // the pass may already have recorded this pair into its command buffer
    Rec *r0 = rec_at(f, ke->first);
    r0->status = VK_OBJMV_JUMPED;
    rec_at(p, r0->partner)->flags &= (uint8_t)~REC_TAKEN;
    r0->partner = VK_OBJMV_NONE;
    ke->free_prev++;   // the one-draw limit only applied with a sole previous candidate
    if (r0->tgi != TGI_NONE) {
        TargetCount *t = &f->tc[r0->tgi];
        t->st[VK_OBJMV_PAIRED]--, t->st[VK_OBJMV_JUMPED]++;
        if (r0->skv && (r0->flags & REC_MOVING)) t->moving--;
    }
    r0->flags &= (uint8_t)~REC_MOVING;
}

static uint32_t note(const VkExec *ex, uint32_t op, const void *payload, int c4o, uint64_t c4a, uint64_t c4s) {
    // A scene pass, and the camera block bound at c3 (ubo[vertex][0]); what the shader reads comes below. The fields of
    // ex first, the depth target's sample count (behind a pointer) last.
    const p_set_rt *rt = &ex->rt;
    const p_bind_buf *cam = &ex->ubo[NVN_SHADER_STAGE_VERTEX][0];
    if (cam->size != CAM_BLOCK || !cam->addr || !ex->ubo_hi[NVN_SHADER_STAGE_VERTEX] || !rt->depth || rt->n < 1 ||
        !rt->color[0] || rt->depth->d.samples > 1)
        return VK_OBJMV_NONE;
    // Runs of draws share a program: the last entry first (the table is 1.8 MiB, a cache miss a draw otherwise)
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
        if (ke->back) take_back(f, p, ke);   // the key has two draws now: the one-draw limit (nearest) no longer holds
    } else {
        if (!(ke = key_add(f, hk, &k, empty))) {
            win.overflow++;
            return VK_OBJMV_NONE;
        }
        const KeyEnt *pk = prev_ok ? key_prev(f, p, hk, &k) : NULL;
        ke->first = id, ke->n = 0, ke->cursor = ke->pfirst = pk ? pk->first : VK_OBJMV_NONE;
        ke->pone = pk && pk->n == 1, ke->back = 0;
        ke->free_prev = pk && pk->n <= NEAREST_MAX ? (uint16_t)pk->n : 0;
    }
    ke->last = id;
    const uint32_t rank = ke->n++;
    const int chained = p->frame && prev_ok;
    if (chained && ke->cursor != VK_OBJMV_NONE) {
        const Rec *q = rec_at(p, ke->cursor);
        __builtin_prefetch(q);
        // a skinned draw also reads the partner's position stream (REC_MOVING), in the record's other two lines
        if (kind == VK_OBJMV_SKINNED && vk_objmv_mode >= VK_OBJMV_MODE_VECTORS)
            __builtin_prefetch(&q->g.vaddr), __builtin_prefetch(&q->g.nb);
    }
    Rec *r = rec_at(f, id);
    memset(r, 0, sizeof *r);
    r->ibuf = k.ibuf, r->vs = k.vs, r->fs = k.fs, r->target = k.target;
    r->kind = (uint8_t)kind, r->slot = slot, r->addr = addr, r->size = size;
    r->next = r->partner = r->sk = VK_OBJMV_NONE, r->rank = rank;
    if (vk_objmv_mode >= VK_OBJMV_MODE_VECTORS &&
        (kind == VK_OBJMV_RIGID || kind == VK_OBJMV_TERRAIN || kind == VK_OBJMV_SKINNED)) {
        geo_note(ex, op, payload, &r->g);
        if (kind == VK_OBJMV_SKINNED) r->skv = (uint8_t)(1 + skin_note(ex, pe, f, r));
    }
    f->nrec++;
    // The bytes the draw binds: the snapshot's (objmv_classify sets size: ROWS for a rigid or terrain draw, its palette
    // for a skinned one). Bytes with a NaN or an infinity are not kept, so no pair is made of them on either side and
    // the draw keeps the camera's motion.
    if (size) {
        static int told;   // note runs on the replay thread only, as pe_last assumes
        const float *src = vk_usnap_bytes(addr, size);
        const int finite = src && floats_finite(src, size / 4);
        if (finite) r->m = kind == VK_OBJMV_SKINNED ? keep_palette(f, addr, size, src) : keep_bytes(f, src, size);
        r->lost = !src ? 1 : finite && !r->m ? 2 : 0;
        if (src && !finite && !told) {
            told = 1;
            rt_log("objmv: a draw's object matrix holds a NaN or an infinity: such draws keep the camera's motion "
                   "(logged once)");
        }
    }
    if (r->m && kind == VK_OBJMV_SKINNED) {   // the mean of the bones' translations
        for (uint32_t b = 0; b < size / BONE; b++)
            for (int i = 0; i < 3; i++) r->pos[i] += r->m[12 * b + 4 * i + 3];
        for (int i = 0; i < 3; i++) r->pos[i] /= (float)(size / BONE);
    } else if (r->m) {
        for (int i = 0; i < 3; i++) r->pos[i] = r->m[4 * i + 3];
    }
    if (!chained) {
        r->status = VK_OBJMV_NO_PREV;
    } else if (ke->cursor == VK_OBJMV_NONE) {
        r->status = VK_OBJMV_NEW;
        // A newly visible copy earlier in the draw order can leave a previous draw unclaimed for this one.
        if (kind == VK_OBJMV_SKINNED && r->m && ke->free_prev && rank < NEAREST_MAX)
            skin_pair(f, p, ke, r, rank);
    } else {
        const Rec *q = rec_at(p, ke->cursor);
        r->partner = ke->cursor;
        ke->cursor = q->next;
        if (!r->m) {
            r->status = VK_OBJMV_NO_DATA;
        } else if (!q->m || q->kind != r->kind || q->size != r->size || q->slot != r->slot) {
            r->status = VK_OBJMV_MISMATCH;
        } else {
            r->status = dist2(r->pos, q->pos) <= JUMP * JUMP ? VK_OBJMV_PAIRED : VK_OBJMV_JUMPED;
            if (kind == VK_OBJMV_SKINNED) skin_pair(f, p, ke, r, rank);
        }
    }
    if (!r->m && r->status != VK_OBJMV_NO_PREV) r->status = VK_OBJMV_NO_DATA;
    // A skinned draw whose position stream is not where its partner's was: the game writes each frame's morphed
    // positions (the faces) into one of two buffers in turn. Guest memory is no record of them: while a frame is
    // replayed the CPU's bytes of its own stream can already differ from what the GPU draws (measured: by up to 364
    // pixels), and most of last frame's stream is overwritten by then. So the pass copies the stream on the GPU
    // (vk_objmv_pass.c, the history) and finds it again next frame through the partner.
    if (r->g.ok && r->g.nb && r->partner != VK_OBJMV_NONE) {
        const Rec *q = rec_at(p, r->partner);
        if (q->g.ok && q->g.nb && q->g.vaddr != r->g.vaddr) r->flags |= REC_MOVING;
    }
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
    pal_next();   // the palettes kept so far were copied from the last submission's snapshot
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
    Frame *f = &fr[fi];
    if (!vk_objmv_on || f->frame != frame || f->bad) return 0;
    f->pass_draws = f->nrec;
    return f->nrec;
}

const VkObjmvGeo *vk_objmv_geo(uint32_t id) {
    const Frame *f = &fr[fi];
    if (!vk_objmv_on || id >= f->nrec) return NULL;
    const Rec *r = rec_at(f, id);
    return r->g.ok ? &r->g : NULL;
}

const VkObjmvSkin *vk_objmv_skin(uint32_t id) {
    const Frame *f = &fr[fi];
    if (!vk_objmv_on || id >= f->nrec) return NULL;
    const Rec *r = rec_at(f, id);
    return r->sk != VK_OBJMV_NONE ? &f->sc[r->sk >> SK_SHIFT][r->sk & (SK_CHUNK - 1)] : NULL;
}

uint32_t vk_objmv_moving_partner(uint32_t id) {
    const Frame *f = &fr[fi];
    if (!vk_objmv_on || id >= f->nrec) return VK_OBJMV_NONE;
    const Rec *r = rec_at(f, id);
    return r->flags & REC_MOVING ? r->partner : VK_OBJMV_NONE;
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
    static const char *const what[] = {"", "the store alone", "the rigid, terrain and skinned draws that moved drawn "
                                       "into the motion vectors", "as 2, and the motion vectors shown in place of the "
                                       "picture", "every rigid, terrain and skinned draw with a partner drawn into the "
                                       "motion vectors (the consistency test), shown in place of the picture"};
    rt_log("objmv: keeping each scene draw's object transform for one frame (DKB_OBJMV=%s, %s%s): rows 0-2 of rigid "
           "meshes and terrain, the palettes of skinned meshes", v, what[m],
           ab ? ", in the B blocks of DKB_AB only" : "");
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
