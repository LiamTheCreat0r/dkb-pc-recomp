// DKB_OBJMV (objmv in dkb.ini, off by default; issue #580): per-object motion vectors for the rigid meshes, terrain
// chunks and skinned characters that move by themselves. The game has no velocity pass and does not keep last frame's
// object constants, so the replay keeps them: vk_objmv.c says what it keeps and how a draw finds its object in the
// previous frame, and vk_objmv_pass.c draws the draws that moved again into the motion vectors. Off, every hook is one
// test of vk_objmv_on and the replay is unchanged.
#pragma once
#include <stdint.h>

#include "nvn_api.h"
#include "vk.h"

struct VkExec;

extern int vk_objmv_on;   // DKB_OBJMV is not 0 (vk_objmv_init, at the replay's first submission)

enum {   // vk_objmv_mode, the value of DKB_OBJMV
    VK_OBJMV_MODE_OFF,       // 0, the default: nothing kept, nothing drawn
    VK_OBJMV_MODE_STORE,     // 1: the store alone (the transforms kept, nothing reads them)
    VK_OBJMV_MODE_VECTORS,   // 2: the rigid, terrain and skinned draws whose transform changed get their own motion
                             //    vectors (also ab, whose pass draws in the B blocks of DKB_AB only: vk_objmv_ab)
    VK_OBJMV_MODE_VIEW,      // 3: as 2, and the motion vector image is shown in place of the picture
    VK_OBJMV_MODE_CHECK,     // 4: every rigid, terrain and skinned draw with a partner goes through the pass (a
                             //    consistency test: an object that did not move must get the camera's vector), the
                             //    skinned draws that write no depth too, shown as in 3
};
extern int vk_objmv_mode;
extern int vk_objmv_ab;   // DKB_OBJMV=ab: mode 2, the store in every frame, the pass only where rt_ab() is 1

// What the motion pass (vk_objmv_pass.c) needs to draw a noted draw again later in the frame, kept from mode 2 on for
// rigid, terrain and skinned draws (a skinned draw's bone attributes: VkObjmvSkin). Guest addresses only: the pass
// resolves them to buffers when it draws (vk_mem_resolve), so no Vulkan handle is held from the draw to the pass.
typedef struct {
    uint64_t ibuf, ind;       // index buffer and indirect arguments (0: none)
    uint64_t vaddr;           // position stream: attribute 0's stream address plus the attribute's offset
    uint64_t zaddr;           // storage address of the pass's depth target (VkTexImage.addr)
    uint32_t zw, zh;          // the size of the level of it the pass draws into
    uint32_t vsize, vstride;  // bytes of the stream range from vaddr (0: to the end of its backing), its stride
    int32_t count, base;      // index or vertex count, base vertex (first vertex for OP_DRAW)
    int32_t inst, binst;      // instances (0 or 1: one), base instance
    float vp[4], dr[2];       // the draw's viewport x, y, width, height and depth range
    uint64_t cam;             // a hash of the view-projection it was drawn with (vk_objmv_cam_hash of c3 rows 3-6)
    uint8_t op, prim, itype, vfmt;   // OP_DRAW.., NVN primitive, NVN index type, NVN vertex format of attribute 0
    uint8_t ok;               // 1: the pass can draw it (vk_objmv.c geo_note says when not)
    uint8_t restart;          // the game's indices restart strips at the all-ones value
    uint8_t dw;               // the draw writes depth
    uint8_t nb;               // skinned: the influences the vertex shader reads, 1 to 8 (vk_objmv.c skin_note); 0: not
                              // a skinned draw the pass can take
} VkObjmvGeo;

// A skinned draw's bone index and weight attributes, as the vertex shader reads them (vk_objmv.c skin_note): influence
// k is component k % 4 of index attribute k / 4, its weight the same component of weight attribute k / 4.
typedef struct {
    uint8_t wone;             // 1: no weight attribute; the one influence has weight 1
    uint8_t na;               // index attributes (and weight attributes unless wone): 1 or 2
    uint8_t ifmt[2], wfmt[2]; // their NVN vertex formats
    uint32_t istride[2], wstride[2], isize[2], wsize[2];   // as VkObjmvGeo.vstride and .vsize
    uint64_t iaddr[2], waddr[2];                           // as VkObjmvGeo.vaddr
} VkObjmvSkin;

#define VK_OBJMV_NONE UINT32_MAX   // no draw noted

enum {   // VkObjmvDraw.kind (also in DKB_OBJMV_READ's files): where the vertex shader reads its object's transform from
         // (vk_objmv.c objmv_classify)
    VK_OBJMV_RIGID = 1,     // a 256-byte object block in c4, c5 or c6: rows 0-2 are its 3x4 world matrix
    VK_OBJMV_TERRAIN,       // a 256-byte object block in c7: rows 0-2 are its 3x4 world matrix
    VK_OBJMV_OTHER,         // reads the camera block, but neither a 256-byte object block nor a palette: nothing kept
    VK_OBJMV_UNKNOWN,       // the program's uniform slots are not known yet (its first draw): nothing kept
    VK_OBJMV_SKINNED,       // a palette of 3x4 world-space bone matrices in c4, 48 bytes each (last, so that the kinds
                            // above keep the numbers they had in DKB_OBJMV_READ's files before skinned draws)
};
enum {   // VkObjmvDraw.status: what the previous frame has for this draw
    VK_OBJMV_PAIRED = 1,    // the same object's transform: prev is filled
    VK_OBJMV_JUMPED,        // the partner moved too far (another instance of the mesh), or was another draw's partner
                            // already (skinned): prev filled, not to be used
    VK_OBJMV_MISMATCH,      // the partner kept another kind, size or slot, or nothing
    VK_OBJMV_NEW,           // the previous frame had no draw of this key at this rank
    VK_OBJMV_NO_PREV,       // the previous frame had no scene draws (the first frame, a gap)
    VK_OBJMV_NO_DATA,       // nothing kept for this draw (VK_OBJMV_OTHER, _UNKNOWN, a block the snapshot lacks)
};

typedef struct {
    uint64_t addr;          // the block's guest address in its frame
    const float *m;         // the kept rows: 3x4 row-major matrices, 12 floats each; NULL: nothing
    uint32_t size;          // bytes at m: 48 (rows 0-2) or the whole palette
    uint8_t slot;           // vertex-stage constant bank: 4 to 7 (c4 to c7)
} VkObjmvXform;

typedef struct {
    uint8_t kind, status;   // VK_OBJMV_RIGID.., VK_OBJMV_PAIRED..
    uint32_t rank;          // how many draws of the same key came before it in its frame
    VkObjmvXform now;       // this frame's transform
    VkObjmvXform prev;      // the partner's in the previous frame (with VK_OBJMV_PAIRED and VK_OBJMV_JUMPED)
} VkObjmvDraw;

void vk_objmv_init(void);
// The replay thread, at the start of a submission's recording, before its snapshot copies, on every path (the work
// callbacks' too). ordered 0: helper threads of DKB_REPLAY_PAR translate parts of it, whose draws the replay thread
// does not see, so the store leaves that submission's frame out. fence: the value the submission signals (the motion
// pass's readbacks wait for it). Returns whether the store notes this submission's draws: only with a temporal
// upscaler.
int vk_objmv_submit(int ordered, uint64_t fence);
// The replay thread, at a draw op (OP_DRAW, OP_DRAW_IDX, OP_DRAW_IDX_IND) in the submission's order, with ex as of that
// draw: where vk_exec.c collects a sliced pass's draws and where vk_exec_draw.c op_draw_impl replays the others.
// Returns the draw's id in its frame, or VK_OBJMV_NONE when it is not a scene draw.
uint32_t vk_objmv_draw(const struct VkExec *ex, uint32_t op, const void *payload);
// The replay thread, after vk_exec_draw.c vk_exec_draw_merge drew a run of n indexed draws d as instances: draws 1 to
// n-1 of it, which op_draw_impl did not see, with their c4 blocks of the vertex stage (addr[k], size[k]).
void vk_objmv_merged(const struct VkExec *ex, const p_draw_idx *d, const uint64_t *addr, const uint32_t *size, int n);
// Any thread, where vk_exec_draw.c prepare_draw has found a draw's pipeline: notes which uniform slots the vertex stage
// of prog reads, which the store needs from the next draw of that program on, and from mode 2 on which components of
// each vertex input the stage vs reads and how many palette entries it loads (from its SPIR-V, vk_objmv.c spv_scan).
void vk_objmv_note_info(const prog_t *prog, const VkPipeInfo *info, const GfxShader *vs);
// The id the last vk_objmv_draw or vk_objmv_merged call gave (the last draw of a merged run), or VK_OBJMV_NONE.
uint32_t vk_objmv_last(void);
// A draw of the frame being replayed, by its id: 1 and *out. The pointers stay valid until the replay thread notes the
// first draw of the next frame; any thread recording this frame's draws may call it for a draw already noted.
int vk_objmv_get(uint32_t id, VkObjmvDraw *out);
// The lookup for the motion-vector pass: 1 and the draw's transform now and in the previous frame when the store paired
// it with the same object there; 0 when it has none (a new object, a rejected pair, a kind that is not kept, the store
// off), and the draw keeps the camera's motion.
int vk_objmv_prev(uint32_t id, VkObjmvXform *now, VkObjmvXform *prev);
// The run's totals in the log, once (vk_backend.c gfx_exit_log).
void vk_objmv_exit_log(void);
// The replay thread: how many draws the store noted in frame (gfx_counters.frames + 1 of the frame being replayed),
// 0 when the store holds another frame. Their pairings are fixed once the motion pass takes this count.
uint32_t vk_objmv_frame_draws(uint64_t frame);
// A draw's geometry (NULL: none kept).
const VkObjmvGeo *vk_objmv_geo(uint32_t id);
// A skinned draw's bone attributes (NULL: none kept; valid as vk_objmv_geo's geometry).
const VkObjmvSkin *vk_objmv_skin(uint32_t id);
// A skinned draw whose position stream is at another address than its partner's (the game writes each frame's morphed
// positions into one of two buffers in turn): the partner's id in the previous frame, whose stream the pass copied on
// the GPU then; VK_OBJMV_NONE otherwise.
uint32_t vk_objmv_moving_partner(uint32_t id);
// The draw's key parts, for the readback's table: index buffer, vertex and fragment stage code.
void vk_objmv_key(uint32_t id, uint64_t *ibuf, uint64_t *vs, uint64_t *fs);
uint64_t vk_objmv_fence(void);   // the value the submission being replayed signals (vk_objmv_submit)
uint64_t vk_objmv_cam_hash(const float vp[16]);   // VkObjmvGeo.cam of a view-projection (row-major, as c3 rows 3-6)

// ---- the motion pass (vk_objmv_pass.c)

// vk_dlss.c vk_temporal_inputs, on the replay thread, right after the camera's vectors went into t->mv (mv_pass and
// its full barrier): from mode 2 on, the chosen draws of the frame into the scene depth (z, of which level and layer
// are drawn, view zv; a draw counts when its depth target has z's storage address and the size w x h: the address
// alone does not tell the cubemap probes' 128x128 faces apart) are drawn again into t->mv with their own motion.
// prev_vp: the last frame's view-projection (row-major), from the same evaluation the camera vectors used; frame:
// gfx_counters.frames + 1.
void vk_objmv_pass(VkCommandBuffer cb, const VkTemporalIn *t, const double prev_vp[16], VkImageView zv,
                   const VkTexImage *z, uint32_t level, uint32_t layer, uint32_t w, uint32_t h, uint64_t frame);
// Mode 3 and 4: after an upscaler wrote its picture into the game's output image (storage view out, ow x oh), the
// motion vectors of t (w x h) as colours over it. Records a full barrier before and after.
void vk_objmv_view(VkCommandBuffer cb, const VkTemporalIn *t, uint32_t w, uint32_t h, VkImageView out, uint32_t ow,
                   uint32_t oh);
// The pass's totals in the log (vk_objmv_exit_log).
void vk_objmv_pass_log(const char *what);
// Device idle, before it goes away (vk_device.c destroy_all): the pass's pipelines, timer queries, readback, upload and
// history buffers.
void vk_objmv_release(void);
