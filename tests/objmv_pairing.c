// Run the motion store on synthetic draws. No guest data, Vulkan loader or device is needed.
#include "vk_objmv.c"
#ifdef _WIN32
#include <malloc.h>
#endif

GfxStats gfx_counters;
void rt_log(const char *fmt, ...) { (void)fmt; }
uint64_t kern_now_ns(void) { return 1; }
const char *cfg_value(const char *key) { (void)key; return "2"; }
const char *cfg_get(const char *key) { (void)key; return NULL; }
int vk_dlss_wanted(void) { return 1; }
int vk_fsr3_wanted(void) { return 0; }
int vk_fsr4_wanted(void) { return 0; }
void vk_objmv_pass_log(const char *what) { (void)what; }
uint64_t vk_usnap_drops(void) { return 0; }
const void *vk_usnap_bytes(uint64_t addr, uint64_t size) {
    (void)size;
    return addr == 1 ? NULL : (const void *)(uintptr_t)addr;
}
const uint32_t *gfx_shader_spirv(const GfxShader *s, uint64_t *n) { (void)s; (void)n; abort(); }
VkFormat vk_vertex_format(int fmt, int *type) { (void)fmt; (void)type; abort(); }
void *plat_aligned_alloc(size_t size, size_t align) {
#ifdef _WIN32
    return _aligned_malloc(size, align);
#else
    return aligned_alloc(align, size);
#endif
}
void plat_aligned_free(void *p) {
#ifdef _WIN32
    _aligned_free(p);
#else
    free(p);
#endif
}

static int failures;
#define CHECK(c) do { if (!(c)) { fprintf(stderr, "line %d: %s\n", __LINE__, #c); failures++; } } while (0)

static VkExec ex;
static float palette[NEAREST_MAX + 2][2 * BONE / sizeof(float)];
static unsigned ndraw;

static void frame(void) {
    gfx_counters.frames++;
    ndraw = 0;
    vk_objmv_submit(1, gfx_counters.frames);
}

static void draw(float x, uint32_t size, int missing) {
    float *m = palette[ndraw];
    m[3] = m[15] = x;
    ex.ubo[NVN_SHADER_STAGE_VERTEX][1] = (p_bind_buf){.addr = missing ? 1 : (uintptr_t)m, .size = size};
    const p_draw mesh = {.count = 3};
    CHECK(vk_objmv_draw(&ex, OP_DRAW, &mesh) == ndraw);
    ndraw++;
}

static void skin(float x) { draw(x, BONE, 0); }

// Leave one previous draw at the origin, with a frame gap between cases.
static void one(void) { gfx_counters.frames++; frame(); skin(0); frame(); }

// Supply a moving stream for a paired synthetic palette; the fixture has no vertex buffers.
static void moving(uint32_t id) {
    Frame *f = &fr[fi];
    Rec *r = rec_at(f, id);
    CHECK(r->skv && r->tgi != TGI_NONE && !(r->flags & REC_MOVING));
    r->flags |= REC_MOVING;
    f->tc[r->tgi].moving++;
}

static void expect_at(int line, uint32_t id, int status, uint32_t partner) {
    VkObjmvDraw d;
    VkObjmvXform now, prev;
    int paired = vk_objmv_prev(id, &now, &prev);
    if (!vk_objmv_get(id, &d) || (int)d.status != status || paired != (status == VK_OBJMV_PAIRED) ||
        (paired && (partner == VK_OBJMV_NONE || prev.m != rec_at(&fr[fi ^ 1], partner)->m))) {
        fprintf(stderr, "line %d: draw %u expected status %d, previous draw %u\n", line, id, status, partner);
        failures++;
    }
}
#define expect(id, status, partner) expect_at(__LINE__, id, status, partner)

int main(void) {
    static const prog_t prog = {.serial = 1};
    static const tex_t target = {.d = {.width = 128, .height = 128, .samples = 1}};
    const GfxShaderRes slots[] = {{.slot = 3}, {.slot = 4}};
    const VkPipeBinding bindings[] = {{.kind = GFX_RES_UBO, .stage = GFX_STAGE_VS, .res = &slots[0]},
                                      {.kind = GFX_RES_UBO, .stage = GFX_STAGE_VS, .res = &slots[1]}};
    vk_objmv_init();
    vk_objmv_note_info(&prog, &(VkPipeInfo){.n_bindings = 2, .bindings = bindings}, NULL);
    ex.prog = &prog;
    ex.rt = (p_set_rt){.n = 1, .color = {&target}, .depth = &target};
    ex.ubo_hi[NVN_SHADER_STAGE_VERTEX] = 2;
    ex.ubo[NVN_SHADER_STAGE_VERTEX][0] = (p_bind_buf){.addr = 1, .size = CAM_BLOCK};

    one();
    skin(2);
    expect(0, VK_OBJMV_PAIRED, 0);
    moving(0);
    CHECK(vk_objmv_moving_partner(0) == 0);
    rec_at(&fr[fi ^ 1], 0)->flags |= REC_MOVING;
    skin(0.25f); skin(0.1f);
    expect(0, VK_OBJMV_JUMPED, VK_OBJMV_NONE);
    VkObjmvDraw released;
    CHECK(vk_objmv_get(0, &released) && !released.prev.m && !released.prev.size);
    CHECK(rec_at(&fr[fi], 0)->partner == VK_OBJMV_NONE && !(rec_at(&fr[fi], 0)->flags & REC_MOVING));
    CHECK(vk_objmv_moving_partner(0) == VK_OBJMV_NONE && fr[fi].tc[0].moving == 0);
    expect(1, VK_OBJMV_PAIRED, 0);
    expect(2, VK_OBJMV_NEW, VK_OBJMV_NONE);
    CHECK(rec_at(&fr[fi ^ 1], 0)->flags == (REC_MOVING | REC_TAKEN));
    CHECK(fr[fi].tc[0].st[VK_OBJMV_PAIRED] == 1 && fr[fi].tc[0].st[VK_OBJMV_JUMPED] == 1);

    one();
    skin(2); skin(1.25f); skin(0.5f);
    expect(0, VK_OBJMV_JUMPED, VK_OBJMV_NONE);
    expect(1, VK_OBJMV_NEW, VK_OBJMV_NONE);
    expect(2, VK_OBJMV_PAIRED, 0);

    one();
    skin(2);
    moving(0);
    CHECK(vk_objmv_frame_draws(gfx_counters.frames + 1) == 1);
    skin(0.25f);
    expect(0, VK_OBJMV_PAIRED, 0);
    CHECK(vk_objmv_moving_partner(0) == 0 && fr[fi].tc[0].moving == 1);
    expect(1, VK_OBJMV_NEW, VK_OBJMV_NONE);

    one();
    skin(0.8f); skin(0);
    expect(0, VK_OBJMV_PAIRED, 0);
    expect(1, VK_OBJMV_NEW, VK_OBJMV_NONE);

    one();
    skin(5); draw(0, BONE, 1); draw(0, 2 * BONE, 0); draw(0, OBJ_BLOCK, 0); skin(0);
    expect(0, VK_OBJMV_JUMPED, VK_OBJMV_NONE);
    expect(1, VK_OBJMV_NO_DATA, VK_OBJMV_NONE);
    expect(2, VK_OBJMV_NEW, VK_OBJMV_NONE);
    expect(3, VK_OBJMV_NEW, VK_OBJMV_NONE);
    expect(4, VK_OBJMV_PAIRED, 0);

    frame(); draw(0, BONE, 1);
    frame(); skin(9); skin(0);
    expect(0, VK_OBJMV_MISMATCH, VK_OBJMV_NONE);
    expect(1, VK_OBJMV_NEW, VK_OBJMV_NONE);

    one();
    skin(99);
    palette[1][7] = 0.00035f;
    skin(1);   // just outside JUMP, even though sqrtf of the squared distance rounds to 1
    palette[1][7] = 0;
    skin(1);
    expect(1, VK_OBJMV_NEW, VK_OBJMV_NONE);
    expect(2, VK_OBJMV_PAIRED, 0);

    frame(); skin(0); skin(10);
    frame(); skin(100); skin(10); skin(0);
    expect(0, VK_OBJMV_JUMPED, VK_OBJMV_NONE);
    expect(1, VK_OBJMV_PAIRED, 1);
    expect(2, VK_OBJMV_PAIRED, 0);

    frame(); skin(0); skin(2.5f);
    frame(); skin(2.6f); skin(0.1f);
    expect(0, VK_OBJMV_PAIRED, 1);
    expect(1, VK_OBJMV_PAIRED, 0);

    frame(); skin(0); skin(0.75f);
    frame(); skin(99); skin(100); skin(0.5f);
    expect(2, VK_OBJMV_NEW, VK_OBJMV_NONE);   // two plausible unclaimed palettes

    frame();
    for (unsigned i = 0; i < NEAREST_MAX; i++) skin(10.0f * i);
    frame();
    skin(-99);
    for (unsigned i = 1; i < NEAREST_MAX; i++) skin(10.0f * i);
    skin(0);
    expect(NEAREST_MAX, VK_OBJMV_NEW, VK_OBJMV_NONE);   // crowd beyond the search budget

    if (!failures) puts("Object motion pairing checks passed");
    return failures ? EXIT_FAILURE : EXIT_SUCCESS;
}
