#version 450
// DKB_OBJMV (runtime/vk_objmv_pass.c): one of the game's skinned draws drawn again after the scene, so that its pixels
// get the mesh's own motion. Each vertex is skinned twice, as the game's vertex shader skins it: the sum over the
// influences the game's shader reads of weight times bone matrix times position, with this frame's palette for where
// it is and last frame's palette (and last frame's position, where the game rewrites the positions every frame: the
// faces' morph targets) for where it was. Which attributes hold the bone indices and weights, and how many influences
// there are, comes from the game's shader and the draw's vertex formats (runtime/vk_objmv.c skin_note): influence k is
// component k % 4 of index attribute k / 4 and weight attribute k / 4. The palettes are 3x4 row-major world-space
// matrices, 48 bytes each, as c4 holds them, less their origin (bone 0's translation), which pc.now and pc.prev add
// back; skin() makes that exact whatever the weights sum to.
layout(location = 0) in vec3 pos;
layout(location = 1) in uvec4 i0;
layout(location = 2) in uvec4 i1;
layout(location = 3) in vec4 w0;
layout(location = 4) in vec4 w1;
layout(location = 5) in vec3 ppos;    // last frame's position: the pass's history of the stream, or pos again
layout(location = 0) out vec4 last;   // the vertex in last frame's clip space
layout(std430, binding = 2) readonly buffer Pal { vec4 m[]; } pal;   // both frames' palettes (vk_objmv_pass.c Up)
layout(push_constant) uniform P {
    mat4 now, prev;   // world space (less each palette's origin) -> clip space, this frame and the last
    vec4 a;           // jitter x, y (pixels), depth tolerance (relative), 1: NVN depth mode -w..w
    vec4 b;           // the projection's P22, P23, P32 (objmv_fs.frag)
    vec4 c;           // depth range near, far; draw number and readback round (objmv_check.frag)
    vec4 vp;          // the draw's viewport (objmv_fs.frag)
    uvec4 d;          // this frame's palette, last frame's (vec4 index); influences | 256 for weight 1; bones
    vec4 on, op;      // this frame's palette's origin and last frame's (xyz), which the palettes were uploaded less
} pc;

// The game's position X is the sum of the weights times bone matrix times position, whatever the weights add up to, and
// the palette is uploaded less its origin org: the sum is X - (sum of the weights) * org. Adding (sum of the weights -
// 1) * org gives X - org, which pc.now or pc.prev takes back to X exactly, and keeps the numbers near zero when the
// weights add up to 1. A bone past the palette adds neither to s nor to the sum (the game reads zeros there), so the
// result stays exact then too.
vec3 skin(uint base, vec3 p, vec3 org) {
    vec4 q = vec4(p, 1.0);
    vec3 s = vec3(0.0);
    float ws = 0.0;
    uint n = pc.d.z & 15u;
    bool one = (pc.d.z & 256u) != 0u;
    for (uint k = 0u; k < n && k < 8u; k++) {
        uint i = k < 4u ? i0[k] : i1[k - 4u];
        float w = one ? 1.0 : (k < 4u ? w0[k] : w1[k - 4u]);
        // past the palette the game's shader reads zeros (its c4 range ends there, robust buffer access)
        if (i >= pc.d.w) continue;
        uint o = base + 3u * i;
        s += w * vec3(dot(pal.m[o], q), dot(pal.m[o + 1u], q), dot(pal.m[o + 2u], q));
        ws += w;
    }
    return s + (ws - 1.0) * org;
}

void main() {
    vec4 c = pc.now * vec4(skin(pc.d.x, pos, pc.on.xyz), 1.0);
    last = pc.prev * vec4(skin(pc.d.y, ppos, pc.op.xyz), 1.0);
    // NVN's -w..w depth taken to Vulkan's 0..w, as objmv_vs.vert does
    if (pc.a.w != 0.0) c.z = (c.z + c.w) * 0.5;
    gl_Position = c;
}
