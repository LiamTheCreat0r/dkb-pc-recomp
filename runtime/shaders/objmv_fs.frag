#version 450
// DKB_OBJMV (runtime/vk_objmv_pass.c): the motion vector of an object's pixel, where the object is what the scene shows
// there. The scene depth is read, not tested in hardware: this pass computes its positions with other float operations
// than the game's shader, so its depth is close to the scene's but not equal. Both depths are turned into distances
// from the camera through the scene's projection, and the fragment is kept when they differ by at most the tolerance,
// relative to the distance. Elsewhere (something else in front, an alpha-tested hole, a vertex the game's shader moved,
// a matrix that is not finite) the pixel keeps the camera's vector. The vector is written as dlss_mv.comp writes it:
// last frame's position minus this one, in render pixels, both ends without the jitter.
const float MV_MAX = 16384.0;
layout(location = 0) in vec4 last;
layout(location = 0) out vec2 mv;
layout(binding = 0) uniform sampler2D depth;
layout(push_constant) uniform P {
    mat4 now, prev;
    vec4 a;           // jitter x, y, tolerance, NVN depth mode -w..w
    vec4 b;           // P22, P23, P32
    vec4 c;           // depth range near, far; draw number; readback round
    vec4 vp;          // viewport x, y, width, height
} pc;

float dist(float d) {   // depth -> distance from the camera plane
    float t = (d - pc.c.x) / (pc.c.y - pc.c.x);
    float ndc = pc.a.w != 0.0 ? t * 2.0 - 1.0 : t;
    return abs(pc.b.y / (ndc * pc.b.z - pc.b.x));
}

void main() {
    float zs = dist(texelFetch(depth, ivec2(gl_FragCoord.xy), 0).r), zo = dist(gl_FragCoord.z);
    if (!(abs(zo - zs) <= pc.a.z * zs) || !(last.w > 1e-6)) discard;
    vec2 cur = gl_FragCoord.xy - pc.a.xy;
    vec2 n = last.xy / last.w;
    mv = vec2(pc.vp.x + (n.x + 1.0) * 0.5 * pc.vp.z, pc.vp.y + (1.0 - n.y) * 0.5 * pc.vp.w) - cur;
    // A component that is not finite (a NaN or an infinity in a matrix or a position) keeps the camera's vector; a
    // finite one is clamped to MV_MAX, past any render size and within R16F's 65504 (a tiny last.w overflows it)
    if (any(equal(floatBitsToUint(mv) & 0x7f800000u, uvec2(0x7f800000u)))) discard;
    mv = clamp(mv, vec2(-MV_MAX), vec2(MV_MAX));
}
