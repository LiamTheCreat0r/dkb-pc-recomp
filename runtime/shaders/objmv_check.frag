#version 450
// DKB_OBJMV_READ (runtime/vk_objmv_pass.c): objmv_fs.frag for the frames whose vectors are read back. Two rounds over
// the same draws. Round 0 keeps, per pixel, the fragment whose distance from the camera is nearest the scene's: its
// relative difference (the float's top 20 bits, which keep its order) and the draw's number in the low 12 bits, by an
// atomic minimum. Round 1 writes the vector of that fragment alone, when the difference is within the tolerance, so
// that the readback can tell for every pixel which draw it shows, how well its depth matched and what vector it got.
const float MV_MAX = 16384.0;
layout(location = 0) in vec4 last;
layout(location = 0) out vec2 mv;
layout(binding = 0) uniform sampler2D depth;
layout(binding = 1, r32ui) uniform coherent uimage2D best;
layout(push_constant) uniform P {
    mat4 now, prev;
    vec4 a;           // jitter x, y, tolerance, NVN depth mode -w..w
    vec4 b;           // P22, P23, P32
    vec4 c;           // depth range near, far; draw number; round
    vec4 vp;          // viewport x, y, width, height
} pc;

float dist(float d) {
    float t = (d - pc.c.x) / (pc.c.y - pc.c.x);
    float ndc = pc.a.w != 0.0 ? t * 2.0 - 1.0 : t;
    return abs(pc.b.y / (ndc * pc.b.z - pc.b.x));
}

void main() {
    ivec2 p = ivec2(gl_FragCoord.xy);
    float zs = dist(texelFetch(depth, p, 0).r), zo = dist(gl_FragCoord.z);
    float rel = abs(zo - zs) / zs;
    if (!(rel < 1.0e30)) rel = 1.0e30;   // NaN and infinity sort last
    uint key = (floatBitsToUint(rel) & 0xFFFFF000u) | (uint(pc.c.z) & 0xFFFu);
    if (pc.c.w == 0.0) {
        imageAtomicMin(best, p, key);
        discard;
    }
    if (imageLoad(best, p).r != key || !(rel <= pc.a.z) || !(last.w > 1e-6)) discard;
    vec2 cur = gl_FragCoord.xy - pc.a.xy;
    vec2 n = last.xy / last.w;
    mv = vec2(pc.vp.x + (n.x + 1.0) * 0.5 * pc.vp.z, pc.vp.y + (1.0 - n.y) * 0.5 * pc.vp.w) - cur;
    // A component that is not finite (a NaN or an infinity in a matrix or a position) keeps the camera's vector; a
    // finite one is clamped to MV_MAX, past any render size and within R16F's 65504 (a tiny last.w overflows it)
    if (any(equal(floatBitsToUint(mv) & 0x7f800000u, uvec2(0x7f800000u)))) discard;
    mv = clamp(mv, vec2(-MV_MAX), vec2(MV_MAX));
}
