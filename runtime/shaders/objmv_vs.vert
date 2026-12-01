#version 450
// DKB_OBJMV (runtime/vk_objmv_pass.c): one of the game's rigid or terrain draws drawn again, after the scene, with this
// frame's and the last frame's object-to-clip matrices (the camera's view-projection times the object's 3x4 world
// matrix), so that its pixels get the object's own motion. The position is the draw's attribute 0, as the game's vertex
// shader reads it: the rigid and terrain shaders take location 0 through those two matrices and nothing else (read in
// their SPIR-V, issue #580); a shader that also moves its vertices would land elsewhere, and the depth test in
// objmv_fs.frag then leaves its pixels with the camera's motion.
layout(location = 0) in vec3 pos;
layout(location = 0) out vec4 last;   // the vertex in last frame's clip space
layout(push_constant) uniform P {
    mat4 now, prev;   // object space -> clip space, this frame and the last
    vec4 a;           // jitter x, y (pixels), depth tolerance (relative), 1: NVN depth mode -w..w
    vec4 b;           // the projection's z row and w row terms P22, P23, P32 (row-major), unused
    vec4 c;           // depth range near, far; draw number and readback round (objmv_check.frag)
    vec4 vp;          // the draw's viewport x, y, width, height (pixels, before the jitter)
} pc;

void main() {
    vec4 p = vec4(pos, 1.0);
    vec4 c = pc.now * p;
    last = pc.prev * p;
    // NVN's -w..w depth taken to Vulkan's 0..w: the same depth and the same clipping as the scene's pipelines get from
    // VK_EXT_depth_clip_control (vk_pipeline.c, negativeOneToOne)
    if (pc.a.w != 0.0) c.z = (c.z + c.w) * 0.5;
    gl_Position = c;
}
