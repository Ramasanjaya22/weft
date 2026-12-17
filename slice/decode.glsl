#version 450
layout(local_size_x = 8, local_size_y = 8, local_size_z = 1) in;

layout(set = 0, binding = 0, std430) readonly buffer Net { float net[]; };
layout(set = 0, binding = 1, std430) readonly buffer Lat { uint lat[]; };
layout(set = 0, binding = 2, std430) readonly buffer Info { uint info[]; };
layout(set = 0, binding = 3, rgba8) uniform writeonly image2D out_base;
layout(set = 0, binding = 4, rgba8) uniform writeonly image2D out_normal;
layout(set = 0, binding = 5, rgba8) uniform writeonly image2D out_arm;

layout(push_constant, std430) uniform P {
    uint width;
    uint height;
    uint depth;
    uint outputs;
    uint act;
    uint b0; uint w0;
    uint b1; uint w1;
    uint b2; uint w2;
    uint n_mips;
} pc;

uvec3 expand565(uint c) {
    uvec3 v = uvec3(c >> 11, (c >> 5) & 63u, c & 31u);
    return uvec3((v.r << 3) | (v.r >> 2), (v.g << 2) | (v.g >> 4), (v.b << 3) | (v.b >> 2));
}

vec3 bc1At(uint block_base, uvec2 dim, ivec2 p) {
    uvec2 u = uvec2(clamp(p.x, 0, int(dim.x) - 1), clamp(p.y, 0, int(dim.y) - 1));
    uint bw = (dim.x + 3u) / 4u;
    uint b = block_base + (u.y / 4u) * bw + u.x / 4u;
    uint c0 = lat[b * 2u] & 0xffffu;
    uint c1 = lat[b * 2u] >> 16;
    uint idx = (u.y % 4u) * 4u + u.x % 4u;
    uint code = (lat[b * 2u + 1u] >> (2u * idx)) & 3u;
    uvec3 a = expand565(c0);
    uvec3 bcol = expand565(c1);
    uvec3 rgb;
    if (code == 0u) rgb = a;
    else if (code == 1u) rgb = bcol;
    else if (c0 > c1) rgb = (code == 2u ? 2u * a + bcol : a + 2u * bcol) / 3u;
    else rgb = code == 2u ? (a + bcol) >> 1 : uvec3(0u);
    return vec3(rgb) / 255.0;
}

vec3 sampleLatent(uint latent, uint mip, vec2 uv) {
    uint e = (latent * pc.n_mips + mip) * 3u;
    uint off = info[e];
    uint w = info[e + 1u];
    uint h = info[e + 2u];
    uvec2 dim = uvec2(w, h);
    // Same nearest texel rule as Tsnc::decode_mip on the CPU.
    ivec2 p = ivec2(min(uvec2(uv * vec2(dim)), dim - 1u));
    return bc1At(off, dim, p);
}

float activate(float x) {
    if (pc.act == 1u) return x / (1.0 + exp(-x));
    if (pc.act == 2u) return 0.5 * x * (1.0 + x * inversesqrt(0.544790 + x * x));
    return max(x, 0.0);
}

void main() {
    uvec2 p = gl_GlobalInvocationID.xy;
    if (p.x >= pc.width || p.y >= pc.height) return;
    vec2 uv = (vec2(p) + 0.5) / vec2(pc.width, pc.height);

    float inp[12];
    uint table_base = 4u * pc.n_mips * 3u; // after the latent-mip table; output level 0
    for (uint i = 0u; i < 4u; i++) {
        uint e = table_base + i * 3u;
        uint low = info[e];
        uint high = info[e + 1u];
        float blend = uintBitsToFloat(info[e + 2u]);
        vec3 lo = sampleLatent(i, low, uv);
        vec3 hi = sampleLatent(i, high, uv);
        // The CPU rounds the blended byte before dividing by 255.
        vec3 t = floor(lo * 255.0 + (hi - lo) * 255.0 * blend + 0.5) / 255.0;
        inp[i * 3u] = t.r;
        inp[i * 3u + 1u] = t.g;
        inp[i * 3u + 2u] = t.b;
    }

    int D = int(pc.depth);
    float h0[64];
    float h1[64];
    float outv[12];
    for (int q = 0; q < D; q++) {
        float acc = net[pc.b0 + uint(q)];
        for (int c = 0; c < 12; c++) acc += net[pc.w0 + uint(c) * pc.depth + uint(q)] * inp[c];
        h0[q] = activate(acc);
    }
    for (int q = 0; q < D; q++) {
        float acc = net[pc.b1 + uint(q)];
        for (int c = 0; c < D; c++) acc += net[pc.w1 + uint(c) * pc.depth + uint(q)] * h0[c];
        h1[q] = activate(acc);
    }
    for (uint o = 0u; o < pc.outputs; o++) {
        float acc = net[pc.b2 + o];
        for (int c = 0; c < D; c++) acc += net[pc.w2 + uint(c) * pc.outputs + o] * h1[c];
        outv[o] = acc;
    }
    ivec2 at = ivec2(p);
    imageStore(out_base, at, vec4(clamp(outv[0], 0.0, 1.0), clamp(outv[1], 0.0, 1.0), clamp(outv[2], 0.0, 1.0), 1.0));
    imageStore(out_normal, at, vec4(clamp(outv[3], 0.0, 1.0), clamp(outv[4], 0.0, 1.0), clamp(outv[5], 0.0, 1.0), 1.0));
    imageStore(out_arm, at, vec4(clamp(outv[6], 0.0, 1.0), clamp(outv[7], 0.0, 1.0), clamp(outv[8], 0.0, 1.0), 1.0));
}
