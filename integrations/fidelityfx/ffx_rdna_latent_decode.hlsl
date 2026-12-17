// FidelityFX-style compute kernel for the rdna-latent decoder (HLSL).
// Same maths as slice/decode.glsl: BC1 latent sampling (nearest), 12 -> D -> D -> outputs network,
// three RGBA8 outputs (base, normal, arm). Bind via the FidelityFX SDK pipeline description.

cbuffer Params : register(b0) {
    uint width;
    uint height;
    uint depth;
    uint outputs;
    uint act;
    uint b0; uint w0;
    uint b1; uint w1;
    uint b2; uint w2;
    uint n_mips;
};

StructuredBuffer<float> net : register(t0);
StructuredBuffer<uint> lat : register(t1);
StructuredBuffer<uint> info : register(t2);
RWTexture2D<float4> out_base : register(u0);
RWTexture2D<float4> out_normal : register(u1);
RWTexture2D<float4> out_arm : register(u2);

uint3 expand565(uint c) {
    uint3 v = uint3(c >> 11, (c >> 5) & 63u, c & 31u);
    return uint3((v.r << 3) | (v.r >> 2), (v.g << 2) | (v.g >> 4), (v.b << 3) | (v.b >> 2));
}

float3 bc1At(uint block_base, uint2 dim, int2 p) {
    uint2 u = uint2(clamp(p.x, 0, int(dim.x) - 1), clamp(p.y, 0, int(dim.y) - 1));
    uint bw = (dim.x + 3u) / 4u;
    uint b = block_base + (u.y / 4u) * bw + u.x / 4u;
    uint c0 = lat[b * 2u] & 0xffffu;
    uint c1 = lat[b * 2u] >> 16;
    uint idx = (u.y % 4u) * 4u + u.x % 4u;
    uint code = (lat[b * 2u + 1u] >> (2u * idx)) & 3u;
    uint3 a = expand565(c0);
    uint3 bcol = expand565(c1);
    uint3 rgb;
    if (code == 0u) rgb = a;
    else if (code == 1u) rgb = bcol;
    else if (c0 > c1) rgb = (code == 2u ? 2u * a + bcol : a + 2u * bcol) / 3u;
    else rgb = code == 2u ? (a + bcol) >> 1 : uint3(0u);
    return float3(rgb) / 255.0;
}

float3 sampleLatent(uint latent, uint mip, float2 uv) {
    uint e = (latent * n_mips + mip) * 3u;
    uint off = info[e];
    uint w = info[e + 1u];
    uint h = info[e + 2u];
    uint2 dim = uint2(w, h);
    int2 p = int2(min(uint2(uv * float2(dim)), dim - 1u));
    return bc1At(off, dim, p);
}

float activate(float x) {
    if (act == 1u) return x / (1.0 + exp(-x));
    if (act == 2u) return 0.5 * x * (1.0 + x * rsqrt(0.544790 + x * x));
    return max(x, 0.0);
}

[numthreads(8, 8, 1)]
void main(uint3 gid : SV_DispatchThreadID) {
    uint2 p = gid.xy;
    if (p.x >= width || p.y >= height) return;
    float2 uv = (float2(p) + 0.5) / float2(width, height);

    float inp[12];
    uint table_base = 4u * n_mips * 3u;
    for (uint i = 0u; i < 4u; i++) {
        uint e = table_base + i * 3u;
        uint low = info[e];
        uint high = info[e + 1u];
        float blend = asfloat(info[e + 2u]);
        float3 lo = sampleLatent(i, low, uv);
        float3 hi = sampleLatent(i, high, uv);
        float3 t = floor(lo * 255.0 + (hi - lo) * 255.0 * blend + 0.5) / 255.0;
        inp[i * 3u] = t.x;
        inp[i * 3u + 1u] = t.y;
        inp[i * 3u + 2u] = t.z;
    }

    uint D = depth;
    float h0[64];
    float h1[64];
    float outv[12];
    for (uint q = 0u; q < D; q++) {
        float acc = net[b0 + q];
        for (uint c = 0u; c < 12u; c++) acc += net[w0 + c * depth + q] * inp[c];
        h0[q] = activate(acc);
    }
    for (uint q = 0u; q < D; q++) {
        float acc = net[b1 + q];
        for (uint c = 0u; c < D; c++) acc += net[w1 + c * depth + q] * h0[c];
        h1[q] = activate(acc);
    }
    for (uint o = 0u; o < outputs; o++) {
        float acc = net[b2 + o];
        for (uint c = 0u; c < D; c++) acc += net[w2 + c * outputs + o] * h1[c];
        outv[o] = acc;
    }
    out_base[p] = float4(clamp(outv[0], 0.0, 1.0), clamp(outv[1], 0.0, 1.0), clamp(outv[2], 0.0, 1.0), 1.0);
    out_normal[p] = float4(clamp(outv[3], 0.0, 1.0), clamp(outv[4], 0.0, 1.0), clamp(outv[5], 0.0, 1.0), 1.0);
    out_arm[p] = float4(clamp(outv[6], 0.0, 1.0), clamp(outv[7], 0.0, 1.0), clamp(outv[8], 0.0, 1.0), 1.0);
}
