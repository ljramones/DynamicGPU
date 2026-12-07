#include "mip_math.slang"
// Each axis table holds row pointers followed by ordered (source coordinate, signed weight) pairs.
[[vk::binding(0,0)]] StructuredBuffer<int4> source;
[[vk::binding(1,0)]] StructuredBuffer<int> taps;
[[vk::binding(2,0)]] RWStructuredBuffer<int4> dest;
struct Params { uint count, width, sourceWidth, tableOffset, weighted, normal; };
[[vk::push_constant]] ConstantBuffer<Params> p;

[shader("compute")][numthreads(64,1,1)]
void mip_horizontal(uint3 tid : SV_DispatchThreadID) {
    uint i = pixelIndex(tid);
    if (i >= p.count) return;
    uint x = i % p.width, y = i / p.width;
    uint row = p.tableOffset + x;
    Wide4 straight = 0, premul = 0;
    for (int j = taps[row]; j < taps[row+1]; j += 2) {
        int4 v = source[y * p.sourceWidth + uint(taps[j])];
        Wide w = taps[j+1];
        straight += Wide4(v) * w;
        if (p.weighted != 0) premul += Wide4(rounded(Wide4(v) * v.w)) * w;
    }
    uint outAt = i * (1+p.weighted);
    dest[outAt] = rounded(straight);
    if (p.weighted != 0) dest[outAt+1] = rounded(premul);
}

[shader("compute")][numthreads(64,1,1)]
void mip_vertical(uint3 tid : SV_DispatchThreadID) {
    uint i = pixelIndex(tid);
    if (i >= p.count) return;
    uint x = i % p.width, y = i / p.width;
    uint row = p.tableOffset + y;
    Wide4 straight = 0, premul = 0;
    for (int j = taps[row]; j < taps[row+1]; j += 2) {
        uint at = (uint(taps[j]) * p.width + x) * (1+p.weighted);
        Wide w = taps[j+1];
        straight += Wide4(source[at]) * w;
        if (p.weighted != 0) premul += Wide4(source[at+1]) * w;
    }
    int4 v = rounded(straight);
    if (p.weighted != 0 && v.w != 0) {
        int4 scaled = rounded(premul);
        Wide divisor = abs(v.w);
        [ForceUnroll] for (uint c = 0; c < 3; ++c) {
            Wide n = Wide(scaled[c]) * (v.w < 0 ? -Q : Q);
            // All negative quotients clamp to zero, including those rounded down.
            v[c] = int(min(Wide(Q), max(Wide(0), n + divisor/2) / divisor));
        }
    }
    v = clamp(v, 0, Q);
    if (p.normal != 0) v = unitNormal(v);
    dest[i] = v;
}
