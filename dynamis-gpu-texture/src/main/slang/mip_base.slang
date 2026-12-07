#include "mip_math.slang"
[[vk::binding(0,0)]] StructuredBuffer<uint> source;
[[vk::binding(1,0)]] StructuredBuffer<int> transfer;
[[vk::binding(2,0)]] RWStructuredBuffer<int4> level;
struct Params { uint count, channels, bytes, binary32, srgb, normal; };
[[vk::push_constant]] ConstantBuffer<Params> p;

uint floatCode(uint bits) {
    if (bits > 0x7f800000) return 0; // Includes every negative encoding and NaN.
    if (bits >= 0x3f800000) return Q;
    uint exponent = bits >> 23;
    if (exponent < 102) return 0;
    uint shift = 126 - exponent;
    uint mantissa = (1u << 23) | (bits & 0x7fffff);
    return shift == 0 ? mantissa : ((mantissa + (1u << (shift - 1))) >> shift);
}

int expand(uint raw, bool transferColor) {
    if (p.bytes <= 2) {
        uint maximum = p.bytes == 1 ? 255 : 65535;
        if (transferColor) return transfer[raw];
        return int((uint64_t(raw) * Q + maximum/2) / maximum);
    }
    int v = p.binary32 != 0 ? int(floatCode(raw)) : clamp(asint(raw), 0, Q);
    if (!transferColor) return v;
    uint64_t position = uint64_t(v) * 65535;
    uint lo = uint(position >> 24);
    uint fraction = uint(position) & (Q-1);
    int lower = transfer[lo];
    int upper = transfer[min(lo+1, 65535u)];
    return lower + int((Wide(upper-lower) * fraction + Q/2) >> 24);
}

[shader("compute")][numthreads(64,1,1)]
void mip_base(uint3 tid : SV_DispatchThreadID) {
    uint i = pixelIndex(tid);
    if (i >= p.count) return;
    int4 rgba = int4(0, 0, 0, Q);
    [ForceUnroll] for (uint c = 0; c < 4; ++c) {
        if (c < p.channels) {
            uint64_t at = (uint64_t(i) * p.channels + c) * p.bytes;
            uint v = source[uint(at >> 2)] >> ((uint(at) & 3) * 8);
            if (p.bytes < 4) v &= (1u << (8*p.bytes)) - 1;
            rgba[c] = expand(v, p.srgb != 0 && c != 3);
        }
    }
    if (p.channels == 1) rgba.yz = rgba.xx;
    if (p.normal != 0) rgba = unitNormal(rgba);
    level[i] = rgba;
}
