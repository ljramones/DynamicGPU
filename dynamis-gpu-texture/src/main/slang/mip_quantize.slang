#include "mip_math.slang"
[[vk::binding(0,0)]] StructuredBuffer<int4> level;
[[vk::binding(1,0)]] StructuredBuffer<uint> thresholds;
[[vk::binding(2,0)]] RWStructuredBuffer<uint> dest;
struct Params { uint pixels, channels, snorm, srgb, cutout, threshold; };
[[vk::push_constant]] ConstantBuffer<Params> p;

uint code(int value, uint channel) {
    if (channel == 3 && p.cutout != 0) return value >= int(p.threshold) ? 255 : 0;
    if (channel < 3 && p.srgb != 0) {
        // Exactly eight comparisons locate the upper bound in the 255 thresholds.
        uint base = 0;
        [ForceUnroll] for (uint step = 128; step > 0; step >>= 1) {
            uint candidate = base + step;
            if (thresholds[candidate - 1] <= uint(value)) base = candidate;
        }
        return base;
    }
    if (p.snorm != 0) {
        int v = 2 * value - Q;
        int magnitude = int((Wide(abs(v)) * 127 + Q/2) >> 24);
        return uint(v < 0 ? -magnitude : magnitude) & 255;
    }
    return uint((Wide(value) * 255 + Q/2) >> 24);
}

[shader("compute")][numthreads(64,1,1)]
void mip_quantize(uint3 tid : SV_DispatchThreadID) {
    uint word = pixelIndex(tid);
    uint perWord = 4 / p.channels;
    uint first = word * perWord;
    if (word >= (p.pixels - 1) / perWord + 1) return;
    uint packed = 0, mask = 0;
    [ForceUnroll] for (uint b = 0; b < 4; ++b) {
        uint pixel = first + b / p.channels;
        if (pixel < p.pixels) {
            uint channel = b % p.channels;
            packed |= code(level[pixel][channel], channel) << (8*b);
            mask |= 255u << (8*b);
        }
    }
    if (mask != 0xffffffffu) packed |= dest[word] & ~mask;
    dest[word] = packed;
}
