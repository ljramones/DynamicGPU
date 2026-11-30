#include <metal_stdlib>
using namespace metal;

struct Shape {
    uint batch;
    uint prefix;
};
kernel void transpose_queries(
    device const half *source [[buffer(0)]],
    device half *target [[buffer(1)]],
    constant Shape &s [[buffer(2)]],
    uint i [[thread_position_in_grid]]) {
    uint row = i / 128;
    uint component = i % 128;
    uint batch = row / 32;
    uint head = row % 32;
    if (batch < s.batch) target[(head * s.batch + batch) * 128 + component] = source[i];
}

// The prefix flash pass returns FP32 normalized output and log sum exp. One
// SIMD-group completes one head. Its 32 lanes each own four channels. Online
// max subtraction also handles suffixes that dominate the common document.
kernel void merge_private(
    device const half4 *query [[buffer(0)]],
    device const half4 *keys [[buffer(1)]],
    device const half4 *values [[buffer(2)]],
    device const float4 *prefixOut [[buffer(3)]],
    device const float *prefixLse [[buffer(4)]],
    device const uint *table [[buffer(5)]],
    device half4 *output [[buffer(6)]],
    constant Shape &s [[buffer(7)]],
    uint row [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
    uint batch = row / 32;
    uint head = row % 32;
    uint kvHead = head / 4;
    uint length = table[2 * batch];
    uint offset = 2 * s.batch + table[2 * batch + 1];
    uint transposedRow = head * s.batch + batch;
    float4 q = float4(query[row * 32 + lane]);
    float m = prefixLse[transposedRow];
    float l = 1.0f;
    float4 acc = prefixOut[transposedRow * 32 + lane];
    for (uint t = s.prefix; t < length; ++t) {
        uint page = table[offset + t / 64];
        uint block = ((page * 8 + kvHead) * 64 + t % 64) * 32;
        float score = simd_sum(dot(q, float4(keys[block + lane]))) * 0.08838834764831845f;
        float next = max(score, m);
        float alpha = exp(m - next);
        float weight = exp(score - next);
        acc = fma(weight, float4(values[block + lane]), acc * alpha);
        l = fma(l, alpha, weight);
        m = next;
    }
    output[row * 32 + lane] = half4(acc / l);
}
