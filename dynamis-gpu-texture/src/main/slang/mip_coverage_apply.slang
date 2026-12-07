#include "mip_math.slang"
[[vk::binding(0,0)]] StructuredBuffer<uint> state;
[[vk::binding(1,0)]] RWStructuredBuffer<int4> level;
struct Params { uint count; };
[[vk::push_constant]] ConstantBuffer<Params> p;
[shader("compute")][numthreads(64,1,1)]
void mip_coverage_apply(uint3 tid : SV_DispatchThreadID) {
    uint i = pixelIndex(tid);
    if (i < p.count) {
        level[i].w = int(min(uint64_t(Q), (uint64_t(level[i].w) * state[3] + (1u << 21)) >> 22));
    }
}
