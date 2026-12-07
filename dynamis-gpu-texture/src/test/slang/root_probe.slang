#include "mip_math.slang"
[[vk::binding(0,0)]] StructuredBuffer<uint64_t> radicands;
[[vk::binding(1,0)]] RWStructuredBuffer<uint> roots;
struct Params { uint count; };
[[vk::push_constant]] ConstantBuffer<Params> p;
[shader("compute")][numthreads(64,1,1)]
void root_probe(uint3 tid : SV_DispatchThreadID) {
    if (tid.x < p.count) roots[tid.x] = floorRoot(radicands[tid.x]);
}
