// One subtotal per workgroup. The base coverage and each candidate probe use the same reduction.
[[vk::binding(0,0)]] StructuredBuffer<int4> level;
[[vk::binding(1,0)]] StructuredBuffer<uint> state;
[[vk::binding(2,0)]] RWStructuredBuffer<uint> partial;
struct Params { uint count, groups, threshold, probe; };
[[vk::push_constant]] ConstantBuffer<Params> p;
groupshared uint sums[64];

[shader("compute")][numthreads(64,1,1)]
void mip_coverage_count(uint3 tid : SV_DispatchThreadID, uint lane : SV_GroupIndex, uint3 group : SV_GroupID) {
    uint scale = p.probe == 0 ? (1u << 22) : p.probe == 1 ? 0 : p.probe == 2 ? (1u << 24) : (state[1]+state[2])/2;
    // scaled alpha >= threshold iff the unrounded product clears this biased boundary.
    uint64_t boundary = uint64_t(p.threshold) << 22;
    uint hits = 0;
    for (uint64_t i = tid.x; i < p.count; i += p.groups*64) {
        hits += uint(uint64_t(level[uint(i)].w) * scale + (1u << 21) >= boundary);
    }
    sums[lane] = hits;
    GroupMemoryBarrierWithGroupSync();
    [ForceUnroll] for (uint step = 32; step > 0; step >>= 1) {
        if (lane < step) sums[lane] += sums[lane + step];
        GroupMemoryBarrierWithGroupSync();
    }
    if (lane == 0) partial[group.x] = sums[0];
}
