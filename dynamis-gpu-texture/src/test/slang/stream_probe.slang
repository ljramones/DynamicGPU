// One uint32 wrapping checksum per group, covering a contiguous 1 GiB of uint4s per dispatch.
[[vk::binding(0,0)]] StructuredBuffer<uint4> input;
[[vk::binding(1,0)]] RWStructuredBuffer<uint> checksum;
struct Params { uint vectorsPerGroup; };
[[vk::push_constant]] ConstantBuffer<Params> p;
groupshared uint sums[128];

[shader("compute")][numthreads(128,1,1)]
void stream_probe(uint3 group : SV_GroupID, uint lane : SV_GroupIndex) {
    uint4 total = 0;
    uint begin = group.x * p.vectorsPerGroup;
    for (uint i = lane; i < p.vectorsPerGroup; i += 128) total += input[begin+i];
    sums[lane] = total.x + total.y + total.z + total.w;
    GroupMemoryBarrierWithGroupSync();
    [ForceUnroll] for (uint step = 64; step > 0; step >>= 1) {
        if (lane < step) sums[lane] += sums[lane + step];
        GroupMemoryBarrierWithGroupSync();
    }
    if (lane == 0) checksum[group.x] = sums[0];
}
