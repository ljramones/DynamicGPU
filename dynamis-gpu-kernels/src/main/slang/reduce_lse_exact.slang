// One group owns a row. Its lanes form exactly the 256-element blocks consumed by Blasf.sum.
#include "dynamis/kit.slang"
#include "dynamis/reproducible.slang"
#include "lse_params.slang"

groupshared float lanes[256];
groupshared float rowMax;

struct BlockSums : IBlockSource
{
    uint next;
    [mutating] float nextBlock() { return partial[next++]; }
};

[shader("compute")]
[numthreads(256, 1, 1)]
void reduce_lse_exact(uint3 group : SV_GroupID, uint3 local : SV_GroupThreadID)
{
    uint row = dg_linear_group(group, p.gridX);
    if (row >= p.rows) return;
    DgView xv = DG_VIEW4(p, x);
    uint3 c = dg_row(xv, row);
    uint n = xv.extent.w;
    uint t = local.x;
    float maximum = dg_negative_infinity();
    for (uint i = t; i < n; i += 256)
    {
        uint at = dg_at(xv, uint4(c, i));
        if (dg_in_range(errors, at, p.xLength, row)) maximum = jmax(maximum, x[at]);
        if (n - i <= 256) break;
    }
    lanes[t] = maximum;
    DG_GROUP_REDUCE(lanes, t, 256, jmax)
    if (t == 0) rowMax = lanes[0];
    GroupMemoryBarrierWithGroupSync();
    maximum = rowMax;
    uint yi = dg_at(DG_VIEW4(p, y), uint4(c, 0));
    if (isinf(maximum) || dg_is_nan(maximum))
    {
        if (t == 0 && dg_in_range(errors, yi, p.yLength, row)) y[yi] = maximum;
        return;
    }
    uint blocks = (n - 1) / 256 + 1;
    uint lane = t % 8;
    for (uint first = 0; first < blocks; first += 32)
    {
        uint block = first + t / 8;
        float acc = 0.0f;
        if (block < blocks)
        {
            uint base = block * 256;
            uint length = min(256u, n - base);
            for (uint j = lane; j < length; j += 8)
            {
                uint at = dg_at(xv, uint4(c, base + j));
                if (dg_in_range(errors, at, p.xLength, row)) acc += expShifted(x[at], maximum);
            }
        }
        lanes[t] = acc;
        GroupMemoryBarrierWithGroupSync();
        if (lane == 0 && block < blocks)
        {
            partial[row * blocks + block] = combineLanes(lanes[t], lanes[t+1], lanes[t+2], lanes[t+3],
                    lanes[t+4], lanes[t+5], lanes[t+6], lanes[t+7]);
        }
        GroupMemoryBarrierWithGroupSync();
    }
    AllMemoryBarrierWithGroupSync();
    if (t == 0 && dg_in_range(errors, yi, p.yLength, row))
    {
        BlockSums source;
        source.next = row * blocks;
        y[yi] = maximum + reproducibleLog(pairwiseBlocks(source, blocks));
    }
}
