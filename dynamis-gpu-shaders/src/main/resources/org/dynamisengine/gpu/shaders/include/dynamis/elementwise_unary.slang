// Define DG_ELEMENTWISE_ENTRY and the unary operation before including this entry point.
[[vk::binding(0, 0)]] RWStructuredBuffer<float> x;
[[vk::binding(1, 0)]] RWStructuredBuffer<float> y;
[[vk::binding(2, 0)]] RWStructuredBuffer<uint> errors;   // debug builds only
[[vk::push_constant]] ConstantBuffer<UnaryParams> p;

[shader("compute")]
[numthreads(256, 1, 1)]
void DG_ELEMENTWISE_ENTRY(uint3 group : SV_GroupID, uint3 local : SV_GroupThreadID)
{
    uint i = dg_linear_thread(group, local, p.gridX, THREADS);
    if (i >= p.count) return;
    DgView yv = DG_VIEW4(p, y);
    uint4 c = dg_coords(yv, i);
    uint xi = dg_at_broadcast(DG_VIEW4(p, x), c), yi = dg_at(yv, c);
    if (!dg_in_range(errors, xi, p.xLength, i) || !dg_in_range(errors, yi, p.yLength, i)) return;
    y[yi] = unary(IN_PLACE != 0 ? y[yi] : x[xi]);
}
