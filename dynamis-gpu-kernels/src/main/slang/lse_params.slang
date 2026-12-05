struct Params
{
    uint rows;
    uint gridX;
    uint xLength;   // buffer lengths in elements, for debug builds
    uint yLength;
    uint chunks;    // per row
    uint chunkLen;
    DG_VIEW_FIELDS4(x)
    DG_VIEW_FIELDS4(y)
};

[[vk::binding(0, 0)]] RWStructuredBuffer<float> x;
[[vk::binding(1, 0)]] RWStructuredBuffer<float> y;
[[vk::binding(2, 0)]] RWStructuredBuffer<uint> errors;   // debug builds only
[[vk::binding(3, 0)]] RWStructuredBuffer<float> partial; // per row and chunk: max, sum (chunks > 1)
[[vk::push_constant]] ConstantBuffer<Params> p;

