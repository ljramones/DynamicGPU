// One contiguous xyz volume at a fixed world-space w.
#include "noise_common.slang"
#include "noise_4d.slang"

struct NoiseSlice4DParams
{
    NOISE_SETTINGS_FIELDS
    uint width;
    uint height;
    uint depth;
    uint offset;    // output element of grid point (0, 0, 0)
    float originX;
    float originY;
    float originZ;
    float stepX;
    float stepY;
    float stepZ;
    float w;
};

[[vk::binding(0, 0)]] RWStructuredBuffer<float> o;
[[vk::push_constant]] ConstantBuffer<NoiseSlice4DParams> p;

[shader("compute")]
[numthreads(64, 1, 1)]
void noise_slice_4d(uint3 id : SV_DispatchThreadID)
{
    if (id.x < p.width && id.y < p.height && id.z < p.depth)
    {
        FnlSettings s = NOISE_SETTINGS(p);
        float x = p.originX + float(id.x) * p.stepX;
        float y = p.originY + float(id.y) * p.stepY;
        float z = p.originZ + float(id.z) * p.stepZ;
        o[p.offset + (id.z * p.height + id.y) * p.width + id.x] = noise4(s, float4(x, y, z, p.w));
    }
}
