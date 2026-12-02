// noise_grid_3d: fills a 3D grid, x fastest, then y, then z. Element (x, y, z), at
// o[offset + (z * height + y) * width + x], is fnlGetNoise3D(settings, originX + float(x) * stepX,
// originY + float(y) * stepY, originZ + float(z) * stepZ), the coordinates computed in float.
// Dispatch (ceil(width / 64), height, depth) groups; see noise_common.slang for the ABI.
#include "noise_common.slang"

struct NoiseGrid3DParams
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
};

[[vk::binding(0, 0)]] RWStructuredBuffer<float> o;
[[vk::push_constant]] ConstantBuffer<NoiseGrid3DParams> p;

[shader("compute")]
[numthreads(64, 1, 1)]
void noise_grid_3d(uint3 id : SV_DispatchThreadID)
{
    if (id.x < p.width && id.y < p.height && id.z < p.depth)
    {
        FnlSettings s = NOISE_SETTINGS(p);
        float x = p.originX + float(id.x) * p.stepX;
        float y = p.originY + float(id.y) * p.stepY;
        float z = p.originZ + float(id.z) * p.stepZ;
        o[p.offset + (id.z * p.height + id.y) * p.width + id.x] = fnlGetNoise3D(s, x, y, z);
    }
}
