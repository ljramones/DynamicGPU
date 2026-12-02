// noise_grid_2d: fills a row-major 2D grid. Element (x, y) of the grid, at o[offset + y * width + x], is
// fnlGetNoise2D(settings, originX + float(x) * stepX, originY + float(y) * stepY), the coordinate computed in float.
// Dispatch (ceil(width / 64), height, 1) groups; see noise_common.slang for the ABI.
#include "noise_common.slang"

struct NoiseGrid2DParams
{
    NOISE_SETTINGS_FIELDS
    uint width;
    uint height;
    uint offset;    // output element of grid point (0, 0)
    float originX;
    float originY;
    float stepX;
    float stepY;
};

[[vk::binding(0, 0)]] RWStructuredBuffer<float> o;
[[vk::push_constant]] ConstantBuffer<NoiseGrid2DParams> p;

[shader("compute")]
[numthreads(64, 1, 1)]
void noise_grid_2d(uint3 id : SV_DispatchThreadID)
{
    if (id.x < p.width && id.y < p.height)
    {
        FnlSettings s = NOISE_SETTINGS(p);
        float x = p.originX + float(id.x) * p.stepX;
        float y = p.originY + float(id.y) * p.stepY;
        o[p.offset + id.y * p.width + id.x] = fnlGetNoise2D(s, x, y);
    }
}
