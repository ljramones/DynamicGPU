// noise_warp_grid_2d: a domain-warped 2D grid. Element (x, y), at o[offset + y * width + x], warps the point
// (originX + float(x) * stepX, originY + float(y) * stepY) with the warp settings (fnlDomainWarp2D), then samples the
// noise settings there (fnlGetNoise2D): FastNoiseLite's DomainWarp(Vector2) on one facade followed by GetNoise on
// another. Dispatch (ceil(width / 64), height, 1) groups; see noise_common.slang for the ABI.
//
// The warp needs only 8 of its facade's words (seed, frequency, fractal type, octaves, lacunarity, gain, warp type
// and amplitude), which keeps the block at 31 words, inside the 128 bytes every Vulkan device accepts.
#include "noise_common.slang"

// The warp's fractal type (single, progressive or independent) and warp type, as NOISE_TYPE and FRACTAL_TYPE.
[vk::constant_id(2)] const int WARP_FRACTAL_TYPE = -1;
[vk::constant_id(3)] const int WARP_TYPE = -1;

struct NoiseWarpGrid2DParams
{
    NOISE_SETTINGS_FIELDS
    int warpSeed;
    float warpFrequency;
    int warpFractalType;
    int warpOctaves;
    float warpLacunarity;
    float warpGain;
    int warpType;
    float warpAmp;
    uint width;
    uint height;
    uint offset;    // output element of grid point (0, 0)
    float originX;
    float originY;
    float stepX;
    float stepY;
};

[[vk::binding(0, 0)]] RWStructuredBuffer<float> o;
[[vk::push_constant]] ConstantBuffer<NoiseWarpGrid2DParams> p;

[shader("compute")]
[numthreads(64, 1, 1)]
void noise_warp_grid_2d(uint3 id : SV_DispatchThreadID)
{
    if (id.x < p.width && id.y < p.height)
    {
        FnlSettings s = NOISE_SETTINGS(p);
        FnlSettings w = fnlDefaultSettings();
        w.seed = p.warpSeed;
        w.frequency = p.warpFrequency;
        w.fractalType = WARP_FRACTAL_TYPE >= 0 ? WARP_FRACTAL_TYPE : p.warpFractalType;
        w.octaves = p.warpOctaves;
        w.lacunarity = p.warpLacunarity;
        w.gain = p.warpGain;
        w.domainWarpType = WARP_TYPE >= 0 ? WARP_TYPE : p.warpType;
        w.domainWarpAmp = p.warpAmp;
        float2 q = fnlDomainWarp2D(w, float2(p.originX + float(id.x) * p.stepX, p.originY + float(id.y) * p.stepY));
        o[p.offset + id.y * p.width + id.x] = fnlGetNoise2D(s, q.x, q.y);
    }
}
