// 13 sampling words + 9 warp words + 9 grid words = 124 bytes of push constants.
#include "noise_warp_settings.slang"

struct NoiseWarpGrid3DParams
{
    NOISE_SAMPLE_FIELDS
    WARP_SETTINGS_FIELDS
    int warpRotation;
    uint width;
    uint height;
    uint offset;
    float originX;
    float originY;
    float originZ;
    float stepX;
    float stepY;
    float stepZ;
};

[[vk::binding(0, 0)]] RWStructuredBuffer<float> o;
[[vk::push_constant]] ConstantBuffer<NoiseWarpGrid3DParams> p;

[shader("compute")]
[numthreads(64, 1, 1)]
void noise_warp_grid_3d(uint3 id : SV_DispatchThreadID)
{
    // Local size is one in Y and Z. The host dispatches exactly height × depth rows.
    if (id.x < p.width)
    {
        FnlSettings s = noiseSettings(p.seed, p.frequency, p.noiseType, p.rotationType3D, p.fractalType,
                p.octaves, p.lacunarity, p.gain, p.weightedStrength, p.pingPongStrength,
                p.cellularDistanceFunction, p.cellularReturnType, p.cellularJitter, 0, 0.0f);
        FnlSettings w = warpSettings(p.warpSeed, p.warpFrequency, p.warpFractalType, p.warpOctaves,
                p.warpLacunarity, p.warpGain, p.warpType, p.warpAmp, p.warpRotation);
        float3 point = float3(p.originX + float(id.x) * p.stepX, p.originY + float(id.y) * p.stepY,
                p.originZ + float(id.z) * p.stepZ);
        float3 q = fnlDomainWarp3D(w, point);
        o[p.offset + (id.z * p.height + id.y) * p.width + id.x] = fnlGetNoise3D(s, q.x, q.y, q.z);
    }
}
