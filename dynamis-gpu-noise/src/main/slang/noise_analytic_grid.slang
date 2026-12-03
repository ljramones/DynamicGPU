#include "noise_common.slang"
#include "noise_analytic_lattice.slang"

struct AnalyticParams
{
    NOISE_SETTINGS_FIELDS
    uint width;
    uint height;
#if GRAD_3D
    uint depth;
#endif
    uint offset;
    float originX;
    float originY;
#if GRAD_3D
    float originZ;
#endif
    float stepX;
    float stepY;
#if GRAD_3D
    float stepZ;
#endif
};
[[vk::binding(0, 0)]] RWStructuredBuffer<float> result;
[[vk::push_constant]] ConstantBuffer<AnalyticParams> p;

#define ANALYTIC_POINT float3
float4 analyticOctave(FnlSettings s, int octave, float scale, float3 position)
{
    float3 pos = position * scale;
    bool nearest = s.noiseType == FNL_NOISE_CELLULAR || (GRAD_3D != 0 && s.noiseType == FNL_NOISE_OPENSIMPLEX2);
    int3 cell = nearest ? int3(fnlRoundLattice(pos.x), fnlRoundLattice(pos.y), fnlRoundLattice(pos.z)) : int3(floor(pos));
    return analyticSingle(s, s.seed + octave, cell, pos - float3(cell));
}
#include "noise_analytic_field.slang"

[shader("compute")]
[numthreads(64, 1, 1)]
void ENTRY(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= p.width || id.y >= p.height) return;
    FnlSettings s = NOISE_SETTINGS(p);
    float3 pos = float3(p.originX + float(id.x) * p.stepX, p.originY + float(id.y) * p.stepY, 0);
#if GRAD_3D
    if (id.z >= p.depth) return;
    pos.z = p.originZ + float(id.z) * p.stepZ;
    pos *= s.frequency;
    pos = fnlTransform3D(fnlTransformType3D(s), pos.x, pos.y, pos.z);
#else
    pos *= s.frequency;
    if (s.noiseType == FNL_NOISE_OPENSIMPLEX2 || s.noiseType == FNL_NOISE_OPENSIMPLEX2S)
        pos.xy += (pos.x + pos.y) * FNL_F2_NOISE;
#endif
    storeAnalytic(s, pos, (id.z * p.height + id.y) * p.width + id.x);
}
