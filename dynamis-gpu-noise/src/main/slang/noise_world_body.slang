// Each coordinate comes from a Java double evaluated at a global sample index.
// Each uint2 holds a cell and its FP32 local offset or an exact fixed-point coordinate.
#include "noise_common.slang"
#ifdef GRAD_3D
#include "noise_analytic_lattice.slang"
#else
#include "noise_world_lattice.slang"
#endif

struct WorldParams
{
    int seed;
    int octaves;
    float gain;
    float weightedStrength;
    float pingPongStrength;
    int cellularDistanceFunction;
    int cellularReturnType;
    float cellularJitter;
    int noiseType;
    int fractalType;
    uint width;
    uint height;
    uint depth;
    uint offset;
    uint octaveStride;
    uint separateAxes;
    int octaveShift;
#ifdef GRAD_3D
    float frequency;
    int rotationType3D;
    float lacunarity;
#endif
};

[[vk::binding(0, 0)]] StructuredBuffer<uint2> coords;
[[vk::binding(1, 0)]] RWStructuredBuffer<float> result;
[[vk::push_constant]] ConstantBuffer<WorldParams> p;

// Packed coordinates store the low integer word, 31 exact fraction bits and the true sign.
// Scaling by a power of two shifts the two words. The 2D/3D lattice hash uses only the cell's low word.
uint2 atScale(uint2 q, int shift, bool nearest)
{
    uint fraction = q.y & 0xfffffffeu;
    uint cell = q.x;
    if (shift >= 32) { cell = fraction << (shift - 32); fraction = 0; }
    else if (shift > 0) { cell = (cell << shift) | (fraction >> (32 - shift)); fraction <<= shift; }
    bool up = nearest && (fraction > 0x80000000u || (fraction == 0x80000000u && (q.y & 1u) == 0));
    float delta = up ? -float(0u - fraction) : float(fraction);
    return uint2(cell + uint(up), asuint(delta * asfloat(0x2f800000u))); // 2^-32
}

void worldCell(FnlSettings s, int octave, uint3 indices, out int3 cell, out float3 d)
{
    uint start = uint(octave) * p.octaveStride;
    uint2 x = coords[start + indices.x], y = coords[start + indices.y];
#if WORLD_3D
    uint2 z = coords[start + indices.z];
#endif
    if (p.octaveShift >= 0)
    {
        int shift = p.octaveShift * octave;
        bool nearest = s.noiseType == FNL_NOISE_CELLULAR || (WORLD_3D != 0 && s.noiseType == FNL_NOISE_OPENSIMPLEX2);
        x = atScale(x, shift, nearest);
        y = atScale(y, shift, nearest);
#if WORLD_3D
        z = atScale(z, shift, nearest);
#endif
    }
#if WORLD_3D
    cell = int3(asint(x.x), asint(y.x), asint(z.x));
    d = float3(asfloat(x.y), asfloat(y.y), asfloat(z.y));
#else
    cell = int3(asint(x.x), asint(y.x), 0);
    d = float3(asfloat(x.y), asfloat(y.y), 0);
#endif
}

#ifdef GRAD_3D
#define ANALYTIC_POINT uint3
float4 analyticOctave(FnlSettings s, int octave, float scale, uint3 indices)
{
    int3 cell;
    float3 d;
    worldCell(s, octave, indices, cell, d);
    return analyticSingle(s, s.seed + octave, cell, d);
}
#include "noise_analytic_field.slang"
#else
float atOctave(FnlSettings s, int octave, uint3 indices)
{
    int seed = s.seed + octave;
    int3 cell;
    float3 d;
    worldCell(s, octave, indices, cell, d);
#if WORLD_3D
    switch (s.noiseType)
    {
    case FNL_NOISE_OPENSIMPLEX2: return worldOpenSimplex2_3D(seed, cell, d);
    case FNL_NOISE_OPENSIMPLEX2S: return worldOpenSimplex2S3D(seed, cell, d);
    case FNL_NOISE_PERLIN: return worldPerlin3D(seed, cell, d);
    case FNL_NOISE_VALUE_CUBIC: return worldValueCubic3D(seed, cell, d);
    case FNL_NOISE_VALUE: return worldValue3D(seed, cell, d);
    default: return worldCellular3D(seed, cell, d, s.cellularDistanceFunction, s.cellularReturnType, s.cellularJitter);
    }
#else
    switch (s.noiseType)
    {
    case FNL_NOISE_OPENSIMPLEX2: return worldSimplex2D(seed, cell.xy, d.xy);
    case FNL_NOISE_OPENSIMPLEX2S: return worldOpenSimplex2S2D(seed, cell.xy, d.xy);
    case FNL_NOISE_PERLIN: return worldPerlin2D(seed, cell.xy, d.xy);
    case FNL_NOISE_VALUE_CUBIC: return worldValueCubic2D(seed, cell.xy, d.xy);
    case FNL_NOISE_VALUE: return worldValue2D(seed, cell.xy, d.xy);
    default: return worldCellular2D(seed, cell.xy, d.xy, s.cellularDistanceFunction, s.cellularReturnType, s.cellularJitter);
    }
#endif
}

float worldField(FnlSettings s, uint3 indices)
{
    if (!fnlIsNoiseFractal(s.fractalType)) return atOctave(s, 0, indices);
    float bounding = fnlFractalBounding(s, s.octaves);
    if (s.fractalType == FNL_FRACTAL_HYBRID_MULTI)
    {
        float sum = atOctave(s, 0, indices) + 1, weight = sum, amplitude = s.gain;
        for (int i = 1; i < s.octaves; i++)
        {
            weight = min(weight, 1.0f);
            float signal = (atOctave(s, i, indices) + 1) * amplitude;
            sum += weight * signal;
            weight *= signal;
            amplitude *= s.gain;
        }
        return sum * bounding - 1;
    }
    float sum = 0, amplitude = bounding;
    for (int i = 0; i < s.octaves; i++)
    {
        float2 octave = fnlFractalOctave(s, s.fractalType, WORLD_3D == 0, atOctave(s, i, indices));
        sum += octave.y * amplitude;
        amplitude *= fnlLerp(1, octave.x, s.weightedStrength);
        amplitude *= s.gain;
    }
    return sum;
}

#endif

[shader("compute")]
[numthreads(64, 1, 1)]
void ENTRY(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= p.width || id.y >= p.height || id.z >= p.depth) return;
    uint point = (id.z * p.height + id.y) * p.width + id.x;
    uint base = point * (WORLD_3D != 0 ? 3u : 2u);
    uint3 indices = p.separateAxes != 0 ? uint3(id.x, p.width + id.y, p.width + p.height + id.z)
                                        : uint3(base, base + 1, base + 2);
#ifdef GRAD_3D
    FnlSettings s = noiseSettings(p.seed, p.frequency, p.noiseType, p.rotationType3D, p.fractalType, p.octaves, p.lacunarity,
#else
    FnlSettings s = noiseSettings(p.seed, 1, p.noiseType, 0, p.fractalType, p.octaves, 1,
#endif
            p.gain, p.weightedStrength, p.pingPongStrength, p.cellularDistanceFunction,
            p.cellularReturnType, p.cellularJitter, 0, 0);
#ifdef GRAD_3D
    storeAnalytic(s, indices, point);
#else
    result[p.offset + point] = worldField(s, indices);
#endif
}
