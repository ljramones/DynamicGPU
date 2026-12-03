// Shared by the noise grid kernels: the FastNoiseLite Nouveau Slang module (fastnoiselite.slang, copied verbatim
// from the library jar; NoiseSlangSourceTest fails if the copy drifts), the 16 settings words as flat 32-bit
// parameter fields, and the specialization constants.
//
// ABI: slot 0 is the FP32 output buffer; the parameter block comes last (push constants on Vulkan, setBytes at index
// 1 on Metal), every field a 32-bit scalar, little-endian, in declaration order. The settings words are
// NoiseShaders.settingsWords(FastNoiseLite) in Java. Local size 64,1,1; the dispatch is (ceil(width / 64), height,
// depth) groups and the kernels guard the final partial group along x.
#include "fastnoiselite.slang"

// Specialization: GpuNoise compiles one pipeline per noise type and fractal type, so the backend compiler folds the
// generator and fractal switches. -1 (the default) reads the field from the parameter block instead.
[vk::constant_id(0)] const int NOISE_TYPE = -1;
[vk::constant_id(1)] const int FRACTAL_TYPE = -1;

// The 16 FnlSettings words, flattened: ShaderBuild accepts only 32-bit scalar parameter fields.
#define NOISE_SAMPLE_FIELDS \
    int seed; \
    float frequency; \
    int noiseType; \
    int rotationType3D; \
    int fractalType; \
    int octaves; \
    float lacunarity; \
    float gain; \
    float weightedStrength; \
    float pingPongStrength; \
    int cellularDistanceFunction; \
    int cellularReturnType; \
    float cellularJitter;

#define NOISE_SETTINGS_FIELDS \
    NOISE_SAMPLE_FIELDS \
    int domainWarpType; \
    float domainWarpAmp; \
    int reserved;

#define NOISE_SETTINGS(P) noiseSettings(P.seed, P.frequency, P.noiseType, P.rotationType3D, P.fractalType, \
    P.octaves, P.lacunarity, P.gain, P.weightedStrength, P.pingPongStrength, P.cellularDistanceFunction, \
    P.cellularReturnType, P.cellularJitter, P.domainWarpType, P.domainWarpAmp)

FnlSettings noiseSettings(int seed, float frequency, int noiseType, int rotationType3D, int fractalType, int octaves,
        float lacunarity, float gain, float weightedStrength, float pingPongStrength, int cellularDistanceFunction,
        int cellularReturnType, float cellularJitter, int domainWarpType, float domainWarpAmp)
{
    FnlSettings s;
    s.seed = seed;
    s.frequency = frequency;
    s.noiseType = NOISE_TYPE >= 0 ? NOISE_TYPE : noiseType;
    s.rotationType3D = rotationType3D;
    s.fractalType = FRACTAL_TYPE >= 0 ? FRACTAL_TYPE : fractalType;
    s.octaves = octaves;
    s.lacunarity = lacunarity;
    s.gain = gain;
    s.weightedStrength = weightedStrength;
    s.pingPongStrength = pingPongStrength;
    s.cellularDistanceFunction = cellularDistanceFunction;
    s.cellularReturnType = cellularReturnType;
    s.cellularJitter = cellularJitter;
    s.domainWarpType = domainWarpType;
    s.domainWarpAmp = domainWarpAmp;
    s.reserved = 0;
    return s;
}
