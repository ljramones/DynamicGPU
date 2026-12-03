#include "noise_common.slang"

// The warp's fractal type (single, progressive or independent) and warp type, as NOISE_TYPE and FRACTAL_TYPE.
[vk::constant_id(2)] const int WARP_FRACTAL_TYPE = -1;
[vk::constant_id(3)] const int WARP_TYPE = -1;

#define WARP_SETTINGS_FIELDS \
    int warpSeed; \
    float warpFrequency; \
    int warpFractalType; \
    int warpOctaves; \
    float warpLacunarity; \
    float warpGain; \
    int warpType; \
    float warpAmp;

FnlSettings warpSettings(int seed, float frequency, int fractalType, int octaves, float lacunarity,
                         float gain, int warpType, float amp, int rotationType3D)
{
    FnlSettings w = fnlDefaultSettings();
    w.seed = seed;
    w.frequency = frequency;
    w.fractalType = WARP_FRACTAL_TYPE >= 0 ? WARP_FRACTAL_TYPE : fractalType;
    w.octaves = octaves;
    w.lacunarity = lacunarity;
    w.gain = gain;
    w.domainWarpType = WARP_TYPE >= 0 ? WARP_TYPE : warpType;
    w.domainWarpAmp = amp;
    w.rotationType3D = rotationType3D;
    return w;
}
