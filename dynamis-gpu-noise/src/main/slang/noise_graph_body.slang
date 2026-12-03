// GraphProgram emits five words per instruction (opcode, destination, A, B, C),
// followed by source records in the 16-word NoiseShaders.settingsWords layout.
#include "fastnoiselite.slang"

struct GraphGridParams
{
    int seed;
    uint instructions;
    uint offset;
    uint width;
    uint height;
    float originX;
    float originY;
    float stepX;
    float stepY;
#if VOLUME
    float originZ;
    float stepZ;
#endif
};

[[vk::binding(0, 0)]] StructuredBuffer<uint> program;
[[vk::binding(1, 0)]] RWStructuredBuffer<float> outputGrid;
[[vk::push_constant]] ConstantBuffer<GraphGridParams> p;

FnlSettings graphSettings(uint i)
{
    FnlSettings s = fnlDefaultSettings();
    s.frequency = asfloat(program[i + 1]);
    s.noiseType = int(program[i + 2]);
    s.rotationType3D = int(program[i + 3]);
    s.fractalType = int(program[i + 4]);
    s.octaves = int(program[i + 5]);
    s.lacunarity = asfloat(program[i + 6]);
    s.gain = asfloat(program[i + 7]);
    s.weightedStrength = asfloat(program[i + 8]);
    s.pingPongStrength = asfloat(program[i + 9]);
    s.cellularDistanceFunction = int(program[i + 10]);
    s.cellularReturnType = int(program[i + 11]);
    s.cellularJitter = asfloat(program[i + 12]);
    return s;
}

// Preserve Java min/max's signed-zero ties and NaN propagation on each backend.
float graphMin(float a, float b)
{
    if (isnan(a)) return a;
    if (isnan(b)) return b;
    if (a == b) return asfloat(asuint(a) | asuint(b));
    return min(a, b);
}

float graphMax(float a, float b)
{
    if (isnan(a)) return a;
    if (isnan(b)) return b;
    if (a == b) return asfloat(asuint(a) & asuint(b));
    return max(a, b);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void ENTRY(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= p.width) return;
    float x = p.originX + float(id.x) * p.stepX;
    float y = p.originY + float(id.y) * p.stepY;
#if VOLUME
    float z = p.originZ + float(id.z) * p.stepZ;
#endif
    float values[32];
    float result = 0;
    for (uint pc = 0; pc < p.instructions; pc++)
    {
        uint i = pc * 5;
        uint op = program[i];
        uint dest = program[i + 1];
        uint a = program[i + 2];
        uint b = program[i + 3];
        uint c = program[i + 4];
        switch (op)
        {
            case 0:
#if VOLUME
                result = fnlGetNoiseWithSeed3D(graphSettings(a), p.seed, x, y, z);
#else
                result = fnlGetNoiseWithSeed2D(graphSettings(a), p.seed, x, y);
#endif
                break;
            case 1: result = asfloat(a); break;
            case 2: result = values[a] + values[b]; break;
            case 3: result = values[a] - values[b]; break;
            case 4: result = values[a] * values[b]; break;
            case 5: result = graphMin(values[a], values[b]); break;
            case 6: result = graphMax(values[a], values[b]); break;
            case 7: result = abs(values[a]); break;
            case 8: result = -values[a]; break;
            case 9: result = graphMax(asfloat(b), graphMin(asfloat(c), values[a])); break;
            case 10: result = values[a] + (values[b] - values[a]) * values[c]; break;
        }
        values[dest] = result;
    }
    outputGrid[p.offset + (id.z * p.height + id.y) * p.width + id.x] = result;
}
