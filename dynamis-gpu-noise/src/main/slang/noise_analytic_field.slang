// analyticOctave supplies one (value, lattice gradient) at an octave's scaled position.
float4 analyticFractal(FnlSettings s, ANALYTIC_POINT point)
{
    if (!fnlIsNoiseFractal(s.fractalType)) return analyticOctave(s, 0, 1, point);
    float bounding = fnlFractalBounding(s, s.octaves);
    if (s.fractalType == FNL_FRACTAL_HYBRID_MULTI)
    {
        float4 sum = analyticOctave(s, 0, 1, point);
        sum.x += 1;
        float4 weight = sum;
        float amplitude = s.gain, scale = s.lacunarity;
        for (int i = 1; i < s.octaves; i++)
        {
            if (weight.x > 1) weight = float4(1, 0, 0, 0);
            float4 signal = analyticOctave(s, i, scale, point);
            signal.x = (signal.x + 1) * amplitude;
            signal.yzw *= scale * amplitude;
            weight.yzw = weight.yzw * signal.x + weight.x * signal.yzw;
            weight.x *= signal.x;
            sum += weight;
            amplitude *= s.gain;
            scale *= s.lacunarity;
        }
        sum *= bounding;
        sum.x -= 1;
        return sum;
    }
    float4 sum = 0;
    float amplitude = bounding, scale = 1;
    float3 amplitudeSlope = 0;
    for (int i = 0; i < s.octaves; i++)
    {
        float4 f = analyticOctave(s, i, scale, point);
        float2 wv = fnlFractalOctave(s, s.fractalType, GRAD_3D == 0, f.x);
        float sign = f.x < 0 ? -1 : 1, ws, vs;
        switch (s.fractalType)
        {
        case FNL_FRACTAL_FBM: ws = (GRAD_3D == 0 && f.x + 1 > 2) ? 0 : 0.5f; vs = 1; break;
        case FNL_FRACTAL_RIDGED: ws = -sign; vs = -2 * sign; break;
        case FNL_FRACTAL_BILLOW: ws = sign; vs = 2 * sign; break;
        default:
            float t = (f.x + 1) * s.pingPongStrength;
            float folded = t - float(int(t * 0.5f) * 2);
            ws = (folded < 1 ? 1 : -1) * s.pingPongStrength;
            vs = 2 * ws;
        }
        f.yzw *= scale;
        sum.x += wv.y * amplitude;
        sum.yzw += (vs * amplitude) * f.yzw + wv.y * amplitudeSlope;
        float factor = fnlLerp(1, wv.x, s.weightedStrength);
        amplitudeSlope = (amplitudeSlope * factor + (s.weightedStrength * ws * amplitude) * f.yzw) * s.gain;
        amplitude *= factor;
        amplitude *= s.gain;
        scale *= s.lacunarity;
    }
    return sum;
}

// Apply the transpose of the world-to-lattice transform, including the facade frequency.
float3 worldGradient(FnlSettings s, float3 g)
{
#if GRAD_3D
    int rotation = fnlTransformType3D(s);
    if (rotation == FNL_TRANSFORM_IMPROVE_XY_PLANES)
    {
        float k = (g.x + g.y) * FNL_ROT_S2 + g.z * FNL_ROT_R3;
        g = float3(g.x + k, g.y + k, (g.z - g.x - g.y) * FNL_ROT_R3);
    }
    else if (rotation == FNL_TRANSFORM_IMPROVE_XZ_PLANES)
    {
        float k = (g.x + g.z) * FNL_ROT_S2 + g.y * FNL_ROT_R3;
        g = float3(g.x + k, (g.y - g.x - g.z) * FNL_ROT_R3, g.z + k);
    }
    else if (rotation == FNL_TRANSFORM_DEFAULT_OPENSIMPLEX2)
        g = (g.x + g.y + g.z) * FNL_TWO_THIRDS - g;
#else
    if (s.noiseType == FNL_NOISE_OPENSIMPLEX2 || s.noiseType == FNL_NOISE_OPENSIMPLEX2S)
        g.xy += (g.x + g.y) * FNL_F2_NOISE;
#endif
    return g * s.frequency;
}

void storeAnalytic(FnlSettings s, ANALYTIC_POINT position, uint index)
{
    float4 f = analyticFractal(s, position);
    float3 g = worldGradient(s, f.yzw);
    uint base = p.offset + index * (3 + GRAD_3D);
    result[base] = f.x;
    result[base + 1] = g.x;
    result[base + 2] = g.y;
#if GRAD_3D
    result[base + 3] = g.z;
#endif
}
