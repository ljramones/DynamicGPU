// MIT License
//
// Copyright(c) 2023 Jordan Peck (jordan.me2@gmail.com)
// Copyright(c) 2023 Contributors
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files(the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and / or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions :
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.
//
// Fixed-w sampling of the FastNoiseLite Nouveau 1.3.0 four-dimensional fields.
// noise_common.slang supplies the settings ABI, hash primitives, interpolation and octave weights.
static const int PRIME_W = 1183186591;

uint mixHash4(uint h)
{
    h = (h ^ (h >> 16)) * 0x85ebca6bu;
    h = (h ^ (h >> 13)) * 0xc2b2ae35u;
    return h ^ (h >> 16);
}

// NoiseGradients.gradient4D lists three signs and a zero axis in each of its 32 rows.
float gradient4(uint index, float4 d)
{
    uint zero = index >> 3;
    float a = zero == 0 ? d.y : d.x;
    float b = zero <= 1 ? d.z : d.y;
    float c = zero <= 2 ? d.w : d.z;
    return ((index & 4) != 0 ? -a : a) + ((index & 2) != 0 ? -b : b) + ((index & 1) != 0 ? -c : c);
}

float simplex4(int seed, float4 p)
{
    const float G4 = 0.1381966011250105f;
    float4 skewed = p + (p.x + p.y + p.z + p.w) * 0.30901699437494745f;
    float4 cell = floor(skewed);
    float4 f = skewed - cell;
    float4 local = f - (f.x + f.y + f.z + f.w) * G4;
    // Equal components give the later axis the higher rank, as in Simplex4DNoiseGen.
    int4 rank = 0;
    [unroll] for (int i = 0; i < 3; i++)
        [unroll] for (int j = i + 1; j < 4; j++)
            if (local[i] > local[j]) rank[i]++; else rank[j]++;

    float sum = 0;
    [unroll] for (int corner = 0; corner < 5; corner++)
    {
        int4 step = int4(rank >= (4 - corner));
        int4 lattice = (int4(cell) + step) * int4(FNL_PRIME_X, FNL_PRIME_Y, FNL_PRIME_Z, PRIME_W);
        uint index = mixHash4(asuint(seed ^ lattice.x ^ lattice.y ^ lattice.z ^ lattice.w)) & 31;
        float4 d = local - float4(step) + float(corner) * G4;
        float t = max(0.0f, 0.5f - d.x*d.x - d.y*d.y - d.z*d.z - d.w*d.w);
        t *= t;
        sum += t*t * gradient4(index, d);
    }
    return 62.0f * sum;
}

float perlin4(int seed, float4 p)
{
    float4 cell = floor(p);
    float4 d = p - cell;
    float4 blend = float4(fnlInterpQuintic(d.x), fnlInterpQuintic(d.y), fnlInterpQuintic(d.z), fnlInterpQuintic(d.w));
    float v[16];
    [unroll] for (int i = 0; i < 16; i++)
    {
        int4 step = int4(i & 1, (i >> 1) & 1, (i >> 2) & 1, i >> 3);
        int4 corner = (int4(cell) + step) * int4(FNL_PRIME_X, FNL_PRIME_Y, FNL_PRIME_Z, PRIME_W);
        int hash = fnlHash3(seed ^ corner.w, corner.x, corner.y, corner.z);
        v[i] = gradient4((asuint(hash ^ (hash >> 15)) >> 2) & 31, d - float4(step));
    }
    [unroll] for (int axis = 0; axis < 4; axis++)
        [unroll] for (int i = 0; i < (8 >> axis); i++)
            v[i] = fnlLerp(v[2*i], v[2*i+1], blend[axis]);
    return v[0] * 0.6507949f;
}

// Each w plane uses the existing xyz value hash with the primed w coordinate XORed into the seed.
float value4(int seed, float4 p, bool cubic)
{
    int w = int(floor(p.w)) * PRIME_W;
    float t = p.w - floor(p.w);
    if (!cubic)
        return fnlLerp(fnlSingleValue3D(seed ^ w, p.x, p.y, p.z),
                fnlSingleValue3D(seed ^ (w + PRIME_W), p.x, p.y, p.z), fnlInterpHermite(t));

    // Interpolate unnormalized planes. The Java scale is applied once after the fourth axis.
    float3 f = p.xyz - floor(p.xyz);
    int3 cell = int3(floor(p.xyz)) * int3(FNL_PRIME_X, FNL_PRIME_Y, FNL_PRIME_Z);
    float rows[4];
    [loop] for (int iw = 0; iw < 4; iw++)
    {
        int sliceSeed = seed ^ (w + (iw - 1) * PRIME_W);
        float planes[4];
        [loop] for (int iz = 0; iz < 4; iz++)
            planes[iz] = fnlValueCubicPlane3(sliceSeed,
                    cell.x - FNL_PRIME_X, cell.x, cell.x + FNL_PRIME_X, cell.x + (FNL_PRIME_X << 1),
                    cell.y - FNL_PRIME_Y, cell.y, cell.y + FNL_PRIME_Y, cell.y + (FNL_PRIME_Y << 1),
                    cell.z + (iz - 1) * FNL_PRIME_Z, f.x, f.y);
        rows[iw] = fnlCubicLerp(planes[0], planes[1], planes[2], planes[3], f.z);
    }
    return fnlCubicLerp(rows[0], rows[1], rows[2], rows[3], t) * (1.0f / 5.0625f);
}

// The eight base vectors from NoiseUtils.randomVector4D(base * 64 + component).
// Its 256 directions are rotations and sign patterns of these unit vectors.
static const float4 CELL_BASE[8] = {
    float4(0.4639889f, -0.8247151f, 0.053404707f, -0.3189158f),
    float4(0.1633186f, 0.9536943f, 0.24632405f, -0.0558456f),
    float4(0.5212826f, -0.109258935f, 0.8348374f, -0.13918884f),
    float4(-0.9660243f, 0.016688092f, -0.20008357f, 0.1627428f),
    float4(0.38738874f, -0.16585909f, -0.22281726f, 0.87907517f),
    float4(-0.18236367f, 0.8612642f, -0.47141337f, -0.052315064f),
    float4(-0.88542587f, 0.38395f, 0.017600233f, -0.26133052f),
    float4(-0.24375035f, -0.6229758f, -0.48288444f, 0.5650748f)
};

float4 cellVector4(uint index)
{
    float4 v = CELL_BASE[(index >> 4) & 7];
    uint shift = index & 3;
    uint pattern = (index >> 2) & 3;
    float4 rotated = float4(v[shift], v[(shift+1)&3], v[(shift+2)&3], v[(shift+3)&3]);
    if ((pattern & 1) != 0) rotated.yw = -rotated.yw;
    if ((pattern & 2) != 0) rotated.zw = -rotated.zw;
    return (index & 128) != 0 ? -rotated : rotated;
}

float cellular4(FnlSettings s, int seed, float4 p)
{
    int4 center = int4(fnlRoundLattice(p.x), fnlRoundLattice(p.y), fnlRoundLattice(p.z), fnlRoundLattice(p.w));
    float4 offset = float4(center) - p;
    float first = FNL_FLOAT_MAX, second = FNL_FLOAT_MAX;
    int closest = 0;
    float jitter = 0.25f * s.cellularJitter;
    // w varies fastest so equal-distance ties choose the same cell as Java.
    [loop] for (int dx = -1; dx <= 1; dx++)
    [loop] for (int dy = -1; dy <= 1; dy++)
    [loop] for (int dz = -1; dz <= 1; dz++)
    [loop] for (int dw = -1; dw <= 1; dw++)
    {
        int4 step = int4(dx, dy, dz, dw);
        int4 cell = (center + step) * int4(FNL_PRIME_X, FNL_PRIME_Y, FNL_PRIME_Z, PRIME_W);
        int hash = fnlHash3(seed ^ cell.w, cell.x, cell.y, cell.z);
        float4 v = (float4(step) + offset) + cellVector4(mixHash4(asuint(hash)) >> 2) * jitter;
        float lengthSq = v.x*v.x + v.y*v.y + v.z*v.z + v.w*v.w;
        float l1 = abs(v.x) + abs(v.y) + abs(v.z) + abs(v.w);
        float dist = s.cellularDistanceFunction == FNL_CELLULAR_DISTANCE_MANHATTAN ? l1 :
                s.cellularDistanceFunction == FNL_CELLULAR_DISTANCE_HYBRID ? l1 + lengthSq : lengthSq;
        second = max(min(second, dist), first);
        if (dist < first) { first = dist; closest = hash; }
    }
    if (s.cellularReturnType == FNL_CELLULAR_RETURN_CELL_VALUE) return float(closest) * FNL_INV_2_31;
    float j = abs(jitter);
    float bound = 1 + j;
    switch (s.cellularDistanceFunction)
    {
    case FNL_CELLULAR_DISTANCE_EUCLIDEAN: first = sqrt(first); second = sqrt(second); break;
    case FNL_CELLULAR_DISTANCE_EUCLIDEAN_SQ: bound *= bound; break;
    case FNL_CELLULAR_DISTANCE_MANHATTAN: bound = 2 + 2*j; break;
    case FNL_CELLULAR_DISTANCE_HYBRID: bound = 3 + 4*j + j*j; break;
    }
    float scale = 2 / bound;
    switch (s.cellularReturnType)
    {
    case FNL_CELLULAR_RETURN_DISTANCE: return first * scale - 1;
    case FNL_CELLULAR_RETURN_DISTANCE2: return second * scale - 1;
    case FNL_CELLULAR_RETURN_DISTANCE2_ADD: return (second + first) * 0.5f * scale - 1;
    case FNL_CELLULAR_RETURN_DISTANCE2_SUB: return (second - first) * scale - 1;
    case FNL_CELLULAR_RETURN_DISTANCE2_MUL: return (second * scale) * (first * scale) * 0.5f - 1;
    default: return first / second - 1;
    }
}

float single4(FnlSettings s, int seed, float4 p)
{
    switch (s.noiseType)
    {
    case FNL_NOISE_PERLIN: return perlin4(seed, p);
    case FNL_NOISE_CELLULAR: return cellular4(s, seed, p);
    case FNL_NOISE_VALUE: return value4(seed, p, false);
    case FNL_NOISE_VALUE_CUBIC: return value4(seed, p, true);
    default: return simplex4(seed, p);
    }
}

float noise4(FnlSettings s, float4 p)
{
    p *= s.frequency;
    if (!fnlIsNoiseFractal(s.fractalType)) return single4(s, s.seed, p);

    // HybridMulti weights the next signal with the previous weighted signal.
    float bounding = fnlFractalBounding(s, s.octaves);
    if (s.fractalType == FNL_FRACTAL_HYBRID_MULTI)
    {
        float sum = single4(s, s.seed, p) + 1, weight = sum;
        float amplitude = s.gain, scale = s.lacunarity;
        for (int i = 1; i < s.octaves; i++)
        {
            weight = min(weight, 1.0f);
            float signal = (single4(s, s.seed + i, p * scale) + 1) * amplitude;
            sum += weight * signal;
            weight *= signal;
            amplitude *= s.gain;
            scale *= s.lacunarity;
        }
        return sum * bounding - 1;
    }

    float sum = 0, amplitude = bounding, scale = 1;
    for (int i = 0; i < s.octaves; i++)
    {
        float2 octave = fnlFractalOctave(s, s.fractalType, false, single4(s, s.seed + i, p * scale));
        sum += octave.y * amplitude;
        amplitude *= fnlLerp(1, octave.x, s.weightedStrength);
        amplitude *= s.gain;
        scale *= s.lacunarity;
    }
    return sum;
}
