// Every sample carries (value, dx, dy, dz) in lattice space. Hash each vertex once.
float4 gradientCorner2(int seed, int x, int y, float dx, float dy)
{
    int h = fnlHash2(seed, x, y);
    int i = (h ^ (h >> 15)) & (127 << 1);
    float gx = FNL_GRADIENTS_2D[i], gy = FNL_GRADIENTS_2D[i | 1];
    return float4(dx * gx + dy * gy, gx, gy, 0);
}

float4 gradientCorner3(int seed, int x, int y, int z, float dx, float dy, float dz)
{
    int h = fnlHash3(seed, x, y, z);
    int i = (h ^ (h >> 15)) & (63 << 2);
    float gx = FNL_GRADIENTS_3D[i], gy = FNL_GRADIENTS_3D[i | 1], gz = FNL_GRADIENTS_3D[i | 2];
    return float4(dx * gx + dy * gy + dz * gz, gx, gy, gz);
}

// For displacement d and attenuation a = r^2 - |d|^2, differentiate a^4 (g.d).
float simplexVertex(inout float3 gradient, float a, float4 corner, float3 d)
{
    float a4 = (a * a) * (a * a);
    gradient += a4 * corner.yzw - (8 * a * a * a * corner.x) * d;
    return a4 * corner.x;
}

float simplexContribution2(inout float3 gradient, float a, int seed, int x, int y, float dx, float dy)
{
    return simplexVertex(gradient, a, gradientCorner2(seed, x, y, dx, dy), float3(dx, dy, 0));
}

float simplexContribution3(inout float3 gradient, float a, int seed, int x, int y, int z, float dx, float dy, float dz)
{
    return simplexVertex(gradient, a, gradientCorner3(seed, x, y, z, dx, dy, dz), float3(dx, dy, dz));
}

#include "noise_analytic_simplex.slang"

int3 primeCell(int3 cell) { return cell * int3(FNL_PRIME_X, FNL_PRIME_Y, FNL_PRIME_Z); }

float4 latticeCorner(bool perlin, int seed, int3 cell, float3 d)
{
    int3 c = primeCell(cell);
#if GRAD_3D
    if (perlin) return gradientCorner3(seed, c.x, c.y, c.z, d.x, d.y, d.z);
    return float4(fnlValCoord3(seed, c.x, c.y, c.z), 0, 0, 0);
#else
    if (perlin) return gradientCorner2(seed, c.x, c.y, d.x, d.y);
    return float4(fnlValCoord2(seed, c.x, c.y), 0, 0, 0);
#endif
}

float4 blendAxis(float4 a, float4 b, float t, float slope, int axis)
{
    float4 result = a + t * (b - a);
    result[axis + 1] += slope * (b.x - a.x);
    return result;
}

float4 analyticInterpolated(bool perlin, int seed, int3 cell, float3 d)
{
    float3 t, slope;
    [ForceUnroll] for (int axis = 0; axis < 3; axis++)
    {
        float u = d[axis], q = u * (u - 1);
        t[axis] = perlin ? fnlInterpQuintic(u) : fnlInterpHermite(u);
        slope[axis] = perlin ? 30 * q * q : 6 * u * (1 - u);
    }
    float4 planes[GRAD_3D + 1];
    [ForceUnroll] for (int z = 0; z <= GRAD_3D; z++)
    {
        float4 rows[2];
        [ForceUnroll] for (int y = 0; y < 2; y++)
        {
            int3 a = int3(0, y, z), b = int3(1, y, z);
            rows[y] = blendAxis(latticeCorner(perlin, seed, cell + a, d - a),
                                latticeCorner(perlin, seed, cell + b, d - b), t.x, slope.x, 0);
        }
        planes[z] = blendAxis(rows[0], rows[1], t.y, slope.y, 1);
    }
#if GRAD_3D
    return blendAxis(planes[0], planes[1], t.z, slope.z, 2) * (perlin ? FNL_SCALE_PERLIN_3D : 1);
#else
    return planes[0] * (perlin ? FNL_SCALE_PERLIN_2D : 1);
#endif
}

float4 cubicAxis(float4 a, float4 b, float4 c, float4 d, float t, int axis)
{
    float4 p = (d - c) - (a - b), q = (a - b) - p;
    float4 result = t * t * t * p + t * t * q + t * (c - a) + b;
    result[axis + 1] += 3 * t * t * p.x + 2 * t * q.x + (c.x - a.x);
    return result;
}

float4 analyticCubic(int seed, int3 cell, float3 d)
{
    float4 planes[1 + 3 * GRAD_3D];
    [ForceUnroll] for (int z = 0; z < 1 + 3 * GRAD_3D; z++)
    {
        float4 rows[4];
        [ForceUnroll] for (int y = 0; y < 4; y++)
        {
            int3 base = cell + int3(-1, y - 1, z - GRAD_3D);
            float4 corners[4];
            [ForceUnroll] for (int x = 0; x < 4; x++)
                corners[x] = latticeCorner(false, seed, base + int3(x, 0, 0), 0);
            rows[y] = cubicAxis(corners[0], corners[1], corners[2], corners[3], d.x, 0);
        }
        planes[z] = cubicAxis(rows[0], rows[1], rows[2], rows[3], d.y, 1);
    }
#if GRAD_3D
    return cubicAxis(planes[0], planes[1], planes[2], planes[3], d.z, 2) * FNL_SCALE_VALUE_CUBIC_3D;
#else
    return planes[0] * FNL_SCALE_VALUE_CUBIC_2D;
#endif
}

float3 distanceSlope(int metric, float3 v, float distance)
{
    if (metric == FNL_CELLULAR_DISTANCE_EUCLIDEAN) return distance > 0 ? -v / distance : 0;
    float3 manhattan = select(v < 0, 1.0f, -1.0f);
    if (metric == FNL_CELLULAR_DISTANCE_MANHATTAN) return manhattan;
    return (metric == FNL_CELLULAR_DISTANCE_HYBRID ? manhattan : 0) - 2 * v;
}

float4 analyticCellular(FnlSettings s, int seed, int3 cell, float3 d)
{
    float jitter = s.cellularJitter * (GRAD_3D != 0 ? FNL_CELLULAR_JITTER_3D : FNL_CELLULAR_JITTER_2D);
    float4 first = float4(asfloat(0x7f7fffffu), 0, 0, 0), second = first;
    int closest = 0, metric = s.cellularDistanceFunction, mode = s.cellularReturnType;
    for (int x = -1; x <= 1; x++)
    for (int y = -1; y <= 1; y++)
    for (int z = -GRAD_3D; z <= GRAD_3D; z++)
    {
        int3 offset = int3(x, y, z), c = primeCell(cell + offset);
#if GRAD_3D
        int h = fnlHash3(seed, c.x, c.y, c.z), i = h & (255 << 2);
        float3 v = (float3(offset) - d) + jitter * float3(FNL_RAND_VECS_3D[i], FNL_RAND_VECS_3D[i|1], FNL_RAND_VECS_3D[i|2]);
        float distance = fnlCellularDistance3(metric, v.x, v.y, v.z);
#else
        int h = fnlHash2(seed, c.x, c.y), i = h & (255 << 1);
        float3 v = float3((float2(offset.xy) - d.xy) + jitter * float2(FNL_RAND_VECS_2D[i], FNL_RAND_VECS_2D[i|1]), 0);
        float distance = fnlCellularDistance2(metric, v.x, v.y);
#endif
        float4 candidate = float4(distance, v);
        // Java's max(min(second, candidate), first) chooses its right operand on ties.
        float4 lower = second.x < distance ? second : candidate;
        second = lower.x > first.x ? lower : first;
        if (distance < first.x) { first = candidate; closest = h; }
    }
    float value = fnlCellularResult(metric, mode, first.x, second.x, closest);
    if (mode == FNL_CELLULAR_RETURN_CELL_VALUE) return float4(value, 0, 0, 0);
    float a = first.x, b = second.x;
    if (metric == FNL_CELLULAR_DISTANCE_EUCLIDEAN) { a = sqrt(a); b = sqrt(b); }
    float3 ga = distanceSlope(metric, first.yzw, a), gb = distanceSlope(metric, second.yzw, b);
    float3 slope;
    switch (mode)
    {
    case FNL_CELLULAR_RETURN_DISTANCE: slope = ga; break;
    case FNL_CELLULAR_RETURN_DISTANCE2: slope = gb; break;
    case FNL_CELLULAR_RETURN_DISTANCE2_ADD: slope = (gb + ga) * 0.5f; break;
    case FNL_CELLULAR_RETURN_DISTANCE2_SUB: slope = gb - ga; break;
    case FNL_CELLULAR_RETURN_DISTANCE2_MUL: slope = (gb * a + b * ga) * 0.5f; break;
    default: slope = (ga * b - a * gb) / (b * b); break;
    }
    return float4(value, slope);
}

float4 analyticSingle(FnlSettings s, int seed, int3 cell, float3 d)
{
    float3 grad;
    float value;
    switch (s.noiseType)
    {
    case FNL_NOISE_OPENSIMPLEX2:
#if GRAD_3D
        value = analyticOpenSimplex2_3D(seed, cell, d, grad);
#else
        value = analyticSimplex2D(seed, cell.xy, d.xy, grad);
#endif
        return float4(value, grad);
    case FNL_NOISE_OPENSIMPLEX2S:
#if GRAD_3D
        value = analyticOpenSimplex2S3D(seed, cell, d, grad);
#else
        value = analyticOpenSimplex2S2D(seed, cell.xy, d.xy, grad);
#endif
        return float4(value, grad);
    case FNL_NOISE_VALUE_CUBIC: return analyticCubic(seed, cell, d);
    case FNL_NOISE_CELLULAR: return analyticCellular(s, seed, cell, d);
    default: return analyticInterpolated(s.noiseType == FNL_NOISE_PERLIN, seed, cell, d);
    }
}
