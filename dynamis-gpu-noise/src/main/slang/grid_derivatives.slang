// Spatial derivatives of FP32 samples. Offsets count scalar floats, including the packed output offset.
struct GridDerivativeParams
{
    uint width;
    uint height;
    uint depth;
    uint inputOffset;
    uint outputOffset;
    uint volume;
    uint normals;
    float stepX;
    float stepY;
    float stepZ;
    float heightScale;
};

[[vk::binding(0, 0)]] StructuredBuffer<float> values;
[[vk::binding(1, 0)]] RWStructuredBuffer<float> vectors;
[[vk::push_constant]] ConstantBuffer<GridDerivativeParams> p;

float slope(uint i, uint axis, uint size, uint stride, float step)
{
    if (size == 1) return 0.0f;
    bool prev = axis > 0;
    bool next = axis < size - 1;
    float lo = values[prev ? i - stride : i];
    float hi = values[next ? i + stride : i];
    float delta = hi - lo;
    if (isinf(delta))
    {
        float halfDelta = (0.5f * hi - 0.5f * lo) / step;
        return prev && next ? halfDelta : 2.0f * halfDelta;
    }
    return (prev && next ? 0.5f * delta : delta) / step;
}

float3 unitNormal(float3 v, bool surface)
{
    float m = max(max(abs(v.x), abs(v.y)), abs(v.z));
    if (m != 0)
    {
        v = v / m;
        float len = sqrt(v.x * v.x + v.y * v.y + v.z * v.z);
        if (!surface || m >= 0.0001f || m * len >= 0.0001f) return v / len;
    }
    return surface ? float3(0, 1, 0) : float3(0, 0, 1);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void grid_derivatives(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= p.width) return;
    uint plane = p.width * p.height;
    uint point = (id.z * p.height + id.y) * p.width + id.x;
    uint i = p.inputOffset + point;
    float dx = slope(i, id.x, p.width, 1, p.stepX);
    float dy = slope(i, id.y, p.height, p.width, p.stepY);
    uint components = (p.volume != 0 || p.normals != 0) ? 3 : 2;
    uint outIndex = p.outputOffset + components * point;
    float3 v = float3(dx, dy, 0);
    if (p.volume != 0)
    {
        v.z = slope(i, id.z, p.depth, plane, p.stepZ);
        if (p.normals != 0) v = unitNormal(v, true);
    }
    else if (p.normals != 0)
    {
        float scale = p.heightScale;
        if (abs(scale) > 1)
            v = float3(-dx * sign(scale), -dy * sign(scale), 1.0f / abs(scale));
        else
            v = float3(-dx * scale, -dy * scale, 1);
        v = unitNormal(v, false);
    }
    vectors[outIndex] = v.x;
    vectors[outIndex + 1] = v.y;
    if (components == 3) vectors[outIndex + 2] = v.z;
}
