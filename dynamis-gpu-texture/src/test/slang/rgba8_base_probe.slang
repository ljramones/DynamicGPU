// Timing control for an RGBA8 sRGB source. One load supplies all channels.
// 2^24 = 255 * 65793 + 1, so the exact rounded alpha needs only a multiply and a comparison.
[[vk::binding(0,0)]] StructuredBuffer<uint> codes;
[[vk::binding(1,0)]] StructuredBuffer<int> eotf;
[[vk::binding(2,0)]] RWStructuredBuffer<int4> pixels;
struct Params { uint count; };
[[vk::push_constant]] ConstantBuffer<Params> p;
[shader("compute")][numthreads(64,1,1)]
void rgba8_base_probe(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x + (tid.y << 16);
    if (i < p.count) {
        uint code = codes[i];
        uint a = code >> 24;
        pixels[i] = int4(eotf[code & 255],eotf[(code >> 8) & 255],eotf[(code >> 16) & 255],
                         a * 65793 + uint(a >= 128));
    }
}
