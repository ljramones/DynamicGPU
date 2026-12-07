// One lane per RGBA8 texel. All arithmetic uses 32-bit integers.
#include "bc7_partitions.slang"

[[vk::binding(0, 0)]] StructuredBuffer<uint4> blocks;
[[vk::binding(1, 0)]] RWStructuredBuffer<uint> rgba;
struct Params { uint width; uint height; uint outOffset; uint rowStride; };
[[vk::push_constant]] ConstantBuffer<Params> p;

struct Mode {
    uint subsets, partitionBits, colorBits, alphaBits, indexBits, secondaryBits;
};
static const Mode modes[8] = {
    {3,4,4,0,3,0}, {2,6,6,0,3,0}, {3,6,5,0,2,0}, {2,6,7,0,2,0},
    {1,0,5,6,2,3}, {1,0,7,8,2,2}, {1,0,7,7,4,0}, {2,6,5,5,2,0}
};

uint word(uint4 b, uint i) {
    return i == 0 ? b.x : i == 1 ? b.y : i == 2 ? b.z : b.w;
}

// A little-endian field of at most eight bits, possibly spanning two words.
uint bits(uint4 b, uint start, uint count) {
    uint shift = start & 31;
    uint value = word(b, start >> 5) >> shift;
    if (shift + count > 32)
        value |= word(b, (start >> 5) + 1) << (32 - shift);
    return value & ((1u << count) - 1);
}

uint endpoint(uint4 b, uint start, uint depth, uint pCount, uint pBit) {
    uint code = (bits(b, start, depth) << pCount) | pBit;
    uint total = depth + pCount;
    uint high = code << (8 - total);
    return high | (high >> total);
}

uint weight(uint index, uint depth) {
    if (depth == 2) return 21 * index + (index >> 1);
    if (depth == 3) return 9 * index + (index >> 2);
    return 4 * index + (index >> 2) + ((index >> 1) & 1);
}

uint decodeTexel(uint4 b, uint texel) {
    if ((b.x & 255) == 0) return 0;
    uint mode = firstbitlow(b.x);
    Mode m = modes[mode];
    uint part = bits(b, mode + 1, m.partitionBits);
    uint cursor = mode + 1 + m.partitionBits;
    uint rotation = 0, indexSelect = 0;
    if (m.secondaryBits != 0) {
        rotation = bits(b, cursor, 2);
        cursor += 2;
        if (mode == 4) {
            indexSelect = bits(b, cursor, 1);
            cursor++;
        }
    }

    uint subsets = 0, anchorA = 16, anchorB = 16;
    if (m.subsets == 2) {
        subsets = partition2[part];
        anchorA = anchor2[part];
    } else if (m.subsets == 3) {
        subsets = partition3[part];
        anchorA = anchor31[part];
        anchorB = anchor32[part];
    }
    uint subset = (subsets >> (2 * texel)) & 3;
    uint endpoints = 2 * m.subsets;
    uint pBase = cursor + endpoints * (3 * m.colorBits + m.alphaBits);
    uint pBits = (mode == 1) ? m.subsets :
                 (mode == 0 || mode == 3 || mode == 6 || mode == 7) ? endpoints : 0;
    uint pCount = uint(pBits != 0);
    uint pStart = pBase + (mode == 1 ? subset : 2 * subset);
    uint p0 = bits(b, pStart, pCount);
    uint p1 = bits(b, pStart + uint(mode != 1), pCount);

    // Each subset omits the high index bit at its anchor (texel zero for subset zero).
    uint indexBase = pBase + pBits;
    uint skipped = uint(texel > 0) + uint(texel > anchorA) + uint(texel > anchorB);
    uint fixup = uint(texel == 0 || texel == anchorA || texel == anchorB);
    uint primary = bits(b, indexBase + texel * m.indexBits - skipped, m.indexBits - fixup);
    uint rgbWeight = weight(primary, m.indexBits);
    uint alphaWeight = rgbWeight;
    if (m.secondaryBits != 0) {
        uint secondBase = indexBase + 16 * m.indexBits - 1;
        uint secondary = bits(b, secondBase + texel * m.secondaryBits - uint(texel > 0),
                              m.secondaryBits - uint(texel == 0));
        uint w = weight(secondary, m.secondaryBits);
        if (indexSelect == 0) alphaWeight = w;
        else rgbWeight = w;
    }

    uint packed = 0;
    [ForceUnroll] for (uint channel = 0; channel < 4; channel++) {
        uint depth = channel == 3 ? m.alphaBits : m.colorBits;
        uint value = 255;
        if (depth != 0) {
            uint start = cursor + channel * endpoints * m.colorBits + 2 * subset * depth;
            uint lo = endpoint(b, start, depth, pCount, p0);
            uint hi = endpoint(b, start + depth, depth, pCount, p1);
            uint w = channel == 3 ? alphaWeight : rgbWeight;
            value = ((64 - w) * lo + w * hi + 32) >> 6;
        }
        uint dest = channel;
        if (rotation != 0) {
            if (channel == 3) dest = rotation - 1;
            if (channel == rotation - 1) dest = 3;
        }
        packed |= value << (8 * dest);
    }
    return packed;
}

[shader("compute")]
[numthreads(8, 8, 1)]
void texture_bc7_decode(uint3 id : SV_DispatchThreadID) {
    if (id.x >= p.width || id.y >= p.height) return;
    uint block = (id.y >> 2) * ((p.width + 3) >> 2) + (id.x >> 2);
    uint texel = 4 * (id.y & 3) + (id.x & 3);
    rgba[p.outOffset + id.y * p.rowStride + id.x] = decodeTexel(blocks[block], texel);
}
