static const int Q = 1 << 24;
typedef int64_t Wide;
typedef vector<int64_t, 4> Wide4;

uint pixelIndex(uint3 tid) { return tid.x + (tid.y << 16); }

int4 rounded(Wide4 sum) { return int4((sum + (Q / 2)) >> 24); }

// Binary restoring square root. The remainder never needs more than 64 bits.
uint floorRoot(uint64_t n) {
    uint64_t root = 0;
    for (int pair = 31; pair >= 0; --pair) {
        uint64_t bit = uint64_t(1) << (2 * pair);
        uint64_t trial = root + bit;
        root >>= 1;
        if (n >= trial) {
            n -= trial;
            root += bit;
        }
    }
    return uint(root);
}

int4 unitNormal(int4 rgba) {
    int3 d = 2 * rgba.xyz - Q;
    uint64_t square = uint64_t(Wide(d.x)*d.x + Wide(d.y)*d.y + Wide(d.z)*d.z);
    if (square == 0) return int4(Q/2, Q/2, Q, rgba.w);
    uint hi = uint(square >> 32);
    uint top = hi == 0 ? firstbithigh(uint(square)) : 32 + firstbithigh(hi);
    uint k = min(24u, (62u - top) >> 1);
    Wide len = Wide(floorRoot(square << (2*k)));
    [ForceUnroll] for (uint c = 0; c < 3; ++c) {
        Wide biased = (len + Wide(d[c]) * (Wide(1) << k)) * Q + len;
        rgba[c] = int(clamp(biased / (2 * len), Wide(0), Wide(Q)));
    }
    return rgba;
}
