// Shared code of the format kernels: ports of org.dynamisengine.vectrix.nn.Formats and the packing of 8- and 16-bit
// data in 32-bit buffer words. Element i of a packed buffer is at byte i (8-bit) or bytes 2i, 2i + 1 (16-bit) of the
// little-endian buffer: element 0 in the low bits of word 0.
//
// Everything that reads a float's value works on its raw bits where the Java arithmetic is exact, so the results do
// not depend on whether the device flushes subnormal floats to zero: inputs are loaded as uint, and the outputs are
// stored as uint bit patterns.
import fixed_math;

// The 8-bit element i of `buf`, zero-extended.
uint packedByte(RWStructuredBuffer<uint> buf, uint i)
{
    return (buf[i >> 2] >> ((i & 3u) * 8u)) & 0xFFu;
}

// The 16-bit element i of `buf`, zero-extended.
uint packedHalf(RWStructuredBuffer<uint> buf, uint i)
{
    return (buf[i >> 1] >> ((i & 1u) * 16u)) & 0xFFFFu;
}

// Whether float bits b are a NaN (Java's x != x).
bool isNanBits(uint b)
{
    return (b & 0x7FFFFFFFu) > 0x7F800000u;
}


// The value of the non-negative finite FP8 code k (Formats' table entry k, below its first infinity or NaN code).
// E4M3: subnormals m·2^-9, normals 1.m·2^(e-7). E5M2: subnormals m·2^-16, normals 1.m·2^(e-15). All of them are
// normal floats, and the products below are exact.
float fp8Positive(uint k, uint e5m2)
{
    if (e5m2 != 0u)
    {
        uint e = k >> 2;
        uint m = k & 3u;
        if (e == 0u)
        {
            return float(m) * asfloat(0x37800000u); // 2^-16
        }
        return asfloat(((e + 112u) << 23) | (m << 21));
    }
    uint e = k >> 3;
    uint m = k & 7u;
    if (e == 0u)
    {
        return float(m) * asfloat(0x3B000000u); // 2^-9
    }
    return asfloat(((e + 120u) << 23) | (m << 20));
}

// Formats.fromE4M3 / fromE5M2: the float bits of FP8 code c (0..255). The Java table holds s·v with s = ±1, so
// code 0x80 is -0 and every NaN code gives Float.NaN (0x7FC00000), whatever its sign.
uint fp8ToFloatBits(uint c, uint e5m2)
{
    uint mag = c & 0x7Fu;
    uint sign = (c & 0x80u) << 24;
    if (e5m2 != 0u)
    {
        if (mag == 0x7Cu)
        {
            return sign | 0x7F800000u;
        }
        if (mag > 0x7Cu)
        {
            return 0x7FC00000u;
        }
    }
    else if (mag == 0x7Fu)
    {
        return 0x7FC00000u;
    }
    return sign | asuint(fp8Positive(mag, e5m2));
}

// Formats.encode: the FP8 code of float bits xb, rounding to nearest, ties to even, by the Java's search of the
// ascending positive values (code k has the k-th value, so the table is fp8Positive). E4M3 has 127 finite positive
// codes and overflows to NaN; E5M2 has 124 and overflows to infinity.
uint fp8FromFloatBits(uint xb, uint e5m2, uint saturate)
{
    uint sign = (xb & 0x80000000u) != 0u ? 0x80u : 0u;
    if (isNanBits(xb))
    {
        return 0x7Fu; // NaN in both formats
    }
    float a = asfloat(xb & 0x7FFFFFFFu); // Math.abs
    int count = e5m2 != 0u ? 124 : 127;
    float maxValue = fp8Positive(uint(count - 1), e5m2);
    int maxCode = count - 1;
    // the virtual value just past max, one ulp of max beyond it
    float over = 2.0f * maxValue - fp8Positive(uint(count - 2), e5m2);
    int code;
    if (a >= over || a == asfloat(0x7F800000u))
    {
        code = -1;
    }
    else if (a > maxValue)
    {
        // between max and the virtual next value: the nearer wins, a tie goes to the even code
        float dm = a - maxValue;
        float dv = over - a;
        code = dm < dv || dm == dv && (maxCode & 1) == 0 ? maxCode : -1;
    }
    else
    {
        // the largest value <= a, by binary search over the ascending positives
        int lo = 0;
        int hi = count - 1;
        while (lo < hi)
        {
            int mid = (lo + hi + 1) >> 1;
            if (fp8Positive(uint(mid), e5m2) <= a)
            {
                lo = mid;
            }
            else
            {
                hi = mid - 1;
            }
        }
        float v0 = fp8Positive(uint(lo), e5m2);
        if (v0 == a || lo == count - 1)
        {
            code = lo;
        }
        else
        {
            float v1 = fp8Positive(uint(lo + 1), e5m2);
            float d0 = a - v0;
            float d1 = v1 - a;
            int c0 = lo;
            int c1 = lo + 1;
            code = d0 < d1 ? c0 : d1 < d0 ? c1 : (c0 & 1) == 0 ? c0 : c1;
        }
    }
    if (code < 0) // overflow
    {
        if (saturate != 0u)
        {
            code = maxCode;
        }
        else
        {
            return e5m2 != 0u ? 0x7Cu | sign : 0x7Fu | sign; // E5M2: infinity; E4M3: NaN
        }
    }
    return uint(code) | sign;
}

