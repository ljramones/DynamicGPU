#include "dynamis/elementwise_params.slang"

// tanh (1.14.0): an odd polynomial below |x| = 0.625 (the Taylor series through x^25, no cancellation), and
// 1 - 2 / (exp(2|x|) + 1) with x's sign above, where the subtraction amplifies exp's error at most 0.8 times.
float ewTanh(float x)
{
    float ax = asfloat(asuint(x) & 0x7FFFFFFFu);
    if (ax < asfloat(0x39800000u)) return x;   // |x| < 2^-12: tanh x rounds to x (keeps -0, and subnormals unflushed)
    if (ax < 0.625f)
    {
        float z = x * x;
        float q = asfloat(0x37858997u);
        q = q * z + asfloat(0xb824bec7u);
        q = q * z + asfloat(0x38cb3f0cu);
        q = q * z + asfloat(0xb97abebcu);
        q = q * z + asfloat(0x3a1aac12u);
        q = q * z + asfloat(0xbabed1b2u);
        q = q * z + asfloat(0x3b6b69e8u);
        q = q * z + asfloat(0xbc11371bu);
        q = q * z + asfloat(0x3cb327a4u);
        q = q * z + asfloat(0xbd5d0dd1u);
        q = q * z + asfloat(0x3e088889u);
        q = q * z + asfloat(0xbeaaaaabu);
        return x + x * (z * q);
    }
    float t = 1.0f - 2.0f / (exp(2.0f * ax) + 1.0f);   // NaN stays NaN; overflow gives 1
    return asfloat(asuint(t) | (asuint(x) & 0x80000000u));
}

float unary(float x)
{
    switch (OP)
    {
    case 0: return x;                                       // COPY
    case 1: return asfloat(asuint(x) ^ 0x80000000u);        // NEG: the sign bit, NaN payloads kept
    case 2: return asfloat(asuint(x) & 0x7FFFFFFFu);        // ABS
    case 3: return x * x;                                   // SQUARE
    case 4: return sqrt(x);                                 // SQRT
    case 5: return exp(x);                                  // EXP
    case 6: return log(x);                                  // LOG
    case 7: return 1.0f / x;                                // RECIPROCAL
    default: return ewTanh(x);                              // TANH (1.14.0)
    }
}

#define DG_ELEMENTWISE_ENTRY ew_unary
#include "dynamis/elementwise_unary.slang"
