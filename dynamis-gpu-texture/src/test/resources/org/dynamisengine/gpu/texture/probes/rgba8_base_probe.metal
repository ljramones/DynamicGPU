#pragma METAL fp math_mode(safe)
#pragma METAL fp contract(off)
#include <metal_stdlib>
#include <metal_math>
#include <metal_texture>
using namespace metal;
struct Params_0
{
    uint count_0;
};

struct KernelContext_0
{
    Params_0 constant* p_0;
    uint device* codes_0;
    int4 device* pixels_0;
    int device* eotf_0;
};

[[kernel]] void rgba8_base_probe(uint3 tid_0 [[thread_position_in_grid]], Params_0 constant* p_1 [[buffer(3)]], uint device* codes_1 [[buffer(0)]], int4 device* pixels_1 [[buffer(2)]], int device* eotf_1 [[buffer(1)]])
{
    thread KernelContext_0 kernelContext_0;
    (&kernelContext_0)->p_0 = p_1;
    (&kernelContext_0)->codes_0 = codes_1;
    (&kernelContext_0)->pixels_0 = pixels_1;
    (&kernelContext_0)->eotf_0 = eotf_1;
    uint i_0 = tid_0.x + ((tid_0.y) << 16U);
    if(i_0 < (p_1->count_0))
    {
        uint code_0 = (&kernelContext_0)->codes_0[i_0];
        uint a_0 = code_0 >> 24U;
        *((&kernelContext_0)->pixels_0+i_0) = int4((&kernelContext_0)->eotf_0[code_0 & 255U], (&kernelContext_0)->eotf_0[(code_0 >> 8U) & 255U], (&kernelContext_0)->eotf_0[(code_0 >> 16U) & 255U], int(a_0 * 65793U + uint(a_0 >= 128U)));
    }
    return;
}

