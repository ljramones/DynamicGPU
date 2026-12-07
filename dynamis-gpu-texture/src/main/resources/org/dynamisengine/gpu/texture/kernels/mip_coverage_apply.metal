#pragma METAL fp math_mode(safe)
#pragma METAL fp contract(off)
#include <metal_stdlib>
#include <metal_math>
#include <metal_texture>
using namespace metal;
uint pixelIndex_0(uint3 tid_0)
{
    return tid_0.x + ((tid_0.y) << 16U);
}

struct Params_0
{
    uint count_0;
};

struct KernelContext_0
{
    Params_0 constant* p_0;
    int4 device* level_0;
    uint device* state_0;
};

[[kernel]] void mip_coverage_apply(uint3 tid_1 [[thread_position_in_grid]], Params_0 constant* p_1 [[buffer(2)]], int4 device* level_1 [[buffer(1)]], uint device* state_1 [[buffer(0)]])
{
    thread KernelContext_0 kernelContext_0;
    (&kernelContext_0)->p_0 = p_1;
    (&kernelContext_0)->level_0 = level_1;
    (&kernelContext_0)->state_0 = state_1;
    uint i_0 = pixelIndex_0(tid_1);
    if(i_0 < (p_1->count_0))
    {
        (*((&kernelContext_0)->level_0+i_0)).w = int(min(16777216ULL, (ulong((*((&kernelContext_0)->level_0+i_0)).w) * ulong((&kernelContext_0)->state_0[int(3)]) + 2097152ULL) >> 22U));
    }
    return;
}

