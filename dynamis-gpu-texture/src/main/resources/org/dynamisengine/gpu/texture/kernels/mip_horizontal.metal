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

int4 rounded_0(long4 sum_0)
{
    return int4((sum_0 + long4(8388608LL) ) >> (uint4(24U) ));
}

struct Params_0
{
    uint count_0;
    uint width_0;
    uint sourceWidth_0;
    uint tableOffset_0;
    uint weighted_0;
    uint normal_0;
};

struct KernelContext_0
{
    Params_0 constant* p_0;
    int device* taps_0;
    int4 device* source_0;
    int4 device* dest_0;
};

[[kernel]] void mip_horizontal(uint3 tid_1 [[thread_position_in_grid]], Params_0 constant* p_1 [[buffer(3)]], int device* taps_1 [[buffer(1)]], int4 device* source_1 [[buffer(0)]], int4 device* dest_1 [[buffer(2)]])
{
    thread KernelContext_0 kernelContext_0;
    (&kernelContext_0)->p_0 = p_1;
    (&kernelContext_0)->taps_0 = taps_1;
    (&kernelContext_0)->source_0 = source_1;
    (&kernelContext_0)->dest_0 = dest_1;
    uint i_0 = pixelIndex_0(tid_1);
    if(i_0 >= (p_1->count_0))
    {
        return;
    }
    uint x_0 = i_0 % (&kernelContext_0)->p_0->width_0;
    uint _S1 = i_0 / (&kernelContext_0)->p_0->width_0;
    uint row_0 = (&kernelContext_0)->p_0->tableOffset_0 + x_0;
    long4 _S2 = long4(int4(int(0)) );
    int j_0 = (&kernelContext_0)->taps_0[row_0];
    long4 straight_0 = _S2;
    long4 premul_0 = _S2;
    for(;;)
    {
        if(j_0 < ((&kernelContext_0)->taps_0)[row_0 + 1U])
        {
        }
        else
        {
            break;
        }
        int4 v_0 = (&kernelContext_0)->source_0[_S1 * (&kernelContext_0)->p_0->sourceWidth_0 + uint((&kernelContext_0)->taps_0[j_0])];
        long4 _S3 = long4(v_0);
        long4 _S4 = long4(long((&kernelContext_0)->taps_0[j_0 + int(1)])) ;
        long4 straight_1 = straight_0 + _S3 * _S4;
        if(((&kernelContext_0)->p_0->weighted_0) != 0U)
        {
            premul_0 = premul_0 + long4(rounded_0(_S3 * long4(long(v_0.w)) )) * _S4;
        }
        j_0 = j_0 + int(2);
        straight_0 = straight_1;
    }
    uint outAt_0 = i_0 * (1U + (&kernelContext_0)->p_0->weighted_0);
    *((&kernelContext_0)->dest_0+outAt_0) = rounded_0(straight_0);
    if(((&kernelContext_0)->p_0->weighted_0) != 0U)
    {
        *((&kernelContext_0)->dest_0+(outAt_0 + 1U)) = rounded_0(premul_0);
    }
    return;
}

