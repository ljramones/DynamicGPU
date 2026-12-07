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

uint firstbithigh_0(uint value_0)
{
    uint _S1;
    if(int(value_0) < int(0))
    {
        _S1 = ~value_0;
    }
    else
    {
        _S1 = value_0;
    }
    if(_S1 == 0U)
    {
        return 4294967295U;
    }
    uint _S2 = clz(_S1);
    return 31U - _S2;
}

uint floorRoot_0(ulong n_0)
{
    int pair_0 = int(31);
    ulong root_0 = 0ULL;
    ulong _S3 = n_0;
    for(;;)
    {
        if(pair_0 >= int(0))
        {
        }
        else
        {
            break;
        }
        ulong bit_0 = 1ULL << uint(int(2) * pair_0);
        ulong trial_0 = root_0 + bit_0;
        ulong root_1 = root_0 >> 1U;
        if(_S3 >= trial_0)
        {
            ulong _S4 = _S3 - trial_0;
            root_0 = root_1 + bit_0;
            _S3 = _S4;
        }
        else
        {
            root_0 = root_1;
        }
        pair_0 = pair_0 - int(1);
    }
    return uint(root_0);
}

int4 unitNormal_0(int4 rgba_0)
{
    thread int4 _S5 = rgba_0;
    int3 d_0 = int3(int(2))  * rgba_0.xyz - int3(int(16777216)) ;
    long _S6 = long(d_0.x);
    long _S7 = long(d_0.y);
    long _S8 = long(d_0.z);
    ulong square_0 = ulong(_S6 * _S6 + _S7 * _S7 + _S8 * _S8);
    if(square_0 == 0ULL)
    {
        return int4(int(8388608), int(8388608), int(16777216), _S5.w);
    }
    uint hi_0 = uint(square_0 >> 32U);
    uint top_0;
    if(hi_0 == 0U)
    {
        top_0 = firstbithigh_0(uint(square_0));
    }
    else
    {
        top_0 = 32U + firstbithigh_0(hi_0);
    }
    uint _S9 = min(24U, (62U - top_0) >> 1U);
    long _S10 = long(floorRoot_0(square_0 << (2U * _S9)));
    long _S11 = 1LL << _S9;
    long _S12 = 2LL * _S10;
    long _S13 = ((_S10 + long(d_0[0U]) * _S11) * 16777216LL + _S10) / _S12;
    _S5.x = int(clamp(_S13, 0LL, 16777216LL));
    long _S14 = ((_S10 + long(d_0[1U]) * _S11) * 16777216LL + _S10) / _S12;
    _S5.y = int(clamp(_S14, 0LL, 16777216LL));
    long _S15 = ((_S10 + long(d_0[2U]) * _S11) * 16777216LL + _S10) / _S12;
    _S5.z = int(clamp(_S15, 0LL, 16777216LL));
    return _S5;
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

[[kernel]] void mip_vertical(uint3 tid_1 [[thread_position_in_grid]], Params_0 constant* p_1 [[buffer(3)]], int device* taps_1 [[buffer(1)]], int4 device* source_1 [[buffer(0)]], int4 device* dest_1 [[buffer(2)]])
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
    uint _S16 = i_0 % (&kernelContext_0)->p_0->width_0;
    uint y_0 = i_0 / (&kernelContext_0)->p_0->width_0;
    uint row_0 = (&kernelContext_0)->p_0->tableOffset_0 + y_0;
    long4 _S17 = long4(int4(int(0)) );
    int j_0 = (&kernelContext_0)->taps_0[row_0];
    long4 straight_0 = _S17;
    long4 premul_0 = _S17;
    for(;;)
    {
        if(j_0 < ((&kernelContext_0)->taps_0)[row_0 + 1U])
        {
        }
        else
        {
            break;
        }
        uint at_0 = (uint((&kernelContext_0)->taps_0[j_0]) * (&kernelContext_0)->p_0->width_0 + _S16) * (1U + (&kernelContext_0)->p_0->weighted_0);
        long4 _S18 = long4(long((&kernelContext_0)->taps_0[j_0 + int(1)])) ;
        long4 straight_1 = straight_0 + long4((&kernelContext_0)->source_0[at_0]) * _S18;
        if(((&kernelContext_0)->p_0->weighted_0) != 0U)
        {
            premul_0 = premul_0 + long4((&kernelContext_0)->source_0[at_0 + 1U]) * _S18;
        }
        j_0 = j_0 + int(2);
        straight_0 = straight_1;
    }
    thread int4 v_0 = rounded_0(straight_0);
    bool _S19;
    if(((&kernelContext_0)->p_0->weighted_0) != 0U)
    {
        _S19 = (v_0.w) != int(0);
    }
    else
    {
        _S19 = false;
    }
    if(_S19)
    {
        int4 _S20 = rounded_0(premul_0);
        long _S21 = long(abs(v_0.w));
        long _S22 = long(_S20[0U]);
        if((v_0.w) < int(0))
        {
            j_0 = int(-16777216);
        }
        else
        {
            j_0 = int(16777216);
        }
        long _S23 = max(0LL, _S22 * long(j_0) + _S21 / 2LL) / _S21;
        v_0.x = int(min(16777216LL, _S23));
        long _S24 = long(_S20[1U]);
        if((v_0.w) < int(0))
        {
            j_0 = int(-16777216);
        }
        else
        {
            j_0 = int(16777216);
        }
        long _S25 = max(0LL, _S24 * long(j_0) + _S21 / 2LL) / _S21;
        v_0.y = int(min(16777216LL, _S25));
        long _S26 = long(_S20[2U]);
        if((v_0.w) < int(0))
        {
            j_0 = int(-16777216);
        }
        else
        {
            j_0 = int(16777216);
        }
        long _S27 = max(0LL, _S26 * long(j_0) + _S21 / 2LL) / _S21;
        v_0.z = int(min(16777216LL, _S27));
    }
    v_0 = clamp(v_0, int4(int(0)) , int4(int(16777216)) );
    if(((&kernelContext_0)->p_0->normal_0) != 0U)
    {
        int4 _S28 = unitNormal_0(v_0);
        v_0 = _S28;
    }
    *((&kernelContext_0)->dest_0+i_0) = v_0;
    return;
}

