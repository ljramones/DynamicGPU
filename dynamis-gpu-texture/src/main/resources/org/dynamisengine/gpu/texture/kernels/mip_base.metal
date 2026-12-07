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

uint floatCode_0(uint bits_0)
{
    if(bits_0 > 2139095040U)
    {
        return 0U;
    }
    if(bits_0 >= 1065353216U)
    {
        return 16777216U;
    }
    uint exponent_0 = bits_0 >> 23U;
    if(exponent_0 < 102U)
    {
        return 0U;
    }
    uint shift_0 = 126U - exponent_0;
    uint mantissa_0 = 8388608U | (bits_0 & 8388607U);
    uint _S1;
    if(shift_0 == 0U)
    {
        _S1 = mantissa_0;
    }
    else
    {
        _S1 = (mantissa_0 + (1U << (shift_0 - 1U))) >> shift_0;
    }
    return _S1;
}

struct Params_0
{
    uint count_0;
    uint channels_0;
    uint bytes_0;
    uint binary32_0;
    uint srgb_0;
    uint normal_0;
};

struct KernelContext_0
{
    Params_0 constant* p_0;
    uint device* source_0;
    int device* transfer_0;
    int4 device* level_0;
};

int expand_0(uint raw_0, bool transferColor_0, KernelContext_0 thread* kernelContext_0)
{
    int v_0;
    if((kernelContext_0->p_0->bytes_0) <= 2U)
    {
        if((kernelContext_0->p_0->bytes_0) == 1U)
        {
            v_0 = int(255);
        }
        else
        {
            v_0 = int(65535);
        }
        uint maximum_0 = uint(v_0);
        if(transferColor_0)
        {
            return kernelContext_0->transfer_0[raw_0];
        }
        ulong _S2 = (ulong(raw_0) * 16777216ULL + ulong(maximum_0 / 2U)) / ulong(maximum_0);
        return int(_S2);
    }
    if((kernelContext_0->p_0->binary32_0) != 0U)
    {
        v_0 = int(floatCode_0(raw_0));
    }
    else
    {
        v_0 = clamp((as_type<int>((raw_0))), int(0), int(16777216));
    }
    if(!transferColor_0)
    {
        return v_0;
    }
    ulong position_0 = ulong(v_0) * 65535ULL;
    uint lo_0 = uint(position_0 >> 24U);
    int lower_0 = kernelContext_0->transfer_0[lo_0];
    return lower_0 + int((long(kernelContext_0->transfer_0[min(lo_0 + 1U, 65535U)] - lower_0) * long(uint(position_0) & 16777215U) + 8388608LL) >> 24U);
}

uint firstbithigh_0(uint value_0)
{
    uint _S3;
    if(int(value_0) < int(0))
    {
        _S3 = ~value_0;
    }
    else
    {
        _S3 = value_0;
    }
    if(_S3 == 0U)
    {
        return 4294967295U;
    }
    uint _S4 = clz(_S3);
    return 31U - _S4;
}

uint floorRoot_0(ulong n_0)
{
    int pair_0 = int(31);
    ulong root_0 = 0ULL;
    ulong _S5 = n_0;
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
        if(_S5 >= trial_0)
        {
            ulong _S6 = _S5 - trial_0;
            root_0 = root_1 + bit_0;
            _S5 = _S6;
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
    thread int4 _S7 = rgba_0;
    int3 d_0 = int3(int(2))  * rgba_0.xyz - int3(int(16777216)) ;
    long _S8 = long(d_0.x);
    long _S9 = long(d_0.y);
    long _S10 = long(d_0.z);
    ulong square_0 = ulong(_S8 * _S8 + _S9 * _S9 + _S10 * _S10);
    if(square_0 == 0ULL)
    {
        return int4(int(8388608), int(8388608), int(16777216), _S7.w);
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
    uint _S11 = min(24U, (62U - top_0) >> 1U);
    long _S12 = long(floorRoot_0(square_0 << (2U * _S11)));
    long _S13 = 1LL << _S11;
    long _S14 = 2LL * _S12;
    long _S15 = ((_S12 + long(d_0[0U]) * _S13) * 16777216LL + _S12) / _S14;
    _S7.x = int(clamp(_S15, 0LL, 16777216LL));
    long _S16 = ((_S12 + long(d_0[1U]) * _S13) * 16777216LL + _S12) / _S14;
    _S7.y = int(clamp(_S16, 0LL, 16777216LL));
    long _S17 = ((_S12 + long(d_0[2U]) * _S13) * 16777216LL + _S12) / _S14;
    _S7.z = int(clamp(_S17, 0LL, 16777216LL));
    return _S7;
}

[[kernel]] void mip_base(uint3 tid_1 [[thread_position_in_grid]], Params_0 constant* p_1 [[buffer(3)]], uint device* source_1 [[buffer(0)]], int device* transfer_1 [[buffer(1)]], int4 device* level_1 [[buffer(2)]])
{
    thread KernelContext_0 kernelContext_1;
    (&kernelContext_1)->p_0 = p_1;
    (&kernelContext_1)->source_0 = source_1;
    (&kernelContext_1)->transfer_0 = transfer_1;
    (&kernelContext_1)->level_0 = level_1;
    uint i_0 = pixelIndex_0(tid_1);
    if(i_0 >= (p_1->count_0))
    {
        return;
    }
    thread int4 rgba_1 = int4(int(0), int(0), int(0), int(16777216));
    uint v_1;
    if(0U < ((&kernelContext_1)->p_0->channels_0))
    {
        ulong at_0 = ulong(i_0) * ulong((&kernelContext_1)->p_0->channels_0) * ulong((&kernelContext_1)->p_0->bytes_0);
        uint v_2 = (&kernelContext_1)->source_0[uint(at_0 >> 2U)] >> ((uint(at_0) & 3U) * 8U);
        if(((&kernelContext_1)->p_0->bytes_0) < 4U)
        {
            v_1 = v_2 & ((1U << (8U * (&kernelContext_1)->p_0->bytes_0)) - 1U);
        }
        else
        {
            v_1 = v_2;
        }
        bool _S18 = ((&kernelContext_1)->p_0->srgb_0) != 0U;
        int _S19 = expand_0(v_1, _S18, &kernelContext_1);
        rgba_1.x = _S19;
    }
    if(1U < ((&kernelContext_1)->p_0->channels_0))
    {
        ulong at_1 = (ulong(i_0) * ulong((&kernelContext_1)->p_0->channels_0) + 1ULL) * ulong((&kernelContext_1)->p_0->bytes_0);
        uint v_3 = (&kernelContext_1)->source_0[uint(at_1 >> 2U)] >> ((uint(at_1) & 3U) * 8U);
        if(((&kernelContext_1)->p_0->bytes_0) < 4U)
        {
            v_1 = v_3 & ((1U << (8U * (&kernelContext_1)->p_0->bytes_0)) - 1U);
        }
        else
        {
            v_1 = v_3;
        }
        bool _S20 = ((&kernelContext_1)->p_0->srgb_0) != 0U;
        int _S21 = expand_0(v_1, _S20, &kernelContext_1);
        rgba_1.y = _S21;
    }
    if(2U < ((&kernelContext_1)->p_0->channels_0))
    {
        ulong at_2 = (ulong(i_0) * ulong((&kernelContext_1)->p_0->channels_0) + 2ULL) * ulong((&kernelContext_1)->p_0->bytes_0);
        uint v_4 = (&kernelContext_1)->source_0[uint(at_2 >> 2U)] >> ((uint(at_2) & 3U) * 8U);
        if(((&kernelContext_1)->p_0->bytes_0) < 4U)
        {
            v_1 = v_4 & ((1U << (8U * (&kernelContext_1)->p_0->bytes_0)) - 1U);
        }
        else
        {
            v_1 = v_4;
        }
        bool _S22 = ((&kernelContext_1)->p_0->srgb_0) != 0U;
        int _S23 = expand_0(v_1, _S22, &kernelContext_1);
        rgba_1.z = _S23;
    }
    if(3U < ((&kernelContext_1)->p_0->channels_0))
    {
        ulong at_3 = (ulong(i_0) * ulong((&kernelContext_1)->p_0->channels_0) + 3ULL) * ulong((&kernelContext_1)->p_0->bytes_0);
        uint v_5 = (&kernelContext_1)->source_0[uint(at_3 >> 2U)] >> ((uint(at_3) & 3U) * 8U);
        if(((&kernelContext_1)->p_0->bytes_0) < 4U)
        {
            v_1 = v_5 & ((1U << (8U * (&kernelContext_1)->p_0->bytes_0)) - 1U);
        }
        else
        {
            v_1 = v_5;
        }
        int _S24 = expand_0(v_1, false, &kernelContext_1);
        rgba_1.w = _S24;
    }
    if(((&kernelContext_1)->p_0->channels_0) == 1U)
    {
        rgba_1.yz = rgba_1.xx;
    }
    if(((&kernelContext_1)->p_0->normal_0) != 0U)
    {
        int4 _S25 = unitNormal_0(rgba_1);
        rgba_1 = _S25;
    }
    *((&kernelContext_1)->level_0+i_0) = rgba_1;
    return;
}

