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
    uint pixels_0;
    uint channels_0;
    uint snorm_0;
    uint srgb_0;
    uint cutout_0;
    uint threshold_0;
};

struct KernelContext_0
{
    Params_0 constant* p_0;
    int4 device* level_0;
    uint device* thresholds_0;
    uint device* dest_0;
};

uint code_0(int value_0, uint channel_0, KernelContext_0 thread* kernelContext_0)
{
    bool _S1;
    if(channel_0 == 3U)
    {
        _S1 = (kernelContext_0->p_0->cutout_0) != 0U;
    }
    else
    {
        _S1 = false;
    }
    int _S2;
    if(_S1)
    {
        if(value_0 >= int(kernelContext_0->p_0->threshold_0))
        {
            _S2 = int(255);
        }
        else
        {
            _S2 = int(0);
        }
        return uint(_S2);
    }
    if(channel_0 < 3U)
    {
        _S1 = (kernelContext_0->p_0->srgb_0) != 0U;
    }
    else
    {
        _S1 = false;
    }
    if(_S1)
    {
        uint _S3 = uint(value_0);
        uint base_0;
        if(kernelContext_0->thresholds_0[127U] <= _S3)
        {
            base_0 = 128U;
        }
        else
        {
            base_0 = 0U;
        }
        uint candidate_0 = base_0 + 64U;
        if(kernelContext_0->thresholds_0[candidate_0 - 1U] <= _S3)
        {
            base_0 = candidate_0;
        }
        uint candidate_1 = base_0 + 32U;
        if(kernelContext_0->thresholds_0[candidate_1 - 1U] <= _S3)
        {
            base_0 = candidate_1;
        }
        uint candidate_2 = base_0 + 16U;
        if(kernelContext_0->thresholds_0[candidate_2 - 1U] <= _S3)
        {
            base_0 = candidate_2;
        }
        uint candidate_3 = base_0 + 8U;
        if(kernelContext_0->thresholds_0[candidate_3 - 1U] <= _S3)
        {
            base_0 = candidate_3;
        }
        uint candidate_4 = base_0 + 4U;
        if(kernelContext_0->thresholds_0[candidate_4 - 1U] <= _S3)
        {
            base_0 = candidate_4;
        }
        uint candidate_5 = base_0 + 2U;
        if(kernelContext_0->thresholds_0[candidate_5 - 1U] <= _S3)
        {
            base_0 = candidate_5;
        }
        uint candidate_6 = base_0 + 1U;
        if(kernelContext_0->thresholds_0[candidate_6 - 1U] <= _S3)
        {
            base_0 = candidate_6;
        }
        return base_0;
    }
    if((kernelContext_0->p_0->snorm_0) != 0U)
    {
        int v_0 = int(2) * value_0 - int(16777216);
        int magnitude_0 = int((long(abs(v_0)) * 127LL + 8388608LL) >> 24U);
        if(v_0 < int(0))
        {
            _S2 = - magnitude_0;
        }
        else
        {
            _S2 = magnitude_0;
        }
        return uint(_S2) & 255U;
    }
    return uint((long(value_0) * 255LL + 8388608LL) >> 24U);
}

[[kernel]] void mip_quantize(uint3 tid_1 [[thread_position_in_grid]], Params_0 constant* p_1 [[buffer(3)]], int4 device* level_1 [[buffer(0)]], uint device* thresholds_1 [[buffer(1)]], uint device* dest_1 [[buffer(2)]])
{
    thread KernelContext_0 kernelContext_1;
    (&kernelContext_1)->p_0 = p_1;
    (&kernelContext_1)->level_0 = level_1;
    (&kernelContext_1)->thresholds_0 = thresholds_1;
    (&kernelContext_1)->dest_0 = dest_1;
    uint word_0 = pixelIndex_0(tid_1);
    uint perWord_0 = 4U / p_1->channels_0;
    uint _S4 = word_0 * perWord_0;
    uint _S5 = ((&kernelContext_1)->p_0->pixels_0 - 1U) / perWord_0;
    if(word_0 >= (_S5 + 1U))
    {
        return;
    }
    uint packed_0;
    uint mask_0;
    if(_S4 < ((&kernelContext_1)->p_0->pixels_0))
    {
        uint channel_1 = 0U % p_1->channels_0;
        uint _S6 = code_0((&kernelContext_1)->level_0[_S4][channel_1], channel_1, &kernelContext_1);
        packed_0 = 0U | (_S6 << 0U);
        mask_0 = 255U;
    }
    else
    {
        packed_0 = 0U;
        mask_0 = 0U;
    }
    uint _S7 = 1U / p_1->channels_0;
    uint pixel_0 = _S4 + _S7;
    if(pixel_0 < ((&kernelContext_1)->p_0->pixels_0))
    {
        uint channel_2 = 1U % p_1->channels_0;
        uint _S8 = code_0((&kernelContext_1)->level_0[pixel_0][channel_2], channel_2, &kernelContext_1);
        uint mask_1 = mask_0 | 65280U;
        packed_0 = packed_0 | (_S8 << 8U);
        mask_0 = mask_1;
    }
    uint _S9 = 2U / p_1->channels_0;
    uint pixel_1 = _S4 + _S9;
    if(pixel_1 < ((&kernelContext_1)->p_0->pixels_0))
    {
        uint channel_3 = 2U % p_1->channels_0;
        uint _S10 = code_0((&kernelContext_1)->level_0[pixel_1][channel_3], channel_3, &kernelContext_1);
        uint mask_2 = mask_0 | 16711680U;
        packed_0 = packed_0 | (_S10 << 16U);
        mask_0 = mask_2;
    }
    uint _S11 = 3U / p_1->channels_0;
    uint pixel_2 = _S4 + _S11;
    if(pixel_2 < ((&kernelContext_1)->p_0->pixels_0))
    {
        uint channel_4 = 3U % p_1->channels_0;
        uint _S12 = code_0((&kernelContext_1)->level_0[pixel_2][channel_4], channel_4, &kernelContext_1);
        uint packed_1 = packed_0 | (_S12 << 24U);
        mask_0 = mask_0 | 4278190080U;
        packed_0 = packed_1;
    }
    if(mask_0 != 4294967295U)
    {
        packed_0 = packed_0 | ((*((&kernelContext_1)->dest_0+word_0)) & (~mask_0));
    }
    *((&kernelContext_1)->dest_0+word_0) = packed_0;
    return;
}

