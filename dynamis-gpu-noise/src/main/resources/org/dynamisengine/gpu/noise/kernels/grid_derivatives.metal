#pragma METAL fp math_mode(safe)
#pragma METAL fp contract(off)
#include <metal_stdlib>
#include <metal_math>
#include <metal_texture>
using namespace metal;
struct GridDerivativeParams_0
{
    uint width_0;
    uint height_0;
    uint depth_0;
    uint inputOffset_0;
    uint outputOffset_0;
    uint volume_0;
    uint normals_0;
    float stepX_0;
    float stepY_0;
    float stepZ_0;
    float heightScale_0;
};

struct KernelContext_0
{
    GridDerivativeParams_0 constant* p_0;
    float device* values_0;
    float device* vectors_0;
};

float slope_0(uint i_0, uint axis_0, uint size_0, uint stride_0, float step_0, KernelContext_0 thread* kernelContext_0)
{
    if(size_0 == 1U)
    {
        return 0.0;
    }
    bool prev_0 = axis_0 > 0U;
    bool next_0 = axis_0 < (size_0 - 1U);
    uint _S1;
    if(prev_0)
    {
        _S1 = i_0 - stride_0;
    }
    else
    {
        _S1 = i_0;
    }
    float lo_0 = kernelContext_0->values_0[_S1];
    if(next_0)
    {
        _S1 = i_0 + stride_0;
    }
    else
    {
        _S1 = i_0;
    }
    float hi_0 = kernelContext_0->values_0[_S1];
    float delta_0 = hi_0 - lo_0;
    bool _S2;
    float _S3;
    if(isinf(delta_0))
    {
        float halfDelta_0 = (0.5 * hi_0 - 0.5 * lo_0) / step_0;
        if(prev_0)
        {
            _S2 = next_0;
        }
        else
        {
            _S2 = false;
        }
        if(_S2)
        {
            _S3 = halfDelta_0;
        }
        else
        {
            _S3 = 2.0 * halfDelta_0;
        }
        return _S3;
    }
    if(prev_0)
    {
        _S2 = next_0;
    }
    else
    {
        _S2 = false;
    }
    if(_S2)
    {
        _S3 = 0.5 * delta_0;
    }
    else
    {
        _S3 = delta_0;
    }
    return _S3 / step_0;
}

float3 unitNormal_0(float3 v_0, bool surface_0)
{
    float _S4 = max(max(abs(v_0.x), abs(v_0.y)), abs(v_0.z));
    if(_S4 != 0.0)
    {
        float3 _S5 = v_0 / float3(_S4) ;
        float _S6 = _S5.x;
        float _S7 = _S5.y;
        float _S8 = _S5.z;
        float len_0 = sqrt(_S6 * _S6 + _S7 * _S7 + _S8 * _S8);
        bool _S9;
        if(!surface_0)
        {
            _S9 = true;
        }
        else
        {
            _S9 = _S4 >= 0.00009999999747379;
        }
        if(_S9)
        {
            _S9 = true;
        }
        else
        {
            _S9 = (_S4 * len_0) >= 0.00009999999747379;
        }
        if(_S9)
        {
            return _S5 / float3(len_0) ;
        }
    }
    float3 _S10;
    if(surface_0)
    {
        _S10 = float3(0.0, 1.0, 0.0);
    }
    else
    {
        _S10 = float3(0.0, 0.0, 1.0);
    }
    return _S10;
}

[[kernel]] void grid_derivatives(uint3 id_0 [[thread_position_in_grid]], GridDerivativeParams_0 constant* p_1 [[buffer(2)]], float device* values_1 [[buffer(0)]], float device* vectors_1 [[buffer(1)]])
{
    thread KernelContext_0 kernelContext_1;
    (&kernelContext_1)->p_0 = p_1;
    (&kernelContext_1)->values_0 = values_1;
    (&kernelContext_1)->vectors_0 = vectors_1;
    uint _S11 = id_0.x;
    if(_S11 >= (p_1->width_0))
    {
        return;
    }
    uint plane_0 = p_1->width_0 * (&kernelContext_1)->p_0->height_0;
    uint _S12 = id_0.z;
    uint _S13 = id_0.y;
    uint point_0 = (_S12 * (&kernelContext_1)->p_0->height_0 + _S13) * p_1->width_0 + _S11;
    uint i_1 = (&kernelContext_1)->p_0->inputOffset_0 + point_0;
    float _S14 = slope_0(i_1, _S11, p_1->width_0, 1U, (&kernelContext_1)->p_0->stepX_0, &kernelContext_1);
    float _S15 = slope_0(i_1, _S13, (&kernelContext_1)->p_0->height_0, p_1->width_0, (&kernelContext_1)->p_0->stepY_0, &kernelContext_1);
    bool _S16;
    if(((&kernelContext_1)->p_0->volume_0) != 0U)
    {
        _S16 = true;
    }
    else
    {
        _S16 = ((&kernelContext_1)->p_0->normals_0) != 0U;
    }
    int _S17;
    if(_S16)
    {
        _S17 = int(3);
    }
    else
    {
        _S17 = int(2);
    }
    uint components_0 = uint(_S17);
    uint outIndex_0 = (&kernelContext_1)->p_0->outputOffset_0 + components_0 * point_0;
    thread float3 v_1 = float3(_S14, _S15, 0.0);
    if(((&kernelContext_1)->p_0->volume_0) != 0U)
    {
        float _S18 = slope_0(i_1, _S12, (&kernelContext_1)->p_0->depth_0, plane_0, (&kernelContext_1)->p_0->stepZ_0, &kernelContext_1);
        v_1.z = _S18;
        if(((&kernelContext_1)->p_0->normals_0) != 0U)
        {
            v_1 = unitNormal_0(v_1, true);
        }
    }
    else
    {
        if(((&kernelContext_1)->p_0->normals_0) != 0U)
        {
            float scale_0 = (&kernelContext_1)->p_0->heightScale_0;
            float _S19 = abs((&kernelContext_1)->p_0->heightScale_0);
            if(_S19 > 1.0)
            {
                float _S20 = float((int(sign((scale_0)))));
                v_1 = float3(- _S14 * _S20, - _S15 * _S20, 1.0 / _S19);
            }
            else
            {
                v_1 = float3(- _S14 * scale_0, - _S15 * scale_0, 1.0);
            }
            v_1 = unitNormal_0(v_1, false);
        }
    }
    *((&kernelContext_1)->vectors_0+outIndex_0) = v_1.x;
    *((&kernelContext_1)->vectors_0+(outIndex_0 + 1U)) = v_1.y;
    if(components_0 == 3U)
    {
        *((&kernelContext_1)->vectors_0+(outIndex_0 + 2U)) = v_1.z;
    }
    return;
}

