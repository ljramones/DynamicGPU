#pragma METAL fp math_mode(safe)
#pragma METAL fp contract(off)
#include <metal_stdlib>
#include <metal_math>
#include <metal_texture>
using namespace metal;
constant bool fc_DG_DEBUG_0 [[function_constant(100)]];
constant bool DG_DEBUG_0 = is_function_constant_defined(fc_DG_DEBUG_0) ? fc_DG_DEBUG_0 : false;
uint dg_linear_group_0(uint3 group_0, uint gridX_0)
{
    return group_0.y * gridX_0 + group_0.x;
}

uint dg_linear_thread_0(uint3 group_1, uint3 local_0, uint gridX_1, uint groupThreads_0)
{
    return dg_linear_group_0(group_1, gridX_1) * groupThreads_0 + local_0.x;
}

struct DgView_0
{
    uint offset_0;
    uint4 extent_0;
    uint4 stride_0;
};

DgView_0 dg_view_0(uint offset_1, uint4 extent_1, uint4 stride_1)
{
    thread DgView_0 v_0;
    (&v_0)->offset_0 = offset_1;
    (&v_0)->extent_0 = extent_1;
    (&v_0)->stride_0 = stride_1;
    return v_0;
}

uint4 dg_coords_0(const DgView_0 thread* v_1, uint linear_0)
{
    thread uint4 i_0;
    uint4 _S1 = v_1->extent_0;
    uint _S2 = v_1->extent_0.w;
    uint _S3 = linear_0 % _S2;
    i_0.w = _S3;
    uint _S4 = linear_0 / _S2;
    uint _S5 = _S1.z;
    uint _S6 = _S4 % _S5;
    i_0.z = _S6;
    uint _S7 = _S4 / _S5;
    uint _S8 = _S1.y;
    uint _S9 = _S7 % _S8;
    i_0.y = _S9;
    uint _S10 = _S7 / _S8;
    i_0.x = _S10;
    return i_0;
}

uint dg_at_0(const DgView_0 thread* v_2, uint4 i_1)
{
    return v_2->offset_0 + i_1.x * v_2->stride_0.x + i_1.y * v_2->stride_0.y + i_1.z * v_2->stride_0.z + i_1.w * v_2->stride_0.w;
}

uint dg_at_broadcast_0(const DgView_0 thread* v_3, uint4 i_2)
{
    uint _S11 = dg_at_0(v_3, select(i_2, uint4(0U, 0U, 0U, 0U), (v_3->extent_0) == uint4(1U, 1U, 1U, 1U)));
    return _S11;
}

void dg_report_error_0(uint device* errors_0, uint code_0, uint index_0)
{
    uint _S12 = atomic_fetch_or_explicit(((atomic_uint device*)(errors_0+int(0))), code_0, memory_order_relaxed);
    uint _S13 = atomic_fetch_max_explicit(((atomic_uint device*)(errors_0+int(1))), ~index_0, memory_order_relaxed);
    uint _S14 = atomic_fetch_add_explicit(((atomic_uint device*)(errors_0+int(2))), 1U, memory_order_relaxed);
    return;
}

bool dg_in_range_0(uint device* errors_1, uint index_1, uint length_0, uint at_0)
{
    bool _S15;
    if(!DG_DEBUG_0)
    {
        _S15 = true;
    }
    else
    {
        _S15 = index_1 < length_0;
    }
    if(_S15)
    {
        return true;
    }
    dg_report_error_0(errors_1, 1U, at_0);
    return false;
}

constant uint fc_IN_PLACE_0 [[function_constant(1)]];
constant uint IN_PLACE_0 = is_function_constant_defined(fc_IN_PLACE_0) ? fc_IN_PLACE_0 : 0U;
constant uint fc_OP_0 [[function_constant(0)]];
constant uint OP_0 = is_function_constant_defined(fc_OP_0) ? fc_OP_0 : 0U;
float jmax_0(float a_0, float b_0)
{
    if(a_0 != a_0)
    {
        return a_0;
    }
    bool _S16;
    if(a_0 == 0.0)
    {
        _S16 = b_0 == 0.0;
    }
    else
    {
        _S16 = false;
    }
    if(_S16)
    {
        _S16 = (as_type<uint>((a_0))) == 2147483648U;
    }
    else
    {
        _S16 = false;
    }
    if(_S16)
    {
        return b_0;
    }
    float _S17;
    if(a_0 >= b_0)
    {
        _S17 = a_0;
    }
    else
    {
        _S17 = b_0;
    }
    return _S17;
}

float jmin_0(float a_1, float b_1)
{
    if(a_1 != a_1)
    {
        return a_1;
    }
    bool _S18;
    if(a_1 == 0.0)
    {
        _S18 = b_1 == 0.0;
    }
    else
    {
        _S18 = false;
    }
    if(_S18)
    {
        _S18 = (as_type<uint>((b_1))) == 2147483648U;
    }
    else
    {
        _S18 = false;
    }
    if(_S18)
    {
        return b_1;
    }
    float _S19;
    if(a_1 <= b_1)
    {
        _S19 = a_1;
    }
    else
    {
        _S19 = b_1;
    }
    return _S19;
}

float reproducibleExp_0(float x_0)
{
    float c_0 = jmin_0(jmax_0(x_0, -104.0), 89.0);
    float kf_0 = c_0 * 1.4426950216293335 + 1.2582912e+07 - 1.2582912e+07;
    float r_0 = fma(kf_0, 0.00021219444170129, fma(kf_0, -0.693359375, c_0));
    int k_0 = int(kf_0);
    int k1_0 = k_0 >> 1U;
    return (fma(fma(fma(fma(fma(fma(0.0001984127011383, r_0, 0.00138888892251998), r_0, 0.00833333376795053), r_0, 0.0416666679084301), r_0, 0.1666666716337204), r_0, 0.5), r_0 * r_0, r_0) + 1.0) * (as_type<float>((uint((k1_0 + int(127)) << 23U)))) * (as_type<float>((uint((k_0 - k1_0 + int(127)) << 23U))));
}

float logReduced_0(float f_0, int e_0)
{
    float s_0 = f_0 / (2.0 + f_0);
    float z_0 = s_0 * s_0;
    float ef_0 = float(e_0);
    return fma(ef_0, 0.693359375, fma(ef_0, -0.00021219444170129, 2.0 * fma(s_0, z_0 * fma(fma(fma(0.1111111119389534, z_0, 0.1428571492433548), z_0, 0.20000000298023224), z_0, 0.3333333432674408), s_0)));
}

float reproducibleLog_0(float x_1)
{
    bool _S20;
    if(!(x_1 > 0.0))
    {
        _S20 = true;
    }
    else
    {
        _S20 = x_1 == (as_type<float>((2139095040U)));
    }
    float m_0;
    if(_S20)
    {
        if(x_1 == 0.0)
        {
            m_0 = (as_type<float>((4286578688U)));
        }
        else
        {
            if(x_1 == (as_type<float>((2139095040U))))
            {
                m_0 = x_1;
            }
            else
            {
                m_0 = (as_type<float>((2143289344U)));
            }
        }
        return m_0;
    }
    int sub_0;
    if(x_1 < (as_type<float>((8388608U))))
    {
        float _S21 = x_1 * 8.388608e+06;
        sub_0 = int(23);
        m_0 = _S21;
    }
    else
    {
        sub_0 = int(0);
        m_0 = x_1;
    }
    int bits_0 = (as_type<int>((m_0)));
    int e_1 = (bits_0 >> 23U) - int(127) - sub_0;
    float m_1 = (as_type<float>((uint((bits_0 & int(8388607)) | int(1065353216)))));
    int e_2;
    if(m_1 > 1.41421353816986084)
    {
        int e_3 = e_1 + int(1);
        m_0 = m_1 * 0.5;
        e_2 = e_3;
    }
    else
    {
        m_0 = m_1;
        e_2 = e_1;
    }
    return logReduced_0(m_0 - 1.0, e_2);
}

float jabs_0(float x_2)
{
    return (as_type<float>(((as_type<uint>((x_2))) & 2147483647U)));
}

float reproducibleExpm1_0(float x_3)
{
    if((jabs_0(x_3)) < 0.5)
    {
        return fma(fma(fma(fma(fma(fma(fma(fma(fma(2.75573199814971304e-07, x_3, 2.75573188446287531e-06), x_3, 0.00002480158764229), x_3, 0.0001984127011383), x_3, 0.00138888892251998), x_3, 0.00833333376795053), x_3, 0.0416666679084301), x_3, 0.1666666716337204), x_3, 0.5), x_3 * x_3, x_3);
    }
    return reproducibleExp_0(x_3) - 1.0;
}

float jcopySign_0(float magnitude_0, float sign_0)
{
    return (as_type<float>((((as_type<uint>((magnitude_0))) & 2147483647U) | ((as_type<uint>((sign_0))) & 2147483648U))));
}

float reproducibleTanh_0(float x_4)
{
    float e_4 = reproducibleExpm1_0(2.0 * jmin_0(jabs_0(x_4), 9.10000038146972656));
    return jcopySign_0(e_4 / (e_4 + 2.0), x_4);
}

float unary_0(float x_5)
{
    switch(OP_0)
    {
    case 0U:
        {
            return x_5;
        }
    case 1U:
        {
            return (as_type<float>(((as_type<uint>((x_5))) ^ 2147483648U)));
        }
    case 2U:
        {
            return (as_type<float>(((as_type<uint>((x_5))) & 2147483647U)));
        }
    case 3U:
        {
            return x_5 * x_5;
        }
    case 4U:
        {
            return sqrt(x_5);
        }
    case 5U:
        {
            return reproducibleExp_0(x_5);
        }
    case 6U:
        {
            return reproducibleLog_0(x_5);
        }
    case 7U:
        {
            return 1.0 / x_5;
        }
    default:
        {
            return reproducibleTanh_0(x_5);
        }
    }
}

struct UnaryParams_0
{
    uint count_0;
    uint gridX_2;
    uint xLength_0;
    uint yLength_0;
    uint xOffset_0;
    uint xExtent0_0;
    uint xStride0_0;
    uint xExtent1_0;
    uint xStride1_0;
    uint xExtent2_0;
    uint xStride2_0;
    uint xExtent3_0;
    uint xStride3_0;
    uint yOffset_0;
    uint yExtent0_0;
    uint yStride0_0;
    uint yExtent1_0;
    uint yStride1_0;
    uint yExtent2_0;
    uint yStride2_0;
    uint yExtent3_0;
    uint yStride3_0;
};

struct KernelContext_0
{
    UnaryParams_0 constant* p_0;
    uint device* errors_2;
    float device* y_0;
    float device* x_6;
};

[[kernel]] void ew_unary_exact(uint3 group_2 [[threadgroup_position_in_grid]], uint3 local_1 [[thread_position_in_threadgroup]], UnaryParams_0 constant* p_1 [[buffer(3)]], uint device* errors_3 [[buffer(2)]], float device* y_1 [[buffer(1)]], float device* x_7 [[buffer(0)]])
{
    thread KernelContext_0 kernelContext_0;
    (&kernelContext_0)->p_0 = p_1;
    (&kernelContext_0)->errors_2 = errors_3;
    (&kernelContext_0)->y_0 = y_1;
    (&kernelContext_0)->x_6 = x_7;
    uint i_3 = dg_linear_thread_0(group_2, local_1, p_1->gridX_2, 256U);
    if(i_3 >= (p_1->count_0))
    {
        return;
    }
    DgView_0 yv_0 = dg_view_0((&kernelContext_0)->p_0->yOffset_0, uint4((&kernelContext_0)->p_0->yExtent0_0, (&kernelContext_0)->p_0->yExtent1_0, (&kernelContext_0)->p_0->yExtent2_0, (&kernelContext_0)->p_0->yExtent3_0), uint4((&kernelContext_0)->p_0->yStride0_0, (&kernelContext_0)->p_0->yStride1_0, (&kernelContext_0)->p_0->yStride2_0, (&kernelContext_0)->p_0->yStride3_0));
    thread DgView_0 _S22 = yv_0;
    uint4 _S23 = dg_coords_0(&_S22, i_3);
    thread DgView_0 _S24 = dg_view_0((&kernelContext_0)->p_0->xOffset_0, uint4((&kernelContext_0)->p_0->xExtent0_0, (&kernelContext_0)->p_0->xExtent1_0, (&kernelContext_0)->p_0->xExtent2_0, (&kernelContext_0)->p_0->xExtent3_0), uint4((&kernelContext_0)->p_0->xStride0_0, (&kernelContext_0)->p_0->xStride1_0, (&kernelContext_0)->p_0->xStride2_0, (&kernelContext_0)->p_0->xStride3_0));
    uint _S25 = dg_at_broadcast_0(&_S24, _S23);
    thread DgView_0 _S26 = yv_0;
    uint _S27 = dg_at_0(&_S26, _S23);
    bool _S28 = dg_in_range_0((&kernelContext_0)->errors_2, _S25, (&kernelContext_0)->p_0->xLength_0, i_3);
    bool _S29;
    if(!_S28)
    {
        _S29 = true;
    }
    else
    {
        bool _S30 = dg_in_range_0((&kernelContext_0)->errors_2, _S27, (&kernelContext_0)->p_0->yLength_0, i_3);
        _S29 = !_S30;
    }
    if(_S29)
    {
        return;
    }
    float device* _S31 = (&kernelContext_0)->y_0+_S27;
    float _S32;
    if(IN_PLACE_0 != 0U)
    {
        _S32 = *((&kernelContext_0)->y_0+_S27);
    }
    else
    {
        _S32 = *((&kernelContext_0)->x_6+_S25);
    }
    *_S31 = unary_0(_S32);
    return;
}

