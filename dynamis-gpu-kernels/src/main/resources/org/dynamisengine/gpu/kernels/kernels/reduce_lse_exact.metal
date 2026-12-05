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

uint3 dg_row_0(const DgView_0 thread* v_1, uint row_0)
{
    thread uint3 i_0;
    uint4 _S1 = v_1->extent_0;
    uint _S2 = v_1->extent_0.z;
    uint _S3 = row_0 % _S2;
    i_0.z = _S3;
    uint _S4 = row_0 / _S2;
    uint _S5 = _S1.y;
    uint _S6 = _S4 % _S5;
    i_0.y = _S6;
    uint _S7 = _S4 / _S5;
    i_0.x = _S7;
    return i_0;
}

float dg_negative_infinity_0()
{
    return (as_type<float>((4286578688U)));
}

uint dg_at_0(const DgView_0 thread* v_2, uint4 i_1)
{
    return v_2->offset_0 + i_1.x * v_2->stride_0.x + i_1.y * v_2->stride_0.y + i_1.z * v_2->stride_0.z + i_1.w * v_2->stride_0.w;
}

void dg_report_error_0(uint device* errors_0, uint code_0, uint index_0)
{
    uint _S8 = atomic_fetch_or_explicit(((atomic_uint device*)(errors_0+int(0))), code_0, memory_order_relaxed);
    uint _S9 = atomic_fetch_max_explicit(((atomic_uint device*)(errors_0+int(1))), ~index_0, memory_order_relaxed);
    uint _S10 = atomic_fetch_add_explicit(((atomic_uint device*)(errors_0+int(2))), 1U, memory_order_relaxed);
    return;
}

bool dg_in_range_0(uint device* errors_1, uint index_1, uint length_0, uint at_0)
{
    bool _S11;
    if(!DG_DEBUG_0)
    {
        _S11 = true;
    }
    else
    {
        _S11 = index_1 < length_0;
    }
    if(_S11)
    {
        return true;
    }
    dg_report_error_0(errors_1, 1U, at_0);
    return false;
}

float jmax_0(float a_0, float b_0)
{
    if(a_0 != a_0)
    {
        return a_0;
    }
    bool _S12;
    if(a_0 == 0.0)
    {
        _S12 = b_0 == 0.0;
    }
    else
    {
        _S12 = false;
    }
    if(_S12)
    {
        _S12 = (as_type<uint>((a_0))) == 2147483648U;
    }
    else
    {
        _S12 = false;
    }
    if(_S12)
    {
        return b_0;
    }
    float _S13;
    if(a_0 >= b_0)
    {
        _S13 = a_0;
    }
    else
    {
        _S13 = b_0;
    }
    return _S13;
}

bool dg_is_nan_0(float x_0)
{
    uint _S14 = (as_type<uint>((x_0)));
    bool _S15;
    if((_S14 & 2139095040U) == 2139095040U)
    {
        _S15 = (_S14 & 8388607U) != 0U;
    }
    else
    {
        _S15 = false;
    }
    return _S15;
}

float jmin_0(float a_1, float b_1)
{
    if(a_1 != a_1)
    {
        return a_1;
    }
    bool _S16;
    if(a_1 == 0.0)
    {
        _S16 = b_1 == 0.0;
    }
    else
    {
        _S16 = false;
    }
    if(_S16)
    {
        _S16 = (as_type<uint>((b_1))) == 2147483648U;
    }
    else
    {
        _S16 = false;
    }
    if(_S16)
    {
        return b_1;
    }
    float _S17;
    if(a_1 <= b_1)
    {
        _S17 = a_1;
    }
    else
    {
        _S17 = b_1;
    }
    return _S17;
}

float reproducibleExp_0(float x_1)
{
    float c_0 = jmin_0(jmax_0(x_1, -104.0), 89.0);
    float kf_0 = c_0 * 1.4426950216293335 + 1.2582912e+07 - 1.2582912e+07;
    float r_0 = fma(kf_0, 0.00021219444170129, fma(kf_0, -0.693359375, c_0));
    int k_0 = int(kf_0);
    int k1_0 = k_0 >> 1U;
    return (fma(fma(fma(fma(fma(fma(0.0001984127011383, r_0, 0.00138888892251998), r_0, 0.00833333376795053), r_0, 0.0416666679084301), r_0, 0.1666666716337204), r_0, 0.5), r_0 * r_0, r_0) + 1.0) * (as_type<float>((uint((k1_0 + int(127)) << 23U)))) * (as_type<float>((uint((k_0 - k1_0 + int(127)) << 23U))));
}

float expShifted_0(float xv_0, float m_0)
{
    float a_2 = jmax_0(xv_0, m_0 - 9.99999968028569247e+37);
    float s_0 = a_2 - m_0;
    float bv_0 = s_0 - a_2;
    float e_0 = reproducibleExp_0(s_0);
    return fma(e_0, a_2 - (s_0 - bv_0) + (- bv_0 - m_0), e_0);
}

float combineLanes_0(float a0_0, float a1_0, float a2_0, float a3_0, float a4_0, float a5_0, float a6_0, float a7_0)
{
    return a0_0 + a4_0 + (a2_0 + a6_0) + (a1_0 + a5_0 + (a3_0 + a7_0));
}

struct BlockSums_0
{
    uint next_0;
};

struct Params_0
{
    uint rows_0;
    uint gridX_1;
    uint xLength_0;
    uint yLength_0;
    uint chunks_0;
    uint chunkLen_0;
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
    Params_0 constant* p_0;
    uint device* errors_2;
    float device* x_2;
    float device* y_0;
    float device* partial_0;
    array<float, int(256)> threadgroup* lanes_0;
    float threadgroup* rowMax_0;
};

float BlockSums_nextBlock_0(BlockSums_0 thread* this_0, KernelContext_0 thread* kernelContext_0)
{
    uint _S18 = this_0->next_0;
    this_0->next_0 = this_0->next_0 + 1U;
    return *(kernelContext_0->partial_0+_S18);
}

float pairwiseBlocks_0(BlockSums_0 thread* source_0, uint blocks_0, KernelContext_0 thread* kernelContext_1)
{
    thread array<uint, int(26)> count_0;
    count_0[int(0)] = blocks_0;
    thread array<uint, int(26)> state_0;
    state_0[int(0)] = 0U;
    thread array<float, int(26)> left_0;
    left_0[int(0)] = 0.0;
    float ret_0 = 0.0;
    int sp_0 = int(1);
    for(;;)
    {
        if(sp_0 > int(0))
        {
        }
        else
        {
            break;
        }
        int top_0 = sp_0 - int(1);
        float ret_1;
        int sp_1;
        if((count_0[top_0]) == 1U)
        {
            float _S19 = BlockSums_nextBlock_0(source_0, kernelContext_1);
            ret_1 = _S19;
            sp_1 = top_0;
        }
        else
        {
            if((state_0[top_0]) == 0U)
            {
                state_0[top_0] = 1U;
                count_0[sp_0] = (count_0[top_0] + 1U) / 2U;
                state_0[sp_0] = 0U;
                int _S20 = sp_0 + int(1);
                ret_1 = ret_0;
                sp_1 = _S20;
            }
            else
            {
                if((state_0[top_0]) == 1U)
                {
                    left_0[top_0] = ret_0;
                    state_0[top_0] = 2U;
                    count_0[sp_0] = count_0[top_0] / 2U;
                    state_0[sp_0] = 0U;
                    int _S21 = sp_0 + int(1);
                    ret_1 = ret_0;
                    sp_1 = _S21;
                }
                else
                {
                    ret_1 = left_0[top_0] + ret_0;
                    sp_1 = top_0;
                }
            }
        }
        ret_0 = ret_1;
        sp_0 = sp_1;
    }
    return ret_0;
}

float logReduced_0(float f_0, int e_1)
{
    float s_1 = f_0 / (2.0 + f_0);
    float z_0 = s_1 * s_1;
    float ef_0 = float(e_1);
    return fma(ef_0, 0.693359375, fma(ef_0, -0.00021219444170129, 2.0 * fma(s_1, z_0 * fma(fma(fma(0.1111111119389534, z_0, 0.1428571492433548), z_0, 0.20000000298023224), z_0, 0.3333333432674408), s_1)));
}

float reproducibleLog_0(float x_3)
{
    bool _S22;
    if(!(x_3 > 0.0))
    {
        _S22 = true;
    }
    else
    {
        _S22 = x_3 == (as_type<float>((2139095040U)));
    }
    float m_1;
    if(_S22)
    {
        if(x_3 == 0.0)
        {
            m_1 = (as_type<float>((4286578688U)));
        }
        else
        {
            if(x_3 == (as_type<float>((2139095040U))))
            {
                m_1 = x_3;
            }
            else
            {
                m_1 = (as_type<float>((2143289344U)));
            }
        }
        return m_1;
    }
    int sub_0;
    if(x_3 < (as_type<float>((8388608U))))
    {
        float _S23 = x_3 * 8.388608e+06;
        sub_0 = int(23);
        m_1 = _S23;
    }
    else
    {
        sub_0 = int(0);
        m_1 = x_3;
    }
    int bits_0 = (as_type<int>((m_1)));
    int e_2 = (bits_0 >> 23U) - int(127) - sub_0;
    float m_2 = (as_type<float>((uint((bits_0 & int(8388607)) | int(1065353216)))));
    int e_3;
    if(m_2 > 1.41421353816986084)
    {
        int e_4 = e_2 + int(1);
        m_1 = m_2 * 0.5;
        e_3 = e_4;
    }
    else
    {
        m_1 = m_2;
        e_3 = e_2;
    }
    return logReduced_0(m_1 - 1.0, e_3);
}

[[kernel]] void reduce_lse_exact(uint3 group_1 [[threadgroup_position_in_grid]], uint3 local_0 [[thread_position_in_threadgroup]], Params_0 constant* p_1 [[buffer(4)]], uint device* errors_3 [[buffer(2)]], float device* x_4 [[buffer(0)]], float device* y_1 [[buffer(1)]], float device* partial_1 [[buffer(3)]])
{
    thread KernelContext_0 kernelContext_2;
    (&kernelContext_2)->p_0 = p_1;
    (&kernelContext_2)->errors_2 = errors_3;
    (&kernelContext_2)->x_2 = x_4;
    (&kernelContext_2)->y_0 = y_1;
    (&kernelContext_2)->partial_0 = partial_1;
    threadgroup array<float, int(256)> lanes_1;
    (&kernelContext_2)->lanes_0 = &lanes_1;
    threadgroup float rowMax_1;
    (&kernelContext_2)->rowMax_0 = &rowMax_1;
    uint row_1 = dg_linear_group_0(group_1, p_1->gridX_1);
    if(row_1 >= (p_1->rows_0))
    {
        return;
    }
    float acc_0;
    DgView_0 xv_1 = dg_view_0((&kernelContext_2)->p_0->xOffset_0, uint4((&kernelContext_2)->p_0->xExtent0_0, (&kernelContext_2)->p_0->xExtent1_0, (&kernelContext_2)->p_0->xExtent2_0, (&kernelContext_2)->p_0->xExtent3_0), uint4((&kernelContext_2)->p_0->xStride0_0, (&kernelContext_2)->p_0->xStride1_0, (&kernelContext_2)->p_0->xStride2_0, (&kernelContext_2)->p_0->xStride3_0));
    thread DgView_0 _S24 = xv_1;
    uint3 _S25 = dg_row_0(&_S24, row_1);
    uint n_0 = xv_1.extent_0.w;
    uint t_0 = local_0.x;
    float _S26 = dg_negative_infinity_0();
    uint i_2 = t_0;
    float maximum_0 = _S26;
    for(;;)
    {
        if(i_2 < n_0)
        {
        }
        else
        {
            break;
        }
        uint4 _S27 = uint4(_S25, i_2);
        thread DgView_0 _S28 = xv_1;
        uint _S29 = dg_at_0(&_S28, _S27);
        bool _S30 = dg_in_range_0((&kernelContext_2)->errors_2, _S29, (&kernelContext_2)->p_0->xLength_0, row_1);
        if(_S30)
        {
            acc_0 = jmax_0(maximum_0, *((&kernelContext_2)->x_2+_S29));
        }
        else
        {
            acc_0 = maximum_0;
        }
        if((n_0 - i_2) <= 256U)
        {
            maximum_0 = acc_0;
            break;
        }
        i_2 = i_2 + 256U;
        maximum_0 = acc_0;
    }
    (*(&kernelContext_2)->lanes_0)[t_0] = maximum_0;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(t_0 < 128U)
    {
        (*(&kernelContext_2)->lanes_0)[t_0] = jmax_0((*(&kernelContext_2)->lanes_0)[t_0], (*(&kernelContext_2)->lanes_0)[t_0 + 128U]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(t_0 < 64U)
    {
        (*(&kernelContext_2)->lanes_0)[t_0] = jmax_0((*(&kernelContext_2)->lanes_0)[t_0], (*(&kernelContext_2)->lanes_0)[t_0 + 64U]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(t_0 < 32U)
    {
        (*(&kernelContext_2)->lanes_0)[t_0] = jmax_0((*(&kernelContext_2)->lanes_0)[t_0], (*(&kernelContext_2)->lanes_0)[t_0 + 32U]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(t_0 < 16U)
    {
        (*(&kernelContext_2)->lanes_0)[t_0] = jmax_0((*(&kernelContext_2)->lanes_0)[t_0], (*(&kernelContext_2)->lanes_0)[t_0 + 16U]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(t_0 < 8U)
    {
        (*(&kernelContext_2)->lanes_0)[t_0] = jmax_0((*(&kernelContext_2)->lanes_0)[t_0], (*(&kernelContext_2)->lanes_0)[t_0 + 8U]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(t_0 < 4U)
    {
        (*(&kernelContext_2)->lanes_0)[t_0] = jmax_0((*(&kernelContext_2)->lanes_0)[t_0], (*(&kernelContext_2)->lanes_0)[t_0 + 4U]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(t_0 < 2U)
    {
        (*(&kernelContext_2)->lanes_0)[t_0] = jmax_0((*(&kernelContext_2)->lanes_0)[t_0], (*(&kernelContext_2)->lanes_0)[t_0 + 2U]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(t_0 < 1U)
    {
        (*(&kernelContext_2)->lanes_0)[t_0] = jmax_0((*(&kernelContext_2)->lanes_0)[t_0], (*(&kernelContext_2)->lanes_0)[t_0 + 1U]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    bool _S31 = t_0 == 0U;
    if(_S31)
    {
        *(&kernelContext_2)->rowMax_0 = (*(&kernelContext_2)->lanes_0)[int(0)];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float maximum_1 = *(&kernelContext_2)->rowMax_0;
    uint4 _S32 = uint4(_S25, 0U);
    thread DgView_0 _S33 = dg_view_0((&kernelContext_2)->p_0->yOffset_0, uint4((&kernelContext_2)->p_0->yExtent0_0, (&kernelContext_2)->p_0->yExtent1_0, (&kernelContext_2)->p_0->yExtent2_0, (&kernelContext_2)->p_0->yExtent3_0), uint4((&kernelContext_2)->p_0->yStride0_0, (&kernelContext_2)->p_0->yStride1_0, (&kernelContext_2)->p_0->yStride2_0, (&kernelContext_2)->p_0->yStride3_0));
    uint _S34 = dg_at_0(&_S33, _S32);
    bool _S35;
    if(isinf(maximum_1))
    {
        _S35 = true;
    }
    else
    {
        _S35 = dg_is_nan_0(maximum_1);
    }
    if(_S35)
    {
        if(_S31)
        {
            bool _S36 = dg_in_range_0((&kernelContext_2)->errors_2, _S34, (&kernelContext_2)->p_0->yLength_0, row_1);
            _S35 = _S36;
        }
        else
        {
            _S35 = false;
        }
        if(_S35)
        {
            *((&kernelContext_2)->y_0+_S34) = maximum_1;
        }
        return;
    }
    uint blocks_1 = (n_0 - 1U) / 256U + 1U;
    uint _S37 = t_0 % 8U;
    uint first_0 = 0U;
    for(;;)
    {
        if(first_0 < blocks_1)
        {
        }
        else
        {
            break;
        }
        uint block_0 = first_0 + t_0 / 8U;
        bool _S38 = block_0 < blocks_1;
        if(_S38)
        {
            uint base_0 = block_0 * 256U;
            uint _S39 = min(256U, n_0 - base_0);
            uint j_0 = _S37;
            acc_0 = 0.0;
            for(;;)
            {
                if(j_0 < _S39)
                {
                }
                else
                {
                    break;
                }
                uint4 _S40 = uint4(_S25, base_0 + j_0);
                thread DgView_0 _S41 = xv_1;
                uint _S42 = dg_at_0(&_S41, _S40);
                bool _S43 = dg_in_range_0((&kernelContext_2)->errors_2, _S42, (&kernelContext_2)->p_0->xLength_0, row_1);
                if(_S43)
                {
                    acc_0 = acc_0 + expShifted_0(*((&kernelContext_2)->x_2+_S42), maximum_1);
                }
                j_0 = j_0 + 8U;
            }
        }
        else
        {
            acc_0 = 0.0;
        }
        (*(&kernelContext_2)->lanes_0)[t_0] = acc_0;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if(_S37 == 0U)
        {
            _S35 = _S38;
        }
        else
        {
            _S35 = false;
        }
        if(_S35)
        {
            *((&kernelContext_2)->partial_0+(row_1 * blocks_1 + block_0)) = combineLanes_0((*(&kernelContext_2)->lanes_0)[t_0], (*(&kernelContext_2)->lanes_0)[t_0 + 1U], (*(&kernelContext_2)->lanes_0)[t_0 + 2U], (*(&kernelContext_2)->lanes_0)[t_0 + 3U], (*(&kernelContext_2)->lanes_0)[t_0 + 4U], (*(&kernelContext_2)->lanes_0)[t_0 + 5U], (*(&kernelContext_2)->lanes_0)[t_0 + 6U], (*(&kernelContext_2)->lanes_0)[t_0 + 7U]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        first_0 = first_0 + 32U;
    }
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup | mem_flags::mem_texture | mem_flags::mem_threadgroup_imageblock);
    if(_S31)
    {
        bool _S44 = dg_in_range_0((&kernelContext_2)->errors_2, _S34, (&kernelContext_2)->p_0->yLength_0, row_1);
        _S35 = _S44;
    }
    else
    {
        _S35 = false;
    }
    if(_S35)
    {
        thread BlockSums_0 source_1;
        (&source_1)->next_0 = row_1 * blocks_1;
        float device* _S45 = (&kernelContext_2)->y_0+_S34;
        float _S46 = pairwiseBlocks_0(&source_1, blocks_1, &kernelContext_2);
        *_S45 = maximum_1 + reproducibleLog_0(_S46);
    }
    return;
}

