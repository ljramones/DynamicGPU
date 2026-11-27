#pragma METAL fp math_mode(safe)
#pragma METAL fp contract(off)
#include <metal_stdlib>
#include <metal_math>
#include <metal_texture>
using namespace metal;
constant uint fc_QFORMAT_0 [[function_constant(1)]];
constant uint QFORMAT_0 = is_function_constant_defined(fc_QFORMAT_0) ? fc_QFORMAT_0 : 0U;
struct GemmProblem_0
{
    uint m_0;
    uint n_0;
    uint k_0;
    uint lda_0;
    uint ldb_0;
    uint ldc_0;
    uint baseA_0;
    uint baseB_0;
    uint baseC_0;
    uint baseBias_0;
};

struct GemmParams_0
{
    uint m_1;
    uint n_1;
    uint k_1;
    uint lda_1;
    uint ldb_1;
    uint ldc_1;
    float alpha_0;
    float beta_0;
    uint transB_0;
    uint strideA_0;
    uint strideB_0;
    uint strideC_0;
    uint transA_0;
    uint bias_0;
    uint act_0;
    uint gated_0;
    uint residual_0;
    uint qparams_0;
    uint qhigh_0;
};

struct KernelContext_0
{
    GemmParams_0 constant* p_0;
    uint device* a_0;
    uint device* b_0;
    half device* c_0;
    half device* epBias_0;
    half device* epGate_0;
    half device* epResidual_0;
    array<float, int(128)> threadgroup* sharedUnitSums_0;
    array<array<float, int(256)>, int(2)> threadgroup* red_0;
};

GemmProblem_0 gemmBatchProblem_0(uint z_0, KernelContext_0 thread* kernelContext_0)
{
    thread GemmProblem_0 q_0;
    (&q_0)->m_0 = kernelContext_0->p_0->m_1;
    (&q_0)->n_0 = kernelContext_0->p_0->n_1;
    (&q_0)->k_0 = kernelContext_0->p_0->k_1;
    (&q_0)->lda_0 = kernelContext_0->p_0->lda_1;
    (&q_0)->ldb_0 = kernelContext_0->p_0->ldb_1;
    (&q_0)->ldc_0 = kernelContext_0->p_0->ldc_1;
    (&q_0)->baseA_0 = z_0 * kernelContext_0->p_0->strideA_0;
    (&q_0)->baseB_0 = z_0 * kernelContext_0->p_0->strideB_0;
    (&q_0)->baseC_0 = z_0 * kernelContext_0->p_0->strideC_0;
    (&q_0)->baseBias_0 = 0U;
    return q_0;
}

float aLo_0(uint w_0)
{
    return (as_type<half>((ushort)((w_0 & 65535U))));
}

float aHi_0(uint w_1)
{
    return (as_type<half>((ushort)((w_1 >> 16U))));
}

float elemA_0(uint e_0, KernelContext_0 thread* kernelContext_1)
{
    uint w_2 = *(kernelContext_1->a_0+(e_0 >> 1U));
    float _S1;
    if((e_0 & 1U) != 0U)
    {
        _S1 = aHi_0(w_2);
    }
    else
    {
        _S1 = aLo_0(w_2);
    }
    return _S1;
}

void load8A_0(uint e_1, array<float, int(8)> thread* v_0, KernelContext_0 thread* kernelContext_2)
{
    if((e_1 & 1U) == 0U)
    {
        uint _S2 = e_1 >> 1U;
        uint device* _S3 = kernelContext_2->a_0+_S2;
        uint w_3 = *_S3;
        (*v_0)[0U] = aLo_0(*_S3);
        (*v_0)[1U] = aHi_0(w_3);
        uint device* _S4 = kernelContext_2->a_0+(_S2 + 1U);
        uint w_4 = *_S4;
        (*v_0)[2U] = aLo_0(*_S4);
        (*v_0)[3U] = aHi_0(w_4);
        uint device* _S5 = kernelContext_2->a_0+(_S2 + 2U);
        uint w_5 = *_S5;
        (*v_0)[4U] = aLo_0(*_S5);
        (*v_0)[5U] = aHi_0(w_5);
        uint device* _S6 = kernelContext_2->a_0+(_S2 + 3U);
        uint w_6 = *_S6;
        (*v_0)[6U] = aLo_0(*_S6);
        (*v_0)[7U] = aHi_0(w_6);
    }
    else
    {
        float _S7 = elemA_0(e_1, kernelContext_2);
        (*v_0)[0U] = _S7;
        float _S8 = elemA_0(e_1 + 1U, kernelContext_2);
        (*v_0)[1U] = _S8;
        float _S9 = elemA_0(e_1 + 2U, kernelContext_2);
        (*v_0)[2U] = _S9;
        float _S10 = elemA_0(e_1 + 3U, kernelContext_2);
        (*v_0)[3U] = _S10;
        float _S11 = elemA_0(e_1 + 4U, kernelContext_2);
        (*v_0)[4U] = _S11;
        float _S12 = elemA_0(e_1 + 5U, kernelContext_2);
        (*v_0)[5U] = _S12;
        float _S13 = elemA_0(e_1 + 6U, kernelContext_2);
        (*v_0)[6U] = _S13;
        float _S14 = elemA_0(e_1 + 7U, kernelContext_2);
        (*v_0)[7U] = _S14;
    }
    return;
}

constant uint fc_QROWS_0 [[function_constant(3)]];
constant uint QROWS_0 = is_function_constant_defined(fc_QROWS_0) ? fc_QROWS_0 : 16U;
constant uint fc_QBLOCK_0 [[function_constant(2)]];
constant uint QBLOCK_0 = is_function_constant_defined(fc_QBLOCK_0) ? fc_QBLOCK_0 : 32U;
uint qWord_0(uint w_7, KernelContext_0 thread* kernelContext_3)
{
    return *(kernelContext_3->b_0+w_7);
}

float qF16ToF32_0(uint h_0)
{
    return (as_type<half>((ushort)((h_0 & 65535U))));
}

float2 kScale6Pair_0(uint qparams_1, uint r_0, uint col_0, uint cols_0, KernelContext_0 thread* kernelContext_4)
{
    uint base_0 = qparams_1 + (r_0 * (cols_0 / 256U) + col_0 / 256U) * 5U;
    uint _S15 = qWord_0(base_0, kernelContext_4);
    float d_0 = qF16ToF32_0(_S15);
    uint j_0 = col_0 % 256U / 16U;
    uint _S16 = qWord_0(base_0 + 1U + j_0 / 4U, kernelContext_4);
    uint w_8 = _S16 >> (8U * (j_0 % 4U));
    int s0_0 = int(w_8 & 255U);
    int s1_0 = int((w_8 >> 8U) & 255U);
    int s0_1;
    if(s0_0 >= int(128))
    {
        s0_1 = s0_0 - int(256);
    }
    else
    {
        s0_1 = s0_0;
    }
    int s1_1;
    if(s1_0 >= int(128))
    {
        s1_1 = s1_0 - int(256);
    }
    else
    {
        s1_1 = s1_0;
    }
    return float2(d_0 * float(s0_1), d_0 * float(s1_1));
}

uint qByte_0(uint at_0, KernelContext_0 thread* kernelContext_5)
{
    uint _S17 = qWord_0(at_0 >> 2U, kernelContext_5);
    return (_S17 >> (8U * (at_0 & 3U))) & 255U;
}

float2 kScale_0(uint format_0, uint qparams_2, uint r_1, uint col_1, uint cols_1, KernelContext_0 thread* kernelContext_6)
{
    uint sb_0 = r_1 * (cols_1 / 256U) + col_1 / 256U;
    bool _S18 = format_0 == 5U;
    uint sc_0;
    if(_S18)
    {
        sc_0 = 5U;
    }
    else
    {
        sc_0 = 4U;
    }
    uint base_1 = qparams_2 + sb_0 * sc_0;
    uint _S19 = qWord_0(base_1, kernelContext_6);
    float d_1 = qF16ToF32_0(_S19);
    uint at_1 = 4U * (base_1 + 1U);
    if(_S18)
    {
        uint _S20 = qByte_0(at_1 + col_1 % 256U / 16U, kernelContext_6);
        int sc_1 = int(_S20);
        int sc_2;
        if(sc_1 >= int(128))
        {
            sc_2 = sc_1 - int(256);
        }
        else
        {
            sc_2 = sc_1;
        }
        return float2(d_1 * float(sc_2), 0.0);
    }
    uint j_1 = col_1 % 256U / 32U;
    uint _S21 = at_1 + j_1;
    uint _S22 = qByte_0(_S21, kernelContext_6);
    uint _S23 = qByte_0(_S21 + 4U, kernelContext_6);
    uint _S24 = qByte_0(at_1 + (j_1 ^ 4U), kernelContext_6);
    bool low_0 = j_1 < 4U;
    if(low_0)
    {
        sc_0 = _S22 & 63U;
    }
    else
    {
        sc_0 = (_S23 & 15U) | ((_S24 >> 6U) << 4U);
    }
    uint mn_0;
    if(low_0)
    {
        mn_0 = _S23 & 63U;
    }
    else
    {
        mn_0 = (_S23 >> 4U) | ((_S22 >> 6U) << 4U);
    }
    return float2(d_1 * float(sc_0), qF16ToF32_0(_S19 >> 16U) * float(mn_0));
}

uint qParamHalf_0(uint format_1, uint b_1, uint t_0)
{
    uint _S25;
    if(format_1 == 2U)
    {
        _S25 = 2U * b_1 + t_0;
    }
    else
    {
        _S25 = b_1;
    }
    return _S25;
}

uint wordB_0(uint w_9, KernelContext_0 thread* kernelContext_7)
{
    return *(kernelContext_7->b_0+w_9);
}

float blockParameter_0(uint r_2, uint bl_0, uint t_1, KernelContext_0 thread* kernelContext_8)
{
    uint h_1 = qParamHalf_0(QFORMAT_0, r_2 * (kernelContext_8->p_0->k_1 / QBLOCK_0) + bl_0, t_1);
    uint _S26 = wordB_0(kernelContext_8->p_0->qparams_0 + (h_1 >> 1U), kernelContext_8);
    return qF16ToF32_0(_S26 >> (16U * (h_1 & 1U)));
}

float2 unitScale_0(uint r_3, uint u_0, KernelContext_0 thread* kernelContext_9)
{
    uint _S27;
    if(QFORMAT_0 == 5U)
    {
        uint _S28 = kernelContext_9->p_0->qparams_0;
        if(QFORMAT_0 >= 3U)
        {
            _S27 = 32U;
        }
        else
        {
            _S27 = QBLOCK_0;
        }
        float2 _S29 = kScale6Pair_0(_S28, r_3, u_0 * _S27, kernelContext_9->p_0->k_1, kernelContext_9);
        return _S29;
    }
    if(QFORMAT_0 >= 3U)
    {
        uint _S30 = kernelContext_9->p_0->qparams_0;
        if(QFORMAT_0 >= 3U)
        {
            _S27 = 32U;
        }
        else
        {
            _S27 = QBLOCK_0;
        }
        float2 _S31 = kScale_0(QFORMAT_0, _S30, r_3, u_0 * _S27, kernelContext_9->p_0->k_1, kernelContext_9);
        return _S31;
    }
    float _S32 = blockParameter_0(r_3, u_0, 0U, kernelContext_9);
    float _S33;
    if(QFORMAT_0 == 2U)
    {
        float _S34 = blockParameter_0(r_3, u_0, 1U, kernelContext_9);
        _S33 = _S34;
    }
    else
    {
        _S33 = 0.0;
    }
    return float2(_S32, _S33);
}

uint kHigh8_0(uint format_2, uint qhigh_1, uint e_2, KernelContext_0 thread* kernelContext_10)
{
    if(format_2 == 4U)
    {
        uint _S35 = qWord_0(qhigh_1 + (e_2 >> 5U), kernelContext_10);
        return _S35 >> (e_2 & 31U);
    }
    uint _S36 = qWord_0(qhigh_1 + (e_2 >> 4U), kernelContext_10);
    return _S36 >> (2U * (e_2 & 15U));
}

int kCode_0(uint format_3, uint u_1, uint h_2)
{
    if(format_3 == 3U)
    {
        return int(u_1);
    }
    if(format_3 == 4U)
    {
        return int(u_1 | ((h_2 & 1U) << 4U));
    }
    return int(u_1 | ((h_2 & 3U) << 4U)) - int(32);
}

int qCode_0(uint format_4, uint word_0, uint col_2)
{
    int _S37;
    if(format_4 == 0U)
    {
        uint b_2 = (word_0 >> (8U * (col_2 & 3U))) & 255U;
        int _S38 = int(b_2);
        if(b_2 >= 128U)
        {
            _S37 = int(256);
        }
        else
        {
            _S37 = int(0);
        }
        return _S38 - _S37;
    }
    int u_2 = int((word_0 >> (4U * (col_2 & 7U))) & 15U);
    if(format_4 == 1U)
    {
        _S37 = u_2 - int(8);
    }
    else
    {
        _S37 = u_2;
    }
    return _S37;
}

void load8Codes_0(uint r_4, uint c0_0, array<float, int(8)> thread* q_1, KernelContext_0 thread* kernelContext_11)
{
    if(QFORMAT_0 >= 3U)
    {
        uint _S39 = wordB_0((r_4 * kernelContext_11->p_0->k_1 + c0_0) >> 3U, kernelContext_11);
        uint _S40;
        if(QFORMAT_0 == 3U)
        {
            _S40 = 0U;
        }
        else
        {
            uint _S41 = kHigh8_0(QFORMAT_0, kernelContext_11->p_0->qhigh_0, r_4 * kernelContext_11->p_0->k_1 + c0_0, kernelContext_11);
            _S40 = _S41;
        }
        uint _S42;
        if(QFORMAT_0 == 4U)
        {
            _S42 = 1U;
        }
        else
        {
            _S42 = 2U;
        }
        (*q_1)[0U] = float(kCode_0(QFORMAT_0, (_S39 >> 0U) & 15U, _S40 >> 0U));
        (*q_1)[1U] = float(kCode_0(QFORMAT_0, (_S39 >> 4U) & 15U, _S40 >> _S42));
        (*q_1)[2U] = float(kCode_0(QFORMAT_0, (_S39 >> 8U) & 15U, _S40 >> (_S42 * 2U)));
        (*q_1)[3U] = float(kCode_0(QFORMAT_0, (_S39 >> 12U) & 15U, _S40 >> (_S42 * 3U)));
        (*q_1)[4U] = float(kCode_0(QFORMAT_0, (_S39 >> 16U) & 15U, _S40 >> (_S42 * 4U)));
        (*q_1)[5U] = float(kCode_0(QFORMAT_0, (_S39 >> 20U) & 15U, _S40 >> (_S42 * 5U)));
        (*q_1)[6U] = float(kCode_0(QFORMAT_0, (_S39 >> 24U) & 15U, _S40 >> (_S42 * 6U)));
        (*q_1)[7U] = float(kCode_0(QFORMAT_0, (_S39 >> 28U) & 15U, _S40 >> (_S42 * 7U)));
    }
    else
    {
        if(QFORMAT_0 == 0U)
        {
            uint w_10 = (r_4 * kernelContext_11->p_0->k_1 + c0_0) >> 2U;
            uint _S43 = wordB_0(w_10, kernelContext_11);
            uint _S44 = wordB_0(w_10 + 1U, kernelContext_11);
            (*q_1)[0U] = float(qCode_0(QFORMAT_0, _S43, 0U));
            (*q_1)[4U] = float(qCode_0(QFORMAT_0, _S44, 0U));
            (*q_1)[1U] = float(qCode_0(QFORMAT_0, _S43, 1U));
            (*q_1)[5U] = float(qCode_0(QFORMAT_0, _S44, 1U));
            (*q_1)[2U] = float(qCode_0(QFORMAT_0, _S43, 2U));
            (*q_1)[6U] = float(qCode_0(QFORMAT_0, _S44, 2U));
            (*q_1)[3U] = float(qCode_0(QFORMAT_0, _S43, 3U));
            (*q_1)[7U] = float(qCode_0(QFORMAT_0, _S44, 3U));
        }
        else
        {
            uint _S45 = wordB_0((r_4 * kernelContext_11->p_0->k_1 + c0_0) >> 3U, kernelContext_11);
            (*q_1)[0U] = float(qCode_0(QFORMAT_0, _S45, 0U));
            (*q_1)[1U] = float(qCode_0(QFORMAT_0, _S45, 1U));
            (*q_1)[2U] = float(qCode_0(QFORMAT_0, _S45, 2U));
            (*q_1)[3U] = float(qCode_0(QFORMAT_0, _S45, 3U));
            (*q_1)[4U] = float(qCode_0(QFORMAT_0, _S45, 4U));
            (*q_1)[5U] = float(qCode_0(QFORMAT_0, _S45, 5U));
            (*q_1)[6U] = float(qCode_0(QFORMAT_0, _S45, 6U));
            (*q_1)[7U] = float(qCode_0(QFORMAT_0, _S45, 7U));
        }
    }
    return;
}

float blockTerm_0(float s_0, float sumA_0, float d_2, float m_2)
{
    float t_2 = d_2 * s_0;
    float t_3;
    if(QFORMAT_0 == 2U)
    {
        t_3 = t_2 + m_2 * sumA_0;
    }
    else
    {
        bool _S46;
        if(QFORMAT_0 == 3U)
        {
            _S46 = true;
        }
        else
        {
            _S46 = QFORMAT_0 == 4U;
        }
        if(_S46)
        {
            t_3 = t_2 - m_2 * sumA_0;
        }
        else
        {
            t_3 = t_2;
        }
    }
    return t_3;
}

float addTerms_0(float acc_0, float s_1, float s2_0, float sumA_1, float2 sc_3)
{
    if(QFORMAT_0 == 5U)
    {
        return acc_0 + blockTerm_0(s_1, 0.0, sc_3.x, 0.0) + blockTerm_0(s2_0, 0.0, sc_3.y, 0.0);
    }
    return acc_0 + blockTerm_0(s_1, sumA_1, sc_3.x, sc_3.y);
}

bool dg_is_nan_0(float x_0)
{
    uint _S47 = (as_type<uint>((x_0)));
    bool _S48;
    if((_S47 & 2139095040U) == 2139095040U)
    {
        _S48 = (_S47 & 8388607U) != 0U;
    }
    else
    {
        _S48 = false;
    }
    return _S48;
}

float dg_max_0(float a_1, float b_3)
{
    if(dg_is_nan_0(a_1))
    {
        return a_1;
    }
    if(dg_is_nan_0(b_3))
    {
        return b_3;
    }
    bool _S49;
    if(a_1 == 0.0)
    {
        _S49 = b_3 == 0.0;
    }
    else
    {
        _S49 = false;
    }
    if(_S49)
    {
        return (as_type<float>(((as_type<uint>((a_1))) & (as_type<uint>((b_3))))));
    }
    float _S50;
    if(a_1 > b_3)
    {
        _S50 = a_1;
    }
    else
    {
        _S50 = b_3;
    }
    return _S50;
}

float gemmEpilogue_0(float r_5, uint i_0, uint j_2, uint idx_0, uint biasBase_0, KernelContext_0 thread* kernelContext_12)
{
    float _S51;
    if((kernelContext_12->p_0->bias_0) == 1U)
    {
        _S51 = r_5 + float(*(kernelContext_12->epBias_0+(biasBase_0 + j_2)));
    }
    else
    {
        if((kernelContext_12->p_0->bias_0) == 2U)
        {
            _S51 = r_5 + float(*(kernelContext_12->epBias_0+(biasBase_0 + i_0)));
        }
        else
        {
            _S51 = r_5;
        }
    }
    if((kernelContext_12->p_0->act_0) == 1U)
    {
        _S51 = dg_max_0(_S51, 0.0);
    }
    else
    {
        if((kernelContext_12->p_0->act_0) == 2U)
        {
            _S51 = 0.5 * _S51 * (1.0 + (1.0 - 2.0 / (exp(2.0 * (0.79788458347320557 * (_S51 + 0.04471499845385551 * _S51 * _S51 * _S51))) + 1.0)));
        }
        else
        {
            if((kernelContext_12->p_0->act_0) == 3U)
            {
                _S51 = _S51 / (1.0 + exp(- _S51));
            }
        }
    }
    if((kernelContext_12->p_0->gated_0) != 0U)
    {
        _S51 = _S51 * float(*(kernelContext_12->epGate_0+idx_0));
    }
    if((kernelContext_12->p_0->residual_0) != 0U)
    {
        _S51 = _S51 + float(*(kernelContext_12->epResidual_0+idx_0));
    }
    return _S51;
}

void gemmStore_0(const GemmProblem_0 thread* q_2, uint i_1, uint j_3, float acc_1, KernelContext_0 thread* kernelContext_13)
{
    uint idx_1 = q_2->baseC_0 + i_1 * q_2->ldc_0 + j_3;
    float r_6;
    if((kernelContext_13->p_0->beta_0) == 0.0)
    {
        r_6 = kernelContext_13->p_0->alpha_0 * acc_1;
    }
    else
    {
        r_6 = kernelContext_13->p_0->alpha_0 * acc_1 + kernelContext_13->p_0->beta_0 * float(*(kernelContext_13->c_0+idx_1));
    }
    half device* _S52 = kernelContext_13->c_0+idx_1;
    float _S53 = gemmEpilogue_0(r_6, i_1, j_3, idx_1, q_2->baseBias_0, kernelContext_13);
    *_S52 = half(_S53);
    return;
}

[[kernel]] void gemm_q_skinny_q4k_shared_h(uint3 group_0 [[threadgroup_position_in_grid]], uint3 local_0 [[thread_position_in_threadgroup]], GemmParams_0 constant* p_1 [[buffer(6)]], uint device* a_2 [[buffer(0)]], uint device* b_4 [[buffer(1)]], half device* c_1 [[buffer(2)]], half device* epBias_1 [[buffer(3)]], half device* epGate_1 [[buffer(4)]], half device* epResidual_1 [[buffer(5)]])
{
    thread KernelContext_0 kernelContext_14;
    (&kernelContext_14)->p_0 = p_1;
    (&kernelContext_14)->a_0 = a_2;
    (&kernelContext_14)->b_0 = b_4;
    (&kernelContext_14)->c_0 = c_1;
    (&kernelContext_14)->epBias_0 = epBias_1;
    (&kernelContext_14)->epGate_0 = epGate_1;
    (&kernelContext_14)->epResidual_0 = epResidual_1;
    threadgroup array<float, int(128)> sharedUnitSums_1;
    (&kernelContext_14)->sharedUnitSums_0 = &sharedUnitSums_1;
    threadgroup array<array<float, int(256)>, int(2)> red_1;
    (&kernelContext_14)->red_0 = &red_1;
    uint lid_0 = local_0.x;
    GemmProblem_0 _S54 = gemmBatchProblem_0(group_0.z, &kernelContext_14);
    uint i_2;
    if(lid_0 < 128U)
    {
        i_2 = 0U;
        float sum_0 = 0.0;
        for(;;)
        {
            if(i_2 < 32U)
            {
            }
            else
            {
                break;
            }
            thread array<float, int(8)> av_0;
            load8A_0(_S54.baseA_0 + lid_0 * 32U + i_2, &av_0, &kernelContext_14);
            float sum_1 = sum_0 + av_0[0U] + av_0[1U] + av_0[2U] + av_0[3U] + av_0[4U] + av_0[5U] + av_0[6U] + av_0[7U];
            i_2 = i_2 + 8U;
            sum_0 = sum_1;
        }
        (*(&kernelContext_14)->sharedUnitSums_0)[lid_0] = sum_0;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint _S55 = min((&kernelContext_14)->p_0->m_1, QROWS_0);
    uint lane_0 = lid_0 % 32U;
    uint col0_0 = group_0.x * 16U + lid_0 / 32U * 2U;
    thread array<array<float, int(2)>, int(16)> acc_2;
    acc_2[0U][0U] = 0.0;
    acc_2[0U][1U] = 0.0;
    acc_2[1U][0U] = 0.0;
    acc_2[1U][1U] = 0.0;
    acc_2[2U][0U] = 0.0;
    acc_2[2U][1U] = 0.0;
    acc_2[3U][0U] = 0.0;
    acc_2[3U][1U] = 0.0;
    acc_2[4U][0U] = 0.0;
    acc_2[4U][1U] = 0.0;
    acc_2[5U][0U] = 0.0;
    acc_2[5U][1U] = 0.0;
    acc_2[6U][0U] = 0.0;
    acc_2[6U][1U] = 0.0;
    acc_2[7U][0U] = 0.0;
    acc_2[7U][1U] = 0.0;
    acc_2[8U][0U] = 0.0;
    acc_2[8U][1U] = 0.0;
    acc_2[9U][0U] = 0.0;
    acc_2[9U][1U] = 0.0;
    acc_2[10U][0U] = 0.0;
    acc_2[10U][1U] = 0.0;
    acc_2[11U][0U] = 0.0;
    acc_2[11U][1U] = 0.0;
    acc_2[12U][0U] = 0.0;
    acc_2[12U][1U] = 0.0;
    acc_2[13U][0U] = 0.0;
    acc_2[13U][1U] = 0.0;
    acc_2[14U][0U] = 0.0;
    acc_2[14U][1U] = 0.0;
    acc_2[15U][0U] = 0.0;
    acc_2[15U][1U] = 0.0;
    uint w_11;
    if(col0_0 < ((&kernelContext_14)->p_0->n_1))
    {
        uint _S56 = (&kernelContext_14)->p_0->k_1;
        bool _S57 = QFORMAT_0 >= 3U;
        if(_S57)
        {
            i_2 = 32U;
        }
        else
        {
            i_2 = QBLOCK_0;
        }
        uint _S58 = _S56 / i_2;
        thread array<uint, int(2)> rows_0;
        rows_0[0U] = min(col0_0, (&kernelContext_14)->p_0->n_1 - 1U);
        rows_0[1U] = min(col0_0 + 1U, (&kernelContext_14)->p_0->n_1 - 1U);
        i_2 = lane_0;
        for(;;)
        {
            if(i_2 < _S58)
            {
            }
            else
            {
                break;
            }
            thread array<float2, int(2)> sc_4;
            int _S59;
            int _S60;
            int _S61;
            int _S62;
            int _S63;
            int _S64;
            int _S65;
            int _S66;
            int _S67;
            int _S68;
            int _S69;
            int _S70;
            int _S71;
            int _S72;
            int _S73;
            int _S74;
            int _S75;
            int _S76;
            int _S77;
            int _S78;
            int _S79;
            int _S80;
            int _S81;
            int _S82;
            int _S83;
            int _S84;
            int _S85;
            int _S86;
            int _S87;
            int _S88;
            int _S89;
            int _S90;
            uint _S91;
            float2 _S92 = unitScale_0(rows_0[0U], i_2, &kernelContext_14);
            sc_4[0U] = _S92;
            float2 _S93 = unitScale_0(rows_0[1U], i_2, &kernelContext_14);
            sc_4[1U] = _S93;
            thread array<float, int(16)> sumA_2;
            sumA_2[0U] = 0.0;
            thread array<array<float, int(2)>, int(16)> s_2;
            s_2[0U][0U] = 0.0;
            thread array<array<float, int(2)>, int(16)> s2_1;
            s2_1[0U][0U] = 0.0;
            s_2[0U][1U] = 0.0;
            s2_1[0U][1U] = 0.0;
            sumA_2[1U] = 0.0;
            s_2[1U][0U] = 0.0;
            s2_1[1U][0U] = 0.0;
            s_2[1U][1U] = 0.0;
            s2_1[1U][1U] = 0.0;
            sumA_2[2U] = 0.0;
            s_2[2U][0U] = 0.0;
            s2_1[2U][0U] = 0.0;
            s_2[2U][1U] = 0.0;
            s2_1[2U][1U] = 0.0;
            sumA_2[3U] = 0.0;
            s_2[3U][0U] = 0.0;
            s2_1[3U][0U] = 0.0;
            s_2[3U][1U] = 0.0;
            s2_1[3U][1U] = 0.0;
            sumA_2[4U] = 0.0;
            s_2[4U][0U] = 0.0;
            s2_1[4U][0U] = 0.0;
            s_2[4U][1U] = 0.0;
            s2_1[4U][1U] = 0.0;
            sumA_2[5U] = 0.0;
            s_2[5U][0U] = 0.0;
            s2_1[5U][0U] = 0.0;
            s_2[5U][1U] = 0.0;
            s2_1[5U][1U] = 0.0;
            sumA_2[6U] = 0.0;
            s_2[6U][0U] = 0.0;
            s2_1[6U][0U] = 0.0;
            s_2[6U][1U] = 0.0;
            s2_1[6U][1U] = 0.0;
            sumA_2[7U] = 0.0;
            s_2[7U][0U] = 0.0;
            s2_1[7U][0U] = 0.0;
            s_2[7U][1U] = 0.0;
            s2_1[7U][1U] = 0.0;
            sumA_2[8U] = 0.0;
            s_2[8U][0U] = 0.0;
            s2_1[8U][0U] = 0.0;
            s_2[8U][1U] = 0.0;
            s2_1[8U][1U] = 0.0;
            sumA_2[9U] = 0.0;
            s_2[9U][0U] = 0.0;
            s2_1[9U][0U] = 0.0;
            s_2[9U][1U] = 0.0;
            s2_1[9U][1U] = 0.0;
            sumA_2[10U] = 0.0;
            s_2[10U][0U] = 0.0;
            s2_1[10U][0U] = 0.0;
            s_2[10U][1U] = 0.0;
            s2_1[10U][1U] = 0.0;
            sumA_2[11U] = 0.0;
            s_2[11U][0U] = 0.0;
            s2_1[11U][0U] = 0.0;
            s_2[11U][1U] = 0.0;
            s2_1[11U][1U] = 0.0;
            sumA_2[12U] = 0.0;
            s_2[12U][0U] = 0.0;
            s2_1[12U][0U] = 0.0;
            s_2[12U][1U] = 0.0;
            s2_1[12U][1U] = 0.0;
            sumA_2[13U] = 0.0;
            s_2[13U][0U] = 0.0;
            s2_1[13U][0U] = 0.0;
            s_2[13U][1U] = 0.0;
            s2_1[13U][1U] = 0.0;
            sumA_2[14U] = 0.0;
            s_2[14U][0U] = 0.0;
            s2_1[14U][0U] = 0.0;
            s_2[14U][1U] = 0.0;
            s2_1[14U][1U] = 0.0;
            sumA_2[15U] = 0.0;
            s_2[15U][0U] = 0.0;
            s2_1[15U][0U] = 0.0;
            s_2[15U][1U] = 0.0;
            s2_1[15U][1U] = 0.0;
            w_11 = 0U;
            for(;;)
            {
                uint _S94;
                if(_S57)
                {
                    _S94 = 32U;
                }
                else
                {
                    _S94 = QBLOCK_0;
                }
                if(w_11 < _S94)
                {
                }
                else
                {
                    break;
                }
                if(_S57)
                {
                    _S91 = 32U;
                }
                else
                {
                    _S91 = QBLOCK_0;
                }
                uint _S95 = i_2 * _S91 + w_11;
                bool _S96;
                if(QFORMAT_0 == 5U)
                {
                    _S96 = w_11 >= 16U;
                }
                else
                {
                    _S96 = false;
                }
                thread array<array<float, int(8)>, int(2)> q_3;
                load8Codes_0(rows_0[0U], _S95, &q_3[0U], &kernelContext_14);
                load8Codes_0(rows_0[1U], _S95, &q_3[1U], &kernelContext_14);
                for(;;)
                {
                    uint _S97;
                    for(;;)
                    {
                        for(;;)
                        {
                            if(0U >= _S55)
                            {
                                _S90 = int(2);
                                _S97 = 0U;
                                break;
                            }
                            thread array<float, int(8)> av_1;
                            load8A_0(_S54.baseA_0 + _S95, &av_1, &kernelContext_14);
                            if(_S96)
                            {
                                s2_1[0U][0U] = fma(av_1[0U], q_3[0U][0U], s2_1[0U][0U]);
                            }
                            else
                            {
                                s_2[0U][0U] = fma(av_1[0U], q_3[0U][0U], s_2[0U][0U]);
                            }
                            if(_S96)
                            {
                                s2_1[0U][1U] = fma(av_1[0U], q_3[1U][0U], s2_1[0U][1U]);
                            }
                            else
                            {
                                s_2[0U][1U] = fma(av_1[0U], q_3[1U][0U], s_2[0U][1U]);
                            }
                            if(_S96)
                            {
                                s2_1[0U][0U] = fma(av_1[1U], q_3[0U][1U], s2_1[0U][0U]);
                            }
                            else
                            {
                                s_2[0U][0U] = fma(av_1[1U], q_3[0U][1U], s_2[0U][0U]);
                            }
                            if(_S96)
                            {
                                s2_1[0U][1U] = fma(av_1[1U], q_3[1U][1U], s2_1[0U][1U]);
                            }
                            else
                            {
                                s_2[0U][1U] = fma(av_1[1U], q_3[1U][1U], s_2[0U][1U]);
                            }
                            if(_S96)
                            {
                                s2_1[0U][0U] = fma(av_1[2U], q_3[0U][2U], s2_1[0U][0U]);
                            }
                            else
                            {
                                s_2[0U][0U] = fma(av_1[2U], q_3[0U][2U], s_2[0U][0U]);
                            }
                            if(_S96)
                            {
                                s2_1[0U][1U] = fma(av_1[2U], q_3[1U][2U], s2_1[0U][1U]);
                            }
                            else
                            {
                                s_2[0U][1U] = fma(av_1[2U], q_3[1U][2U], s_2[0U][1U]);
                            }
                            if(_S96)
                            {
                                s2_1[0U][0U] = fma(av_1[3U], q_3[0U][3U], s2_1[0U][0U]);
                            }
                            else
                            {
                                s_2[0U][0U] = fma(av_1[3U], q_3[0U][3U], s_2[0U][0U]);
                            }
                            if(_S96)
                            {
                                s2_1[0U][1U] = fma(av_1[3U], q_3[1U][3U], s2_1[0U][1U]);
                            }
                            else
                            {
                                s_2[0U][1U] = fma(av_1[3U], q_3[1U][3U], s_2[0U][1U]);
                            }
                            if(_S96)
                            {
                                s2_1[0U][0U] = fma(av_1[4U], q_3[0U][4U], s2_1[0U][0U]);
                            }
                            else
                            {
                                s_2[0U][0U] = fma(av_1[4U], q_3[0U][4U], s_2[0U][0U]);
                            }
                            if(_S96)
                            {
                                s2_1[0U][1U] = fma(av_1[4U], q_3[1U][4U], s2_1[0U][1U]);
                            }
                            else
                            {
                                s_2[0U][1U] = fma(av_1[4U], q_3[1U][4U], s_2[0U][1U]);
                            }
                            if(_S96)
                            {
                                s2_1[0U][0U] = fma(av_1[5U], q_3[0U][5U], s2_1[0U][0U]);
                            }
                            else
                            {
                                s_2[0U][0U] = fma(av_1[5U], q_3[0U][5U], s_2[0U][0U]);
                            }
                            if(_S96)
                            {
                                s2_1[0U][1U] = fma(av_1[5U], q_3[1U][5U], s2_1[0U][1U]);
                            }
                            else
                            {
                                s_2[0U][1U] = fma(av_1[5U], q_3[1U][5U], s_2[0U][1U]);
                            }
                            if(_S96)
                            {
                                s2_1[0U][0U] = fma(av_1[6U], q_3[0U][6U], s2_1[0U][0U]);
                            }
                            else
                            {
                                s_2[0U][0U] = fma(av_1[6U], q_3[0U][6U], s_2[0U][0U]);
                            }
                            if(_S96)
                            {
                                s2_1[0U][1U] = fma(av_1[6U], q_3[1U][6U], s2_1[0U][1U]);
                            }
                            else
                            {
                                s_2[0U][1U] = fma(av_1[6U], q_3[1U][6U], s_2[0U][1U]);
                            }
                            if(_S96)
                            {
                                s2_1[0U][0U] = fma(av_1[7U], q_3[0U][7U], s2_1[0U][0U]);
                            }
                            else
                            {
                                s_2[0U][0U] = fma(av_1[7U], q_3[0U][7U], s_2[0U][0U]);
                            }
                            if(_S96)
                            {
                                s2_1[0U][1U] = fma(av_1[7U], q_3[1U][7U], s2_1[0U][1U]);
                            }
                            else
                            {
                                s_2[0U][1U] = fma(av_1[7U], q_3[1U][7U], s_2[0U][1U]);
                            }
                            _S90 = int(4);
                            _S97 = _S54.baseA_0;
                            break;
                        }
                        if(_S90 != int(4))
                        {
                            _S89 = _S90;
                            break;
                        }
                        _S89 = int(3);
                        break;
                    }
                    if(_S89 != int(3))
                    {
                        break;
                    }
                    for(;;)
                    {
                        for(;;)
                        {
                            if(1U >= _S55)
                            {
                                _S88 = int(2);
                                break;
                            }
                            thread array<float, int(8)> av_2;
                            load8A_0(_S97 + (&kernelContext_14)->p_0->lda_1 + _S95, &av_2, &kernelContext_14);
                            if(_S96)
                            {
                                s2_1[1U][0U] = fma(av_2[0U], q_3[0U][0U], s2_1[1U][0U]);
                            }
                            else
                            {
                                s_2[1U][0U] = fma(av_2[0U], q_3[0U][0U], s_2[1U][0U]);
                            }
                            if(_S96)
                            {
                                s2_1[1U][1U] = fma(av_2[0U], q_3[1U][0U], s2_1[1U][1U]);
                            }
                            else
                            {
                                s_2[1U][1U] = fma(av_2[0U], q_3[1U][0U], s_2[1U][1U]);
                            }
                            if(_S96)
                            {
                                s2_1[1U][0U] = fma(av_2[1U], q_3[0U][1U], s2_1[1U][0U]);
                            }
                            else
                            {
                                s_2[1U][0U] = fma(av_2[1U], q_3[0U][1U], s_2[1U][0U]);
                            }
                            if(_S96)
                            {
                                s2_1[1U][1U] = fma(av_2[1U], q_3[1U][1U], s2_1[1U][1U]);
                            }
                            else
                            {
                                s_2[1U][1U] = fma(av_2[1U], q_3[1U][1U], s_2[1U][1U]);
                            }
                            if(_S96)
                            {
                                s2_1[1U][0U] = fma(av_2[2U], q_3[0U][2U], s2_1[1U][0U]);
                            }
                            else
                            {
                                s_2[1U][0U] = fma(av_2[2U], q_3[0U][2U], s_2[1U][0U]);
                            }
                            if(_S96)
                            {
                                s2_1[1U][1U] = fma(av_2[2U], q_3[1U][2U], s2_1[1U][1U]);
                            }
                            else
                            {
                                s_2[1U][1U] = fma(av_2[2U], q_3[1U][2U], s_2[1U][1U]);
                            }
                            if(_S96)
                            {
                                s2_1[1U][0U] = fma(av_2[3U], q_3[0U][3U], s2_1[1U][0U]);
                            }
                            else
                            {
                                s_2[1U][0U] = fma(av_2[3U], q_3[0U][3U], s_2[1U][0U]);
                            }
                            if(_S96)
                            {
                                s2_1[1U][1U] = fma(av_2[3U], q_3[1U][3U], s2_1[1U][1U]);
                            }
                            else
                            {
                                s_2[1U][1U] = fma(av_2[3U], q_3[1U][3U], s_2[1U][1U]);
                            }
                            if(_S96)
                            {
                                s2_1[1U][0U] = fma(av_2[4U], q_3[0U][4U], s2_1[1U][0U]);
                            }
                            else
                            {
                                s_2[1U][0U] = fma(av_2[4U], q_3[0U][4U], s_2[1U][0U]);
                            }
                            if(_S96)
                            {
                                s2_1[1U][1U] = fma(av_2[4U], q_3[1U][4U], s2_1[1U][1U]);
                            }
                            else
                            {
                                s_2[1U][1U] = fma(av_2[4U], q_3[1U][4U], s_2[1U][1U]);
                            }
                            if(_S96)
                            {
                                s2_1[1U][0U] = fma(av_2[5U], q_3[0U][5U], s2_1[1U][0U]);
                            }
                            else
                            {
                                s_2[1U][0U] = fma(av_2[5U], q_3[0U][5U], s_2[1U][0U]);
                            }
                            if(_S96)
                            {
                                s2_1[1U][1U] = fma(av_2[5U], q_3[1U][5U], s2_1[1U][1U]);
                            }
                            else
                            {
                                s_2[1U][1U] = fma(av_2[5U], q_3[1U][5U], s_2[1U][1U]);
                            }
                            if(_S96)
                            {
                                s2_1[1U][0U] = fma(av_2[6U], q_3[0U][6U], s2_1[1U][0U]);
                            }
                            else
                            {
                                s_2[1U][0U] = fma(av_2[6U], q_3[0U][6U], s_2[1U][0U]);
                            }
                            if(_S96)
                            {
                                s2_1[1U][1U] = fma(av_2[6U], q_3[1U][6U], s2_1[1U][1U]);
                            }
                            else
                            {
                                s_2[1U][1U] = fma(av_2[6U], q_3[1U][6U], s_2[1U][1U]);
                            }
                            if(_S96)
                            {
                                s2_1[1U][0U] = fma(av_2[7U], q_3[0U][7U], s2_1[1U][0U]);
                            }
                            else
                            {
                                s_2[1U][0U] = fma(av_2[7U], q_3[0U][7U], s_2[1U][0U]);
                            }
                            if(_S96)
                            {
                                s2_1[1U][1U] = fma(av_2[7U], q_3[1U][7U], s2_1[1U][1U]);
                            }
                            else
                            {
                                s_2[1U][1U] = fma(av_2[7U], q_3[1U][7U], s_2[1U][1U]);
                            }
                            _S88 = int(4);
                            break;
                        }
                        if(_S88 != int(4))
                        {
                            _S87 = _S88;
                            break;
                        }
                        _S87 = int(3);
                        break;
                    }
                    if(_S87 != int(3))
                    {
                        break;
                    }
                    for(;;)
                    {
                        for(;;)
                        {
                            if(2U >= _S55)
                            {
                                _S86 = int(2);
                                break;
                            }
                            thread array<float, int(8)> av_3;
                            load8A_0(_S97 + 2U * (&kernelContext_14)->p_0->lda_1 + _S95, &av_3, &kernelContext_14);
                            if(_S96)
                            {
                                s2_1[2U][0U] = fma(av_3[0U], q_3[0U][0U], s2_1[2U][0U]);
                            }
                            else
                            {
                                s_2[2U][0U] = fma(av_3[0U], q_3[0U][0U], s_2[2U][0U]);
                            }
                            if(_S96)
                            {
                                s2_1[2U][1U] = fma(av_3[0U], q_3[1U][0U], s2_1[2U][1U]);
                            }
                            else
                            {
                                s_2[2U][1U] = fma(av_3[0U], q_3[1U][0U], s_2[2U][1U]);
                            }
                            if(_S96)
                            {
                                s2_1[2U][0U] = fma(av_3[1U], q_3[0U][1U], s2_1[2U][0U]);
                            }
                            else
                            {
                                s_2[2U][0U] = fma(av_3[1U], q_3[0U][1U], s_2[2U][0U]);
                            }
                            if(_S96)
                            {
                                s2_1[2U][1U] = fma(av_3[1U], q_3[1U][1U], s2_1[2U][1U]);
                            }
                            else
                            {
                                s_2[2U][1U] = fma(av_3[1U], q_3[1U][1U], s_2[2U][1U]);
                            }
                            if(_S96)
                            {
                                s2_1[2U][0U] = fma(av_3[2U], q_3[0U][2U], s2_1[2U][0U]);
                            }
                            else
                            {
                                s_2[2U][0U] = fma(av_3[2U], q_3[0U][2U], s_2[2U][0U]);
                            }
                            if(_S96)
                            {
                                s2_1[2U][1U] = fma(av_3[2U], q_3[1U][2U], s2_1[2U][1U]);
                            }
                            else
                            {
                                s_2[2U][1U] = fma(av_3[2U], q_3[1U][2U], s_2[2U][1U]);
                            }
                            if(_S96)
                            {
                                s2_1[2U][0U] = fma(av_3[3U], q_3[0U][3U], s2_1[2U][0U]);
                            }
                            else
                            {
                                s_2[2U][0U] = fma(av_3[3U], q_3[0U][3U], s_2[2U][0U]);
                            }
                            if(_S96)
                            {
                                s2_1[2U][1U] = fma(av_3[3U], q_3[1U][3U], s2_1[2U][1U]);
                            }
                            else
                            {
                                s_2[2U][1U] = fma(av_3[3U], q_3[1U][3U], s_2[2U][1U]);
                            }
                            if(_S96)
                            {
                                s2_1[2U][0U] = fma(av_3[4U], q_3[0U][4U], s2_1[2U][0U]);
                            }
                            else
                            {
                                s_2[2U][0U] = fma(av_3[4U], q_3[0U][4U], s_2[2U][0U]);
                            }
                            if(_S96)
                            {
                                s2_1[2U][1U] = fma(av_3[4U], q_3[1U][4U], s2_1[2U][1U]);
                            }
                            else
                            {
                                s_2[2U][1U] = fma(av_3[4U], q_3[1U][4U], s_2[2U][1U]);
                            }
                            if(_S96)
                            {
                                s2_1[2U][0U] = fma(av_3[5U], q_3[0U][5U], s2_1[2U][0U]);
                            }
                            else
                            {
                                s_2[2U][0U] = fma(av_3[5U], q_3[0U][5U], s_2[2U][0U]);
                            }
                            if(_S96)
                            {
                                s2_1[2U][1U] = fma(av_3[5U], q_3[1U][5U], s2_1[2U][1U]);
                            }
                            else
                            {
                                s_2[2U][1U] = fma(av_3[5U], q_3[1U][5U], s_2[2U][1U]);
                            }
                            if(_S96)
                            {
                                s2_1[2U][0U] = fma(av_3[6U], q_3[0U][6U], s2_1[2U][0U]);
                            }
                            else
                            {
                                s_2[2U][0U] = fma(av_3[6U], q_3[0U][6U], s_2[2U][0U]);
                            }
                            if(_S96)
                            {
                                s2_1[2U][1U] = fma(av_3[6U], q_3[1U][6U], s2_1[2U][1U]);
                            }
                            else
                            {
                                s_2[2U][1U] = fma(av_3[6U], q_3[1U][6U], s_2[2U][1U]);
                            }
                            if(_S96)
                            {
                                s2_1[2U][0U] = fma(av_3[7U], q_3[0U][7U], s2_1[2U][0U]);
                            }
                            else
                            {
                                s_2[2U][0U] = fma(av_3[7U], q_3[0U][7U], s_2[2U][0U]);
                            }
                            if(_S96)
                            {
                                s2_1[2U][1U] = fma(av_3[7U], q_3[1U][7U], s2_1[2U][1U]);
                            }
                            else
                            {
                                s_2[2U][1U] = fma(av_3[7U], q_3[1U][7U], s_2[2U][1U]);
                            }
                            _S86 = int(4);
                            break;
                        }
                        if(_S86 != int(4))
                        {
                            _S85 = _S86;
                            break;
                        }
                        _S85 = int(3);
                        break;
                    }
                    if(_S85 != int(3))
                    {
                        break;
                    }
                    for(;;)
                    {
                        for(;;)
                        {
                            if(3U >= _S55)
                            {
                                _S84 = int(2);
                                break;
                            }
                            thread array<float, int(8)> av_4;
                            load8A_0(_S97 + 3U * (&kernelContext_14)->p_0->lda_1 + _S95, &av_4, &kernelContext_14);
                            if(_S96)
                            {
                                s2_1[3U][0U] = fma(av_4[0U], q_3[0U][0U], s2_1[3U][0U]);
                            }
                            else
                            {
                                s_2[3U][0U] = fma(av_4[0U], q_3[0U][0U], s_2[3U][0U]);
                            }
                            if(_S96)
                            {
                                s2_1[3U][1U] = fma(av_4[0U], q_3[1U][0U], s2_1[3U][1U]);
                            }
                            else
                            {
                                s_2[3U][1U] = fma(av_4[0U], q_3[1U][0U], s_2[3U][1U]);
                            }
                            if(_S96)
                            {
                                s2_1[3U][0U] = fma(av_4[1U], q_3[0U][1U], s2_1[3U][0U]);
                            }
                            else
                            {
                                s_2[3U][0U] = fma(av_4[1U], q_3[0U][1U], s_2[3U][0U]);
                            }
                            if(_S96)
                            {
                                s2_1[3U][1U] = fma(av_4[1U], q_3[1U][1U], s2_1[3U][1U]);
                            }
                            else
                            {
                                s_2[3U][1U] = fma(av_4[1U], q_3[1U][1U], s_2[3U][1U]);
                            }
                            if(_S96)
                            {
                                s2_1[3U][0U] = fma(av_4[2U], q_3[0U][2U], s2_1[3U][0U]);
                            }
                            else
                            {
                                s_2[3U][0U] = fma(av_4[2U], q_3[0U][2U], s_2[3U][0U]);
                            }
                            if(_S96)
                            {
                                s2_1[3U][1U] = fma(av_4[2U], q_3[1U][2U], s2_1[3U][1U]);
                            }
                            else
                            {
                                s_2[3U][1U] = fma(av_4[2U], q_3[1U][2U], s_2[3U][1U]);
                            }
                            if(_S96)
                            {
                                s2_1[3U][0U] = fma(av_4[3U], q_3[0U][3U], s2_1[3U][0U]);
                            }
                            else
                            {
                                s_2[3U][0U] = fma(av_4[3U], q_3[0U][3U], s_2[3U][0U]);
                            }
                            if(_S96)
                            {
                                s2_1[3U][1U] = fma(av_4[3U], q_3[1U][3U], s2_1[3U][1U]);
                            }
                            else
                            {
                                s_2[3U][1U] = fma(av_4[3U], q_3[1U][3U], s_2[3U][1U]);
                            }
                            if(_S96)
                            {
                                s2_1[3U][0U] = fma(av_4[4U], q_3[0U][4U], s2_1[3U][0U]);
                            }
                            else
                            {
                                s_2[3U][0U] = fma(av_4[4U], q_3[0U][4U], s_2[3U][0U]);
                            }
                            if(_S96)
                            {
                                s2_1[3U][1U] = fma(av_4[4U], q_3[1U][4U], s2_1[3U][1U]);
                            }
                            else
                            {
                                s_2[3U][1U] = fma(av_4[4U], q_3[1U][4U], s_2[3U][1U]);
                            }
                            if(_S96)
                            {
                                s2_1[3U][0U] = fma(av_4[5U], q_3[0U][5U], s2_1[3U][0U]);
                            }
                            else
                            {
                                s_2[3U][0U] = fma(av_4[5U], q_3[0U][5U], s_2[3U][0U]);
                            }
                            if(_S96)
                            {
                                s2_1[3U][1U] = fma(av_4[5U], q_3[1U][5U], s2_1[3U][1U]);
                            }
                            else
                            {
                                s_2[3U][1U] = fma(av_4[5U], q_3[1U][5U], s_2[3U][1U]);
                            }
                            if(_S96)
                            {
                                s2_1[3U][0U] = fma(av_4[6U], q_3[0U][6U], s2_1[3U][0U]);
                            }
                            else
                            {
                                s_2[3U][0U] = fma(av_4[6U], q_3[0U][6U], s_2[3U][0U]);
                            }
                            if(_S96)
                            {
                                s2_1[3U][1U] = fma(av_4[6U], q_3[1U][6U], s2_1[3U][1U]);
                            }
                            else
                            {
                                s_2[3U][1U] = fma(av_4[6U], q_3[1U][6U], s_2[3U][1U]);
                            }
                            if(_S96)
                            {
                                s2_1[3U][0U] = fma(av_4[7U], q_3[0U][7U], s2_1[3U][0U]);
                            }
                            else
                            {
                                s_2[3U][0U] = fma(av_4[7U], q_3[0U][7U], s_2[3U][0U]);
                            }
                            if(_S96)
                            {
                                s2_1[3U][1U] = fma(av_4[7U], q_3[1U][7U], s2_1[3U][1U]);
                            }
                            else
                            {
                                s_2[3U][1U] = fma(av_4[7U], q_3[1U][7U], s_2[3U][1U]);
                            }
                            _S84 = int(4);
                            break;
                        }
                        if(_S84 != int(4))
                        {
                            _S83 = _S84;
                            break;
                        }
                        _S83 = int(3);
                        break;
                    }
                    if(_S83 != int(3))
                    {
                        break;
                    }
                    for(;;)
                    {
                        for(;;)
                        {
                            if(4U >= _S55)
                            {
                                _S82 = int(2);
                                break;
                            }
                            thread array<float, int(8)> av_5;
                            load8A_0(_S97 + 4U * (&kernelContext_14)->p_0->lda_1 + _S95, &av_5, &kernelContext_14);
                            if(_S96)
                            {
                                s2_1[4U][0U] = fma(av_5[0U], q_3[0U][0U], s2_1[4U][0U]);
                            }
                            else
                            {
                                s_2[4U][0U] = fma(av_5[0U], q_3[0U][0U], s_2[4U][0U]);
                            }
                            if(_S96)
                            {
                                s2_1[4U][1U] = fma(av_5[0U], q_3[1U][0U], s2_1[4U][1U]);
                            }
                            else
                            {
                                s_2[4U][1U] = fma(av_5[0U], q_3[1U][0U], s_2[4U][1U]);
                            }
                            if(_S96)
                            {
                                s2_1[4U][0U] = fma(av_5[1U], q_3[0U][1U], s2_1[4U][0U]);
                            }
                            else
                            {
                                s_2[4U][0U] = fma(av_5[1U], q_3[0U][1U], s_2[4U][0U]);
                            }
                            if(_S96)
                            {
                                s2_1[4U][1U] = fma(av_5[1U], q_3[1U][1U], s2_1[4U][1U]);
                            }
                            else
                            {
                                s_2[4U][1U] = fma(av_5[1U], q_3[1U][1U], s_2[4U][1U]);
                            }
                            if(_S96)
                            {
                                s2_1[4U][0U] = fma(av_5[2U], q_3[0U][2U], s2_1[4U][0U]);
                            }
                            else
                            {
                                s_2[4U][0U] = fma(av_5[2U], q_3[0U][2U], s_2[4U][0U]);
                            }
                            if(_S96)
                            {
                                s2_1[4U][1U] = fma(av_5[2U], q_3[1U][2U], s2_1[4U][1U]);
                            }
                            else
                            {
                                s_2[4U][1U] = fma(av_5[2U], q_3[1U][2U], s_2[4U][1U]);
                            }
                            if(_S96)
                            {
                                s2_1[4U][0U] = fma(av_5[3U], q_3[0U][3U], s2_1[4U][0U]);
                            }
                            else
                            {
                                s_2[4U][0U] = fma(av_5[3U], q_3[0U][3U], s_2[4U][0U]);
                            }
                            if(_S96)
                            {
                                s2_1[4U][1U] = fma(av_5[3U], q_3[1U][3U], s2_1[4U][1U]);
                            }
                            else
                            {
                                s_2[4U][1U] = fma(av_5[3U], q_3[1U][3U], s_2[4U][1U]);
                            }
                            if(_S96)
                            {
                                s2_1[4U][0U] = fma(av_5[4U], q_3[0U][4U], s2_1[4U][0U]);
                            }
                            else
                            {
                                s_2[4U][0U] = fma(av_5[4U], q_3[0U][4U], s_2[4U][0U]);
                            }
                            if(_S96)
                            {
                                s2_1[4U][1U] = fma(av_5[4U], q_3[1U][4U], s2_1[4U][1U]);
                            }
                            else
                            {
                                s_2[4U][1U] = fma(av_5[4U], q_3[1U][4U], s_2[4U][1U]);
                            }
                            if(_S96)
                            {
                                s2_1[4U][0U] = fma(av_5[5U], q_3[0U][5U], s2_1[4U][0U]);
                            }
                            else
                            {
                                s_2[4U][0U] = fma(av_5[5U], q_3[0U][5U], s_2[4U][0U]);
                            }
                            if(_S96)
                            {
                                s2_1[4U][1U] = fma(av_5[5U], q_3[1U][5U], s2_1[4U][1U]);
                            }
                            else
                            {
                                s_2[4U][1U] = fma(av_5[5U], q_3[1U][5U], s_2[4U][1U]);
                            }
                            if(_S96)
                            {
                                s2_1[4U][0U] = fma(av_5[6U], q_3[0U][6U], s2_1[4U][0U]);
                            }
                            else
                            {
                                s_2[4U][0U] = fma(av_5[6U], q_3[0U][6U], s_2[4U][0U]);
                            }
                            if(_S96)
                            {
                                s2_1[4U][1U] = fma(av_5[6U], q_3[1U][6U], s2_1[4U][1U]);
                            }
                            else
                            {
                                s_2[4U][1U] = fma(av_5[6U], q_3[1U][6U], s_2[4U][1U]);
                            }
                            if(_S96)
                            {
                                s2_1[4U][0U] = fma(av_5[7U], q_3[0U][7U], s2_1[4U][0U]);
                            }
                            else
                            {
                                s_2[4U][0U] = fma(av_5[7U], q_3[0U][7U], s_2[4U][0U]);
                            }
                            if(_S96)
                            {
                                s2_1[4U][1U] = fma(av_5[7U], q_3[1U][7U], s2_1[4U][1U]);
                            }
                            else
                            {
                                s_2[4U][1U] = fma(av_5[7U], q_3[1U][7U], s_2[4U][1U]);
                            }
                            _S82 = int(4);
                            break;
                        }
                        if(_S82 != int(4))
                        {
                            _S81 = _S82;
                            break;
                        }
                        _S81 = int(3);
                        break;
                    }
                    if(_S81 != int(3))
                    {
                        break;
                    }
                    for(;;)
                    {
                        for(;;)
                        {
                            if(5U >= _S55)
                            {
                                _S80 = int(2);
                                break;
                            }
                            thread array<float, int(8)> av_6;
                            load8A_0(_S97 + 5U * (&kernelContext_14)->p_0->lda_1 + _S95, &av_6, &kernelContext_14);
                            if(_S96)
                            {
                                s2_1[5U][0U] = fma(av_6[0U], q_3[0U][0U], s2_1[5U][0U]);
                            }
                            else
                            {
                                s_2[5U][0U] = fma(av_6[0U], q_3[0U][0U], s_2[5U][0U]);
                            }
                            if(_S96)
                            {
                                s2_1[5U][1U] = fma(av_6[0U], q_3[1U][0U], s2_1[5U][1U]);
                            }
                            else
                            {
                                s_2[5U][1U] = fma(av_6[0U], q_3[1U][0U], s_2[5U][1U]);
                            }
                            if(_S96)
                            {
                                s2_1[5U][0U] = fma(av_6[1U], q_3[0U][1U], s2_1[5U][0U]);
                            }
                            else
                            {
                                s_2[5U][0U] = fma(av_6[1U], q_3[0U][1U], s_2[5U][0U]);
                            }
                            if(_S96)
                            {
                                s2_1[5U][1U] = fma(av_6[1U], q_3[1U][1U], s2_1[5U][1U]);
                            }
                            else
                            {
                                s_2[5U][1U] = fma(av_6[1U], q_3[1U][1U], s_2[5U][1U]);
                            }
                            if(_S96)
                            {
                                s2_1[5U][0U] = fma(av_6[2U], q_3[0U][2U], s2_1[5U][0U]);
                            }
                            else
                            {
                                s_2[5U][0U] = fma(av_6[2U], q_3[0U][2U], s_2[5U][0U]);
                            }
                            if(_S96)
                            {
                                s2_1[5U][1U] = fma(av_6[2U], q_3[1U][2U], s2_1[5U][1U]);
                            }
                            else
                            {
                                s_2[5U][1U] = fma(av_6[2U], q_3[1U][2U], s_2[5U][1U]);
                            }
                            if(_S96)
                            {
                                s2_1[5U][0U] = fma(av_6[3U], q_3[0U][3U], s2_1[5U][0U]);
                            }
                            else
                            {
                                s_2[5U][0U] = fma(av_6[3U], q_3[0U][3U], s_2[5U][0U]);
                            }
                            if(_S96)
                            {
                                s2_1[5U][1U] = fma(av_6[3U], q_3[1U][3U], s2_1[5U][1U]);
                            }
                            else
                            {
                                s_2[5U][1U] = fma(av_6[3U], q_3[1U][3U], s_2[5U][1U]);
                            }
                            if(_S96)
                            {
                                s2_1[5U][0U] = fma(av_6[4U], q_3[0U][4U], s2_1[5U][0U]);
                            }
                            else
                            {
                                s_2[5U][0U] = fma(av_6[4U], q_3[0U][4U], s_2[5U][0U]);
                            }
                            if(_S96)
                            {
                                s2_1[5U][1U] = fma(av_6[4U], q_3[1U][4U], s2_1[5U][1U]);
                            }
                            else
                            {
                                s_2[5U][1U] = fma(av_6[4U], q_3[1U][4U], s_2[5U][1U]);
                            }
                            if(_S96)
                            {
                                s2_1[5U][0U] = fma(av_6[5U], q_3[0U][5U], s2_1[5U][0U]);
                            }
                            else
                            {
                                s_2[5U][0U] = fma(av_6[5U], q_3[0U][5U], s_2[5U][0U]);
                            }
                            if(_S96)
                            {
                                s2_1[5U][1U] = fma(av_6[5U], q_3[1U][5U], s2_1[5U][1U]);
                            }
                            else
                            {
                                s_2[5U][1U] = fma(av_6[5U], q_3[1U][5U], s_2[5U][1U]);
                            }
                            if(_S96)
                            {
                                s2_1[5U][0U] = fma(av_6[6U], q_3[0U][6U], s2_1[5U][0U]);
                            }
                            else
                            {
                                s_2[5U][0U] = fma(av_6[6U], q_3[0U][6U], s_2[5U][0U]);
                            }
                            if(_S96)
                            {
                                s2_1[5U][1U] = fma(av_6[6U], q_3[1U][6U], s2_1[5U][1U]);
                            }
                            else
                            {
                                s_2[5U][1U] = fma(av_6[6U], q_3[1U][6U], s_2[5U][1U]);
                            }
                            if(_S96)
                            {
                                s2_1[5U][0U] = fma(av_6[7U], q_3[0U][7U], s2_1[5U][0U]);
                            }
                            else
                            {
                                s_2[5U][0U] = fma(av_6[7U], q_3[0U][7U], s_2[5U][0U]);
                            }
                            if(_S96)
                            {
                                s2_1[5U][1U] = fma(av_6[7U], q_3[1U][7U], s2_1[5U][1U]);
                            }
                            else
                            {
                                s_2[5U][1U] = fma(av_6[7U], q_3[1U][7U], s_2[5U][1U]);
                            }
                            _S80 = int(4);
                            break;
                        }
                        if(_S80 != int(4))
                        {
                            _S79 = _S80;
                            break;
                        }
                        _S79 = int(3);
                        break;
                    }
                    if(_S79 != int(3))
                    {
                        break;
                    }
                    for(;;)
                    {
                        for(;;)
                        {
                            if(6U >= _S55)
                            {
                                _S78 = int(2);
                                break;
                            }
                            thread array<float, int(8)> av_7;
                            load8A_0(_S97 + 6U * (&kernelContext_14)->p_0->lda_1 + _S95, &av_7, &kernelContext_14);
                            if(_S96)
                            {
                                s2_1[6U][0U] = fma(av_7[0U], q_3[0U][0U], s2_1[6U][0U]);
                            }
                            else
                            {
                                s_2[6U][0U] = fma(av_7[0U], q_3[0U][0U], s_2[6U][0U]);
                            }
                            if(_S96)
                            {
                                s2_1[6U][1U] = fma(av_7[0U], q_3[1U][0U], s2_1[6U][1U]);
                            }
                            else
                            {
                                s_2[6U][1U] = fma(av_7[0U], q_3[1U][0U], s_2[6U][1U]);
                            }
                            if(_S96)
                            {
                                s2_1[6U][0U] = fma(av_7[1U], q_3[0U][1U], s2_1[6U][0U]);
                            }
                            else
                            {
                                s_2[6U][0U] = fma(av_7[1U], q_3[0U][1U], s_2[6U][0U]);
                            }
                            if(_S96)
                            {
                                s2_1[6U][1U] = fma(av_7[1U], q_3[1U][1U], s2_1[6U][1U]);
                            }
                            else
                            {
                                s_2[6U][1U] = fma(av_7[1U], q_3[1U][1U], s_2[6U][1U]);
                            }
                            if(_S96)
                            {
                                s2_1[6U][0U] = fma(av_7[2U], q_3[0U][2U], s2_1[6U][0U]);
                            }
                            else
                            {
                                s_2[6U][0U] = fma(av_7[2U], q_3[0U][2U], s_2[6U][0U]);
                            }
                            if(_S96)
                            {
                                s2_1[6U][1U] = fma(av_7[2U], q_3[1U][2U], s2_1[6U][1U]);
                            }
                            else
                            {
                                s_2[6U][1U] = fma(av_7[2U], q_3[1U][2U], s_2[6U][1U]);
                            }
                            if(_S96)
                            {
                                s2_1[6U][0U] = fma(av_7[3U], q_3[0U][3U], s2_1[6U][0U]);
                            }
                            else
                            {
                                s_2[6U][0U] = fma(av_7[3U], q_3[0U][3U], s_2[6U][0U]);
                            }
                            if(_S96)
                            {
                                s2_1[6U][1U] = fma(av_7[3U], q_3[1U][3U], s2_1[6U][1U]);
                            }
                            else
                            {
                                s_2[6U][1U] = fma(av_7[3U], q_3[1U][3U], s_2[6U][1U]);
                            }
                            if(_S96)
                            {
                                s2_1[6U][0U] = fma(av_7[4U], q_3[0U][4U], s2_1[6U][0U]);
                            }
                            else
                            {
                                s_2[6U][0U] = fma(av_7[4U], q_3[0U][4U], s_2[6U][0U]);
                            }
                            if(_S96)
                            {
                                s2_1[6U][1U] = fma(av_7[4U], q_3[1U][4U], s2_1[6U][1U]);
                            }
                            else
                            {
                                s_2[6U][1U] = fma(av_7[4U], q_3[1U][4U], s_2[6U][1U]);
                            }
                            if(_S96)
                            {
                                s2_1[6U][0U] = fma(av_7[5U], q_3[0U][5U], s2_1[6U][0U]);
                            }
                            else
                            {
                                s_2[6U][0U] = fma(av_7[5U], q_3[0U][5U], s_2[6U][0U]);
                            }
                            if(_S96)
                            {
                                s2_1[6U][1U] = fma(av_7[5U], q_3[1U][5U], s2_1[6U][1U]);
                            }
                            else
                            {
                                s_2[6U][1U] = fma(av_7[5U], q_3[1U][5U], s_2[6U][1U]);
                            }
                            if(_S96)
                            {
                                s2_1[6U][0U] = fma(av_7[6U], q_3[0U][6U], s2_1[6U][0U]);
                            }
                            else
                            {
                                s_2[6U][0U] = fma(av_7[6U], q_3[0U][6U], s_2[6U][0U]);
                            }
                            if(_S96)
                            {
                                s2_1[6U][1U] = fma(av_7[6U], q_3[1U][6U], s2_1[6U][1U]);
                            }
                            else
                            {
                                s_2[6U][1U] = fma(av_7[6U], q_3[1U][6U], s_2[6U][1U]);
                            }
                            if(_S96)
                            {
                                s2_1[6U][0U] = fma(av_7[7U], q_3[0U][7U], s2_1[6U][0U]);
                            }
                            else
                            {
                                s_2[6U][0U] = fma(av_7[7U], q_3[0U][7U], s_2[6U][0U]);
                            }
                            if(_S96)
                            {
                                s2_1[6U][1U] = fma(av_7[7U], q_3[1U][7U], s2_1[6U][1U]);
                            }
                            else
                            {
                                s_2[6U][1U] = fma(av_7[7U], q_3[1U][7U], s_2[6U][1U]);
                            }
                            _S78 = int(4);
                            break;
                        }
                        if(_S78 != int(4))
                        {
                            _S77 = _S78;
                            break;
                        }
                        _S77 = int(3);
                        break;
                    }
                    if(_S77 != int(3))
                    {
                        break;
                    }
                    for(;;)
                    {
                        for(;;)
                        {
                            if(7U >= _S55)
                            {
                                _S76 = int(2);
                                break;
                            }
                            thread array<float, int(8)> av_8;
                            load8A_0(_S97 + 7U * (&kernelContext_14)->p_0->lda_1 + _S95, &av_8, &kernelContext_14);
                            if(_S96)
                            {
                                s2_1[7U][0U] = fma(av_8[0U], q_3[0U][0U], s2_1[7U][0U]);
                            }
                            else
                            {
                                s_2[7U][0U] = fma(av_8[0U], q_3[0U][0U], s_2[7U][0U]);
                            }
                            if(_S96)
                            {
                                s2_1[7U][1U] = fma(av_8[0U], q_3[1U][0U], s2_1[7U][1U]);
                            }
                            else
                            {
                                s_2[7U][1U] = fma(av_8[0U], q_3[1U][0U], s_2[7U][1U]);
                            }
                            if(_S96)
                            {
                                s2_1[7U][0U] = fma(av_8[1U], q_3[0U][1U], s2_1[7U][0U]);
                            }
                            else
                            {
                                s_2[7U][0U] = fma(av_8[1U], q_3[0U][1U], s_2[7U][0U]);
                            }
                            if(_S96)
                            {
                                s2_1[7U][1U] = fma(av_8[1U], q_3[1U][1U], s2_1[7U][1U]);
                            }
                            else
                            {
                                s_2[7U][1U] = fma(av_8[1U], q_3[1U][1U], s_2[7U][1U]);
                            }
                            if(_S96)
                            {
                                s2_1[7U][0U] = fma(av_8[2U], q_3[0U][2U], s2_1[7U][0U]);
                            }
                            else
                            {
                                s_2[7U][0U] = fma(av_8[2U], q_3[0U][2U], s_2[7U][0U]);
                            }
                            if(_S96)
                            {
                                s2_1[7U][1U] = fma(av_8[2U], q_3[1U][2U], s2_1[7U][1U]);
                            }
                            else
                            {
                                s_2[7U][1U] = fma(av_8[2U], q_3[1U][2U], s_2[7U][1U]);
                            }
                            if(_S96)
                            {
                                s2_1[7U][0U] = fma(av_8[3U], q_3[0U][3U], s2_1[7U][0U]);
                            }
                            else
                            {
                                s_2[7U][0U] = fma(av_8[3U], q_3[0U][3U], s_2[7U][0U]);
                            }
                            if(_S96)
                            {
                                s2_1[7U][1U] = fma(av_8[3U], q_3[1U][3U], s2_1[7U][1U]);
                            }
                            else
                            {
                                s_2[7U][1U] = fma(av_8[3U], q_3[1U][3U], s_2[7U][1U]);
                            }
                            if(_S96)
                            {
                                s2_1[7U][0U] = fma(av_8[4U], q_3[0U][4U], s2_1[7U][0U]);
                            }
                            else
                            {
                                s_2[7U][0U] = fma(av_8[4U], q_3[0U][4U], s_2[7U][0U]);
                            }
                            if(_S96)
                            {
                                s2_1[7U][1U] = fma(av_8[4U], q_3[1U][4U], s2_1[7U][1U]);
                            }
                            else
                            {
                                s_2[7U][1U] = fma(av_8[4U], q_3[1U][4U], s_2[7U][1U]);
                            }
                            if(_S96)
                            {
                                s2_1[7U][0U] = fma(av_8[5U], q_3[0U][5U], s2_1[7U][0U]);
                            }
                            else
                            {
                                s_2[7U][0U] = fma(av_8[5U], q_3[0U][5U], s_2[7U][0U]);
                            }
                            if(_S96)
                            {
                                s2_1[7U][1U] = fma(av_8[5U], q_3[1U][5U], s2_1[7U][1U]);
                            }
                            else
                            {
                                s_2[7U][1U] = fma(av_8[5U], q_3[1U][5U], s_2[7U][1U]);
                            }
                            if(_S96)
                            {
                                s2_1[7U][0U] = fma(av_8[6U], q_3[0U][6U], s2_1[7U][0U]);
                            }
                            else
                            {
                                s_2[7U][0U] = fma(av_8[6U], q_3[0U][6U], s_2[7U][0U]);
                            }
                            if(_S96)
                            {
                                s2_1[7U][1U] = fma(av_8[6U], q_3[1U][6U], s2_1[7U][1U]);
                            }
                            else
                            {
                                s_2[7U][1U] = fma(av_8[6U], q_3[1U][6U], s_2[7U][1U]);
                            }
                            if(_S96)
                            {
                                s2_1[7U][0U] = fma(av_8[7U], q_3[0U][7U], s2_1[7U][0U]);
                            }
                            else
                            {
                                s_2[7U][0U] = fma(av_8[7U], q_3[0U][7U], s_2[7U][0U]);
                            }
                            if(_S96)
                            {
                                s2_1[7U][1U] = fma(av_8[7U], q_3[1U][7U], s2_1[7U][1U]);
                            }
                            else
                            {
                                s_2[7U][1U] = fma(av_8[7U], q_3[1U][7U], s_2[7U][1U]);
                            }
                            _S76 = int(4);
                            break;
                        }
                        if(_S76 != int(4))
                        {
                            _S75 = _S76;
                            break;
                        }
                        _S75 = int(3);
                        break;
                    }
                    if(_S75 != int(3))
                    {
                        break;
                    }
                    for(;;)
                    {
                        for(;;)
                        {
                            if(8U >= _S55)
                            {
                                _S74 = int(2);
                                break;
                            }
                            thread array<float, int(8)> av_9;
                            load8A_0(_S97 + 8U * (&kernelContext_14)->p_0->lda_1 + _S95, &av_9, &kernelContext_14);
                            if(_S96)
                            {
                                s2_1[8U][0U] = fma(av_9[0U], q_3[0U][0U], s2_1[8U][0U]);
                            }
                            else
                            {
                                s_2[8U][0U] = fma(av_9[0U], q_3[0U][0U], s_2[8U][0U]);
                            }
                            if(_S96)
                            {
                                s2_1[8U][1U] = fma(av_9[0U], q_3[1U][0U], s2_1[8U][1U]);
                            }
                            else
                            {
                                s_2[8U][1U] = fma(av_9[0U], q_3[1U][0U], s_2[8U][1U]);
                            }
                            if(_S96)
                            {
                                s2_1[8U][0U] = fma(av_9[1U], q_3[0U][1U], s2_1[8U][0U]);
                            }
                            else
                            {
                                s_2[8U][0U] = fma(av_9[1U], q_3[0U][1U], s_2[8U][0U]);
                            }
                            if(_S96)
                            {
                                s2_1[8U][1U] = fma(av_9[1U], q_3[1U][1U], s2_1[8U][1U]);
                            }
                            else
                            {
                                s_2[8U][1U] = fma(av_9[1U], q_3[1U][1U], s_2[8U][1U]);
                            }
                            if(_S96)
                            {
                                s2_1[8U][0U] = fma(av_9[2U], q_3[0U][2U], s2_1[8U][0U]);
                            }
                            else
                            {
                                s_2[8U][0U] = fma(av_9[2U], q_3[0U][2U], s_2[8U][0U]);
                            }
                            if(_S96)
                            {
                                s2_1[8U][1U] = fma(av_9[2U], q_3[1U][2U], s2_1[8U][1U]);
                            }
                            else
                            {
                                s_2[8U][1U] = fma(av_9[2U], q_3[1U][2U], s_2[8U][1U]);
                            }
                            if(_S96)
                            {
                                s2_1[8U][0U] = fma(av_9[3U], q_3[0U][3U], s2_1[8U][0U]);
                            }
                            else
                            {
                                s_2[8U][0U] = fma(av_9[3U], q_3[0U][3U], s_2[8U][0U]);
                            }
                            if(_S96)
                            {
                                s2_1[8U][1U] = fma(av_9[3U], q_3[1U][3U], s2_1[8U][1U]);
                            }
                            else
                            {
                                s_2[8U][1U] = fma(av_9[3U], q_3[1U][3U], s_2[8U][1U]);
                            }
                            if(_S96)
                            {
                                s2_1[8U][0U] = fma(av_9[4U], q_3[0U][4U], s2_1[8U][0U]);
                            }
                            else
                            {
                                s_2[8U][0U] = fma(av_9[4U], q_3[0U][4U], s_2[8U][0U]);
                            }
                            if(_S96)
                            {
                                s2_1[8U][1U] = fma(av_9[4U], q_3[1U][4U], s2_1[8U][1U]);
                            }
                            else
                            {
                                s_2[8U][1U] = fma(av_9[4U], q_3[1U][4U], s_2[8U][1U]);
                            }
                            if(_S96)
                            {
                                s2_1[8U][0U] = fma(av_9[5U], q_3[0U][5U], s2_1[8U][0U]);
                            }
                            else
                            {
                                s_2[8U][0U] = fma(av_9[5U], q_3[0U][5U], s_2[8U][0U]);
                            }
                            if(_S96)
                            {
                                s2_1[8U][1U] = fma(av_9[5U], q_3[1U][5U], s2_1[8U][1U]);
                            }
                            else
                            {
                                s_2[8U][1U] = fma(av_9[5U], q_3[1U][5U], s_2[8U][1U]);
                            }
                            if(_S96)
                            {
                                s2_1[8U][0U] = fma(av_9[6U], q_3[0U][6U], s2_1[8U][0U]);
                            }
                            else
                            {
                                s_2[8U][0U] = fma(av_9[6U], q_3[0U][6U], s_2[8U][0U]);
                            }
                            if(_S96)
                            {
                                s2_1[8U][1U] = fma(av_9[6U], q_3[1U][6U], s2_1[8U][1U]);
                            }
                            else
                            {
                                s_2[8U][1U] = fma(av_9[6U], q_3[1U][6U], s_2[8U][1U]);
                            }
                            if(_S96)
                            {
                                s2_1[8U][0U] = fma(av_9[7U], q_3[0U][7U], s2_1[8U][0U]);
                            }
                            else
                            {
                                s_2[8U][0U] = fma(av_9[7U], q_3[0U][7U], s_2[8U][0U]);
                            }
                            if(_S96)
                            {
                                s2_1[8U][1U] = fma(av_9[7U], q_3[1U][7U], s2_1[8U][1U]);
                            }
                            else
                            {
                                s_2[8U][1U] = fma(av_9[7U], q_3[1U][7U], s_2[8U][1U]);
                            }
                            _S74 = int(4);
                            break;
                        }
                        if(_S74 != int(4))
                        {
                            _S73 = _S74;
                            break;
                        }
                        _S73 = int(3);
                        break;
                    }
                    if(_S73 != int(3))
                    {
                        break;
                    }
                    for(;;)
                    {
                        for(;;)
                        {
                            if(9U >= _S55)
                            {
                                _S72 = int(2);
                                break;
                            }
                            thread array<float, int(8)> av_10;
                            load8A_0(_S97 + 9U * (&kernelContext_14)->p_0->lda_1 + _S95, &av_10, &kernelContext_14);
                            if(_S96)
                            {
                                s2_1[9U][0U] = fma(av_10[0U], q_3[0U][0U], s2_1[9U][0U]);
                            }
                            else
                            {
                                s_2[9U][0U] = fma(av_10[0U], q_3[0U][0U], s_2[9U][0U]);
                            }
                            if(_S96)
                            {
                                s2_1[9U][1U] = fma(av_10[0U], q_3[1U][0U], s2_1[9U][1U]);
                            }
                            else
                            {
                                s_2[9U][1U] = fma(av_10[0U], q_3[1U][0U], s_2[9U][1U]);
                            }
                            if(_S96)
                            {
                                s2_1[9U][0U] = fma(av_10[1U], q_3[0U][1U], s2_1[9U][0U]);
                            }
                            else
                            {
                                s_2[9U][0U] = fma(av_10[1U], q_3[0U][1U], s_2[9U][0U]);
                            }
                            if(_S96)
                            {
                                s2_1[9U][1U] = fma(av_10[1U], q_3[1U][1U], s2_1[9U][1U]);
                            }
                            else
                            {
                                s_2[9U][1U] = fma(av_10[1U], q_3[1U][1U], s_2[9U][1U]);
                            }
                            if(_S96)
                            {
                                s2_1[9U][0U] = fma(av_10[2U], q_3[0U][2U], s2_1[9U][0U]);
                            }
                            else
                            {
                                s_2[9U][0U] = fma(av_10[2U], q_3[0U][2U], s_2[9U][0U]);
                            }
                            if(_S96)
                            {
                                s2_1[9U][1U] = fma(av_10[2U], q_3[1U][2U], s2_1[9U][1U]);
                            }
                            else
                            {
                                s_2[9U][1U] = fma(av_10[2U], q_3[1U][2U], s_2[9U][1U]);
                            }
                            if(_S96)
                            {
                                s2_1[9U][0U] = fma(av_10[3U], q_3[0U][3U], s2_1[9U][0U]);
                            }
                            else
                            {
                                s_2[9U][0U] = fma(av_10[3U], q_3[0U][3U], s_2[9U][0U]);
                            }
                            if(_S96)
                            {
                                s2_1[9U][1U] = fma(av_10[3U], q_3[1U][3U], s2_1[9U][1U]);
                            }
                            else
                            {
                                s_2[9U][1U] = fma(av_10[3U], q_3[1U][3U], s_2[9U][1U]);
                            }
                            if(_S96)
                            {
                                s2_1[9U][0U] = fma(av_10[4U], q_3[0U][4U], s2_1[9U][0U]);
                            }
                            else
                            {
                                s_2[9U][0U] = fma(av_10[4U], q_3[0U][4U], s_2[9U][0U]);
                            }
                            if(_S96)
                            {
                                s2_1[9U][1U] = fma(av_10[4U], q_3[1U][4U], s2_1[9U][1U]);
                            }
                            else
                            {
                                s_2[9U][1U] = fma(av_10[4U], q_3[1U][4U], s_2[9U][1U]);
                            }
                            if(_S96)
                            {
                                s2_1[9U][0U] = fma(av_10[5U], q_3[0U][5U], s2_1[9U][0U]);
                            }
                            else
                            {
                                s_2[9U][0U] = fma(av_10[5U], q_3[0U][5U], s_2[9U][0U]);
                            }
                            if(_S96)
                            {
                                s2_1[9U][1U] = fma(av_10[5U], q_3[1U][5U], s2_1[9U][1U]);
                            }
                            else
                            {
                                s_2[9U][1U] = fma(av_10[5U], q_3[1U][5U], s_2[9U][1U]);
                            }
                            if(_S96)
                            {
                                s2_1[9U][0U] = fma(av_10[6U], q_3[0U][6U], s2_1[9U][0U]);
                            }
                            else
                            {
                                s_2[9U][0U] = fma(av_10[6U], q_3[0U][6U], s_2[9U][0U]);
                            }
                            if(_S96)
                            {
                                s2_1[9U][1U] = fma(av_10[6U], q_3[1U][6U], s2_1[9U][1U]);
                            }
                            else
                            {
                                s_2[9U][1U] = fma(av_10[6U], q_3[1U][6U], s_2[9U][1U]);
                            }
                            if(_S96)
                            {
                                s2_1[9U][0U] = fma(av_10[7U], q_3[0U][7U], s2_1[9U][0U]);
                            }
                            else
                            {
                                s_2[9U][0U] = fma(av_10[7U], q_3[0U][7U], s_2[9U][0U]);
                            }
                            if(_S96)
                            {
                                s2_1[9U][1U] = fma(av_10[7U], q_3[1U][7U], s2_1[9U][1U]);
                            }
                            else
                            {
                                s_2[9U][1U] = fma(av_10[7U], q_3[1U][7U], s_2[9U][1U]);
                            }
                            _S72 = int(4);
                            break;
                        }
                        if(_S72 != int(4))
                        {
                            _S71 = _S72;
                            break;
                        }
                        _S71 = int(3);
                        break;
                    }
                    if(_S71 != int(3))
                    {
                        break;
                    }
                    for(;;)
                    {
                        for(;;)
                        {
                            if(10U >= _S55)
                            {
                                _S70 = int(2);
                                break;
                            }
                            thread array<float, int(8)> av_11;
                            load8A_0(_S97 + 10U * (&kernelContext_14)->p_0->lda_1 + _S95, &av_11, &kernelContext_14);
                            if(_S96)
                            {
                                s2_1[10U][0U] = fma(av_11[0U], q_3[0U][0U], s2_1[10U][0U]);
                            }
                            else
                            {
                                s_2[10U][0U] = fma(av_11[0U], q_3[0U][0U], s_2[10U][0U]);
                            }
                            if(_S96)
                            {
                                s2_1[10U][1U] = fma(av_11[0U], q_3[1U][0U], s2_1[10U][1U]);
                            }
                            else
                            {
                                s_2[10U][1U] = fma(av_11[0U], q_3[1U][0U], s_2[10U][1U]);
                            }
                            if(_S96)
                            {
                                s2_1[10U][0U] = fma(av_11[1U], q_3[0U][1U], s2_1[10U][0U]);
                            }
                            else
                            {
                                s_2[10U][0U] = fma(av_11[1U], q_3[0U][1U], s_2[10U][0U]);
                            }
                            if(_S96)
                            {
                                s2_1[10U][1U] = fma(av_11[1U], q_3[1U][1U], s2_1[10U][1U]);
                            }
                            else
                            {
                                s_2[10U][1U] = fma(av_11[1U], q_3[1U][1U], s_2[10U][1U]);
                            }
                            if(_S96)
                            {
                                s2_1[10U][0U] = fma(av_11[2U], q_3[0U][2U], s2_1[10U][0U]);
                            }
                            else
                            {
                                s_2[10U][0U] = fma(av_11[2U], q_3[0U][2U], s_2[10U][0U]);
                            }
                            if(_S96)
                            {
                                s2_1[10U][1U] = fma(av_11[2U], q_3[1U][2U], s2_1[10U][1U]);
                            }
                            else
                            {
                                s_2[10U][1U] = fma(av_11[2U], q_3[1U][2U], s_2[10U][1U]);
                            }
                            if(_S96)
                            {
                                s2_1[10U][0U] = fma(av_11[3U], q_3[0U][3U], s2_1[10U][0U]);
                            }
                            else
                            {
                                s_2[10U][0U] = fma(av_11[3U], q_3[0U][3U], s_2[10U][0U]);
                            }
                            if(_S96)
                            {
                                s2_1[10U][1U] = fma(av_11[3U], q_3[1U][3U], s2_1[10U][1U]);
                            }
                            else
                            {
                                s_2[10U][1U] = fma(av_11[3U], q_3[1U][3U], s_2[10U][1U]);
                            }
                            if(_S96)
                            {
                                s2_1[10U][0U] = fma(av_11[4U], q_3[0U][4U], s2_1[10U][0U]);
                            }
                            else
                            {
                                s_2[10U][0U] = fma(av_11[4U], q_3[0U][4U], s_2[10U][0U]);
                            }
                            if(_S96)
                            {
                                s2_1[10U][1U] = fma(av_11[4U], q_3[1U][4U], s2_1[10U][1U]);
                            }
                            else
                            {
                                s_2[10U][1U] = fma(av_11[4U], q_3[1U][4U], s_2[10U][1U]);
                            }
                            if(_S96)
                            {
                                s2_1[10U][0U] = fma(av_11[5U], q_3[0U][5U], s2_1[10U][0U]);
                            }
                            else
                            {
                                s_2[10U][0U] = fma(av_11[5U], q_3[0U][5U], s_2[10U][0U]);
                            }
                            if(_S96)
                            {
                                s2_1[10U][1U] = fma(av_11[5U], q_3[1U][5U], s2_1[10U][1U]);
                            }
                            else
                            {
                                s_2[10U][1U] = fma(av_11[5U], q_3[1U][5U], s_2[10U][1U]);
                            }
                            if(_S96)
                            {
                                s2_1[10U][0U] = fma(av_11[6U], q_3[0U][6U], s2_1[10U][0U]);
                            }
                            else
                            {
                                s_2[10U][0U] = fma(av_11[6U], q_3[0U][6U], s_2[10U][0U]);
                            }
                            if(_S96)
                            {
                                s2_1[10U][1U] = fma(av_11[6U], q_3[1U][6U], s2_1[10U][1U]);
                            }
                            else
                            {
                                s_2[10U][1U] = fma(av_11[6U], q_3[1U][6U], s_2[10U][1U]);
                            }
                            if(_S96)
                            {
                                s2_1[10U][0U] = fma(av_11[7U], q_3[0U][7U], s2_1[10U][0U]);
                            }
                            else
                            {
                                s_2[10U][0U] = fma(av_11[7U], q_3[0U][7U], s_2[10U][0U]);
                            }
                            if(_S96)
                            {
                                s2_1[10U][1U] = fma(av_11[7U], q_3[1U][7U], s2_1[10U][1U]);
                            }
                            else
                            {
                                s_2[10U][1U] = fma(av_11[7U], q_3[1U][7U], s_2[10U][1U]);
                            }
                            _S70 = int(4);
                            break;
                        }
                        if(_S70 != int(4))
                        {
                            _S69 = _S70;
                            break;
                        }
                        _S69 = int(3);
                        break;
                    }
                    if(_S69 != int(3))
                    {
                        break;
                    }
                    for(;;)
                    {
                        for(;;)
                        {
                            if(11U >= _S55)
                            {
                                _S68 = int(2);
                                break;
                            }
                            thread array<float, int(8)> av_12;
                            load8A_0(_S97 + 11U * (&kernelContext_14)->p_0->lda_1 + _S95, &av_12, &kernelContext_14);
                            if(_S96)
                            {
                                s2_1[11U][0U] = fma(av_12[0U], q_3[0U][0U], s2_1[11U][0U]);
                            }
                            else
                            {
                                s_2[11U][0U] = fma(av_12[0U], q_3[0U][0U], s_2[11U][0U]);
                            }
                            if(_S96)
                            {
                                s2_1[11U][1U] = fma(av_12[0U], q_3[1U][0U], s2_1[11U][1U]);
                            }
                            else
                            {
                                s_2[11U][1U] = fma(av_12[0U], q_3[1U][0U], s_2[11U][1U]);
                            }
                            if(_S96)
                            {
                                s2_1[11U][0U] = fma(av_12[1U], q_3[0U][1U], s2_1[11U][0U]);
                            }
                            else
                            {
                                s_2[11U][0U] = fma(av_12[1U], q_3[0U][1U], s_2[11U][0U]);
                            }
                            if(_S96)
                            {
                                s2_1[11U][1U] = fma(av_12[1U], q_3[1U][1U], s2_1[11U][1U]);
                            }
                            else
                            {
                                s_2[11U][1U] = fma(av_12[1U], q_3[1U][1U], s_2[11U][1U]);
                            }
                            if(_S96)
                            {
                                s2_1[11U][0U] = fma(av_12[2U], q_3[0U][2U], s2_1[11U][0U]);
                            }
                            else
                            {
                                s_2[11U][0U] = fma(av_12[2U], q_3[0U][2U], s_2[11U][0U]);
                            }
                            if(_S96)
                            {
                                s2_1[11U][1U] = fma(av_12[2U], q_3[1U][2U], s2_1[11U][1U]);
                            }
                            else
                            {
                                s_2[11U][1U] = fma(av_12[2U], q_3[1U][2U], s_2[11U][1U]);
                            }
                            if(_S96)
                            {
                                s2_1[11U][0U] = fma(av_12[3U], q_3[0U][3U], s2_1[11U][0U]);
                            }
                            else
                            {
                                s_2[11U][0U] = fma(av_12[3U], q_3[0U][3U], s_2[11U][0U]);
                            }
                            if(_S96)
                            {
                                s2_1[11U][1U] = fma(av_12[3U], q_3[1U][3U], s2_1[11U][1U]);
                            }
                            else
                            {
                                s_2[11U][1U] = fma(av_12[3U], q_3[1U][3U], s_2[11U][1U]);
                            }
                            if(_S96)
                            {
                                s2_1[11U][0U] = fma(av_12[4U], q_3[0U][4U], s2_1[11U][0U]);
                            }
                            else
                            {
                                s_2[11U][0U] = fma(av_12[4U], q_3[0U][4U], s_2[11U][0U]);
                            }
                            if(_S96)
                            {
                                s2_1[11U][1U] = fma(av_12[4U], q_3[1U][4U], s2_1[11U][1U]);
                            }
                            else
                            {
                                s_2[11U][1U] = fma(av_12[4U], q_3[1U][4U], s_2[11U][1U]);
                            }
                            if(_S96)
                            {
                                s2_1[11U][0U] = fma(av_12[5U], q_3[0U][5U], s2_1[11U][0U]);
                            }
                            else
                            {
                                s_2[11U][0U] = fma(av_12[5U], q_3[0U][5U], s_2[11U][0U]);
                            }
                            if(_S96)
                            {
                                s2_1[11U][1U] = fma(av_12[5U], q_3[1U][5U], s2_1[11U][1U]);
                            }
                            else
                            {
                                s_2[11U][1U] = fma(av_12[5U], q_3[1U][5U], s_2[11U][1U]);
                            }
                            if(_S96)
                            {
                                s2_1[11U][0U] = fma(av_12[6U], q_3[0U][6U], s2_1[11U][0U]);
                            }
                            else
                            {
                                s_2[11U][0U] = fma(av_12[6U], q_3[0U][6U], s_2[11U][0U]);
                            }
                            if(_S96)
                            {
                                s2_1[11U][1U] = fma(av_12[6U], q_3[1U][6U], s2_1[11U][1U]);
                            }
                            else
                            {
                                s_2[11U][1U] = fma(av_12[6U], q_3[1U][6U], s_2[11U][1U]);
                            }
                            if(_S96)
                            {
                                s2_1[11U][0U] = fma(av_12[7U], q_3[0U][7U], s2_1[11U][0U]);
                            }
                            else
                            {
                                s_2[11U][0U] = fma(av_12[7U], q_3[0U][7U], s_2[11U][0U]);
                            }
                            if(_S96)
                            {
                                s2_1[11U][1U] = fma(av_12[7U], q_3[1U][7U], s2_1[11U][1U]);
                            }
                            else
                            {
                                s_2[11U][1U] = fma(av_12[7U], q_3[1U][7U], s_2[11U][1U]);
                            }
                            _S68 = int(4);
                            break;
                        }
                        if(_S68 != int(4))
                        {
                            _S67 = _S68;
                            break;
                        }
                        _S67 = int(3);
                        break;
                    }
                    if(_S67 != int(3))
                    {
                        break;
                    }
                    for(;;)
                    {
                        for(;;)
                        {
                            if(12U >= _S55)
                            {
                                _S66 = int(2);
                                break;
                            }
                            thread array<float, int(8)> av_13;
                            load8A_0(_S97 + 12U * (&kernelContext_14)->p_0->lda_1 + _S95, &av_13, &kernelContext_14);
                            if(_S96)
                            {
                                s2_1[12U][0U] = fma(av_13[0U], q_3[0U][0U], s2_1[12U][0U]);
                            }
                            else
                            {
                                s_2[12U][0U] = fma(av_13[0U], q_3[0U][0U], s_2[12U][0U]);
                            }
                            if(_S96)
                            {
                                s2_1[12U][1U] = fma(av_13[0U], q_3[1U][0U], s2_1[12U][1U]);
                            }
                            else
                            {
                                s_2[12U][1U] = fma(av_13[0U], q_3[1U][0U], s_2[12U][1U]);
                            }
                            if(_S96)
                            {
                                s2_1[12U][0U] = fma(av_13[1U], q_3[0U][1U], s2_1[12U][0U]);
                            }
                            else
                            {
                                s_2[12U][0U] = fma(av_13[1U], q_3[0U][1U], s_2[12U][0U]);
                            }
                            if(_S96)
                            {
                                s2_1[12U][1U] = fma(av_13[1U], q_3[1U][1U], s2_1[12U][1U]);
                            }
                            else
                            {
                                s_2[12U][1U] = fma(av_13[1U], q_3[1U][1U], s_2[12U][1U]);
                            }
                            if(_S96)
                            {
                                s2_1[12U][0U] = fma(av_13[2U], q_3[0U][2U], s2_1[12U][0U]);
                            }
                            else
                            {
                                s_2[12U][0U] = fma(av_13[2U], q_3[0U][2U], s_2[12U][0U]);
                            }
                            if(_S96)
                            {
                                s2_1[12U][1U] = fma(av_13[2U], q_3[1U][2U], s2_1[12U][1U]);
                            }
                            else
                            {
                                s_2[12U][1U] = fma(av_13[2U], q_3[1U][2U], s_2[12U][1U]);
                            }
                            if(_S96)
                            {
                                s2_1[12U][0U] = fma(av_13[3U], q_3[0U][3U], s2_1[12U][0U]);
                            }
                            else
                            {
                                s_2[12U][0U] = fma(av_13[3U], q_3[0U][3U], s_2[12U][0U]);
                            }
                            if(_S96)
                            {
                                s2_1[12U][1U] = fma(av_13[3U], q_3[1U][3U], s2_1[12U][1U]);
                            }
                            else
                            {
                                s_2[12U][1U] = fma(av_13[3U], q_3[1U][3U], s_2[12U][1U]);
                            }
                            if(_S96)
                            {
                                s2_1[12U][0U] = fma(av_13[4U], q_3[0U][4U], s2_1[12U][0U]);
                            }
                            else
                            {
                                s_2[12U][0U] = fma(av_13[4U], q_3[0U][4U], s_2[12U][0U]);
                            }
                            if(_S96)
                            {
                                s2_1[12U][1U] = fma(av_13[4U], q_3[1U][4U], s2_1[12U][1U]);
                            }
                            else
                            {
                                s_2[12U][1U] = fma(av_13[4U], q_3[1U][4U], s_2[12U][1U]);
                            }
                            if(_S96)
                            {
                                s2_1[12U][0U] = fma(av_13[5U], q_3[0U][5U], s2_1[12U][0U]);
                            }
                            else
                            {
                                s_2[12U][0U] = fma(av_13[5U], q_3[0U][5U], s_2[12U][0U]);
                            }
                            if(_S96)
                            {
                                s2_1[12U][1U] = fma(av_13[5U], q_3[1U][5U], s2_1[12U][1U]);
                            }
                            else
                            {
                                s_2[12U][1U] = fma(av_13[5U], q_3[1U][5U], s_2[12U][1U]);
                            }
                            if(_S96)
                            {
                                s2_1[12U][0U] = fma(av_13[6U], q_3[0U][6U], s2_1[12U][0U]);
                            }
                            else
                            {
                                s_2[12U][0U] = fma(av_13[6U], q_3[0U][6U], s_2[12U][0U]);
                            }
                            if(_S96)
                            {
                                s2_1[12U][1U] = fma(av_13[6U], q_3[1U][6U], s2_1[12U][1U]);
                            }
                            else
                            {
                                s_2[12U][1U] = fma(av_13[6U], q_3[1U][6U], s_2[12U][1U]);
                            }
                            if(_S96)
                            {
                                s2_1[12U][0U] = fma(av_13[7U], q_3[0U][7U], s2_1[12U][0U]);
                            }
                            else
                            {
                                s_2[12U][0U] = fma(av_13[7U], q_3[0U][7U], s_2[12U][0U]);
                            }
                            if(_S96)
                            {
                                s2_1[12U][1U] = fma(av_13[7U], q_3[1U][7U], s2_1[12U][1U]);
                            }
                            else
                            {
                                s_2[12U][1U] = fma(av_13[7U], q_3[1U][7U], s_2[12U][1U]);
                            }
                            _S66 = int(4);
                            break;
                        }
                        if(_S66 != int(4))
                        {
                            _S65 = _S66;
                            break;
                        }
                        _S65 = int(3);
                        break;
                    }
                    if(_S65 != int(3))
                    {
                        break;
                    }
                    for(;;)
                    {
                        for(;;)
                        {
                            if(13U >= _S55)
                            {
                                _S64 = int(2);
                                break;
                            }
                            thread array<float, int(8)> av_14;
                            load8A_0(_S97 + 13U * (&kernelContext_14)->p_0->lda_1 + _S95, &av_14, &kernelContext_14);
                            if(_S96)
                            {
                                s2_1[13U][0U] = fma(av_14[0U], q_3[0U][0U], s2_1[13U][0U]);
                            }
                            else
                            {
                                s_2[13U][0U] = fma(av_14[0U], q_3[0U][0U], s_2[13U][0U]);
                            }
                            if(_S96)
                            {
                                s2_1[13U][1U] = fma(av_14[0U], q_3[1U][0U], s2_1[13U][1U]);
                            }
                            else
                            {
                                s_2[13U][1U] = fma(av_14[0U], q_3[1U][0U], s_2[13U][1U]);
                            }
                            if(_S96)
                            {
                                s2_1[13U][0U] = fma(av_14[1U], q_3[0U][1U], s2_1[13U][0U]);
                            }
                            else
                            {
                                s_2[13U][0U] = fma(av_14[1U], q_3[0U][1U], s_2[13U][0U]);
                            }
                            if(_S96)
                            {
                                s2_1[13U][1U] = fma(av_14[1U], q_3[1U][1U], s2_1[13U][1U]);
                            }
                            else
                            {
                                s_2[13U][1U] = fma(av_14[1U], q_3[1U][1U], s_2[13U][1U]);
                            }
                            if(_S96)
                            {
                                s2_1[13U][0U] = fma(av_14[2U], q_3[0U][2U], s2_1[13U][0U]);
                            }
                            else
                            {
                                s_2[13U][0U] = fma(av_14[2U], q_3[0U][2U], s_2[13U][0U]);
                            }
                            if(_S96)
                            {
                                s2_1[13U][1U] = fma(av_14[2U], q_3[1U][2U], s2_1[13U][1U]);
                            }
                            else
                            {
                                s_2[13U][1U] = fma(av_14[2U], q_3[1U][2U], s_2[13U][1U]);
                            }
                            if(_S96)
                            {
                                s2_1[13U][0U] = fma(av_14[3U], q_3[0U][3U], s2_1[13U][0U]);
                            }
                            else
                            {
                                s_2[13U][0U] = fma(av_14[3U], q_3[0U][3U], s_2[13U][0U]);
                            }
                            if(_S96)
                            {
                                s2_1[13U][1U] = fma(av_14[3U], q_3[1U][3U], s2_1[13U][1U]);
                            }
                            else
                            {
                                s_2[13U][1U] = fma(av_14[3U], q_3[1U][3U], s_2[13U][1U]);
                            }
                            if(_S96)
                            {
                                s2_1[13U][0U] = fma(av_14[4U], q_3[0U][4U], s2_1[13U][0U]);
                            }
                            else
                            {
                                s_2[13U][0U] = fma(av_14[4U], q_3[0U][4U], s_2[13U][0U]);
                            }
                            if(_S96)
                            {
                                s2_1[13U][1U] = fma(av_14[4U], q_3[1U][4U], s2_1[13U][1U]);
                            }
                            else
                            {
                                s_2[13U][1U] = fma(av_14[4U], q_3[1U][4U], s_2[13U][1U]);
                            }
                            if(_S96)
                            {
                                s2_1[13U][0U] = fma(av_14[5U], q_3[0U][5U], s2_1[13U][0U]);
                            }
                            else
                            {
                                s_2[13U][0U] = fma(av_14[5U], q_3[0U][5U], s_2[13U][0U]);
                            }
                            if(_S96)
                            {
                                s2_1[13U][1U] = fma(av_14[5U], q_3[1U][5U], s2_1[13U][1U]);
                            }
                            else
                            {
                                s_2[13U][1U] = fma(av_14[5U], q_3[1U][5U], s_2[13U][1U]);
                            }
                            if(_S96)
                            {
                                s2_1[13U][0U] = fma(av_14[6U], q_3[0U][6U], s2_1[13U][0U]);
                            }
                            else
                            {
                                s_2[13U][0U] = fma(av_14[6U], q_3[0U][6U], s_2[13U][0U]);
                            }
                            if(_S96)
                            {
                                s2_1[13U][1U] = fma(av_14[6U], q_3[1U][6U], s2_1[13U][1U]);
                            }
                            else
                            {
                                s_2[13U][1U] = fma(av_14[6U], q_3[1U][6U], s_2[13U][1U]);
                            }
                            if(_S96)
                            {
                                s2_1[13U][0U] = fma(av_14[7U], q_3[0U][7U], s2_1[13U][0U]);
                            }
                            else
                            {
                                s_2[13U][0U] = fma(av_14[7U], q_3[0U][7U], s_2[13U][0U]);
                            }
                            if(_S96)
                            {
                                s2_1[13U][1U] = fma(av_14[7U], q_3[1U][7U], s2_1[13U][1U]);
                            }
                            else
                            {
                                s_2[13U][1U] = fma(av_14[7U], q_3[1U][7U], s_2[13U][1U]);
                            }
                            _S64 = int(4);
                            break;
                        }
                        if(_S64 != int(4))
                        {
                            _S63 = _S64;
                            break;
                        }
                        _S63 = int(3);
                        break;
                    }
                    if(_S63 != int(3))
                    {
                        break;
                    }
                    for(;;)
                    {
                        for(;;)
                        {
                            if(14U >= _S55)
                            {
                                _S62 = int(2);
                                break;
                            }
                            thread array<float, int(8)> av_15;
                            load8A_0(_S97 + 14U * (&kernelContext_14)->p_0->lda_1 + _S95, &av_15, &kernelContext_14);
                            if(_S96)
                            {
                                s2_1[14U][0U] = fma(av_15[0U], q_3[0U][0U], s2_1[14U][0U]);
                            }
                            else
                            {
                                s_2[14U][0U] = fma(av_15[0U], q_3[0U][0U], s_2[14U][0U]);
                            }
                            if(_S96)
                            {
                                s2_1[14U][1U] = fma(av_15[0U], q_3[1U][0U], s2_1[14U][1U]);
                            }
                            else
                            {
                                s_2[14U][1U] = fma(av_15[0U], q_3[1U][0U], s_2[14U][1U]);
                            }
                            if(_S96)
                            {
                                s2_1[14U][0U] = fma(av_15[1U], q_3[0U][1U], s2_1[14U][0U]);
                            }
                            else
                            {
                                s_2[14U][0U] = fma(av_15[1U], q_3[0U][1U], s_2[14U][0U]);
                            }
                            if(_S96)
                            {
                                s2_1[14U][1U] = fma(av_15[1U], q_3[1U][1U], s2_1[14U][1U]);
                            }
                            else
                            {
                                s_2[14U][1U] = fma(av_15[1U], q_3[1U][1U], s_2[14U][1U]);
                            }
                            if(_S96)
                            {
                                s2_1[14U][0U] = fma(av_15[2U], q_3[0U][2U], s2_1[14U][0U]);
                            }
                            else
                            {
                                s_2[14U][0U] = fma(av_15[2U], q_3[0U][2U], s_2[14U][0U]);
                            }
                            if(_S96)
                            {
                                s2_1[14U][1U] = fma(av_15[2U], q_3[1U][2U], s2_1[14U][1U]);
                            }
                            else
                            {
                                s_2[14U][1U] = fma(av_15[2U], q_3[1U][2U], s_2[14U][1U]);
                            }
                            if(_S96)
                            {
                                s2_1[14U][0U] = fma(av_15[3U], q_3[0U][3U], s2_1[14U][0U]);
                            }
                            else
                            {
                                s_2[14U][0U] = fma(av_15[3U], q_3[0U][3U], s_2[14U][0U]);
                            }
                            if(_S96)
                            {
                                s2_1[14U][1U] = fma(av_15[3U], q_3[1U][3U], s2_1[14U][1U]);
                            }
                            else
                            {
                                s_2[14U][1U] = fma(av_15[3U], q_3[1U][3U], s_2[14U][1U]);
                            }
                            if(_S96)
                            {
                                s2_1[14U][0U] = fma(av_15[4U], q_3[0U][4U], s2_1[14U][0U]);
                            }
                            else
                            {
                                s_2[14U][0U] = fma(av_15[4U], q_3[0U][4U], s_2[14U][0U]);
                            }
                            if(_S96)
                            {
                                s2_1[14U][1U] = fma(av_15[4U], q_3[1U][4U], s2_1[14U][1U]);
                            }
                            else
                            {
                                s_2[14U][1U] = fma(av_15[4U], q_3[1U][4U], s_2[14U][1U]);
                            }
                            if(_S96)
                            {
                                s2_1[14U][0U] = fma(av_15[5U], q_3[0U][5U], s2_1[14U][0U]);
                            }
                            else
                            {
                                s_2[14U][0U] = fma(av_15[5U], q_3[0U][5U], s_2[14U][0U]);
                            }
                            if(_S96)
                            {
                                s2_1[14U][1U] = fma(av_15[5U], q_3[1U][5U], s2_1[14U][1U]);
                            }
                            else
                            {
                                s_2[14U][1U] = fma(av_15[5U], q_3[1U][5U], s_2[14U][1U]);
                            }
                            if(_S96)
                            {
                                s2_1[14U][0U] = fma(av_15[6U], q_3[0U][6U], s2_1[14U][0U]);
                            }
                            else
                            {
                                s_2[14U][0U] = fma(av_15[6U], q_3[0U][6U], s_2[14U][0U]);
                            }
                            if(_S96)
                            {
                                s2_1[14U][1U] = fma(av_15[6U], q_3[1U][6U], s2_1[14U][1U]);
                            }
                            else
                            {
                                s_2[14U][1U] = fma(av_15[6U], q_3[1U][6U], s_2[14U][1U]);
                            }
                            if(_S96)
                            {
                                s2_1[14U][0U] = fma(av_15[7U], q_3[0U][7U], s2_1[14U][0U]);
                            }
                            else
                            {
                                s_2[14U][0U] = fma(av_15[7U], q_3[0U][7U], s_2[14U][0U]);
                            }
                            if(_S96)
                            {
                                s2_1[14U][1U] = fma(av_15[7U], q_3[1U][7U], s2_1[14U][1U]);
                            }
                            else
                            {
                                s_2[14U][1U] = fma(av_15[7U], q_3[1U][7U], s_2[14U][1U]);
                            }
                            _S62 = int(4);
                            break;
                        }
                        if(_S62 != int(4))
                        {
                            _S61 = _S62;
                            break;
                        }
                        _S61 = int(3);
                        break;
                    }
                    if(_S61 != int(3))
                    {
                        break;
                    }
                    for(;;)
                    {
                        for(;;)
                        {
                            if(15U >= _S55)
                            {
                                _S60 = int(2);
                                break;
                            }
                            thread array<float, int(8)> av_16;
                            load8A_0(_S97 + 15U * (&kernelContext_14)->p_0->lda_1 + _S95, &av_16, &kernelContext_14);
                            if(_S96)
                            {
                                s2_1[15U][0U] = fma(av_16[0U], q_3[0U][0U], s2_1[15U][0U]);
                            }
                            else
                            {
                                s_2[15U][0U] = fma(av_16[0U], q_3[0U][0U], s_2[15U][0U]);
                            }
                            if(_S96)
                            {
                                s2_1[15U][1U] = fma(av_16[0U], q_3[1U][0U], s2_1[15U][1U]);
                            }
                            else
                            {
                                s_2[15U][1U] = fma(av_16[0U], q_3[1U][0U], s_2[15U][1U]);
                            }
                            if(_S96)
                            {
                                s2_1[15U][0U] = fma(av_16[1U], q_3[0U][1U], s2_1[15U][0U]);
                            }
                            else
                            {
                                s_2[15U][0U] = fma(av_16[1U], q_3[0U][1U], s_2[15U][0U]);
                            }
                            if(_S96)
                            {
                                s2_1[15U][1U] = fma(av_16[1U], q_3[1U][1U], s2_1[15U][1U]);
                            }
                            else
                            {
                                s_2[15U][1U] = fma(av_16[1U], q_3[1U][1U], s_2[15U][1U]);
                            }
                            if(_S96)
                            {
                                s2_1[15U][0U] = fma(av_16[2U], q_3[0U][2U], s2_1[15U][0U]);
                            }
                            else
                            {
                                s_2[15U][0U] = fma(av_16[2U], q_3[0U][2U], s_2[15U][0U]);
                            }
                            if(_S96)
                            {
                                s2_1[15U][1U] = fma(av_16[2U], q_3[1U][2U], s2_1[15U][1U]);
                            }
                            else
                            {
                                s_2[15U][1U] = fma(av_16[2U], q_3[1U][2U], s_2[15U][1U]);
                            }
                            if(_S96)
                            {
                                s2_1[15U][0U] = fma(av_16[3U], q_3[0U][3U], s2_1[15U][0U]);
                            }
                            else
                            {
                                s_2[15U][0U] = fma(av_16[3U], q_3[0U][3U], s_2[15U][0U]);
                            }
                            if(_S96)
                            {
                                s2_1[15U][1U] = fma(av_16[3U], q_3[1U][3U], s2_1[15U][1U]);
                            }
                            else
                            {
                                s_2[15U][1U] = fma(av_16[3U], q_3[1U][3U], s_2[15U][1U]);
                            }
                            if(_S96)
                            {
                                s2_1[15U][0U] = fma(av_16[4U], q_3[0U][4U], s2_1[15U][0U]);
                            }
                            else
                            {
                                s_2[15U][0U] = fma(av_16[4U], q_3[0U][4U], s_2[15U][0U]);
                            }
                            if(_S96)
                            {
                                s2_1[15U][1U] = fma(av_16[4U], q_3[1U][4U], s2_1[15U][1U]);
                            }
                            else
                            {
                                s_2[15U][1U] = fma(av_16[4U], q_3[1U][4U], s_2[15U][1U]);
                            }
                            if(_S96)
                            {
                                s2_1[15U][0U] = fma(av_16[5U], q_3[0U][5U], s2_1[15U][0U]);
                            }
                            else
                            {
                                s_2[15U][0U] = fma(av_16[5U], q_3[0U][5U], s_2[15U][0U]);
                            }
                            if(_S96)
                            {
                                s2_1[15U][1U] = fma(av_16[5U], q_3[1U][5U], s2_1[15U][1U]);
                            }
                            else
                            {
                                s_2[15U][1U] = fma(av_16[5U], q_3[1U][5U], s_2[15U][1U]);
                            }
                            if(_S96)
                            {
                                s2_1[15U][0U] = fma(av_16[6U], q_3[0U][6U], s2_1[15U][0U]);
                            }
                            else
                            {
                                s_2[15U][0U] = fma(av_16[6U], q_3[0U][6U], s_2[15U][0U]);
                            }
                            if(_S96)
                            {
                                s2_1[15U][1U] = fma(av_16[6U], q_3[1U][6U], s2_1[15U][1U]);
                            }
                            else
                            {
                                s_2[15U][1U] = fma(av_16[6U], q_3[1U][6U], s_2[15U][1U]);
                            }
                            if(_S96)
                            {
                                s2_1[15U][0U] = fma(av_16[7U], q_3[0U][7U], s2_1[15U][0U]);
                            }
                            else
                            {
                                s_2[15U][0U] = fma(av_16[7U], q_3[0U][7U], s_2[15U][0U]);
                            }
                            if(_S96)
                            {
                                s2_1[15U][1U] = fma(av_16[7U], q_3[1U][7U], s2_1[15U][1U]);
                            }
                            else
                            {
                                s_2[15U][1U] = fma(av_16[7U], q_3[1U][7U], s_2[15U][1U]);
                            }
                            _S60 = int(4);
                            break;
                        }
                        if(_S60 != int(4))
                        {
                            _S59 = _S60;
                            break;
                        }
                        _S59 = int(3);
                        break;
                    }
                    if(_S59 != int(3))
                    {
                        break;
                    }
                    break;
                }
                w_11 = w_11 + 8U;
            }
            for(;;)
            {
                for(;;)
                {
                    for(;;)
                    {
                        if(0U >= _S55)
                        {
                            _S90 = int(1);
                            _S91 = 0U;
                            break;
                        }
                        sumA_2[0U] = (*(&kernelContext_14)->sharedUnitSums_0)[i_2];
                        acc_2[0U][0U] = addTerms_0(acc_2[0U][0U], s_2[0U][0U], s2_1[0U][0U], sumA_2[0U], sc_4[0U]);
                        acc_2[0U][1U] = addTerms_0(acc_2[0U][1U], s_2[0U][1U], s2_1[0U][1U], sumA_2[0U], sc_4[1U]);
                        _S90 = int(3);
                        _S91 = i_2;
                        break;
                    }
                    if(_S90 != int(3))
                    {
                        _S89 = _S90;
                        break;
                    }
                    _S89 = int(2);
                    break;
                }
                if(_S89 != int(2))
                {
                    break;
                }
                for(;;)
                {
                    for(;;)
                    {
                        if(1U >= _S55)
                        {
                            _S88 = int(1);
                            break;
                        }
                        sumA_2[1U] = (*(&kernelContext_14)->sharedUnitSums_0)[_S91];
                        acc_2[1U][0U] = addTerms_0(acc_2[1U][0U], s_2[1U][0U], s2_1[1U][0U], sumA_2[1U], sc_4[0U]);
                        acc_2[1U][1U] = addTerms_0(acc_2[1U][1U], s_2[1U][1U], s2_1[1U][1U], sumA_2[1U], sc_4[1U]);
                        _S88 = int(3);
                        break;
                    }
                    if(_S88 != int(3))
                    {
                        _S87 = _S88;
                        break;
                    }
                    _S87 = int(2);
                    break;
                }
                if(_S87 != int(2))
                {
                    break;
                }
                for(;;)
                {
                    for(;;)
                    {
                        if(2U >= _S55)
                        {
                            _S86 = int(1);
                            break;
                        }
                        sumA_2[2U] = (*(&kernelContext_14)->sharedUnitSums_0)[_S91];
                        acc_2[2U][0U] = addTerms_0(acc_2[2U][0U], s_2[2U][0U], s2_1[2U][0U], sumA_2[2U], sc_4[0U]);
                        acc_2[2U][1U] = addTerms_0(acc_2[2U][1U], s_2[2U][1U], s2_1[2U][1U], sumA_2[2U], sc_4[1U]);
                        _S86 = int(3);
                        break;
                    }
                    if(_S86 != int(3))
                    {
                        _S85 = _S86;
                        break;
                    }
                    _S85 = int(2);
                    break;
                }
                if(_S85 != int(2))
                {
                    break;
                }
                for(;;)
                {
                    for(;;)
                    {
                        if(3U >= _S55)
                        {
                            _S84 = int(1);
                            break;
                        }
                        sumA_2[3U] = (*(&kernelContext_14)->sharedUnitSums_0)[_S91];
                        acc_2[3U][0U] = addTerms_0(acc_2[3U][0U], s_2[3U][0U], s2_1[3U][0U], sumA_2[3U], sc_4[0U]);
                        acc_2[3U][1U] = addTerms_0(acc_2[3U][1U], s_2[3U][1U], s2_1[3U][1U], sumA_2[3U], sc_4[1U]);
                        _S84 = int(3);
                        break;
                    }
                    if(_S84 != int(3))
                    {
                        _S83 = _S84;
                        break;
                    }
                    _S83 = int(2);
                    break;
                }
                if(_S83 != int(2))
                {
                    break;
                }
                for(;;)
                {
                    for(;;)
                    {
                        if(4U >= _S55)
                        {
                            _S82 = int(1);
                            break;
                        }
                        sumA_2[4U] = (*(&kernelContext_14)->sharedUnitSums_0)[_S91];
                        acc_2[4U][0U] = addTerms_0(acc_2[4U][0U], s_2[4U][0U], s2_1[4U][0U], sumA_2[4U], sc_4[0U]);
                        acc_2[4U][1U] = addTerms_0(acc_2[4U][1U], s_2[4U][1U], s2_1[4U][1U], sumA_2[4U], sc_4[1U]);
                        _S82 = int(3);
                        break;
                    }
                    if(_S82 != int(3))
                    {
                        _S81 = _S82;
                        break;
                    }
                    _S81 = int(2);
                    break;
                }
                if(_S81 != int(2))
                {
                    break;
                }
                for(;;)
                {
                    for(;;)
                    {
                        if(5U >= _S55)
                        {
                            _S80 = int(1);
                            break;
                        }
                        sumA_2[5U] = (*(&kernelContext_14)->sharedUnitSums_0)[_S91];
                        acc_2[5U][0U] = addTerms_0(acc_2[5U][0U], s_2[5U][0U], s2_1[5U][0U], sumA_2[5U], sc_4[0U]);
                        acc_2[5U][1U] = addTerms_0(acc_2[5U][1U], s_2[5U][1U], s2_1[5U][1U], sumA_2[5U], sc_4[1U]);
                        _S80 = int(3);
                        break;
                    }
                    if(_S80 != int(3))
                    {
                        _S79 = _S80;
                        break;
                    }
                    _S79 = int(2);
                    break;
                }
                if(_S79 != int(2))
                {
                    break;
                }
                for(;;)
                {
                    for(;;)
                    {
                        if(6U >= _S55)
                        {
                            _S78 = int(1);
                            break;
                        }
                        sumA_2[6U] = (*(&kernelContext_14)->sharedUnitSums_0)[_S91];
                        acc_2[6U][0U] = addTerms_0(acc_2[6U][0U], s_2[6U][0U], s2_1[6U][0U], sumA_2[6U], sc_4[0U]);
                        acc_2[6U][1U] = addTerms_0(acc_2[6U][1U], s_2[6U][1U], s2_1[6U][1U], sumA_2[6U], sc_4[1U]);
                        _S78 = int(3);
                        break;
                    }
                    if(_S78 != int(3))
                    {
                        _S77 = _S78;
                        break;
                    }
                    _S77 = int(2);
                    break;
                }
                if(_S77 != int(2))
                {
                    break;
                }
                for(;;)
                {
                    for(;;)
                    {
                        if(7U >= _S55)
                        {
                            _S76 = int(1);
                            break;
                        }
                        sumA_2[7U] = (*(&kernelContext_14)->sharedUnitSums_0)[_S91];
                        acc_2[7U][0U] = addTerms_0(acc_2[7U][0U], s_2[7U][0U], s2_1[7U][0U], sumA_2[7U], sc_4[0U]);
                        acc_2[7U][1U] = addTerms_0(acc_2[7U][1U], s_2[7U][1U], s2_1[7U][1U], sumA_2[7U], sc_4[1U]);
                        _S76 = int(3);
                        break;
                    }
                    if(_S76 != int(3))
                    {
                        _S75 = _S76;
                        break;
                    }
                    _S75 = int(2);
                    break;
                }
                if(_S75 != int(2))
                {
                    break;
                }
                for(;;)
                {
                    for(;;)
                    {
                        if(8U >= _S55)
                        {
                            _S74 = int(1);
                            break;
                        }
                        sumA_2[8U] = (*(&kernelContext_14)->sharedUnitSums_0)[_S91];
                        acc_2[8U][0U] = addTerms_0(acc_2[8U][0U], s_2[8U][0U], s2_1[8U][0U], sumA_2[8U], sc_4[0U]);
                        acc_2[8U][1U] = addTerms_0(acc_2[8U][1U], s_2[8U][1U], s2_1[8U][1U], sumA_2[8U], sc_4[1U]);
                        _S74 = int(3);
                        break;
                    }
                    if(_S74 != int(3))
                    {
                        _S73 = _S74;
                        break;
                    }
                    _S73 = int(2);
                    break;
                }
                if(_S73 != int(2))
                {
                    break;
                }
                for(;;)
                {
                    for(;;)
                    {
                        if(9U >= _S55)
                        {
                            _S72 = int(1);
                            break;
                        }
                        sumA_2[9U] = (*(&kernelContext_14)->sharedUnitSums_0)[_S91];
                        acc_2[9U][0U] = addTerms_0(acc_2[9U][0U], s_2[9U][0U], s2_1[9U][0U], sumA_2[9U], sc_4[0U]);
                        acc_2[9U][1U] = addTerms_0(acc_2[9U][1U], s_2[9U][1U], s2_1[9U][1U], sumA_2[9U], sc_4[1U]);
                        _S72 = int(3);
                        break;
                    }
                    if(_S72 != int(3))
                    {
                        _S71 = _S72;
                        break;
                    }
                    _S71 = int(2);
                    break;
                }
                if(_S71 != int(2))
                {
                    break;
                }
                for(;;)
                {
                    for(;;)
                    {
                        if(10U >= _S55)
                        {
                            _S70 = int(1);
                            break;
                        }
                        sumA_2[10U] = (*(&kernelContext_14)->sharedUnitSums_0)[_S91];
                        acc_2[10U][0U] = addTerms_0(acc_2[10U][0U], s_2[10U][0U], s2_1[10U][0U], sumA_2[10U], sc_4[0U]);
                        acc_2[10U][1U] = addTerms_0(acc_2[10U][1U], s_2[10U][1U], s2_1[10U][1U], sumA_2[10U], sc_4[1U]);
                        _S70 = int(3);
                        break;
                    }
                    if(_S70 != int(3))
                    {
                        _S69 = _S70;
                        break;
                    }
                    _S69 = int(2);
                    break;
                }
                if(_S69 != int(2))
                {
                    break;
                }
                for(;;)
                {
                    for(;;)
                    {
                        if(11U >= _S55)
                        {
                            _S68 = int(1);
                            break;
                        }
                        sumA_2[11U] = (*(&kernelContext_14)->sharedUnitSums_0)[_S91];
                        acc_2[11U][0U] = addTerms_0(acc_2[11U][0U], s_2[11U][0U], s2_1[11U][0U], sumA_2[11U], sc_4[0U]);
                        acc_2[11U][1U] = addTerms_0(acc_2[11U][1U], s_2[11U][1U], s2_1[11U][1U], sumA_2[11U], sc_4[1U]);
                        _S68 = int(3);
                        break;
                    }
                    if(_S68 != int(3))
                    {
                        _S67 = _S68;
                        break;
                    }
                    _S67 = int(2);
                    break;
                }
                if(_S67 != int(2))
                {
                    break;
                }
                for(;;)
                {
                    for(;;)
                    {
                        if(12U >= _S55)
                        {
                            _S66 = int(1);
                            break;
                        }
                        sumA_2[12U] = (*(&kernelContext_14)->sharedUnitSums_0)[_S91];
                        acc_2[12U][0U] = addTerms_0(acc_2[12U][0U], s_2[12U][0U], s2_1[12U][0U], sumA_2[12U], sc_4[0U]);
                        acc_2[12U][1U] = addTerms_0(acc_2[12U][1U], s_2[12U][1U], s2_1[12U][1U], sumA_2[12U], sc_4[1U]);
                        _S66 = int(3);
                        break;
                    }
                    if(_S66 != int(3))
                    {
                        _S65 = _S66;
                        break;
                    }
                    _S65 = int(2);
                    break;
                }
                if(_S65 != int(2))
                {
                    break;
                }
                for(;;)
                {
                    for(;;)
                    {
                        if(13U >= _S55)
                        {
                            _S64 = int(1);
                            break;
                        }
                        sumA_2[13U] = (*(&kernelContext_14)->sharedUnitSums_0)[_S91];
                        acc_2[13U][0U] = addTerms_0(acc_2[13U][0U], s_2[13U][0U], s2_1[13U][0U], sumA_2[13U], sc_4[0U]);
                        acc_2[13U][1U] = addTerms_0(acc_2[13U][1U], s_2[13U][1U], s2_1[13U][1U], sumA_2[13U], sc_4[1U]);
                        _S64 = int(3);
                        break;
                    }
                    if(_S64 != int(3))
                    {
                        _S63 = _S64;
                        break;
                    }
                    _S63 = int(2);
                    break;
                }
                if(_S63 != int(2))
                {
                    break;
                }
                for(;;)
                {
                    for(;;)
                    {
                        if(14U >= _S55)
                        {
                            _S62 = int(1);
                            break;
                        }
                        sumA_2[14U] = (*(&kernelContext_14)->sharedUnitSums_0)[_S91];
                        acc_2[14U][0U] = addTerms_0(acc_2[14U][0U], s_2[14U][0U], s2_1[14U][0U], sumA_2[14U], sc_4[0U]);
                        acc_2[14U][1U] = addTerms_0(acc_2[14U][1U], s_2[14U][1U], s2_1[14U][1U], sumA_2[14U], sc_4[1U]);
                        _S62 = int(3);
                        break;
                    }
                    if(_S62 != int(3))
                    {
                        _S61 = _S62;
                        break;
                    }
                    _S61 = int(2);
                    break;
                }
                if(_S61 != int(2))
                {
                    break;
                }
                for(;;)
                {
                    for(;;)
                    {
                        if(15U >= _S55)
                        {
                            _S60 = int(1);
                            break;
                        }
                        sumA_2[15U] = (*(&kernelContext_14)->sharedUnitSums_0)[_S91];
                        acc_2[15U][0U] = addTerms_0(acc_2[15U][0U], s_2[15U][0U], s2_1[15U][0U], sumA_2[15U], sc_4[0U]);
                        acc_2[15U][1U] = addTerms_0(acc_2[15U][1U], s_2[15U][1U], s2_1[15U][1U], sumA_2[15U], sc_4[1U]);
                        _S60 = int(3);
                        break;
                    }
                    if(_S60 != int(3))
                    {
                        _S59 = _S60;
                        break;
                    }
                    _S59 = int(2);
                    break;
                }
                if(_S59 != int(2))
                {
                    break;
                }
                break;
            }
            i_2 = i_2 + 32U;
        }
    }
    i_2 = 0U;
    for(;;)
    {
        if(i_2 < _S55)
        {
        }
        else
        {
            break;
        }
        (*(&kernelContext_14)->red_0)[0U][lid_0] = acc_2[i_2][0U];
        (*(&kernelContext_14)->red_0)[1U][lid_0] = acc_2[i_2][1U];
        w_11 = 16U;
        for(;;)
        {
            if(w_11 > 0U)
            {
            }
            else
            {
                break;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if(lane_0 < w_11)
            {
                uint _S98 = lid_0 + w_11;
                (*(&kernelContext_14)->red_0)[0U][lid_0] = (*(&kernelContext_14)->red_0)[0U][lid_0] + (*(&kernelContext_14)->red_0)[0U][_S98];
                (*(&kernelContext_14)->red_0)[1U][lid_0] = (*(&kernelContext_14)->red_0)[1U][lid_0] + (*(&kernelContext_14)->red_0)[1U][_S98];
            }
            w_11 = w_11 / 2U;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if(lane_0 == 0U)
        {
            if(col0_0 < ((&kernelContext_14)->p_0->n_1))
            {
                float _S99 = (*(&kernelContext_14)->red_0)[0U][lid_0];
                thread GemmProblem_0 _S100 = _S54;
                gemmStore_0(&_S100, i_2, col0_0, _S99, &kernelContext_14);
            }
            uint _S101 = col0_0 + 1U;
            if(_S101 < ((&kernelContext_14)->p_0->n_1))
            {
                float _S102 = (*(&kernelContext_14)->red_0)[1U][lid_0];
                thread GemmProblem_0 _S103 = _S54;
                gemmStore_0(&_S103, i_2, _S101, _S102, &kernelContext_14);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        i_2 = i_2 + 1U;
    }
    return;
}

