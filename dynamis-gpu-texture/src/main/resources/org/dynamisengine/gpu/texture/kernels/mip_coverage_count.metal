#pragma METAL fp math_mode(safe)
#pragma METAL fp contract(off)
#include <metal_stdlib>
#include <metal_math>
#include <metal_texture>
using namespace metal;
struct Params_0
{
    uint count_0;
    uint groups_0;
    uint threshold_0;
    uint probe_0;
};

struct KernelContext_0
{
    Params_0 constant* p_0;
    uint device* state_0;
    int4 device* level_0;
    uint device* partial_0;
    array<uint, int(64)> threadgroup* sums_0;
};

[[kernel]] void mip_coverage_count(uint3 sv_groupthreadid_0 [[thread_position_in_threadgroup]], uint3 tid_0 [[thread_position_in_grid]], uint3 group_0 [[threadgroup_position_in_grid]], Params_0 constant* p_1 [[buffer(3)]], uint device* state_1 [[buffer(1)]], int4 device* level_1 [[buffer(0)]], uint device* partial_1 [[buffer(2)]])
{
    thread KernelContext_0 kernelContext_0;
    (&kernelContext_0)->p_0 = p_1;
    (&kernelContext_0)->state_0 = state_1;
    (&kernelContext_0)->level_0 = level_1;
    (&kernelContext_0)->partial_0 = partial_1;
    threadgroup array<uint, int(64)> sums_1;
    (&kernelContext_0)->sums_0 = &sums_1;
    uint sv_groupindex_0 = (sv_groupthreadid_0[int(2)] + sv_groupthreadid_0[int(1)]) * 64U + sv_groupthreadid_0[int(0)];
    uint _S1;
    if((p_1->probe_0) == 0U)
    {
        _S1 = 4194304U;
    }
    else
    {
        if((p_1->probe_0) == 1U)
        {
            _S1 = 0U;
        }
        else
        {
            if((p_1->probe_0) == 2U)
            {
                _S1 = 16777216U;
            }
            else
            {
                _S1 = ((&kernelContext_0)->state_0[int(1)] + (&kernelContext_0)->state_0[int(2)]) / 2U;
            }
        }
    }
    ulong _S2 = ulong((&kernelContext_0)->p_0->threshold_0) << 22U;
    ulong i_0 = ulong(tid_0.x);
    uint hits_0 = 0U;
    for(;;)
    {
        if(i_0 < ulong((&kernelContext_0)->p_0->count_0))
        {
        }
        else
        {
            break;
        }
        uint hits_1 = hits_0 + uint((ulong((&kernelContext_0)->level_0[uint(i_0)].w) * ulong(_S1) + 2097152ULL) >= _S2);
        i_0 = i_0 + ulong((&kernelContext_0)->p_0->groups_0 * 64U);
        hits_0 = hits_1;
    }
    (*(&kernelContext_0)->sums_0)[sv_groupindex_0] = hits_0;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(sv_groupindex_0 < 32U)
    {
        (*(&kernelContext_0)->sums_0)[sv_groupindex_0] = (*(&kernelContext_0)->sums_0)[sv_groupindex_0] + (*(&kernelContext_0)->sums_0)[sv_groupindex_0 + 32U];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(sv_groupindex_0 < 16U)
    {
        (*(&kernelContext_0)->sums_0)[sv_groupindex_0] = (*(&kernelContext_0)->sums_0)[sv_groupindex_0] + (*(&kernelContext_0)->sums_0)[sv_groupindex_0 + 16U];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(sv_groupindex_0 < 8U)
    {
        (*(&kernelContext_0)->sums_0)[sv_groupindex_0] = (*(&kernelContext_0)->sums_0)[sv_groupindex_0] + (*(&kernelContext_0)->sums_0)[sv_groupindex_0 + 8U];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(sv_groupindex_0 < 4U)
    {
        (*(&kernelContext_0)->sums_0)[sv_groupindex_0] = (*(&kernelContext_0)->sums_0)[sv_groupindex_0] + (*(&kernelContext_0)->sums_0)[sv_groupindex_0 + 4U];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(sv_groupindex_0 < 2U)
    {
        (*(&kernelContext_0)->sums_0)[sv_groupindex_0] = (*(&kernelContext_0)->sums_0)[sv_groupindex_0] + (*(&kernelContext_0)->sums_0)[sv_groupindex_0 + 2U];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(sv_groupindex_0 < 1U)
    {
        (*(&kernelContext_0)->sums_0)[sv_groupindex_0] = (*(&kernelContext_0)->sums_0)[sv_groupindex_0] + (*(&kernelContext_0)->sums_0)[sv_groupindex_0 + 1U];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(sv_groupindex_0 == 0U)
    {
        *((&kernelContext_0)->partial_0+group_0.x) = (*(&kernelContext_0)->sums_0)[int(0)];
    }
    return;
}

