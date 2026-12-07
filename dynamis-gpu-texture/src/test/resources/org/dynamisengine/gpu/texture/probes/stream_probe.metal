#pragma METAL fp math_mode(safe)
#pragma METAL fp contract(off)
#include <metal_stdlib>
#include <metal_math>
#include <metal_texture>
using namespace metal;
struct Params_0
{
    uint vectorsPerGroup_0;
};

struct KernelContext_0
{
    Params_0 constant* p_0;
    uint4 device* input_0;
    uint device* checksum_0;
    array<uint, int(128)> threadgroup* sums_0;
};

[[kernel]] void stream_probe(uint3 sv_groupthreadid_0 [[thread_position_in_threadgroup]], uint3 group_0 [[threadgroup_position_in_grid]], Params_0 constant* p_1 [[buffer(2)]], uint4 device* input_1 [[buffer(0)]], uint device* checksum_1 [[buffer(1)]])
{
    thread KernelContext_0 kernelContext_0;
    (&kernelContext_0)->p_0 = p_1;
    (&kernelContext_0)->input_0 = input_1;
    (&kernelContext_0)->checksum_0 = checksum_1;
    threadgroup array<uint, int(128)> sums_1;
    (&kernelContext_0)->sums_0 = &sums_1;
    uint sv_groupindex_0 = (sv_groupthreadid_0[int(2)] + sv_groupthreadid_0[int(1)]) * 128U + sv_groupthreadid_0[int(0)];
    uint4 _S1 = uint4(int4(int(0)) );
    uint _S2 = group_0.x;
    uint _S3 = _S2 * p_1->vectorsPerGroup_0;
    uint i_0 = sv_groupindex_0;
    uint4 total_0 = _S1;
    for(;;)
    {
        if(i_0 < (p_1->vectorsPerGroup_0))
        {
        }
        else
        {
            break;
        }
        uint4 total_1 = total_0 + (&kernelContext_0)->input_0[_S3 + i_0];
        i_0 = i_0 + 128U;
        total_0 = total_1;
    }
    (*(&kernelContext_0)->sums_0)[sv_groupindex_0] = total_0.x + total_0.y + total_0.z + total_0.w;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(sv_groupindex_0 < 64U)
    {
        (*(&kernelContext_0)->sums_0)[sv_groupindex_0] = (*(&kernelContext_0)->sums_0)[sv_groupindex_0] + (*(&kernelContext_0)->sums_0)[sv_groupindex_0 + 64U];
    }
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
        *((&kernelContext_0)->checksum_0+_S2) = (*(&kernelContext_0)->sums_0)[int(0)];
    }
    return;
}

