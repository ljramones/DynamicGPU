#pragma METAL fp math_mode(safe)
#pragma METAL fp contract(off)
#include <metal_stdlib>
#include <metal_math>
#include <metal_texture>
using namespace metal;
struct Params_0
{
    uint count_0;
    uint baseCount_0;
    uint groups_0;
    uint probe_0;
};

struct KernelContext_0
{
    Params_0 constant* p_0;
    uint device* partial_0;
    uint device* state_0;
};

[[kernel]] void mip_coverage_select(uint3 tid_0 [[thread_position_in_grid]], Params_0 constant* p_1 [[buffer(2)]], uint device* partial_1 [[buffer(0)]], uint device* state_1 [[buffer(1)]])
{
    thread KernelContext_0 kernelContext_0;
    (&kernelContext_0)->p_0 = p_1;
    (&kernelContext_0)->partial_0 = partial_1;
    (&kernelContext_0)->state_0 = state_1;
    uint i_0 = 0U;
    uint hits_0 = 0U;
    for(;;)
    {
        if(i_0 < ((&kernelContext_0)->p_0->groups_0))
        {
        }
        else
        {
            break;
        }
        uint hits_1 = hits_0 + (&kernelContext_0)->partial_0[i_0];
        i_0 = i_0 + 1U;
        hits_0 = hits_1;
    }
    if(((&kernelContext_0)->p_0->probe_0) == 0U)
    {
        *((&kernelContext_0)->state_0+int(0)) = hits_0;
    }
    else
    {
        if(((&kernelContext_0)->p_0->probe_0) == 1U)
        {
            *((&kernelContext_0)->state_0+int(1)) = 0U;
            *((&kernelContext_0)->state_0+int(2)) = 16777216U;
            *((&kernelContext_0)->state_0+int(3)) = 0U;
            *((&kernelContext_0)->state_0+int(4)) = hits_0;
        }
        else
        {
            uint scale_0;
            if(((&kernelContext_0)->p_0->probe_0) == 2U)
            {
                scale_0 = 16777216U;
            }
            else
            {
                scale_0 = (*((&kernelContext_0)->state_0+int(1)) + *((&kernelContext_0)->state_0+int(2))) / 2U;
            }
            ulong target_0 = ulong((&kernelContext_0)->p_0->count_0) * ulong(*((&kernelContext_0)->state_0+int(0)));
            ulong actual_0 = ulong(hits_0) * ulong((&kernelContext_0)->p_0->baseCount_0);
            ulong best_0 = ulong(*((&kernelContext_0)->state_0+int(4))) * ulong((&kernelContext_0)->p_0->baseCount_0);
            bool _S1 = actual_0 >= target_0;
            ulong err_0;
            if(_S1)
            {
                err_0 = actual_0 - target_0;
            }
            else
            {
                err_0 = target_0 - actual_0;
            }
            ulong prior_0;
            if(best_0 >= target_0)
            {
                prior_0 = best_0 - target_0;
            }
            else
            {
                prior_0 = target_0 - best_0;
            }
            bool _S2;
            if(err_0 < prior_0)
            {
                _S2 = true;
            }
            else
            {
                if(err_0 == prior_0)
                {
                    _S2 = scale_0 < (*((&kernelContext_0)->state_0+int(3)));
                }
                else
                {
                    _S2 = false;
                }
            }
            if(_S2)
            {
                *((&kernelContext_0)->state_0+int(3)) = scale_0;
                *((&kernelContext_0)->state_0+int(4)) = hits_0;
            }
            if(((&kernelContext_0)->p_0->probe_0) > 2U)
            {
                if(_S1)
                {
                    *((&kernelContext_0)->state_0+int(2)) = scale_0;
                }
                else
                {
                    *((&kernelContext_0)->state_0+int(1)) = scale_0;
                }
            }
        }
    }
    return;
}

