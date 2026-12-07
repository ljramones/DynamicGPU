#pragma METAL fp math_mode(safe)
#pragma METAL fp contract(off)
#include <metal_stdlib>
#include <metal_math>
#include <metal_texture>
using namespace metal;
uint floorRoot_0(ulong n_0)
{
    int pair_0 = int(31);
    ulong root_0 = 0ULL;
    ulong _S1 = n_0;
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
        if(_S1 >= trial_0)
        {
            ulong _S2 = _S1 - trial_0;
            root_0 = root_1 + bit_0;
            _S1 = _S2;
        }
        else
        {
            root_0 = root_1;
        }
        pair_0 = pair_0 - int(1);
    }
    return uint(root_0);
}

struct Params_0
{
    uint count_0;
};

struct KernelContext_0
{
    Params_0 constant* p_0;
    uint device* roots_0;
    ulong device* radicands_0;
};

[[kernel]] void root_probe(uint3 tid_0 [[thread_position_in_grid]], Params_0 constant* p_1 [[buffer(2)]], uint device* roots_1 [[buffer(1)]], ulong device* radicands_1 [[buffer(0)]])
{
    thread KernelContext_0 kernelContext_0;
    (&kernelContext_0)->p_0 = p_1;
    (&kernelContext_0)->roots_0 = roots_1;
    (&kernelContext_0)->radicands_0 = radicands_1;
    uint _S3 = tid_0.x;
    if(_S3 < (p_1->count_0))
    {
        *((&kernelContext_0)->roots_0+_S3) = floorRoot_0((&kernelContext_0)->radicands_0[_S3]);
    }
    return;
}

