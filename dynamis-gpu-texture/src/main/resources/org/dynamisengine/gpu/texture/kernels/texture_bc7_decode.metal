#pragma METAL fp math_mode(safe)
#pragma METAL fp contract(off)
#include <metal_stdlib>
#include <metal_math>
#include <metal_texture>
using namespace metal;
constant array<uint, int(64)> anchor32_0 = { 15U, 8U, 8U, 3U, 15U, 15U, 3U, 8U, 15U, 15U, 15U, 15U, 15U, 15U, 15U, 8U, 15U, 8U, 15U, 3U, 15U, 8U, 15U, 8U, 3U, 15U, 6U, 10U, 15U, 15U, 10U, 8U, 15U, 3U, 15U, 10U, 10U, 8U, 9U, 10U, 6U, 15U, 8U, 15U, 3U, 6U, 6U, 8U, 15U, 3U, 15U, 15U, 15U, 15U, 15U, 15U, 15U, 15U, 15U, 15U, 3U, 15U, 15U, 8U };
constant array<uint, int(64)> anchor31_0 = { 3U, 3U, 15U, 15U, 8U, 3U, 15U, 15U, 8U, 8U, 6U, 6U, 6U, 5U, 3U, 3U, 3U, 3U, 8U, 15U, 3U, 3U, 6U, 10U, 5U, 8U, 8U, 6U, 8U, 5U, 15U, 15U, 8U, 15U, 3U, 5U, 6U, 10U, 8U, 15U, 15U, 3U, 15U, 5U, 15U, 15U, 15U, 15U, 3U, 15U, 5U, 5U, 5U, 8U, 5U, 10U, 5U, 10U, 8U, 13U, 15U, 12U, 3U, 3U };
constant array<uint, int(64)> partition3_0 = { 2858963024U, 1784303680U, 1515864576U, 1414570152U, 2779054080U, 2694860880U, 1431675040U, 1515868240U, 2857697280U, 2857719040U, 2863289600U, 2425393296U, 2492765332U, 2762253476U, 2846200912U, 705315408U, 2777960512U, 172118100U, 2779096320U, 1436590240U, 2829603924U, 1785348160U, 2762231808U, 437912832U, 5285028U, 2862977168U, 342452500U, 1768494080U, 2693105056U, 2860651540U, 1352967248U, 1784283648U, 2846195712U, 1351655592U, 2829094992U, 606348324U, 11162880U, 613566756U, 608801316U, 1352993360U, 1342874960U, 2863285316U, 1717960704U, 2778768800U, 1352683680U, 1764256040U, 1152035396U, 1717986816U, 2856600644U, 1420317864U, 2508232064U, 2526451200U, 2824098984U, 2157286784U, 2853442580U, 2526412800U, 2863272980U, 2689618080U, 2695210400U, 2516582400U, 1082146944U, 2846402984U, 2863311428U, 709513812U };
constant array<uint, int(64)> anchor2_0 = { 15U, 15U, 15U, 15U, 15U, 15U, 15U, 15U, 15U, 15U, 15U, 15U, 15U, 15U, 15U, 15U, 15U, 2U, 8U, 2U, 2U, 8U, 8U, 15U, 2U, 8U, 2U, 2U, 8U, 8U, 2U, 2U, 15U, 15U, 6U, 8U, 2U, 8U, 15U, 15U, 2U, 8U, 2U, 2U, 2U, 15U, 15U, 6U, 6U, 2U, 6U, 8U, 15U, 15U, 2U, 2U, 15U, 15U, 15U, 15U, 15U, 2U, 2U, 15U };
constant array<uint, int(64)> partition2_0 = { 1347440720U, 1077952576U, 1414812756U, 1414549568U, 1346387968U, 1431589968U, 1431588928U, 1414545408U, 1346371584U, 1431655504U, 1431584768U, 1413480448U, 1431655488U, 1431633920U, 1431655680U, 1426063360U, 1427439872U, 16468U, 352387072U, 4214868U, 16464U, 352649472U, 83951616U, 1079005268U, 4210768U, 83951872U, 336860180U, 85202000U, 18175040U, 5592320U, 352403540U, 88162640U, 1145324612U, 1426085120U, 289673540U, 84234320U, 89130320U, 286344260U, 1091846420U, 1141969220U, 352669780U, 17125440U, 84152400U, 88428880U, 339820820U, 1342506320U, 1094784020U, 1315840U, 267524U, 1070096U, 273944576U, 68486144U, 1346438420U, 1090851920U, 88166420U, 335888720U, 1090848020U, 1095782420U, 1073812820U, 1410662720U, 1347441920U, 5591120U, 353701904U, 1414792196U };
uint firstbitlow_0(uint value_0)
{
    uint _S1;
    if(value_0 == 0U)
    {
        _S1 = 4294967295U;
    }
    else
    {
        uint _S2 = ctz(value_0);
        _S1 = _S2;
    }
    return _S1;
}

struct Mode_0
{
    uint subsets_0;
    uint partitionBits_0;
    uint colorBits_0;
    uint alphaBits_0;
    uint indexBits_0;
    uint secondaryBits_0;
};

Mode_0 Mode_x24init_0(uint subsets_1, uint partitionBits_1, uint colorBits_1, uint alphaBits_1, uint indexBits_1, uint secondaryBits_1)
{
    thread Mode_0 _S3;
    (&_S3)->subsets_0 = subsets_1;
    (&_S3)->partitionBits_0 = partitionBits_1;
    (&_S3)->colorBits_0 = colorBits_1;
    (&_S3)->alphaBits_0 = alphaBits_1;
    (&_S3)->indexBits_0 = indexBits_1;
    (&_S3)->secondaryBits_0 = secondaryBits_1;
    return _S3;
}

uint word_0(uint4 b_0, uint i_0)
{
    uint _S4;
    if(i_0 == 0U)
    {
        _S4 = b_0.x;
    }
    else
    {
        if(i_0 == 1U)
        {
            _S4 = b_0.y;
        }
        else
        {
            if(i_0 == 2U)
            {
                _S4 = b_0.z;
            }
            else
            {
                _S4 = b_0.w;
            }
        }
    }
    return _S4;
}

uint bits_0(uint4 b_1, uint start_0, uint count_0)
{
    uint shift_0 = start_0 & 31U;
    uint _S5 = start_0 >> 5U;
    uint value_1 = (word_0(b_1, _S5)) >> shift_0;
    uint value_2;
    if((shift_0 + count_0) > 32U)
    {
        value_2 = value_1 | ((word_0(b_1, _S5 + 1U)) << (32U - shift_0));
    }
    else
    {
        value_2 = value_1;
    }
    return value_2 & ((1U << count_0) - 1U);
}

uint weight_0(uint index_0, uint depth_0)
{
    if(depth_0 == 2U)
    {
        return 21U * index_0 + (index_0 >> 1U);
    }
    if(depth_0 == 3U)
    {
        return 9U * index_0 + (index_0 >> 2U);
    }
    return 4U * index_0 + (index_0 >> 2U) + ((index_0 >> 1U) & 1U);
}

uint endpoint_0(uint4 b_2, uint start_1, uint depth_1, uint pCount_0, uint pBit_0)
{
    uint total_0 = depth_1 + pCount_0;
    uint high_0 = (((bits_0(b_2, start_1, depth_1)) << pCount_0) | pBit_0) << (8U - total_0);
    return high_0 | (high_0 >> total_0);
}

uint decodeTexel_0(uint4 b_3, uint texel_0)
{
    uint _S6 = b_3.x;
    if((_S6 & 255U) == 0U)
    {
        return 0U;
    }
    uint mode_0 = firstbitlow_0(_S6);
    array<Mode_0, int(8)> modes_0 = { Mode_x24init_0(3U, 4U, 4U, 0U, 3U, 0U), Mode_x24init_0(2U, 6U, 6U, 0U, 3U, 0U), Mode_x24init_0(3U, 6U, 5U, 0U, 2U, 0U), Mode_x24init_0(2U, 6U, 7U, 0U, 2U, 0U), Mode_x24init_0(1U, 0U, 5U, 6U, 2U, 3U), Mode_x24init_0(1U, 0U, 7U, 8U, 2U, 2U), Mode_x24init_0(1U, 0U, 7U, 7U, 4U, 0U), Mode_x24init_0(2U, 6U, 5U, 5U, 2U, 0U) };
    uint _S7 = mode_0 + 1U;
    uint part_0 = bits_0(b_3, _S7, modes_0[mode_0].partitionBits_0);
    uint cursor_0 = _S7 + modes_0[mode_0].partitionBits_0;
    bool _S8 = (modes_0[mode_0].secondaryBits_0) != 0U;
    uint indexSelect_0;
    uint cursor_1;
    uint rotation_0;
    if(_S8)
    {
        uint _S9 = bits_0(b_3, cursor_0, 2U);
        uint cursor_2 = cursor_0 + 2U;
        if(mode_0 == 4U)
        {
            uint _S10 = cursor_2 + 1U;
            indexSelect_0 = bits_0(b_3, cursor_2, 1U);
            cursor_1 = _S10;
        }
        else
        {
            indexSelect_0 = 0U;
            cursor_1 = cursor_2;
        }
        rotation_0 = _S9;
    }
    else
    {
        cursor_1 = cursor_0;
        indexSelect_0 = 0U;
        rotation_0 = 0U;
    }
    uint subsets_2;
    uint anchorA_0;
    uint anchorB_0;
    if((modes_0[mode_0].subsets_0) == 2U)
    {
        subsets_2 = partition2_0[part_0];
        anchorA_0 = anchor2_0[part_0];
        anchorB_0 = 16U;
    }
    else
    {
        if((modes_0[mode_0].subsets_0) == 3U)
        {
            subsets_2 = partition3_0[part_0];
            anchorA_0 = anchor31_0[part_0];
            anchorB_0 = anchor32_0[part_0];
        }
        else
        {
            subsets_2 = 0U;
            anchorA_0 = 16U;
            anchorB_0 = 16U;
        }
    }
    uint subset_0 = (subsets_2 >> (2U * texel_0)) & 3U;
    uint endpoints_0 = 2U * modes_0[mode_0].subsets_0;
    uint pBase_0 = cursor_1 + endpoints_0 * (3U * modes_0[mode_0].colorBits_0 + modes_0[mode_0].alphaBits_0);
    bool _S11 = mode_0 == 1U;
    uint pBits_0;
    bool _S12;
    if(_S11)
    {
        pBits_0 = modes_0[mode_0].subsets_0;
    }
    else
    {
        if(mode_0 == 0U)
        {
            _S12 = true;
        }
        else
        {
            _S12 = mode_0 == 3U;
        }
        if(_S12)
        {
            _S12 = true;
        }
        else
        {
            _S12 = mode_0 == 6U;
        }
        if(_S12)
        {
            _S12 = true;
        }
        else
        {
            _S12 = mode_0 == 7U;
        }
        if(_S12)
        {
            subsets_2 = endpoints_0;
        }
        else
        {
            subsets_2 = 0U;
        }
        pBits_0 = subsets_2;
    }
    uint pCount_1 = uint(pBits_0 != 0U);
    if(_S11)
    {
        subsets_2 = subset_0;
    }
    else
    {
        subsets_2 = 2U * subset_0;
    }
    uint pStart_0 = pBase_0 + subsets_2;
    uint _S13 = bits_0(b_3, pStart_0, pCount_1);
    uint _S14 = bits_0(b_3, pStart_0 + uint(mode_0 != 1U), pCount_1);
    uint indexBase_0 = pBase_0 + pBits_0;
    uint _S15 = uint(texel_0 > 0U);
    uint skipped_0 = _S15 + uint(texel_0 > anchorA_0) + uint(texel_0 > anchorB_0);
    bool _S16 = texel_0 == 0U;
    if(_S16)
    {
        _S12 = true;
    }
    else
    {
        _S12 = texel_0 == anchorA_0;
    }
    if(_S12)
    {
        _S12 = true;
    }
    else
    {
        _S12 = texel_0 == anchorB_0;
    }
    uint rgbWeight_0 = weight_0(bits_0(b_3, indexBase_0 + texel_0 * modes_0[mode_0].indexBits_0 - skipped_0, modes_0[mode_0].indexBits_0 - uint(_S12)), modes_0[mode_0].indexBits_0);
    uint alphaWeight_0;
    uint rgbWeight_1;
    if(_S8)
    {
        uint w_0 = weight_0(bits_0(b_3, indexBase_0 + 16U * modes_0[mode_0].indexBits_0 - 1U + texel_0 * modes_0[mode_0].secondaryBits_0 - _S15, modes_0[mode_0].secondaryBits_0 - uint(_S16)), modes_0[mode_0].secondaryBits_0);
        if(indexSelect_0 == 0U)
        {
            alphaWeight_0 = w_0;
            rgbWeight_1 = rgbWeight_0;
        }
        else
        {
            alphaWeight_0 = rgbWeight_0;
            rgbWeight_1 = w_0;
        }
    }
    else
    {
        rgbWeight_1 = rgbWeight_0;
        alphaWeight_0 = rgbWeight_0;
    }
    bool _S17 = (modes_0[mode_0].colorBits_0) != 0U;
    uint value_3;
    if(_S17)
    {
        uint start_2 = cursor_1 + 2U * subset_0 * modes_0[mode_0].colorBits_0;
        value_3 = ((64U - rgbWeight_1) * endpoint_0(b_3, start_2, modes_0[mode_0].colorBits_0, pCount_1, _S13) + rgbWeight_1 * endpoint_0(b_3, start_2 + modes_0[mode_0].colorBits_0, modes_0[mode_0].colorBits_0, pCount_1, _S14) + 32U) >> 6U;
    }
    else
    {
        value_3 = 255U;
    }
    bool _S18 = rotation_0 != 0U;
    uint dest_0;
    if(_S18)
    {
        if(0U == (rotation_0 - 1U))
        {
            dest_0 = 3U;
        }
        else
        {
            dest_0 = 0U;
        }
    }
    else
    {
        dest_0 = 0U;
    }
    uint packed_0 = 0U | (value_3 << (8U * dest_0));
    if(_S17)
    {
        uint start_3 = cursor_1 + endpoints_0 * modes_0[mode_0].colorBits_0 + 2U * subset_0 * modes_0[mode_0].colorBits_0;
        value_3 = ((64U - rgbWeight_1) * endpoint_0(b_3, start_3, modes_0[mode_0].colorBits_0, pCount_1, _S13) + rgbWeight_1 * endpoint_0(b_3, start_3 + modes_0[mode_0].colorBits_0, modes_0[mode_0].colorBits_0, pCount_1, _S14) + 32U) >> 6U;
    }
    else
    {
        value_3 = 255U;
    }
    if(_S18)
    {
        if(1U == (rotation_0 - 1U))
        {
            dest_0 = 3U;
        }
        else
        {
            dest_0 = 1U;
        }
    }
    else
    {
        dest_0 = 1U;
    }
    uint packed_1 = packed_0 | (value_3 << (8U * dest_0));
    if(_S17)
    {
        uint start_4 = cursor_1 + 2U * endpoints_0 * modes_0[mode_0].colorBits_0 + 2U * subset_0 * modes_0[mode_0].colorBits_0;
        value_3 = ((64U - rgbWeight_1) * endpoint_0(b_3, start_4, modes_0[mode_0].colorBits_0, pCount_1, _S13) + rgbWeight_1 * endpoint_0(b_3, start_4 + modes_0[mode_0].colorBits_0, modes_0[mode_0].colorBits_0, pCount_1, _S14) + 32U) >> 6U;
    }
    else
    {
        value_3 = 255U;
    }
    if(_S18)
    {
        if(2U == (rotation_0 - 1U))
        {
            dest_0 = 3U;
        }
        else
        {
            dest_0 = 2U;
        }
    }
    else
    {
        dest_0 = 2U;
    }
    uint packed_2 = packed_1 | (value_3 << (8U * dest_0));
    if((modes_0[mode_0].alphaBits_0) != 0U)
    {
        uint start_5 = cursor_1 + 3U * endpoints_0 * modes_0[mode_0].colorBits_0 + 2U * subset_0 * modes_0[mode_0].alphaBits_0;
        value_3 = ((64U - alphaWeight_0) * endpoint_0(b_3, start_5, modes_0[mode_0].alphaBits_0, pCount_1, _S13) + alphaWeight_0 * endpoint_0(b_3, start_5 + modes_0[mode_0].alphaBits_0, modes_0[mode_0].alphaBits_0, pCount_1, _S14) + 32U) >> 6U;
    }
    else
    {
        value_3 = 255U;
    }
    if(_S18)
    {
        uint _S19 = rotation_0 - 1U;
        if(3U == _S19)
        {
            dest_0 = 3U;
        }
        else
        {
            dest_0 = _S19;
        }
    }
    else
    {
        dest_0 = 3U;
    }
    uint packed_3 = packed_2 | (value_3 << (8U * dest_0));
    return packed_3;
}

struct Params_0
{
    uint width_0;
    uint height_0;
    uint outOffset_0;
    uint rowStride_0;
};

struct KernelContext_0
{
    Params_0 constant* p_0;
    uint device* rgba_0;
    uint4 device* blocks_0;
};

[[kernel]] void texture_bc7_decode(uint3 id_0 [[thread_position_in_grid]], Params_0 constant* p_1 [[buffer(2)]], uint device* rgba_1 [[buffer(1)]], uint4 device* blocks_1 [[buffer(0)]])
{
    thread KernelContext_0 kernelContext_0;
    (&kernelContext_0)->p_0 = p_1;
    (&kernelContext_0)->rgba_0 = rgba_1;
    (&kernelContext_0)->blocks_0 = blocks_1;
    uint _S20 = id_0.x;
    bool _S21;
    if(_S20 >= (p_1->width_0))
    {
        _S21 = true;
    }
    else
    {
        _S21 = (id_0.y) >= ((&kernelContext_0)->p_0->height_0);
    }
    if(_S21)
    {
        return;
    }
    uint _S22 = id_0.y;
    *((&kernelContext_0)->rgba_0+((&kernelContext_0)->p_0->outOffset_0 + _S22 * (&kernelContext_0)->p_0->rowStride_0 + _S20)) = decodeTexel_0((&kernelContext_0)->blocks_0[(_S22 >> 2U) * ((p_1->width_0 + 3U) >> 2U) + (_S20 >> 2U)], 4U * (_S22 & 3U) + (_S20 & 3U));
    return;
}

