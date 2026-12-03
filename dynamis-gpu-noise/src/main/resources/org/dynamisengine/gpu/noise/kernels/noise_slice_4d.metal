#pragma METAL fp math_mode(safe)
#pragma METAL fp contract(off)
#include <metal_stdlib>
#include <metal_math>
#include <metal_texture>
using namespace metal;
constant array<float4, int(8)> CELL_BASE_0 = { float4(0.46398890018463135, -0.82471507787704468, 0.05340470746159554, -0.31891581416130066), float4(0.16331860423088074, 0.95369428396224976, 0.24632404744625092, -0.05584559962153435), float4(0.5212826132774353, -0.10925893485546112, 0.83483737707138062, -0.13918884098529816), float4(-0.96602427959442139, 0.01668809168040752, -0.20008356869220734, 0.16274279356002808), float4(0.38738873600959778, -0.16585908830165863, -0.22281725704669952, 0.87907516956329346), float4(-0.18236367404460907, 0.86126422882080078, -0.47141337394714355, -0.05231506377458572), float4(-0.885425865650177, 0.38394999504089355, 0.01760023273527622, -0.26133051514625549), float4(-0.24375034868717194, -0.62297582626342773, -0.48288443684577942, 0.56507480144500732) };
constant int fc_NOISE_TYPE_0 [[function_constant(0)]];
constant int NOISE_TYPE_0 = is_function_constant_defined(fc_NOISE_TYPE_0) ? fc_NOISE_TYPE_0 : int(-1);
constant int fc_FRACTAL_TYPE_0 [[function_constant(1)]];
constant int FRACTAL_TYPE_0 = is_function_constant_defined(fc_FRACTAL_TYPE_0) ? fc_FRACTAL_TYPE_0 : int(-1);
struct FnlSettings_0
{
    int seed_0;
    float frequency_0;
    int noiseType_0;
    int rotationType3D_0;
    int fractalType_0;
    int octaves_0;
    float lacunarity_0;
    float gain_0;
    float weightedStrength_0;
    float pingPongStrength_0;
    int cellularDistanceFunction_0;
    int cellularReturnType_0;
    float cellularJitter_0;
    int domainWarpType_0;
    float domainWarpAmp_0;
    int reserved_0;
};

FnlSettings_0 noiseSettings_0(int seed_1, float frequency_1, int noiseType_1, int rotationType3D_1, int fractalType_1, int octaves_1, float lacunarity_1, float gain_1, float weightedStrength_1, float pingPongStrength_1, int cellularDistanceFunction_1, int cellularReturnType_1, float cellularJitter_1, int domainWarpType_1, float domainWarpAmp_1)
{
    thread FnlSettings_0 s_0;
    (&s_0)->seed_0 = seed_1;
    (&s_0)->frequency_0 = frequency_1;
    int _S1;
    if(NOISE_TYPE_0 >= int(0))
    {
        _S1 = NOISE_TYPE_0;
    }
    else
    {
        _S1 = noiseType_1;
    }
    (&s_0)->noiseType_0 = _S1;
    (&s_0)->rotationType3D_0 = rotationType3D_1;
    if(FRACTAL_TYPE_0 >= int(0))
    {
        _S1 = FRACTAL_TYPE_0;
    }
    else
    {
        _S1 = fractalType_1;
    }
    (&s_0)->fractalType_0 = _S1;
    (&s_0)->octaves_0 = octaves_1;
    (&s_0)->lacunarity_0 = lacunarity_1;
    (&s_0)->gain_0 = gain_1;
    (&s_0)->weightedStrength_0 = weightedStrength_1;
    (&s_0)->pingPongStrength_0 = pingPongStrength_1;
    (&s_0)->cellularDistanceFunction_0 = cellularDistanceFunction_1;
    (&s_0)->cellularReturnType_0 = cellularReturnType_1;
    (&s_0)->cellularJitter_0 = cellularJitter_1;
    (&s_0)->domainWarpType_0 = domainWarpType_1;
    (&s_0)->domainWarpAmp_0 = domainWarpAmp_1;
    (&s_0)->reserved_0 = int(0);
    return s_0;
}

bool fnlIsNoiseFractal_0(int fractalType_2)
{
    bool _S2;
    if(fractalType_2 == int(1))
    {
        _S2 = true;
    }
    else
    {
        _S2 = fractalType_2 == int(2);
    }
    if(_S2)
    {
        _S2 = true;
    }
    else
    {
        _S2 = fractalType_2 == int(3);
    }
    if(_S2)
    {
        _S2 = true;
    }
    else
    {
        _S2 = fractalType_2 == int(6);
    }
    if(_S2)
    {
        _S2 = true;
    }
    else
    {
        _S2 = fractalType_2 == int(7);
    }
    return _S2;
}

float fnlInterpQuintic_0(float t_0)
{
    return t_0 * t_0 * t_0 * (t_0 * (t_0 * 6.0 - 15.0) + 10.0);
}

int fnlHash3_0(int seed_2, int xPrimed_0, int yPrimed_0, int zPrimed_0)
{
    return (((seed_2 ^ xPrimed_0) ^ yPrimed_0) ^ zPrimed_0) * int(668265261);
}

float gradient4_0(uint index_0, float4 d_0)
{
    uint zero_0 = index_0 >> 3U;
    float a_0;
    if(zero_0 == 0U)
    {
        a_0 = d_0.y;
    }
    else
    {
        a_0 = d_0.x;
    }
    float b_0;
    if(zero_0 <= 1U)
    {
        b_0 = d_0.z;
    }
    else
    {
        b_0 = d_0.y;
    }
    float c_0;
    if(zero_0 <= 2U)
    {
        c_0 = d_0.w;
    }
    else
    {
        c_0 = d_0.z;
    }
    if((index_0 & 4U) != 0U)
    {
        a_0 = - a_0;
    }
    if((index_0 & 2U) != 0U)
    {
        b_0 = - b_0;
    }
    float _S3 = a_0 + b_0;
    if((index_0 & 1U) != 0U)
    {
        a_0 = - c_0;
    }
    else
    {
        a_0 = c_0;
    }
    return _S3 + a_0;
}

float fnlLerp_0(float a_1, float b_1, float t_1)
{
    return a_1 + t_1 * (b_1 - a_1);
}

float perlin4_0(int seed_3, float4 p_0)
{
    float4 cell_0 = floor(p_0);
    float4 d_1 = p_0 - cell_0;
    float4 _S4 = float4(fnlInterpQuintic_0(d_1.x), fnlInterpQuintic_0(d_1.y), fnlInterpQuintic_0(d_1.z), fnlInterpQuintic_0(d_1.w));
    thread array<float, int(16)> v_0;
    int i_0 = int(0);
    for(;;)
    {
        if(i_0 < int(16))
        {
        }
        else
        {
            break;
        }
        int4 step_0 = int4(i_0 & int(1), (i_0 >> 1U) & int(1), (i_0 >> 2U) & int(1), i_0 >> 3U);
        int4 corner_0 = (int4(cell_0) + step_0) * int4(int(501125321), int(1136930381), int(1720413743), int(1183186591));
        int hash_0 = fnlHash3_0(seed_3 ^ (corner_0.w), corner_0.x, corner_0.y, corner_0.z);
        v_0[i_0] = gradient4_0(((as_type<uint>((hash_0 ^ (hash_0 >> 15U)))) >> 2U) & 31U, d_1 - float4(step_0));
        i_0 = i_0 + int(1);
    }
    int axis_0 = int(0);
    for(;;)
    {
        if(axis_0 < int(4))
        {
        }
        else
        {
            break;
        }
        i_0 = int(0);
        for(;;)
        {
            if(i_0 < (int(8) >> uint(axis_0)))
            {
            }
            else
            {
                break;
            }
            int _S5 = int(2) * i_0;
            v_0[i_0] = fnlLerp_0(v_0[_S5], v_0[_S5 + int(1)], _S4[axis_0]);
            i_0 = i_0 + int(1);
        }
        axis_0 = axis_0 + int(1);
    }
    return v_0[int(0)] * 0.65079492330551147;
}

int fnlRoundLattice_0(float coordinate_0)
{
    int whole_0 = int(coordinate_0);
    float fraction_0 = coordinate_0 - float(whole_0);
    if(fraction_0 >= 0.5)
    {
        return whole_0 + int(1);
    }
    if(fraction_0 <= -0.5)
    {
        return whole_0 - int(1);
    }
    return whole_0;
}

uint mixHash4_0(uint h_0)
{
    uint _S6 = (h_0 ^ (h_0 >> 16U)) * 2246822507U;
    uint _S7 = (_S6 ^ (_S6 >> 13U)) * 3266489909U;
    return _S7 ^ (_S7 >> 16U);
}

float4 cellVector4_0(uint index_1)
{
    uint _S8 = (index_1 >> 4U) & 7U;
    uint shift_0 = index_1 & 3U;
    uint pattern_0 = (index_1 >> 2U) & 3U;
    thread float4 rotated_0 = float4(CELL_BASE_0[_S8][shift_0], CELL_BASE_0[_S8][(shift_0 + 1U) & 3U], CELL_BASE_0[_S8][(shift_0 + 2U) & 3U], CELL_BASE_0[_S8][(shift_0 + 3U) & 3U]);
    if((pattern_0 & 1U) != 0U)
    {
        rotated_0.yw = - rotated_0.yw;
    }
    if((pattern_0 & 2U) != 0U)
    {
        rotated_0.zw = - rotated_0.zw;
    }
    float4 _S9;
    if((index_1 & 128U) != 0U)
    {
        _S9 = - rotated_0;
    }
    else
    {
        _S9 = rotated_0;
    }
    return _S9;
}

float cellular4_0(const FnlSettings_0 thread* s_1, int seed_4, float4 p_1)
{
    float second_0;
    int4 center_0 = int4(fnlRoundLattice_0(p_1.x), fnlRoundLattice_0(p_1.y), fnlRoundLattice_0(p_1.z), fnlRoundLattice_0(p_1.w));
    float4 _S10 = float4(center_0) - p_1;
    float _S11 = (as_type<float>((2139095039U)));
    float jitter_0 = 0.25 * s_1->cellularJitter_0;
    float second_1 = _S11;
    float first_0 = _S11;
    int closest_0 = int(0);
    int dx_0 = int(-1);
    for(;;)
    {
        if(dx_0 <= int(1))
        {
        }
        else
        {
            break;
        }
        int dy_0 = int(-1);
        for(;;)
        {
            if(dy_0 <= int(1))
            {
            }
            else
            {
                break;
            }
            second_0 = second_1;
            float first_1 = first_0;
            int closest_1 = closest_0;
            int dz_0 = int(-1);
            for(;;)
            {
                if(dz_0 <= int(1))
                {
                }
                else
                {
                    break;
                }
                float first_2 = first_1;
                int closest_2 = closest_1;
                int dw_0 = int(-1);
                for(;;)
                {
                    if(dw_0 <= int(1))
                    {
                    }
                    else
                    {
                        break;
                    }
                    int4 step_1 = int4(dx_0, dy_0, dz_0, dw_0);
                    int4 cell_1 = (center_0 + step_1) * int4(int(501125321), int(1136930381), int(1720413743), int(1183186591));
                    int hash_1 = fnlHash3_0(seed_4 ^ (cell_1.w), cell_1.x, cell_1.y, cell_1.z);
                    float4 v_1 = float4(step_1) + _S10 + cellVector4_0((mixHash4_0((as_type<uint>((hash_1))))) >> 2U) * float4(jitter_0) ;
                    float _S12 = v_1.x;
                    float _S13 = v_1.y;
                    float _S14 = v_1.z;
                    float _S15 = v_1.w;
                    float lengthSq_0 = _S12 * _S12 + _S13 * _S13 + _S14 * _S14 + _S15 * _S15;
                    float l1_0 = abs(_S12) + abs(_S13) + abs(_S14) + abs(_S15);
                    int _S16 = s_1->cellularDistanceFunction_0;
                    float dist_0;
                    if((s_1->cellularDistanceFunction_0) == int(2))
                    {
                        dist_0 = l1_0;
                    }
                    else
                    {
                        if(_S16 == int(3))
                        {
                            dist_0 = l1_0 + lengthSq_0;
                        }
                        else
                        {
                            dist_0 = lengthSq_0;
                        }
                    }
                    float _S17 = max(min(second_0, dist_0), first_2);
                    if(dist_0 < first_2)
                    {
                        first_2 = dist_0;
                        closest_2 = hash_1;
                    }
                    int _S18 = dw_0 + int(1);
                    second_0 = _S17;
                    dw_0 = _S18;
                }
                int _S19 = dz_0 + int(1);
                first_1 = first_2;
                closest_1 = closest_2;
                dz_0 = _S19;
            }
            int _S20 = dy_0 + int(1);
            second_1 = second_0;
            first_0 = first_1;
            closest_0 = closest_1;
            dy_0 = _S20;
        }
        dx_0 = dx_0 + int(1);
    }
    int _S21 = s_1->cellularReturnType_0;
    if((s_1->cellularReturnType_0) == int(0))
    {
        return float(closest_0) * (as_type<float>((805306368U)));
    }
    float j_0 = abs(jitter_0);
    float bound_0 = 1.0 + j_0;
    switch(s_1->cellularDistanceFunction_0)
    {
    case int(0):
        {
            float _S22 = sqrt(second_1);
            first_0 = sqrt(first_0);
            second_1 = _S22;
            second_0 = bound_0;
            break;
        }
    case int(1):
        {
            second_0 = bound_0 * bound_0;
            break;
        }
    case int(2):
        {
            second_0 = 2.0 + 2.0 * j_0;
            break;
        }
    case int(3):
        {
            second_0 = 3.0 + 4.0 * j_0 + j_0 * j_0;
            break;
        }
    default:
        {
            second_0 = bound_0;
            break;
        }
    }
    float scale_0 = 2.0 / second_0;
    switch(_S21)
    {
    case int(1):
        {
            return first_0 * scale_0 - 1.0;
        }
    case int(2):
        {
            return second_1 * scale_0 - 1.0;
        }
    case int(3):
        {
            return (second_1 + first_0) * 0.5 * scale_0 - 1.0;
        }
    case int(4):
        {
            return (second_1 - first_0) * scale_0 - 1.0;
        }
    case int(5):
        {
            return second_1 * scale_0 * (first_0 * scale_0) * 0.5 - 1.0;
        }
    default:
        {
            return first_0 / second_1 - 1.0;
        }
    }
}

float fnlInterpHermite_0(float t_2)
{
    return t_2 * t_2 * (3.0 - 2.0 * t_2);
}

float fnlValCoord3_0(int seed_5, int xPrimed_1, int yPrimed_1, int zPrimed_1)
{
    int hash_2 = fnlHash3_0(seed_5, xPrimed_1, yPrimed_1, zPrimed_1);
    int hash_3 = hash_2 * hash_2;
    return float(hash_3 ^ (hash_3 << 19U)) * (as_type<float>((805306368U)));
}

float fnlSingleValue3D_0(int seed_6, float x_0, float y_0, float z_0)
{
    float cellX_0 = floor(x_0);
    float cellY_0 = floor(y_0);
    float cellZ_0 = floor(z_0);
    float xs_0 = fnlInterpHermite_0(x_0 - cellX_0);
    float ys_0 = fnlInterpHermite_0(y_0 - cellY_0);
    int x0_0 = int(cellX_0) * int(501125321);
    int y0_0 = int(cellY_0) * int(1136930381);
    int z0_0 = int(cellZ_0) * int(1720413743);
    int x1_0 = x0_0 + int(501125321);
    int y1_0 = y0_0 + int(1136930381);
    int z1_0 = z0_0 + int(1720413743);
    return fnlLerp_0(fnlLerp_0(fnlLerp_0(fnlValCoord3_0(seed_6, x0_0, y0_0, z0_0), fnlValCoord3_0(seed_6, x1_0, y0_0, z0_0), xs_0), fnlLerp_0(fnlValCoord3_0(seed_6, x0_0, y1_0, z0_0), fnlValCoord3_0(seed_6, x1_0, y1_0, z0_0), xs_0), ys_0), fnlLerp_0(fnlLerp_0(fnlValCoord3_0(seed_6, x0_0, y0_0, z1_0), fnlValCoord3_0(seed_6, x1_0, y0_0, z1_0), xs_0), fnlLerp_0(fnlValCoord3_0(seed_6, x0_0, y1_0, z1_0), fnlValCoord3_0(seed_6, x1_0, y1_0, z1_0), xs_0), ys_0), fnlInterpHermite_0(z_0 - cellZ_0));
}

float fnlCubicLerp_0(float a_2, float b_2, float c_1, float d_2, float t_3)
{
    float _S23 = a_2 - b_2;
    float p_2 = d_2 - c_1 - _S23;
    float _S24 = t_3 * t_3;
    return _S24 * t_3 * p_2 + _S24 * (_S23 - p_2) + t_3 * (c_1 - a_2) + b_2;
}

float fnlValueCubicRow3_0(int seed_7, int x0_1, int x1_1, int x2_0, int x3_0, int y_1, int z_1, float xs_1)
{
    return fnlCubicLerp_0(fnlValCoord3_0(seed_7, x0_1, y_1, z_1), fnlValCoord3_0(seed_7, x1_1, y_1, z_1), fnlValCoord3_0(seed_7, x2_0, y_1, z_1), fnlValCoord3_0(seed_7, x3_0, y_1, z_1), xs_1);
}

float fnlValueCubicPlane3_0(int seed_8, int x0_2, int x1_2, int x2_1, int x3_1, int y0_1, int y1_1, int y2_0, int y3_0, int z_2, float xs_2, float ys_1)
{
    return fnlCubicLerp_0(fnlValueCubicRow3_0(seed_8, x0_2, x1_2, x2_1, x3_1, y0_1, z_2, xs_2), fnlValueCubicRow3_0(seed_8, x0_2, x1_2, x2_1, x3_1, y1_1, z_2, xs_2), fnlValueCubicRow3_0(seed_8, x0_2, x1_2, x2_1, x3_1, y2_0, z_2, xs_2), fnlValueCubicRow3_0(seed_8, x0_2, x1_2, x2_1, x3_1, y3_0, z_2, xs_2), ys_1);
}

float value4_0(int seed_9, float4 p_3, bool cubic_0)
{
    float _S25 = p_3.w;
    float _S26 = floor(_S25);
    int w_0 = int(_S26) * int(1183186591);
    float t_4 = _S25 - _S26;
    if(!cubic_0)
    {
        float _S27 = p_3.x;
        float _S28 = p_3.y;
        float _S29 = p_3.z;
        return fnlLerp_0(fnlSingleValue3D_0(seed_9 ^ w_0, _S27, _S28, _S29), fnlSingleValue3D_0(seed_9 ^ (w_0 + int(1183186591)), _S27, _S28, _S29), fnlInterpHermite_0(t_4));
    }
    float3 _S30 = p_3.xyz;
    float3 _S31 = floor(_S30);
    float3 _S32 = _S30 - _S31;
    int3 _S33 = int3(_S31) * int3(int(501125321), int(1136930381), int(1720413743));
    thread array<float, int(4)> rows_0;
    int iw_0 = int(0);
    for(;;)
    {
        if(iw_0 < int(4))
        {
        }
        else
        {
            break;
        }
        int _S34 = seed_9 ^ (w_0 + (iw_0 - int(1)) * int(1183186591));
        thread array<float, int(4)> planes_0;
        int iz_0 = int(0);
        for(;;)
        {
            if(iz_0 < int(4))
            {
            }
            else
            {
                break;
            }
            int _S35 = _S33.x;
            int _S36 = _S33.y;
            planes_0[iz_0] = fnlValueCubicPlane3_0(_S34, _S35 - int(501125321), _S35, _S35 + int(501125321), _S35 + int(1002250642), _S36 - int(1136930381), _S36, _S36 + int(1136930381), _S36 + int(-2021106534), _S33.z + (iz_0 - int(1)) * int(1720413743), _S32.x, _S32.y);
            iz_0 = iz_0 + int(1);
        }
        rows_0[iw_0] = fnlCubicLerp_0(planes_0[int(0)], planes_0[int(1)], planes_0[int(2)], planes_0[int(3)], _S32.z);
        iw_0 = iw_0 + int(1);
    }
    return fnlCubicLerp_0(rows_0[int(0)], rows_0[int(1)], rows_0[int(2)], rows_0[int(3)], t_4) * 0.19753086566925049;
}

float simplex4_0(int seed_10, float4 p_4)
{
    int j_1;
    float4 skewed_0 = p_4 + float4(((p_4.x + p_4.y + p_4.z + p_4.w) * 0.30901700258255005)) ;
    float4 cell_2 = floor(skewed_0);
    float4 f_0 = skewed_0 - cell_2;
    float4 _S37 = f_0 - float4(((f_0.x + f_0.y + f_0.z + f_0.w) * 0.13819660246372223)) ;
    thread int4 rank_0 = int4(int(0)) ;
    int i_1 = int(0);
    for(;;)
    {
        if(i_1 < int(3))
        {
        }
        else
        {
            break;
        }
        int _S38 = i_1 + int(1);
        j_1 = _S38;
        for(;;)
        {
            if(j_1 < int(4))
            {
            }
            else
            {
                break;
            }
            if((_S37[i_1]) > (_S37[j_1]))
            {
                rank_0[i_1] = rank_0[i_1] + int(1);
            }
            else
            {
                rank_0[j_1] = rank_0[j_1] + int(1);
            }
            j_1 = j_1 + int(1);
        }
        i_1 = _S38;
    }
    j_1 = int(0);
    float sum_0 = 0.0;
    for(;;)
    {
        if(j_1 < int(5))
        {
        }
        else
        {
            break;
        }
        int4 _S39 = int4(rank_0 >= (int4((int(4) - j_1)) ));
        int4 lattice_0 = (int4(cell_2) + _S39) * int4(int(501125321), int(1136930381), int(1720413743), int(1183186591));
        float4 d_3 = _S37 - float4(_S39) + float4((float(j_1) * 0.13819660246372223)) ;
        float _S40 = d_3.x;
        float _S41 = d_3.y;
        float _S42 = d_3.z;
        float _S43 = d_3.w;
        float _S44 = max(0.0, 0.5 - _S40 * _S40 - _S41 * _S41 - _S42 * _S42 - _S43 * _S43);
        float t_5 = _S44 * _S44;
        float sum_1 = sum_0 + t_5 * t_5 * gradient4_0((mixHash4_0((as_type<uint>(((((seed_10 ^ (lattice_0.x)) ^ (lattice_0.y)) ^ (lattice_0.z)) ^ (lattice_0.w)))))) & 31U, d_3);
        j_1 = j_1 + int(1);
        sum_0 = sum_1;
    }
    return 62.0 * sum_0;
}

float single4_0(const FnlSettings_0 thread* s_2, int seed_11, float4 p_5)
{
    switch(s_2->noiseType_0)
    {
    case int(3):
        {
            return perlin4_0(seed_11, p_5);
        }
    case int(2):
        {
            float _S45 = cellular4_0(s_2, seed_11, p_5);
            return _S45;
        }
    case int(5):
        {
            return value4_0(seed_11, p_5, false);
        }
    case int(4):
        {
            return value4_0(seed_11, p_5, true);
        }
    default:
        {
            return simplex4_0(seed_11, p_5);
        }
    }
}

float fnlFastAbs_0(float f_1)
{
    float _S46;
    if(f_1 < 0.0)
    {
        _S46 = - f_1;
    }
    else
    {
        _S46 = f_1;
    }
    return _S46;
}

float fnlFractalBounding_0(const FnlSettings_0 thread* s_3, int octaves_2)
{
    float g_0 = fnlFastAbs_0(s_3->gain_0);
    int i_2 = int(1);
    float amp_0 = g_0;
    float ampFractal_0 = 1.0;
    for(;;)
    {
        if(i_2 < octaves_2)
        {
        }
        else
        {
            break;
        }
        float ampFractal_1 = ampFractal_0 + amp_0;
        float amp_1 = amp_0 * g_0;
        i_2 = i_2 + int(1);
        amp_0 = amp_1;
        ampFractal_0 = ampFractal_1;
    }
    return 1.0 / ampFractal_0;
}

float fnlFastMin_0(float a_3, float b_3)
{
    float _S47;
    if(a_3 < b_3)
    {
        _S47 = a_3;
    }
    else
    {
        _S47 = b_3;
    }
    return _S47;
}

float fnlPingPong_0(float t_6)
{
    float _S48 = t_6 - float(int(t_6 * 0.5) * int(2));
    float _S49;
    if(_S48 < 1.0)
    {
        _S49 = _S48;
    }
    else
    {
        _S49 = 2.0 - _S48;
    }
    return _S49;
}

float2 fnlFractalOctave_0(const FnlSettings_0 thread* s_4, int type_0, bool clampFbm_0, float value_0)
{
    float weight_0;
    float _S50;
    if(type_0 == int(1))
    {
        float v_2 = value_0 + 1.0;
        if(clampFbm_0)
        {
            weight_0 = fnlFastMin_0(v_2, 2.0);
        }
        else
        {
            weight_0 = v_2;
        }
        weight_0 = weight_0 * 0.5;
        _S50 = value_0;
    }
    else
    {
        if(type_0 == int(2))
        {
            float _S51 = abs(value_0);
            float _S52 = 1.0 - 2.0 * _S51;
            weight_0 = 1.0 - _S51;
            _S50 = _S52;
        }
        else
        {
            if(type_0 == int(3))
            {
                float weight_1 = fnlPingPong_0((value_0 + 1.0) * s_4->pingPongStrength_0);
                float _S53 = (weight_1 - 0.5) * 2.0;
                weight_0 = weight_1;
                _S50 = _S53;
            }
            else
            {
                float weight_2 = abs(value_0);
                float _S54 = weight_2 * 2.0 - 1.0;
                weight_0 = weight_2;
                _S50 = _S54;
            }
        }
    }
    return float2(weight_0, _S50);
}

float noise4_0(const FnlSettings_0 thread* s_5, float4 p_6)
{
    float4 _S55 = p_6 * float4(s_5->frequency_0) ;
    int _S56 = s_5->fractalType_0;
    if(!fnlIsNoiseFractal_0(s_5->fractalType_0))
    {
        float _S57 = single4_0(s_5, s_5->seed_0, _S55);
        return _S57;
    }
    int _S58 = s_5->octaves_0;
    float _S59 = fnlFractalBounding_0(s_5, s_5->octaves_0);
    int i_3;
    float weight_3;
    float scale_1;
    float amplitude_0;
    if(_S56 == int(7))
    {
        int _S60 = s_5->seed_0;
        float _S61 = single4_0(s_5, s_5->seed_0, _S55);
        float sum_2 = _S61 + 1.0;
        float _S62 = s_5->gain_0;
        float _S63 = s_5->lacunarity_0;
        i_3 = int(1);
        weight_3 = sum_2;
        scale_1 = s_5->lacunarity_0;
        amplitude_0 = s_5->gain_0;
        float sum_3 = sum_2;
        for(;;)
        {
            if(i_3 < _S58)
            {
            }
            else
            {
                break;
            }
            float _S64 = min(weight_3, 1.0);
            float _S65 = single4_0(s_5, _S60 + i_3, _S55 * float4(scale_1) );
            float _S66 = _S64 * ((_S65 + 1.0) * amplitude_0);
            float sum_4 = sum_3 + _S66;
            float amplitude_1 = amplitude_0 * _S62;
            float scale_2 = scale_1 * _S63;
            i_3 = i_3 + int(1);
            weight_3 = _S66;
            scale_1 = scale_2;
            amplitude_0 = amplitude_1;
            sum_3 = sum_4;
        }
        return sum_3 * _S59 - 1.0;
    }
    i_3 = int(0);
    weight_3 = 1.0;
    scale_1 = _S59;
    amplitude_0 = 0.0;
    for(;;)
    {
        if(i_3 < _S58)
        {
        }
        else
        {
            break;
        }
        float _S67 = single4_0(s_5, s_5->seed_0 + i_3, _S55 * float4(weight_3) );
        float2 _S68 = fnlFractalOctave_0(s_5, _S56, false, _S67);
        float sum_5 = amplitude_0 + _S68.y * scale_1;
        float amplitude_2 = scale_1 * fnlLerp_0(1.0, _S68.x, s_5->weightedStrength_0) * s_5->gain_0;
        float scale_3 = weight_3 * s_5->lacunarity_0;
        i_3 = i_3 + int(1);
        weight_3 = scale_3;
        scale_1 = amplitude_2;
        amplitude_0 = sum_5;
    }
    return amplitude_0;
}

struct NoiseSlice4DParams_0
{
    int seed_12;
    float frequency_2;
    int noiseType_2;
    int rotationType3D_2;
    int fractalType_3;
    int octaves_3;
    float lacunarity_2;
    float gain_2;
    float weightedStrength_2;
    float pingPongStrength_2;
    int cellularDistanceFunction_2;
    int cellularReturnType_2;
    float cellularJitter_2;
    int domainWarpType_2;
    float domainWarpAmp_2;
    int reserved_1;
    uint width_0;
    uint height_0;
    uint depth_0;
    uint offset_0;
    float originX_0;
    float originY_0;
    float originZ_0;
    float stepX_0;
    float stepY_0;
    float stepZ_0;
    float w_1;
};

struct KernelContext_0
{
    NoiseSlice4DParams_0 constant* p_7;
    float device* o_0;
};

[[kernel]] void noise_slice_4d(uint3 id_0 [[thread_position_in_grid]], NoiseSlice4DParams_0 constant* p_8 [[buffer(1)]], float device* o_1 [[buffer(0)]])
{
    thread KernelContext_0 kernelContext_0;
    (&kernelContext_0)->p_7 = p_8;
    (&kernelContext_0)->o_0 = o_1;
    uint _S69 = id_0.x;
    bool _S70;
    if(_S69 < (p_8->width_0))
    {
        _S70 = (id_0.y) < ((&kernelContext_0)->p_7->height_0);
    }
    else
    {
        _S70 = false;
    }
    if(_S70)
    {
        _S70 = (id_0.z) < ((&kernelContext_0)->p_7->depth_0);
    }
    else
    {
        _S70 = false;
    }
    if(_S70)
    {
        uint _S71 = id_0.y;
        uint _S72 = id_0.z;
        float device* _S73 = (&kernelContext_0)->o_0+((&kernelContext_0)->p_7->offset_0 + (_S72 * (&kernelContext_0)->p_7->height_0 + _S71) * p_8->width_0 + _S69);
        float4 _S74 = float4((&kernelContext_0)->p_7->originX_0 + float(_S69) * (&kernelContext_0)->p_7->stepX_0, (&kernelContext_0)->p_7->originY_0 + float(_S71) * (&kernelContext_0)->p_7->stepY_0, (&kernelContext_0)->p_7->originZ_0 + float(_S72) * (&kernelContext_0)->p_7->stepZ_0, (&kernelContext_0)->p_7->w_1);
        thread FnlSettings_0 _S75 = noiseSettings_0((&kernelContext_0)->p_7->seed_12, (&kernelContext_0)->p_7->frequency_2, (&kernelContext_0)->p_7->noiseType_2, (&kernelContext_0)->p_7->rotationType3D_2, (&kernelContext_0)->p_7->fractalType_3, (&kernelContext_0)->p_7->octaves_3, (&kernelContext_0)->p_7->lacunarity_2, (&kernelContext_0)->p_7->gain_2, (&kernelContext_0)->p_7->weightedStrength_2, (&kernelContext_0)->p_7->pingPongStrength_2, (&kernelContext_0)->p_7->cellularDistanceFunction_2, (&kernelContext_0)->p_7->cellularReturnType_2, (&kernelContext_0)->p_7->cellularJitter_2, (&kernelContext_0)->p_7->domainWarpType_2, (&kernelContext_0)->p_7->domainWarpAmp_2);
        float _S76 = noise4_0(&_S75, _S74);
        *_S73 = _S76;
    }
    return;
}

