#pragma once
#include "dynamis/kit.slang"

[vk::constant_id(0)] const uint OP = 0;
// Bit 0 reads the first input from the output binding; bit 1 does the same for the second.
[vk::constant_id(1)] const uint IN_PLACE = 0;

struct UnaryParams
{
    uint count;
    uint gridX;
    uint xLength;   // buffer lengths in elements, for debug builds
    uint yLength;
    DG_VIEW_FIELDS4(x)
    DG_VIEW_FIELDS4(y)
};

struct BinaryParams
{
    uint count;
    uint gridX;
    uint aLength;   // buffer lengths in elements, for debug builds
    uint bLength;
    uint yLength;
    DG_VIEW_FIELDS4(a)
    DG_VIEW_FIELDS4(b)
    DG_VIEW_FIELDS4(y)
};

static const uint THREADS = 256;
