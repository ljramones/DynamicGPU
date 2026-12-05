#include "dynamis/elementwise_params.slang"

float binary(float a, float b)
{
    switch (OP)
    {
    case 0: return a + b;                                   // ADD
    case 1: return a - b;                                   // SUB
    case 2: return a * b;                                   // MUL
    case 3: return a / b;                                   // DIV
    case 4: return dg_max(a, b);                            // MAX: Java Math.max
    default: return dg_min(a, b);                            // MIN: Java Math.min
    }
}

#define DG_ELEMENTWISE_ENTRY ew_binary
#include "dynamis/elementwise_binary.slang"
