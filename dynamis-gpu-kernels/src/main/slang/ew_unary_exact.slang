#include "dynamis/reproducible.slang"
#define EW_EXP reproducibleExp
#define EW_LOG reproducibleLog
#define EW_TANH reproducibleTanh
#define DG_ELEMENTWISE_ENTRY ew_unary_exact
#include "ew_unary_body.slang"
