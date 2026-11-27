// Experimental single-row FP16 Q4K GEMM for K=4096.
#define IN_KIND 0
#define OUT_T half
#define ENTRY gemm_q_skinny_q4k_shared_h
#define Q4K_SHARED_SUMS 1
#include "gemm_q_skinny_body.slang"
