# Frozen Q6K candidate

Frozen at 2026-11-27 15:36:45 UTC, after both calibration suites completed and before validation started. Production QuantizedGemm.java SHA-256 is 14f16c2c18b8bb4793e6f0e6aa33150458de7399eaf33bb06da837603a6f2d1c.

For M4 Max devices with FP16 input/FP16 output or BF16 input/FP32 output and inner dimension 4096–8192, keep SKINNY through M=16 when N is at most 3200, 1600 or 1152 for batches 1, 2 or 4 respectively. Other configurations use the Step 7 public cutoff. M≤13 and M≥17 are unaffected. Forced selection and reproducible AUTO retain their respective fixed orders. The identity epilogue was timed. K=4096 and 8192 were measured; intermediate legal K are interpolated.

Twenty-four of the 79 calibration picks per backend are new. On each backend all 24 meet the frozen paired wall win rule with no inconclusive changed choices. SKINNY/TILED ranged from 0.349 to 0.936 on Metal, and 0.313 to 0.938 on MoltenVK. A common width gate covers M=14–16 without fitting a per-row parameter. The batch-2 and batch-4 TILED time has discontinuities as the number of tile groups increases; an apparently fast wider case does not justify routing every smaller case. Positive islands outside the conservative cutoffs remain open.

The 84 validation rows include one Step 7 regression control (16×1025×4096 at batch 1, BF16 input/FP32 output). Eighty-three shape/type tuples have no Step 7 measurement, and all 84 are disjoint from the Step 8 calibration set. Report the control and the other tuples separately.
