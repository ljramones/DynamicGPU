# Step 7 validation freeze

Frozen at 2026-11-27T14:46:43+00:00 UTC against unchanged production candidate `44e554c`, before the new measurements. Step 5 estimator (dense) and the 13-row Q6K rule supply the selector baselines. The ordinary-B 5×4352×4096 row intentionally repeats the previous gate miss and is a regression control. The typed 16×512/528×4096 rows intentionally cover the previous FP16 seam with other input types. Report those separately from fresh shape coverage.

Dense grid: 40 observations per backend. Gate each dense observation on median public AUTO GPU time / fastest eligible forced median GPU time ≤1.15. Report paired AUTO/same-forced and all timings, including explicit-only FP32 SIMD-group separately. Preserve misses across repeats.

Q6K/256 grid: 38 observations per backend. Compare patched public AUTO to forced SKINNY and TILED in 12 counterbalanced rounds at the same rotating packed-weight working set (>256 MiB), output type and epilogue. Record actual selection and full AUTO/selected-forced output parity. For comparing the two alternatives use median paired wall ratio ≤0.95 with ≥10/12 wins, or ≥1.05 with ≤2/12 wins. Retain intermediate cases as inconclusive. Target rows immediately above 1024 test for a missed opportunity under the current cutoff. Use identical packed bytes across arms within a case.
