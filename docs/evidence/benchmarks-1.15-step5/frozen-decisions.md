# Frozen routing decisions (written 2026-11-26 before the second-seed validation and the routed stack)
Rule: direct where the median paired wall ratio to the fastest eligible current path is <= 0.95 and direct wins >= 10/12; else keep.
Source: routing-20261126-1414-serial (seed 1515), M = 13..17, 32, 63, 64, 65, 127, 128 (+256/512/1024 MoltenVK Q6K, 2048 Q4/Q8).

Metal (all seven formats): direct from m = 17 for K/V and up/gate.
  Q/O, down: direct from 17 for Q4K, Q4M/32, Q4M/128, Q5K; from 64 for Q4, Q6K (Q6K Q/O res 0.96 at 63), Q8 (direct at 63 for Q8, 64 used).
  Q6K below 17 (SKINNY limit 13): direct at 14-16 for Q/O and up/gate (and up/gate at 13); keep elsewhere.
  m <= 16, other formats: keep SKINNY.
MoltenVK:
  Q4K, Q4M/32, Q5K: Q/O from 14, up/gate from 13, down from 15, K/V from 17 (no upper limit seen to 128; large-M per step 3).
  Q4M/128: Q/O and up/gate from 15; down from 65 (inconclusive 17-64; 0.91 at 16 left as an exception, not routed).
  Q4, Q8: K/V only, m 17-64; everything else keep (also keep at m = 2048).
  Q6K: K/V m 17-64; Q/O, up/gate, down at 14-16 (Q/O & up/gate also 13); keep 17-256; direct from 512 for Q/O, K/V, up/gate; down keep.
Q4K stack routes (block.route): Metal q=17,k=17,v=17,o=17,up=17,gate=17,down=17 ; MoltenVK q=14,k=17,v=17,o=14,up=13,gate=13,down=15
