# Section 4 decisions frozen before the second seed

Frozen 2026-11-27 ~01:55 UTC, before stage `metal-qskinny-s2718` ran (segment 3). Source: seed 1616 on Metal and MoltenVK
(`metal-qskinny-s1616`, `vulkan-qskinny-s1616`, production f8fb938 + harness 66b508b), scored by `analysis/qs6.py`.
`frozen-decisions-s1616.csv` lists every per-backend, format/block, role, weight mode, epilogue and M decision (FP16 C).

Planned extrapolation test: seed 2718 at fresh M = 18, 23, 30, 47 (same formats and roles), on the candidate revision.
The frozen expectation from seed 1616, by row range (applied to the fresh M):
- Q4K/256 K/V: composite SKINNY beats AUTO/TILED (challenger) at 17-33; direct vs every exact arm keeps the composite at 17-24 on Metal and 17 on MoltenVK; at 30-31 Metal keeps composite, MoltenVK picks direct.
- Q6K/256 K/V: composite challenger at 17-33; direct vs all: keep at 17 (both), 18-24 keep (Metal) / inconclusive (MoltenVK), 30-32 direct.
- Q4/32 and Q8/32 Q/O: composite challenger at 17-24, keep at 31-33; direct vs existing: keep (MoltenVK) from 17; Metal Q4 keep or inconclusive at 17-24 and inconclusive at 31-33, Metal Q8 inconclusive at 17-32 and direct at 33 (rotate only).
- Q6K/256 Q/O: composite keep at 17-33; direct inconclusive at 17-32 and direct at 33 (Metal) / keep at 17-33 (MoltenVK); at 14-16 direct (MoltenVK, ratio 0.81-0.83) and mostly direct at 0.93-0.95 (Metal).
- At M = 47 no seed-1616 observation exists (composites reach 33): any result there is new.
