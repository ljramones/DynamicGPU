# Step 20 · Exact 256-key partition qualification
Two seeded input sets and two distinct physical page maps cover every visible length in 24,574–24,703 and 32,768–33,281 inclusive. At each length the ordinary packaged encoders exposed the selected entry, 256-key split width and GPU grid before submission. FP16 outputs were compared to an independently accumulated CPU reference.
Across the two packages, both seeds and both page layouts, 5,152 main dispatches were checked. Each package produced 10,551,296 checked FP16 values. All values matched across packages and layouts. The largest absolute difference against the CPU reference was 0.00003040.
| Occupied prefix | Physical page map | Median exact / stock GPU time | Paired wins |
|---:|---|---:|---:|
| 24,574 | fragmented | 0.9165 | 11/12 |
| 24,574 | linear | 0.9190 | 10/12 |
| 32,768 | fragmented | 0.9994 | 6/12 |
| 32,768 | linear | 0.9968 | 7/12 |
| 32,896 | fragmented | 0.9139 | 12/12 |
| 32,896 | linear | 0.9097 | 12/12 |
| 33,024 | fragmented | 0.9099 | 12/12 |
| 33,024 | linear | 0.9064 | 12/12 |
| 33,152 | fragmented | 0.9149 | 12/12 |
| 33,152 | linear | 0.9071 | 12/12 |

Each timed window is 128 successive single-token dispatches over two layers. Medians pool the paired ratios over seeds. These timings measure attention in isolation. The packaged model comparison measures user-visible response time and determines the accepted range.

The mutable-recording checks covered 56 complete output comparisons (229,376 FP16 results) with output poisoning before replay. All preserved the freshly encoded outputs. The lower-level regression also compared the FP32 split partials byte for byte under six geometry and layout mutations.

| Profile | Reported tests | Skipped | Failures | Errors |
|---|---:|---:|---:|---:|
| portable | 604 | 300 | 0 | 0 |
| metal | 604 | 172 | 0 | 0 |
| moltenvk | 604 | 174 | 0 | 0 |
| lavapipe | 192 | 19 | 0 | 0 |
| cross | 4 | 0 | 0 | 0 |

All five suites ran on the combined-range source. Any one-range-only promotion requires the separate subset package and its own source qualification.

The selected package uses revision `e07420a8fe44177602cf5a7faede20a10187a8f2`. Its changed class bytes match the Maven build used for all five successful profiles. The probe table above used the combined candidate. The final selected package adds only the fixture range that passed the fresh packaged confirmation.
