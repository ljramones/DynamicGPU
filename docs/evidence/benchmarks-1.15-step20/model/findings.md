# Step 20 continuous model responses

Times include the complete full-vocabulary synchronous call on the 40-core M4 Max. The original 32K fixture extends the original source document. The independent fixture extends the same Sherlock Holmes passage. Neither 512-token trajectory resets its KV state between windows. Reruns begin from each model’s original prefix. The 24K case uses 128 advancing calls from 24,574 occupied keys.

## Packaged wall timings

| Fixture | Calls | Stock ms/token | Extended ms/token | Native ms/token | Candidate native share | ms saved/token | Wins | Fresh-set gains |
|---|---|---|---|---|---|---|---|---|
| legacy32 | response | 31.719 | 30.972 | 27.551 | 89.0% | +0.747 | 7/8 | +0.926 / +0.569 |
| legacy32 | 1-128 | 30.827 | 30.861 | 27.386 | 88.7% | -0.033 | 6/8 | +0.002 / -0.069 |
| legacy32 | 129-256 | 31.943 | 30.941 | 27.688 | 89.5% | +1.002 | 7/8 | +1.286 / +0.719 |
| legacy32 | 257-384 | 32.056 | 30.955 | 27.762 | 89.7% | +1.102 | 7/8 | +1.358 / +0.845 |
| legacy32 | 385-512 | 32.042 | 31.124 | 27.367 | 87.9% | +0.918 | 6/8 | +1.057 / +0.779 |
| legacy32 | 129-512 | 32.014 | 31.006 | 27.606 | 89.0% | +1.007 | 7/8 | +1.234 / +0.781 |
| independent32 | response | 31.819 | 30.854 | 27.479 | 89.1% | +0.965 | 7/8 | +1.241 / +0.689 |
| independent32 | 1-128 | 30.838 | 30.593 | 27.237 | 89.0% | +0.245 | 5/8 | +0.387 / +0.104 |
| independent32 | 129-256 | 32.166 | 30.929 | 27.530 | 89.0% | +1.237 | 7/8 | +1.680 / +0.794 |
| independent32 | 257-384 | 32.103 | 30.881 | 27.513 | 89.1% | +1.223 | 8/8 | +1.528 / +0.918 |
| independent32 | 385-512 | 32.161 | 31.006 | 27.637 | 89.1% | +1.155 | 8/8 | +1.368 / +0.942 |
| independent32 | 129-512 | 32.144 | 30.938 | 27.560 | 89.1% | +1.205 | 8/8 | +1.525 / +0.885 |
| seam24 | response | 28.472 | 27.793 | 24.928 | 89.7% | +0.679 | 7/8 | +0.600 / +0.759 |
| seam24 | 1-128 | 28.470 | 27.791 | 24.928 | 89.7% | +0.679 | 7/8 | +0.600 / +0.759 |

All whole-response rows use the synchronous outer wall clock; individual windows use the sum of their complete-call timers. Native share uses the contemporaneous control.

## Numerical and admission results

| Fixture | Route | Positions | Native passes | Top-one agreements | Worst KL | Worst abs | Candidate-stock mismatched hashes (both sets) |
|---|---|---|---|---|---|---|---|
| legacy32 | stock | 513 | 513 | 513 | 0.000031 | 0.777 | — |
| legacy32 | exact | 513 | 513 | 513 | 0.000031 | 0.777 | 0 |
| independent32 | stock | 513 | 513 | 512 | 0.001017 | 0.392 | — |
| independent32 | exact | 513 | 513 | 512 | 0.001017 | 0.392 | 0 |
| seam24 | stock | 129 | 129 | 129 | 0.000355 | 0.400 | — |
| seam24 | exact | 129 | 129 | 129 | 0.000355 | 0.400 | 0 |

| Fixture | Extension or seam speed | New 128-call windows | Old window control | Combined speed | Numerical | Model admission |
|---|---|---|---|---|---|---|
| legacy32 | True | {'129-256': True, '257-384': True, '385-512': True} | True | True | True | True |
| independent32 | True | {'129-256': True, '257-384': True, '385-512': True} | True | True | True | True |
| seam24 | True | {} | True | True | True | True |

The speed gate at 32K additionally requires positive total-trajectory savings. Each numerical gate includes every full FP32 vector, cross-process replication and the frozen 129 earlier vectors on the two 32K inputs. Actual-selection diagnostics and fragmented-page tests are documented separately.

## Fresh release confirmation

| Fixture | Package | Window | Wins of 4 | Mean ms saved | Exact frozen vectors | Fixture admission |
|---|---|---|---|---|---|---|
| legacy32 | combined | response | 2 | -0.290 | 1026/1026 | False |
| legacy32 | combined | 1-128 | 1 | -1.284 | 1026/1026 | False |
| legacy32 | combined | 129-512 | 2 | 0.041 | 1026/1026 | False |
| legacy32 | combined | 129-256 | 2 | 0.134 | 1026/1026 | False |
| legacy32 | combined | 257-384 | 2 | -0.480 | 1026/1026 | False |
| legacy32 | combined | 385-512 | 3 | 0.470 | 1026/1026 | False |
| independent32 | combined | response | 4 | 1.366 | 1026/1026 | True |
| independent32 | combined | 1-128 | 3 | 0.797 | 1026/1026 | True |
| independent32 | combined | 129-512 | 4 | 1.556 | 1026/1026 | True |
| independent32 | combined | 129-256 | 3 | 0.950 | 1026/1026 | True |
| independent32 | combined | 257-384 | 4 | 1.590 | 1026/1026 | True |
| independent32 | combined | 385-512 | 4 | 2.126 | 1026/1026 | True |
| seam24 | combined | response | 4 | 1.215 | 258/258 | True |
| seam24 | combined | 1-128 | 4 | 1.215 | 258/258 | True |
| seam24 | only24 | response | 4 | 1.243 | 258/258 | True |
| seam24 | only24 | 1-128 | 4 | 1.242 | 258/258 | True |
