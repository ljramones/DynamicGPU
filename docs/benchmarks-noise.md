# GPU noise benchmarks: `GpuNoise` against FastNoiseLite on the CPU

This page measures what the GPU can do with FastNoiseLite noise. It compares `GpuNoise` (module `dynamis-gpu-noise`,
see [GPU noise](primitives.md#gpu-noise-dynamis-gpu-noise)) with FastNoiseLite Nouveau 1.3.0's own CPU bulk fills,
on the same grids and the same machine. Both sides compute the same function: the hardware tests check every GPU
element against the CPU reference (bit for bit on this machine) and the facade.

## Machine and software

| | |
|---|---|
| Machine | MacBook Pro, Apple M4 Max: 16 CPU cores (12 performance, 4 efficiency), 40-core GPU, 128 GB unified memory |
| OS | macOS 27.0.1 (build 26A434) |
| JDK | Temurin 25.0.4+7, HotSpot; FastNoiseLite's SIMD kernels need `--add-modules jdk.incubator.vector` |
| Native Metal | DynamisGPU's FFM bridge; MSL compiled at run time from Slang's Metal output, safe math, `fp contract(off)` |
| Vulkan | MoltenVK 1.4.1 (Vulkan 1.4.334) from the Vulkan SDK 1.4.341.0; fast math off through `VK_EXT_layer_settings` |
| Shader build | slangc 2026.1-52-gc8ddf20bb, through `ShaderBuild` (`-O0`, no contraction) |
| Noise library | `com.cognitivedynamics:fastnoiselitenouveau:1.3.0` |
| DynamisGPU | branch `feat/gpu-noise` on 1.14.1 |

## What is measured

- **Grids:** 2D grids of n² points at unit spacing around the origin, for n from 32 to 4096, and 3D grids of n³
  points, for n from 16 to 256. The small sizes locate the crossover; the task's sizes are 2D 256², 1024², 2048² and
  4096², and 3D 64³, 128³ and 256³.
- **Configurations:** each at frequency 0.01 and seed 1337.
  - OpenSimplex2, Perlin and Value, with no fractal;
  - Cellular, with the defaults: EuclideanSq distance, Distance return, jitter 1;
  - OpenSimplex2 FBm at 1, 4 and 8 octaves (lacunarity 2, gain 0.5);
  - Warped OpenSimplex2 FBm 4, 2D only: a single OpenSimplex2 domain warp (amplitude 30, frequency 0.005), then the
    FBm.
- **GPU kernel:** GPU time per fill, from `GpuSubmission.gpuTime()` (device timestamps). Fills run back to back in one
  submission of at least 20 ms of GPU time; the figure is the median of five such rounds, after a warm-up round.
- **GPU resident:** the wall time of one fill into a device buffer, from encoding to completion. The results stay on the
  GPU, for a consumer such as a renderer.
- **GPU read-back:** the wall time of `GpuNoise.fill2D/fill3D` into a `float[]`. It encodes into a shared buffer the
  instance reuses, submits, waits, and copies out through a mapping. This is the end-to-end figure.
- **CPU:** FastNoiseLite's `fillGrid2D/fillGrid3D`:
  - **scalar:** with SIMD switched off;
  - **SIMD:** with the Vector API kernels on. They cover OpenSimplex2, Perlin and Value; Cellular falls back to the
    scalar path;
  - **parallel:** the SIMD fill with a `ForkJoinPool` of all 16 cores.

  The warped configuration has no bulk fill in the library. Its CPU time is `DomainWarp(Vector2)` then `GetNoise` per
  point, with rows split across the pool for the parallel time.
- **Timing:** every wall-time figure is a median, after at least 0.3 s of warm-up. There are at least 3 timed runs
  (7 for the GPU wall times), and more until a second has passed (0.3 s for the GPU wall times). The desktop was
  idle apart from the benchmark.

## Reproducing

```sh
cd DynamisGPU
# native Metal
mvn -pl dynamis-gpu-metal,dynamis-gpu-noise -am -Pmetal-native,metal-hardware -Dnoise.benchmark=true \
  -Dtest=MetalGpuNoiseBenchmarkTest -Dsurefire.failIfNoSpecifiedTests=false test
# MoltenVK
SDK=~/VulkanSDK/1.4.341.0/macOS
VK_DRIVER_FILES=$SDK/share/vulkan/icd.d/MoltenVK_icd.json mvn -pl dynamis-gpu-vulkan,dynamis-gpu-noise -am \
  -Pvulkan-hardware -Ddynamisgpu.vk.loader=$SDK/lib/libvulkan.1.dylib -Dnoise.benchmark=true \
  -Dtest=VulkanGpuNoiseBenchmarkTest -Dsurefire.failIfNoSpecifiedTests=false test
# CPU baselines (the module's surefire line adds --add-modules jdk.incubator.vector)
mvn -pl dynamis-gpu-noise -Dnoise.benchmark=true -Dtest=CpuNoiseBenchmarkTest -Dsurefire.failIfNoSpecifiedTests=false test
```

Results print to stdout (kept in `target/surefire-reports`) and go to `dynamis-gpu-noise/target/noise-benchmark/`:
`gpu-METAL.csv`, `gpu-VULKAN.csv`, `cpu.csv` and `ablation-*.csv`. Run the three commands one after another, never
together, so that they do not compete for the machine.

## Summary

Measured on 2026-12-02. The M4 Max GPU and the native Metal backend:

- **GPU throughput (kernel time, native Metal):**
  - **Simple fields:** OpenSimplex2, Perlin, Value and OpenSimplex2 FBm 1 run at 0.025 to 0.034 ns/sample, or 29 to
    40 Gsamples/s, in 2D and 3D. They run at the same speed whatever the noise type, so writing the output limits
    them, not arithmetic. 64 MiB of floats in about 0.43 ms is about 155 GB/s.
  - **Heavier fields:**

    | Field | 2D | 3D |
    |---|---|---|
    | Cellular | 24 Gsamples/s | 8.4 Gsamples/s |
    | OpenSimplex2 FBm 4 | 14.4 Gsamples/s | 7.4 Gsamples/s |
    | OpenSimplex2 FBm 8 | 7.4 Gsamples/s | 3.5 Gsamples/s |
    | Warped FBm 4 | 11.7 Gsamples/s | |

- **The best CPU** is FastNoiseLite's SIMD fill on all 16 cores. It reaches 6.8 Gsamples/s for Value 2D, 2.6 for
  OpenSimplex2 2D, 0.70 for Cellular 2D, 0.41 for FBm 8 2D and 0.19 for the warped fill.
  - **Parallel scaling:** 10 to 12.6 times over one thread at the largest grids.
  - **SIMD on one thread:** 1.4 to 3.6 times scalar where it applies; Cellular and the warp have no SIMD path.
- **GPU over the best CPU at the largest grids:**
  - **Kernel time:** 6 times faster (Value 2D) to 61 times faster (the warped fill).
  - **End to end, including read-back into a `float[]`:** 1.4 times faster (Value 2D) to 31 times faster (warped).
  - **Read-back cost:** about 0.08 ns/sample, a copy out of the mapped buffer at about 50 GB/s. At 4096² that is
    1.3 ms of the 1.75 ms read-back time for the simple fields.
- **Fixed cost and crossover:**
  - **Fixed cost:** one GPU submission, from encoding to completion, has a floor of about 105 to 125 us on native
    Metal and 170 to 190 us on MoltenVK.
  - **When the CPU wins:** below that work, end to end. That is under 1024² for the simple 2D fields (2048² for
    Value), under 128² for Cellular, FBm 4 and the warped fill in 2D, and under 64² for FBm 8. In 3D, the GPU wins
    from 32³ to 64³ for the simple fields, and at every size measured (from 16³) for Cellular, FBm 4 and FBm 8.
  - **Results kept on the GPU** (for a renderer, say) avoid the read-back. From about 1024² the GPU's resident
    time is a fraction of the CPU's.
- **MoltenVK against native Metal:**
  - **Write-bound fields:** the same kernel time (Value, Perlin 2D).
  - **Compute-bound kernels:** 2.1 to 2.8 times slower.
  - **Fixed cost:** about 1.6 times native Metal's.
  - This is a DynamisGPU/MoltenVK observation; see [Open questions](#open-questions).
- **Specialization:** specializing the kernel per noise type and fractal type has no effect on the write-bound fields
  on Metal. It is 1.1 to 1.24 times faster on compute-bound ones, and up to 1.43 times faster on MoltenVK.

## Headline: the largest grids

ns/sample (lower is better). Best CPU is the fastest of scalar, SIMD and parallel. Speed-ups are best CPU time / GPU time.

| Configuration | Grid | Metal kernel | Metal read-back | MoltenVK kernel | MoltenVK read-back | Best CPU | GPU kernel speed-up | GPU read-back speed-up |
|---|---|---|---|---|---|---|---|---|
| OpenSimplex2 | 4096² | 0.026 | 0.105 | 0.038 | 0.123 | 0.38 (parallel) | 15x | 3.6x |
| OpenSimplex2 | 256³ | 0.030 | 0.111 | 0.080 | 0.167 | 0.88 (parallel) | 29x | 7.9x |
| Perlin | 4096² | 0.025 | 0.103 | 0.028 | 0.112 | 0.35 (parallel) | 14x | 3.4x |
| Perlin | 256³ | 0.025 | 0.107 | 0.069 | 0.156 | 0.68 (parallel) | 27x | 6.3x |
| Value | 4096² | 0.026 | 0.105 | 0.025 | 0.108 | 0.15 (parallel) | 5.9x | 1.4x |
| Value | 256³ | 0.025 | 0.103 | 0.032 | 0.118 | 0.25 (parallel) | 10.0x | 2.4x |
| Cellular | 4096² | 0.041 | 0.120 | 0.088 | 0.171 | 1.44 (parallel) | 35x | 12x |
| Cellular | 256³ | 0.119 | 0.201 | 0.330 | 0.417 | 3.44 (parallel) | 29x | 17x |
| OpenSimplex2 FBm 1 | 4096² | 0.025 | 0.106 | 0.047 | 0.132 | 0.37 (parallel) | 15x | 3.5x |
| OpenSimplex2 FBm 1 | 256³ | 0.034 | 0.117 | 0.089 | 0.175 | 0.88 (parallel) | 26x | 7.6x |
| OpenSimplex2 FBm 4 | 4096² | 0.069 | 0.150 | 0.169 | 0.253 | 1.29 (parallel) | 19x | 8.6x |
| OpenSimplex2 FBm 4 | 256³ | 0.136 | 0.220 | 0.371 | 0.455 | 3.33 (parallel) | 25x | 15x |
| OpenSimplex2 FBm 8 | 4096² | 0.136 | 0.215 | 0.328 | 0.414 | 2.42 (parallel) | 18x | 11x |
| OpenSimplex2 FBm 8 | 256³ | 0.286 | 0.370 | 0.774 | 0.868 | 6.43 (parallel) | 22x | 17x |
| Warped OpenSimplex2 FBm 4 | 4096² | 0.085 | 0.166 | 0.219 | 0.303 | 5.18 (parallel) | 61x | 31x |

## Crossover: where the GPU starts to win end to end

The smallest grid at which the GPU's read-back fill (into a `float[]`) beats the best CPU fill, and the CPU's lead below it. Sizes measured: 2D 32² to 4096², 3D 16³ to 256³.

| Configuration | Dims | Metal: GPU wins from | MoltenVK: GPU wins from | Below that, best CPU vs Metal read-back |
|---|---|---|---|---|
| OpenSimplex2 | 2D | 1024² | 1024² | at 256²: CPU 82.9 us (parallel) vs GPU 113.5 us |
| OpenSimplex2 | 3D | 64³ | 64³ | at 32³: CPU 111.2 us (parallel) vs GPU 111.7 us |
| Perlin | 2D | 1024² | 1024² | at 256²: CPU 89.2 us (parallel) vs GPU 107.3 us |
| Perlin | 3D | 64³ | 64³ | at 32³: CPU 100.1 us (parallel) vs GPU 111.4 us |
| Value | 2D | 2048² | 2048² | at 1024²: CPU 208.0 us (parallel) vs GPU 209.5 us |
| Value | 3D | 64³ | 128³ | at 32³: CPU 56.2 us (parallel) vs GPU 105.0 us |
| Cellular | 2D | 128² | 1024² | at 64²: CPU 55.0 us (scalar) vs GPU 103.6 us |
| Cellular | 3D | 16³ | 32³ | GPU wins at every size measured |
| OpenSimplex2 FBm 1 | 2D | 1024² | 1024² | at 256²: CPU 77.3 us (parallel) vs GPU 107.9 us |
| OpenSimplex2 FBm 1 | 3D | 32³ | 64³ | at 16³: CPU 51.4 us (SIMD) vs GPU 102.2 us |
| OpenSimplex2 FBm 4 | 2D | 128² | 1024² | at 64²: CPU 61.2 us (parallel) vs GPU 102.0 us |
| OpenSimplex2 FBm 4 | 3D | 16³ | 16³ | GPU wins at every size measured |
| OpenSimplex2 FBm 8 | 2D | 64² | 128² | at 32²: CPU 36.0 us (parallel) vs GPU 96.6 us |
| OpenSimplex2 FBm 8 | 3D | 16³ | 16³ | GPU wins at every size measured |
| Warped OpenSimplex2 FBm 4 | 2D | 128² | 256² | at 64²: CPU 68.6 us (parallel) vs GPU 106.5 us |

## All measurements

Microseconds per fill (median). Kernel is GPU time per fill; resident is wall time of one fill into a device buffer; read-back is `GpuNoise.fill2D/fill3D` into a `float[]`. CPU columns are FastNoiseLite's `fillGrid2D/3D`.

### OpenSimplex2

| Grid | Metal kernel | Metal resident | Metal read-back | MoltenVK kernel | MoltenVK resident | MoltenVK read-back | CPU scalar | CPU SIMD | CPU parallel | Metal kernel Msamples/s | Best CPU Msamples/s |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 32² | 1.8 | 137.8 | 126.0 | 8.1 | 212.7 | 191.6 | 10.0 | 6.7 | 5.4 | 560 | 189 |
| 64² | 2.4 | 131.2 | 111.3 | 10.7 | 197.5 | 187.6 | 41.0 | 16.8 | 16.7 | 1,702 | 245 |
| 128² | 2.0 | 125.1 | 108.8 | 10.0 | 196.8 | 172.5 | 143.7 | 68.9 | 53.0 | 8,321 | 309 |
| 256² | 3.3 | 129.0 | 113.5 | 9.2 | 177.1 | 176.6 | 515.9 | 268.0 | 82.9 | 20,005 | 790 |
| 1024² | 30.6 | 158.0 | 242.9 | 46.0 | 211.5 | 310.2 | 8,150.5 | 4,187.3 | 430.2 | 34,267 | 2,437 |
| 2048² | 114.7 | 252.5 | 530.4 | 166.5 | 335.8 | 652.5 | 32,397 | 16,860 | 1,626.4 | 36,563 | 2,579 |
| 4096² | 431.0 | 594.1 | 1,764.1 | 636.6 | 894.1 | 2,066.4 | 125,298 | 66,661 | 6,379.2 | 38,926 | 2,630 |
| 16³ | 2.1 | 130.2 | 106.4 | 9.8 | 197.2 | 188.3 | 38.9 | 108.9 | 50.7 | 1,905 | 105 |
| 32³ | 4.0 | 131.9 | 111.7 | 9.0 | 172.2 | 174.8 | 542.9 | 332.4 | 111.2 | 8,134 | 295 |
| 64³ | 10.4 | 134.6 | 142.7 | 28.2 | 183.3 | 210.7 | 4,925.3 | 2,533.1 | 286.8 | 25,152 | 914 |
| 128³ | 68.8 | 213.0 | 369.1 | 171.9 | 350.9 | 527.5 | 43,880 | 20,313 | 1,845.3 | 30,503 | 1,136 |
| 256³ | 511.2 | 715.9 | 1,858.2 | 1,343.2 | 1,598.0 | 2,795.4 | 353,324 | 164,280 | 14,765 | 32,816 | 1,136 |

### Perlin

| Grid | Metal kernel | Metal resident | Metal read-back | MoltenVK kernel | MoltenVK resident | MoltenVK read-back | CPU scalar | CPU SIMD | CPU parallel | Metal kernel Msamples/s | Best CPU Msamples/s |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 32² | 1.3 | 125.9 | 106.0 | 8.0 | 185.3 | 177.8 | 17.4 | 5.4 | 5.5 | 765 | 191 |
| 64² | 1.8 | 123.2 | 101.5 | 10.7 | 195.7 | 176.2 | 31.0 | 16.7 | 16.3 | 2,231 | 251 |
| 128² | 1.9 | 133.2 | 118.0 | 6.6 | 173.6 | 179.2 | 105.9 | 62.7 | 42.2 | 8,519 | 389 |
| 256² | 3.0 | 125.1 | 107.3 | 10.6 | 189.9 | 183.7 | 443.7 | 244.5 | 89.2 | 21,537 | 735 |
| 1024² | 30.4 | 157.5 | 213.7 | 35.8 | 184.9 | 277.8 | 6,936.9 | 3,890.1 | 378.1 | 34,544 | 2,773 |
| 2048² | 113.1 | 255.5 | 532.7 | 123.5 | 281.9 | 601.4 | 28,066 | 15,567 | 1,466.4 | 37,077 | 2,860 |
| 4096² | 425.8 | 577.8 | 1,727.4 | 464.9 | 714.4 | 1,879.7 | 110,860 | 62,453 | 5,823.0 | 39,401 | 2,881 |
| 16³ | 1.7 | 127.1 | 104.7 | 9.2 | 190.2 | 170.3 | 48.1 | 49.9 | 47.7 | 2,461 | 86 |
| 32³ | 3.1 | 125.4 | 111.4 | 9.3 | 180.5 | 176.5 | 378.9 | 304.0 | 100.1 | 10,445 | 327 |
| 64³ | 8.5 | 126.6 | 131.0 | 25.5 | 173.0 | 194.7 | 2,959.7 | 2,230.4 | 267.7 | 30,882 | 979 |
| 128³ | 56.6 | 186.5 | 359.8 | 150.6 | 308.8 | 482.3 | 23,617 | 17,082 | 1,456.1 | 37,065 | 1,440 |
| 256³ | 422.3 | 577.6 | 1,791.1 | 1,161.5 | 1,411.9 | 2,619.3 | 193,256 | 136,562 | 11,350 | 39,727 | 1,478 |

### Value

| Grid | Metal kernel | Metal resident | Metal read-back | MoltenVK kernel | MoltenVK resident | MoltenVK read-back | CPU scalar | CPU SIMD | CPU parallel | Metal kernel Msamples/s | Best CPU Msamples/s |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 32² | 1.1 | 122.4 | 101.8 | 8.3 | 169.4 | 168.6 | 8.2 | 2.4 | 2.5 | 894 | 424 |
| 64² | 1.3 | 127.6 | 102.7 | 10.3 | 177.0 | 168.2 | 21.3 | 8.2 | 8.2 | 3,192 | 502 |
| 128² | 2.2 | 124.4 | 102.7 | 6.7 | 179.1 | 165.8 | 90.1 | 29.4 | 25.3 | 7,286 | 647 |
| 256² | 2.9 | 123.0 | 108.8 | 7.9 | 179.5 | 174.8 | 355.9 | 116.5 | 45.7 | 22,733 | 1,433 |
| 1024² | 30.3 | 152.5 | 209.5 | 32.0 | 177.8 | 271.2 | 5,798.0 | 1,822.9 | 208.0 | 34,610 | 5,041 |
| 2048² | 113.5 | 245.6 | 539.6 | 111.7 | 267.3 | 583.2 | 23,057 | 7,298.2 | 639.1 | 36,939 | 6,563 |
| 4096² | 428.3 | 581.0 | 1,757.4 | 417.7 | 624.9 | 1,818.6 | 91,695 | 29,044 | 2,471.3 | 39,168 | 6,789 |
| 16³ | 1.6 | 124.0 | 102.4 | 8.6 | 190.1 | 182.7 | 33.9 | 22.7 | 22.7 | 2,610 | 181 |
| 32³ | 2.9 | 124.1 | 105.0 | 10.7 | 196.9 | 169.7 | 243.4 | 132.6 | 56.2 | 11,164 | 583 |
| 64³ | 8.1 | 126.5 | 126.5 | 13.6 | 186.4 | 202.0 | 1,901.4 | 878.1 | 128.6 | 32,396 | 2,038 |
| 128³ | 55.9 | 183.9 | 325.1 | 73.2 | 235.0 | 404.7 | 15,203 | 6,252.3 | 556.8 | 37,549 | 3,766 |
| 256³ | 417.3 | 567.1 | 1,732.4 | 529.4 | 772.6 | 1,975.0 | 120,974 | 49,326 | 4,167.5 | 40,209 | 4,026 |

### Cellular

| Grid | Metal kernel | Metal resident | Metal read-back | MoltenVK kernel | MoltenVK resident | MoltenVK read-back | CPU scalar | CPU SIMD | CPU parallel | Metal kernel Msamples/s | Best CPU Msamples/s |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 32² | 2.8 | 126.6 | 105.7 | 10.4 | 199.4 | 175.3 | 13.9 | 14.4 | 14.3 | 370 | 74 |
| 64² | 2.7 | 126.5 | 103.6 | 10.9 | 196.4 | 170.6 | 55.0 | 55.2 | 56.3 | 1,505 | 74 |
| 128² | 2.8 | 114.1 | 94.5 | 10.7 | 176.9 | 168.5 | 232.4 | 225.2 | 125.6 | 5,901 | 130 |
| 256² | 5.0 | 124.0 | 110.4 | 12.5 | 168.4 | 171.8 | 941.5 | 906.1 | 152.6 | 13,220 | 429 |
| 1024² | 47.3 | 164.7 | 227.0 | 98.4 | 253.4 | 342.6 | 15,393 | 15,097 | 1,403.6 | 22,178 | 747 |
| 2048² | 179.0 | 310.3 | 605.4 | 375.6 | 564.1 | 859.8 | 61,853 | 61,841 | 5,900.9 | 23,436 | 711 |
| 4096² | 687.5 | 887.7 | 2,013.0 | 1,472.4 | 1,720.9 | 2,872.0 | 245,794 | 246,271 | 24,076 | 24,401 | 697 |
| 16³ | 5.1 | 135.9 | 113.7 | 18.6 | 186.4 | 167.1 | 157.0 | 156.1 | 151.5 | 796 | 27 |
| 32³ | 7.5 | 129.6 | 115.6 | 18.0 | 167.1 | 172.7 | 1,208.2 | 1,211.7 | 332.5 | 4,353 | 99 |
| 64³ | 35.7 | 164.1 | 162.6 | 96.9 | 253.3 | 276.4 | 9,623.4 | 9,688.9 | 989.7 | 7,336 | 265 |
| 128³ | 254.6 | 400.7 | 542.8 | 698.4 | 935.9 | 1,143.1 | 78,673 | 78,566 | 7,164.1 | 8,237 | 293 |
| 256³ | 1,998.7 | 2,213.1 | 3,380.2 | 5,539.7 | 5,784.0 | 6,992.4 | 633,073 | 631,616 | 57,743 | 8,394 | 291 |

### OpenSimplex2 FBm 1

| Grid | Metal kernel | Metal resident | Metal read-back | MoltenVK kernel | MoltenVK resident | MoltenVK read-back | CPU scalar | CPU SIMD | CPU parallel | Metal kernel Msamples/s | Best CPU Msamples/s |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 32² | 2.0 | 125.2 | 103.4 | 8.6 | 170.2 | 154.9 | 10.2 | 7.5 | 5.9 | 519 | 173 |
| 64² | 1.9 | 123.0 | 103.5 | 9.1 | 191.9 | 167.7 | 42.2 | 19.7 | 19.2 | 2,193 | 213 |
| 128² | 2.1 | 124.3 | 105.0 | 8.4 | 183.0 | 172.5 | 173.0 | 72.3 | 46.4 | 7,858 | 353 |
| 256² | 3.5 | 123.1 | 107.9 | 9.6 | 171.5 | 158.6 | 714.8 | 289.3 | 77.3 | 18,595 | 848 |
| 1024² | 29.0 | 155.0 | 212.1 | 56.5 | 211.6 | 302.2 | 11,169 | 4,458.5 | 426.6 | 36,168 | 2,458 |
| 2048² | 112.2 | 248.4 | 555.1 | 205.3 | 368.1 | 693.2 | 44,642 | 17,812 | 1,529.3 | 37,368 | 2,743 |
| 4096² | 424.4 | 584.7 | 1,771.0 | 792.9 | 1,043.4 | 2,214.1 | 179,851 | 71,435 | 6,258.8 | 39,533 | 2,681 |
| 16³ | 2.2 | 126.4 | 102.2 | 9.5 | 179.2 | 159.3 | 73.9 | 51.4 | 51.6 | 1,863 | 80 |
| 32³ | 4.0 | 124.5 | 104.8 | 9.9 | 166.4 | 154.9 | 662.5 | 342.0 | 110.6 | 8,115 | 296 |
| 64³ | 12.1 | 134.4 | 136.0 | 30.4 | 170.7 | 193.1 | 5,929.1 | 2,662.4 | 281.0 | 21,624 | 933 |
| 128³ | 75.9 | 214.9 | 365.7 | 191.9 | 351.5 | 527.0 | 49,832 | 21,457 | 1,870.3 | 27,642 | 1,121 |
| 256³ | 569.8 | 763.1 | 1,955.5 | 1,496.2 | 1,746.2 | 2,939.0 | 396,490 | 173,600 | 14,820 | 29,446 | 1,132 |

### OpenSimplex2 FBm 4

| Grid | Metal kernel | Metal resident | Metal read-back | MoltenVK kernel | MoltenVK resident | MoltenVK read-back | CPU scalar | CPU SIMD | CPU parallel | Metal kernel Msamples/s | Best CPU Msamples/s |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 32² | 3.6 | 122.2 | 103.1 | 10.5 | 173.2 | 157.8 | 36.9 | 19.6 | 19.7 | 288 | 52 |
| 64² | 3.4 | 123.1 | 102.0 | 8.6 | 157.9 | 161.4 | 139.2 | 62.2 | 61.2 | 1,193 | 67 |
| 128² | 3.4 | 127.4 | 104.8 | 9.4 | 153.2 | 154.9 | 535.8 | 236.4 | 130.3 | 4,857 | 126 |
| 256² | 7.2 | 125.6 | 113.1 | 17.0 | 168.3 | 172.4 | 2,212.7 | 948.5 | 162.8 | 9,118 | 403 |
| 1024² | 76.8 | 217.3 | 293.9 | 183.4 | 342.0 | 424.5 | 36,037 | 15,116 | 1,342.5 | 13,656 | 781 |
| 2048² | 298.9 | 444.9 | 735.3 | 713.8 | 943.6 | 1,288.7 | 146,182 | 60,463 | 5,783.9 | 14,033 | 725 |
| 4096² | 1,164.1 | 1,364.6 | 2,509.2 | 2,830.9 | 3,076.0 | 4,249.0 | 582,185 | 241,590 | 21,559 | 14,412 | 778 |
| 16³ | 4.6 | 128.3 | 106.8 | 14.9 | 182.1 | 168.5 | 297.2 | 184.8 | 182.3 | 893 | 22 |
| 32³ | 8.3 | 125.2 | 107.1 | 21.7 | 171.2 | 173.1 | 2,932.4 | 1,342.9 | 359.5 | 3,947 | 91 |
| 64³ | 39.3 | 159.1 | 167.2 | 105.4 | 254.3 | 274.7 | 28,146 | 10,770 | 1,021.9 | 6,673 | 257 |
| 128³ | 292.3 | 440.1 | 597.1 | 783.0 | 1,010.0 | 1,221.6 | 234,860 | 83,292 | 7,110.6 | 7,174 | 295 |
| 256³ | 2,281.2 | 2,488.9 | 3,683.1 | 6,221.4 | 6,496.9 | 7,634.1 | 1,944,498 | 671,890 | 55,911 | 7,355 | 300 |

### OpenSimplex2 FBm 8

| Grid | Metal kernel | Metal resident | Metal read-back | MoltenVK kernel | MoltenVK resident | MoltenVK read-back | CPU scalar | CPU SIMD | CPU parallel | Metal kernel Msamples/s | Best CPU Msamples/s |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 32² | 5.5 | 124.8 | 96.6 | 15.0 | 187.8 | 175.3 | 57.6 | 36.6 | 36.0 | 187 | 28 |
| 64² | 5.3 | 130.3 | 106.2 | 11.7 | 174.9 | 169.3 | 279.0 | 118.9 | 118.8 | 778 | 34 |
| 128² | 5.2 | 124.2 | 110.1 | 12.2 | 177.7 | 176.5 | 1,330.6 | 458.2 | 241.5 | 3,156 | 68 |
| 256² | 12.3 | 129.9 | 117.7 | 30.2 | 178.4 | 175.7 | 6,035.2 | 1,838.1 | 281.6 | 5,346 | 233 |
| 1024² | 147.1 | 272.1 | 365.8 | 353.0 | 507.1 | 617.1 | 102,773 | 29,370 | 2,571.2 | 7,128 | 408 |
| 2048² | 575.5 | 751.9 | 1,093.9 | 1,386.7 | 1,622.6 | 1,960.2 | 414,271 | 116,977 | 10,127 | 7,288 | 414 |
| 4096² | 2,273.5 | 2,471.9 | 3,612.9 | 5,506.3 | 5,795.1 | 6,951.0 | 1,671,624 | 472,513 | 40,619 | 7,380 | 413 |
| 16³ | 7.8 | 125.5 | 104.9 | 23.9 | 192.3 | 167.5 | 758.7 | 402.3 | 398.9 | 523 | 10 |
| 32³ | 17.0 | 136.0 | 119.8 | 40.3 | 182.6 | 183.4 | 8,584.0 | 2,894.4 | 756.9 | 1,922 | 43 |
| 64³ | 80.5 | 204.4 | 228.6 | 216.2 | 363.2 | 388.1 | 71,082 | 22,520 | 2,107.6 | 3,256 | 124 |
| 128³ | 606.4 | 789.4 | 998.0 | 1,653.4 | 1,876.2 | 2,077.8 | 561,500 | 168,535 | 13,935 | 3,459 | 150 |
| 256³ | 4,804.2 | 4,993.0 | 6,205.3 | 12,987 | 13,302 | 14,556 | 4,362,207 | 1,354,737 | 107,847 | 3,492 | 156 |

### Warped OpenSimplex2 FBm 4

| Grid | Metal kernel | Metal resident | Metal read-back | MoltenVK kernel | MoltenVK resident | MoltenVK read-back | CPU scalar | CPU SIMD | CPU parallel | Metal kernel Msamples/s | Best CPU Msamples/s |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 32² | 4.2 | 127.2 | 107.0 | 12.2 | 183.9 | 166.9 | 52.8 | 48.2 | 61.0 | 243 | 21 |
| 64² | 4.2 | 124.9 | 106.5 | 9.8 | 157.9 | 160.2 | 192.5 | 194.8 | 68.6 | 980 | 60 |
| 128² | 4.0 | 128.6 | 107.5 | 9.5 | 161.5 | 160.0 | 823.3 | 821.7 | 125.4 | 4,129 | 131 |
| 256² | 8.5 | 128.2 | 112.2 | 21.0 | 172.3 | 176.5 | 3,532.1 | 3,531.9 | 375.3 | 7,677 | 175 |
| 1024² | 93.4 | 224.4 | 317.4 | 237.1 | 400.1 | 511.0 | 60,374 | 60,266 | 5,408.9 | 11,227 | 194 |
| 2048² | 366.3 | 502.9 | 805.0 | 925.4 | 1,174.4 | 1,509.3 | 240,522 | 240,825 | 21,240 | 11,450 | 197 |
| 4096² | 1,428.6 | 1,620.8 | 2,779.6 | 3,679.8 | 3,947.7 | 5,090.4 | 967,236 | 960,879 | 86,897 | 11,744 | 193 |

## Specialized against generic kernels

| Backend | Configuration | 2048² specialized | 2048² generic | 128³ specialized | 128³ generic |
|---|---|---|---|---|---|
| Metal | Value | 114.1 us | 109.8 us | 55.6 us | 56.6 us |
| Metal | Cellular | 180.1 us | 210.9 us | 256.2 us | 282.0 us |
| Metal | OpenSimplex2 FBm 4 | 297.6 us | 370.2 us | 290.3 us | 330.9 us |
| Vulkan | Value | 114.0 us | 118.2 us | 75.2 us | 107.5 us |
| Vulkan | Cellular | 373.8 us | 414.7 us | 699.1 us | 829.6 us |
| Vulkan | OpenSimplex2 FBm 4 | 714.1 us | 822.2 us | 783.3 us | 931.5 us |

The specialized kernels compile one pipeline per noise type and fractal type (`GpuNoise`'s default). The generic
kernel reads both from the parameter block (`GpuNoise.specialize = false`, package-private, for this comparison
only). Both give identical results (`genericKernelsMatchTheSpecializedOnes`).

## Open questions

- **MoltenVK's compute-bound kernels are 2.1 to 2.8 times slower than native Metal's.**
  - **The two paths:** native Metal compiles Slang's MSL. MoltenVK compiles SPIRV-Cross's translation of the `-O0`
    SPIR-V. Both have fast math off.
  - **Ruled out:**
    - The lookup tables are `constant` arrays in both (no per-thread copies).
    - Optimizing the SPIR-V: `spirv-opt -O` on `noise_grid_2d.spv` gave no gain on MoltenVK at 2048² (Cellular
      375 us at `-O0`, 379 us optimized; Perlin 124 and 123 us). It also changed OpenSimplex2 FBm 4 results by an
      ulp, which is why `ShaderBuild` compiles at `-O0`.
  - **Not tried:** comparing the two MSL sources on one backend.
- **Buffer-fill reference figures:** the device's own buffer fill of 64 MiB takes 304 us on Metal (221 GB/s) and
  101 us on MoltenVK (665 GB/s). The MoltenVK figure is above the M4 Max's DRAM bandwidth, so caching is likely, and
  neither is a clean write ceiling. The noise kernels' 0.43 ms at 4096² is the more useful figure.
