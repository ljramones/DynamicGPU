# GPU noise benchmarks: `GpuNoise` against FastNoiseLite on the CPU

On the Apple M4 Max, DynamisGPU 1.15.0’s native Metal backend beat the fastest CPU fill in **58 of 91 cases**
after returning the results to Java. MoltenVK won **51 of 91**. Both won all 15 comparisons at 4096² or 256³.
The largest Metal speedup was **30.2×** for a 4096² domain-warped, four-octave OpenSimplex2 field.

Each case uses the same FastNoiseLite Nouveau 1.3.0 settings and grid on the CPU and both GPU backends.
The CPU comparison selects the fastest of scalar, SIMD and 16-core parallel fills for that case.
[Speedup chart for every grid (PDF)](https://github.com/ljramones/DynamicGPU/blob/evidence-1.15/docs/evidence/benchmarks-noise-1.15.0/readback-speedup.pdf) · [GPU noise API and accuracy](primitives.md#gpu-noise-dynamis-gpu-noise)

## Analytic value and gradients

The fused kernel returns the field value and its continuous world-space gradient in one dispatch. The two-pass measurement records a scalar fill followed by gradients from neighboring grid samples on the same encoder. Both paths produce one value and two or three slopes per point. The sampled slopes depend on grid spacing. The analytic slopes also work at a single point or with zero spacing.

Median GPU time in **microseconds** on an Apple M4 Max, December 2, 2026. The 512² tile and 64³ volume each contain 262,144 points, centered at the origin with unit spacing, seed 1337 and frequency 0.01. Each GPU timing uses the median of five warmed batches. Outputs stay on the device.

| Field | Grid | Metal analytic | Metal two passes | MoltenVK analytic | MoltenVK two passes |
|---|---:|---:|---:|---:|---:|
| Perlin | 512² | 9.55 | 17.82 | 20.47 | 28.42 |
| Perlin | 64³ | 12.57 | 18.36 | 35.75 | 39.97 |
| OpenSimplex2 FBm, 4 octaves | 512² | 31.25 | 31.20 | 75.43 | 66.06 |
| OpenSimplex2 FBm, 4 octaves | 64³ | 56.66 | 49.79 | 133.85 | 123.64 |

Perlin used less GPU time in all four comparisons. For four-octave FBm the Metal tile times were within 0.1 µs, and two passes used less GPU time in the other three comparisons. Submission and completion change the comparison. The 512² Metal Perlin workload took 158 µs wall time for the fused path and 132 µs for two passes. On Temurin 25.0.4, the 16-worker Java analytic baseline took 290 µs for that tile and 2,894 µs for the 64³ FBm volume. Java timings include writing the packed host array. The CSVs include each GPU's completed device-resident wall times and both single-thread and parallel Java measurements. [Java CSV](https://github.com/ljramones/DynamicGPU/blob/evidence-1.15/docs/evidence/benchmarks-noise-analytic/cpu.csv) · [Metal CSV](https://github.com/ljramones/DynamicGPU/blob/evidence-1.15/docs/evidence/benchmarks-noise-analytic/metal.csv) · [MoltenVK CSV](https://github.com/ljramones/DynamicGPU/blob/evidence-1.15/docs/evidence/benchmarks-noise-analytic/vulkan.csv)

To reproduce, use the commands below with `-Dnoise.benchmark=true` and select `CpuNoiseBenchmarkTest#analyticGradients`, `MetalGpuNoiseBenchmarkTest#analyticGradients` or `VulkanGpuNoiseBenchmarkTest#analyticGradients`. Run each segment separately under `scripts/with-benchmark-lock.py`. [API and precision](primitives.md#analytic-value-and-gradients)

## Large-world terrain grids

Median milliseconds for windows of 262,144 points on the Apple M4 Max with Temurin 25.0.4, December 2, 2026. The xyz origins were `(2⁴⁰ + 0.375, −2⁴¹ + 0.125, 2³⁶)` with spacing `(0.25, −0.5, 0.75)`, seed 1337 and frequency 0.01. Each backend sampled the same global field. The parallel Java fill used 16 workers.

| Field | Shape | Coordinate table | CPU parallel | Metal reused | Metal one-shot | MoltenVK reused | MoltenVK one-shot |
|---|---:|---:|---:|---:|---:|---:|---:|
| Perlin | 512² | 8 KiB | 0.162 | 0.138 | 0.510 | 0.214 | 0.688 |
| Perlin | 64³ | 1.5 KiB | 0.260 | 0.139 | 0.392 | 0.202 | 0.595 |
| Simplex FBm 4 | 512² | 4 MiB | 0.400 | 0.150 | 1.197 | 0.227 | 1.569 |
| Simplex FBm 4 | 64³ | 6 MiB | 0.975 | 0.166 | 2.541 | 0.261 | 2.392 |

Both GPU columns return the complete field in a reused Java array. A reused window already has its coordinates, pipeline and readback buffer. One-shot timing starts before window preparation and ends after readback and resource cleanup in a warmed JVM. For 64³ four-octave simplex, repeated readback was 5.9× faster on Metal and 3.7× faster on MoltenVK than the parallel Java fill. Java was faster for a single freshly prepared window in all four workloads.

The 64³ simplex coordinate table took 1.620 ms to prepare on Metal and 1.380 ms on MoltenVK. Perlin used independent axis tables, totaling 1.5 KiB for the same volume. GPU-only timing, completed device-resident fills, Java single-thread times and all preparation times are in the raw CSVs. [CPU](https://github.com/ljramones/DynamicGPU/blob/evidence-1.15/docs/evidence/benchmarks-noise-world/cpu.csv) · [Metal](https://github.com/ljramones/DynamicGPU/blob/evidence-1.15/docs/evidence/benchmarks-noise-world/metal.csv) · [MoltenVK](https://github.com/ljramones/DynamicGPU/blob/evidence-1.15/docs/evidence/benchmarks-noise-world/vulkan.csv)

To reproduce, use the hardware and CPU commands below with `-Dnoise.benchmark=true` and select `CpuNoiseBenchmarkTest#largeWorld`, `MetalGpuNoiseBenchmarkTest#largeWorld` or `VulkanGpuNoiseBenchmarkTest#largeWorld`. Run the three segments separately under `scripts/with-benchmark-lock.py`. [World grid API and precision](primitives.md#large-world-terrain-grids)

## Animated 4D slices

Median milliseconds per complete frame on the Apple M4 Max, Temurin 25.0.4, December 2, 2026. Each workload cycles through four world-space time coordinates (−0.25, 0, 0.25, 0.5) on the same centered cube with unit spacing, seed 1337 and frequency 0.01. Java uses the 1.3.0 sequential and 16-worker parallel `fillGrid4D` methods. The GPU records one dispatch per frame. Resident times include submission and completion. Readback times also copy the frame into a reused Java array.

| Field | Volume | CPU single | CPU parallel | Metal resident | Metal readback | MoltenVK resident | MoltenVK readback |
|---|---:|---:|---:|---:|---:|---:|---:|
| Perlin | 32³ | 0.791 | 0.234 | 0.150 | 0.139 | 0.267 | 0.229 |
| Perlin | 128³ | 50.481 | 4.533 | 0.389 | 0.540 | 0.806 | 1.019 |
| Simplex FBm 4 | 32³ | 3.692 | 1.002 | 0.133 | 0.130 | 0.206 | 0.194 |
| Simplex FBm 4 | 128³ | 270.021 | 22.423 | 0.511 | 0.664 | 1.293 | 1.482 |

For a 128³ frame, Metal readback was 8.4× faster than the parallel CPU fill for Perlin and 33.8× faster for four-octave simplex FBm. MoltenVK readback was 4.4× and 15.1× faster respectively. Pipeline compilation and initial buffer allocation occur during warmup.

To reproduce, select `CpuNoiseBenchmarkTest#animatedSlices`, `MetalGpuNoiseBenchmarkTest#animatedSlices` or `VulkanGpuNoiseBenchmarkTest#animatedSlices` with `-Dnoise.benchmark=true` using the commands below. Run each segment separately under `scripts/with-benchmark-lock.py`. Raw GPU data includes kernel-only times. [CPU timings](https://github.com/ljramones/DynamicGPU/blob/evidence-1.15/docs/evidence/benchmarks-noise-4d/cpu.csv) · [Metal timings](https://github.com/ljramones/DynamicGPU/blob/evidence-1.15/docs/evidence/benchmarks-noise-4d/metal.csv) · [MoltenVK timings](https://github.com/ljramones/DynamicGPU/blob/evidence-1.15/docs/evidence/benchmarks-noise-4d/vulkan.csv)

## Compiled noise graphs

Measured on December 2, 2026 with the M4 Max and Temurin 25.0.4. The workload computes `clamp(Perlin(0.03125) + 0.375 × Value(0.0625), -0.75, 0.75)` with evaluation seed 1337, unit spacing and a grid centered at the origin. The GPU executes all six nodes in one dispatch. Java uses the same root through `NoiseFields` and `FieldSampler`. The parallel CPU pass uses 16 workers.

| Grid | CPU single | CPU parallel | Metal resident | Metal readback | MoltenVK resident | MoltenVK readback |
|---|---:|---:|---:|---:|---:|---:|
| 256² | 0.586 | 0.123 | 0.152 | 0.129 | 0.246 | 0.214 |
| 1024² | 9.433 | 0.805 | 0.221 | 0.288 | 0.338 | 0.421 |
| 64³ | 4.716 | 0.491 | 0.159 | 0.159 | 0.241 | 0.243 |
| 128³ | 37.811 | 3.101 | 0.320 | 0.482 | 0.650 | 0.879 |

All figures are median milliseconds per completed grid with graph compilation and initial upload outside timing. Resident timings include encoding, submission and waiting on a private output buffer. Readback measures a separate run that writes a reusable shared buffer and copies it to a Java array. The two timings can cross on small grids. At 128³, readback on Metal was 6.4× faster than the parallel CPU pass and readback on MoltenVK was 3.5× faster.

To reproduce, use the hardware and CPU benchmark commands below on the graph branch with `-Dnoise.benchmark=true` and select `CpuNoiseBenchmarkTest#compiledGraph`, `MetalGpuNoiseBenchmarkTest#compiledGraph` or `VulkanGpuNoiseBenchmarkTest#compiledGraph`. Run each suite separately under `scripts/with-benchmark-lock.py`. The raw GPU files also include kernel-only medians. [CPU timings](https://github.com/ljramones/DynamicGPU/blob/evidence-1.15/docs/evidence/benchmarks-noise-graphs/cpu.csv) · [Metal timings](https://github.com/ljramones/DynamicGPU/blob/evidence-1.15/docs/evidence/benchmarks-noise-graphs/metal.csv) · [MoltenVK timings](https://github.com/ljramones/DynamicGPU/blob/evidence-1.15/docs/evidence/benchmarks-noise-graphs/vulkan.csv)

## Gradients and normals of sampled grids

Measured on the M4 Max with Temurin 25.0.4 on December 2, 2026. Each pass starts with an existing FP32 scalar grid. CPU times use 16 workers. GPU resident times include recording, submission and completion. Readback times also include downloading the packed result into a Java array. Times are median milliseconds per complete derivative pass. The input grid was filled with default OpenSimplex2, seed 1337 and unit spacing. The height scale was 16.

| Operation | Grid | CPU parallel | Metal resident | Metal readback | MoltenVK resident | MoltenVK readback |
|---|---:|---:|---:|---:|---:|---:|
| Tile gradients | 256² | 0.050 | 0.158 | 0.297 | 0.196 | 0.362 |
| Height normals | 256² | 0.071 | 0.134 | 0.261 | 0.171 | 0.335 |
| Tile gradients | 1024² | 0.189 | 0.171 | 0.832 | 0.204 | 0.914 |
| Height normals | 1024² | 0.379 | 0.184 | 1.204 | 0.224 | 1.363 |
| Volume gradients | 64³ | 0.133 | 0.141 | 0.800 | 0.210 | 0.906 |
| Isosurface normals | 64³ | 0.229 | 0.146 | 0.605 | 0.202 | 0.585 |
| Volume gradients | 128³ | 0.609 | 0.204 | 5.077 | 0.251 | 6.442 |
| Isosurface normals | 128³ | 1.394 | 0.241 | 5.023 | 0.293 | 6.475 |

On the 128³ volume, the GPU-resident normal pass finished in under 0.3 ms on either backend. Downloading the 24 MiB XYZ result made the parallel CPU pass faster for a Java consumer. Both GPU runs excluded the initial scalar upload. A GPU producer can record the two passes on the same encoder. [Buffer API](primitives.md#gradients-and-normals-from-device-buffers)

The raw CSVs include single-thread CPU times and GPU kernel-only timings. CPU warmup lasted at least 0.5 s and ten passes per mode. GPU kernel times use five timed batches and wall times use at least seven timed submissions after warmup. [CPU timing data](https://github.com/ljramones/DynamicGPU/blob/evidence-1.15/docs/evidence/benchmarks-grid-derivatives/cpu.csv) · [Metal timing data](https://github.com/ljramones/DynamicGPU/blob/evidence-1.15/docs/evidence/benchmarks-grid-derivatives/metal.csv) · [MoltenVK timing data](https://github.com/ljramones/DynamicGPU/blob/evidence-1.15/docs/evidence/benchmarks-grid-derivatives/vulkan.csv)

To rerun the GPU segment, use the hardware commands below on the derivative branch with `-Dnoise.benchmark=true` and select `-Dtest=MetalGpuNoiseBenchmarkTest#gridDerivatives` or `-Dtest=VulkanGpuNoiseBenchmarkTest#gridDerivatives`. The CPU harness is `com.cognitivedynamics.noisegen.benchmark.GridDerivativeBenchmark` in the FastNoiseLite test classes.

## Warped volumes in development after 1.15.0

The new kernel warps and samples each 3D point in one dispatch. These medians were measured on December 2, 2026 on the M4 Max described below, using JDK 25.0.4. Each grid uses a single OpenSimplex2 warp (seed 4321, frequency 0.005, amplitude 30) followed by four-octave OpenSimplex2 FBm (seed 1337, frequency 0.01). All times are milliseconds per volume.

| Volume | Fastest CPU (1.3.0) | Metal kernel | Metal through Java readback | MoltenVK kernel | MoltenVK through Java readback |
|---|---:|---:|---:|---:|---:|
| 16³ | 0.084 | 0.005 | 0.109 | 0.017 | 0.188 |
| 32³ | 0.313 | 0.009 | 0.122 | 0.025 | 0.194 |
| 64³ | 2.703 | 0.047 | 0.198 | 0.128 | 0.340 |
| 128³ | 22.425 | 0.354 | 0.672 | 0.970 | 1.425 |
| 256³ | 190.334 | 2.798 | 4.130 | 7.683 | 9.119 |

The CPU column includes the per-point warp and sample using the float coordinate vector in FastNoiseLite Nouveau 1.3.0. The GPU includes FP32 coordinate math and uses the same settings. At 16³, CPU won on end-to-end time. From 32³ through 256³, both GPU backends won on the measured sizes. The *kernel* columns exclude submission and transfer time.

For a focused rerun on this branch, add `-Dnoise.benchmark.warpedOnly=true` to the three benchmark commands below. The raw timings also include all seven 2D sizes and the GPU-resident submission times. [CPU CSV](https://github.com/ljramones/DynamicGPU/blob/evidence-1.15/docs/evidence/benchmarks-noise-warped-grids/cpu.csv) · [Metal CSV](https://github.com/ljramones/DynamicGPU/blob/evidence-1.15/docs/evidence/benchmarks-noise-warped-grids/gpu-METAL.csv) · [MoltenVK CSV](https://github.com/ljramones/DynamicGPU/blob/evidence-1.15/docs/evidence/benchmarks-noise-warped-grids/gpu-VULKAN.csv)

## Machine and software

| Component | Benchmark environment |
|---|---|
| Machine | MacBook Pro, Apple M4 Max: 16 CPU cores (12 performance, 4 efficiency), 40-core GPU, 128 GB unified memory |
| OS | macOS 27.0.1 (build 26A434) |
| JDK | Temurin 25.0.4+7, HotSpot; FastNoiseLite's SIMD kernels need `--add-modules jdk.incubator.vector` |
| Native Metal | DynamisGPU's FFM bridge; MSL compiled at run time from Slang's Metal output, safe math, `fp contract(off)` |
| Vulkan | MoltenVK 1.4.1 (Vulkan 1.4.334) from the Vulkan SDK 1.4.341.0; fast math off through `VK_EXT_layer_settings` |
| Shader build | slangc 2026.1-52-gc8ddf20bb, through `ShaderBuild` (`-O0`, no contraction) |
| Noise library | `com.cognitivedynamics:fastnoiselitenouveau:1.3.0` |
| DynamisGPU | Release `v1.15.0`, commit `4b5dd57` |
| Run | December 2, 2026, 19:23–19:29 EST. The machine began on battery at 65%. |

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
  submission targeting 20 ms of GPU time, capped at 4096 fills. The figure is the median of five rounds after warm-up.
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
- Each wall time is a median. Warm-up targets 0.3 s (2 to 51 fills). The timed CPU rounds target 1 s with at least
  three fills. GPU wall-time rounds target 0.3 s with at least seven fills. Both stop after at most 200 timed fills.
  The three suites ran sequentially under the project benchmark lock.

## Reproducing

```sh
cd DynamisGPU
# Start in a fresh checkout of v1.15.0 with the release dependencies installed.
# native Metal
mvn -pl dynamis-gpu-metal,dynamis-gpu-noise -am -Pmetal-native,metal-hardware -Dnoise.benchmark=true \
  -Dtest=MetalGpuNoiseBenchmarkTest -Dsurefire.failIfNoSpecifiedTests=false test
# MoltenVK
SDK=~/VulkanSDK/1.4.341.0/macOS
VK_DRIVER_FILES=$SDK/share/vulkan/icd.d/MoltenVK_icd.json mvn -pl dynamis-gpu-vulkan,dynamis-gpu-noise -am \
  -Pvulkan-hardware -Ddynamisgpu.vk.loader=$SDK/lib/libvulkan.1.dylib -Dnoise.benchmark=true \
  -Dtest=VulkanGpuNoiseBenchmarkTest -Dsurefire.failIfNoSpecifiedTests=false test
# CPU baselines (the module's surefire line adds --add-modules jdk.incubator.vector)
mvn -pl dynamis-gpu-noise -am -Dnoise.benchmark=true -Dtest=CpuNoiseBenchmarkTest -Dsurefire.failIfNoSpecifiedTests=false test
```

Run the three commands in order. The harness appends to `gpu-METAL.csv`, `gpu-VULKAN.csv`, `cpu.csv` and
`ablation-*.csv` under `dynamis-gpu-noise/target/noise-benchmark/`. Start each sweep with an empty benchmark
output directory to keep its results together. Surefire also captures the console output in `target/surefire-reports`.

## Summary

- **Keeping data on the GPU.** At 4096², Metal ran the Perlin kernel in 0.425 ms. A single fill into a device buffer
  took 0.592 ms including submission and completion. Returning the same 64 MiB to a Java array took 1.744 ms.
- **Returning data to Java.** Speedups over the fastest CPU fill on the largest grids ranged from 1.40× to
  30.25× on Metal and from 1.38× to 16.55× on MoltenVK. The endpoints were 2D Value and warped FBm.
- **Grid size.** For unwarped 2D OpenSimplex2 and Perlin, both GPU backends first won at 1024². Value needed
  2048² on both. Native Metal first won at 128² for Cellular and four-octave FBm and at 64² for eight-octave FBm.
- **Heavy 3D fields.** At 256³, eight-octave FBm took 104.39 ms on the fastest CPU path, 6.15 ms on Metal,
  and 14.48 ms on MoltenVK including read-back. The two GPU kernels took 4.81 ms and 13.01 ms respectively.

### Comparison with the earlier run

The original `feat/gpu-noise` measurements used FastNoiseLite Nouveau 1.3.0 on the same M4 Max.
The table gives the median percentage change in elapsed time across the 15 largest grids, weighting each
configuration and dimension equally. Negative values indicate shorter times. The release figures come from one
repeat that started on battery. The earlier power source is unknown.
[Earlier measurements](https://github.com/ljramones/DynamicGPU/blob/v1.15.0/docs/benchmarks-noise.md#all-measurements) · [Per-grid comparison (CSV)](https://github.com/ljramones/DynamicGPU/blob/evidence-1.15/docs/evidence/benchmarks-noise-1.15.0/comparison.csv)

| Measurement | Median change in time |
|---|---:|
| Metal kernel | +0.16% |
| Metal read-back | -1.27% |
| MoltenVK kernel | +0.04% |
| MoltenVK read-back | -0.41% |
| Fastest CPU fill | -4.43% |

## Headline: the largest grids

Median milliseconds per fill. Both 4096² and 256³ produce 16,777,216 floats. The speedups include read-back to Java.

| Configuration | Grid | Best CPU | Metal kernel | Metal read-back | MoltenVK kernel | MoltenVK read-back | Metal speedup | MoltenVK speedup |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| OpenSimplex2 | 4096² | 5.765 | 0.431 | 1.714 | 0.637 | 2.076 | 3.36× | 2.78× |
| OpenSimplex2 | 256³ | 13.521 | 0.512 | 1.811 | 1.336 | 2.784 | 7.47× | 4.86× |
| Perlin | 4096² | 5.423 | 0.425 | 1.744 | 0.463 | 1.884 | 3.11× | 2.88× |
| Perlin | 256³ | 10.812 | 0.424 | 1.743 | 1.164 | 2.596 | 6.20× | 4.17× |
| Value | 4096² | 2.444 | 0.429 | 1.743 | 0.418 | 1.776 | 1.40× | 1.38× |
| Value | 256³ | 3.983 | 0.418 | 1.754 | 0.531 | 1.952 | 2.27× | 2.04× |
| Cellular | 4096² | 22.694 | 0.689 | 1.974 | 1.474 | 2.857 | 11.50× | 7.94× |
| Cellular | 256³ | 55.283 | 1.997 | 3.319 | 5.537 | 7.035 | 16.65× | 7.86× |
| OpenSimplex2 FBm 1 | 4096² | 6.091 | 0.425 | 1.752 | 0.793 | 2.198 | 3.48× | 2.77× |
| OpenSimplex2 FBm 1 | 256³ | 13.918 | 0.572 | 1.930 | 1.497 | 2.938 | 7.21× | 4.74× |
| OpenSimplex2 FBm 4 | 4096² | 20.898 | 1.167 | 2.477 | 2.828 | 4.243 | 8.44× | 4.92× |
| OpenSimplex2 FBm 4 | 256³ | 53.090 | 2.288 | 3.626 | 6.213 | 7.625 | 14.64× | 6.96× |
| OpenSimplex2 FBm 8 | 4096² | 40.065 | 2.274 | 3.591 | 5.515 | 6.920 | 11.16× | 5.79× |
| OpenSimplex2 FBm 8 | 256³ | 104.390 | 4.808 | 6.152 | 13.012 | 14.478 | 16.97× | 7.21× |
| Warped OpenSimplex2 FBm 4 | 4096² | 84.114 | 1.432 | 2.781 | 3.676 | 5.083 | 30.25× | 16.55× |

## Crossover: where the GPU starts to win end to end

Smallest tested grid where a fill into a Java array beat the fastest CPU fill and stayed ahead at every larger
tested size for that configuration. The 2D sweep jumps from 256² to 1024².

| Configuration | Dimensions | Metal wins from | MoltenVK wins from |
|---|---|---:|---:|
| OpenSimplex2 | 2D | 1024² | 1024² |
| OpenSimplex2 | 3D | 64³ | 64³ |
| Perlin | 2D | 1024² | 1024² |
| Perlin | 3D | 64³ | 64³ |
| Value | 2D | 2048² | 2048² |
| Value | 3D | 128³ | 128³ |
| Cellular | 2D | 128² | 1024² |
| Cellular | 3D | 16³ | 32³ |
| OpenSimplex2 FBm 1 | 2D | 1024² | 1024² |
| OpenSimplex2 FBm 1 | 3D | 64³ | 64³ |
| OpenSimplex2 FBm 4 | 2D | 128² | 1024² |
| OpenSimplex2 FBm 4 | 3D | 16³ | 16³ |
| OpenSimplex2 FBm 8 | 2D | 64² | 128² |
| OpenSimplex2 FBm 8 | 3D | 16³ | 16³ |
| Warped OpenSimplex2 FBm 4 | 2D | 128² | 256² |

## All measurements

Median microseconds per fill. The last two columns give throughput in millions of samples per second.
The source CSVs record nanoseconds per complete fill.
[CPU](https://github.com/ljramones/DynamicGPU/blob/evidence-1.15/docs/evidence/benchmarks-noise-1.15.0/cpu.csv) · [Metal](https://github.com/ljramones/DynamicGPU/blob/evidence-1.15/docs/evidence/benchmarks-noise-1.15.0/gpu-METAL.csv) · [MoltenVK](https://github.com/ljramones/DynamicGPU/blob/evidence-1.15/docs/evidence/benchmarks-noise-1.15.0/gpu-VULKAN.csv)

### OpenSimplex2

| Grid | Metal kernel | Metal resident | Metal read-back | MoltenVK kernel | MoltenVK resident | MoltenVK read-back | CPU scalar | CPU SIMD | CPU parallel | Metal kernel Msamples/s | Best CPU Msamples/s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 32² | 1.9 | 140.0 | 119.2 | 8.6 | 210.9 | 189.4 | 10.0 | 6.7 | 5.4 | 543 | 191 |
| 64² | 2.1 | 142.6 | 115.6 | 9.7 | 201.9 | 190.9 | 41.6 | 16.8 | 16.5 | 1,911 | 249 |
| 128² | 2.0 | 140.6 | 112.1 | 12.9 | 218.0 | 191.3 | 125.5 | 64.7 | 53.0 | 8,170 | 309 |
| 256² | 3.4 | 137.0 | 115.7 | 10.8 | 220.5 | 189.0 | 475.9 | 261.6 | 82.0 | 19,327 | 799 |
| 1024² | 30.4 | 159.7 | 226.9 | 46.7 | 221.6 | 297.2 | 7,687.4 | 4,178.3 | 435.8 | 34,514 | 2,406 |
| 2048² | 114.7 | 264.2 | 540.2 | 167.2 | 339.6 | 669.1 | 30,779.0 | 16,669.6 | 1,434.2 | 36,568 | 2,924 |
| 4096² | 431.3 | 623.3 | 1,714.3 | 636.9 | 916.2 | 2,076.0 | 123,281.5 | 66,827.5 | 5,765.4 | 38,901 | 2,910 |
| 16³ | 2.2 | 139.0 | 118.1 | 10.5 | 204.8 | 186.6 | 38.4 | 108.4 | 52.0 | 1,849 | 107 |
| 32³ | 4.2 | 129.8 | 120.7 | 10.5 | 191.6 | 193.4 | 525.7 | 337.3 | 110.0 | 7,811 | 298 |
| 64³ | 10.6 | 143.9 | 145.8 | 29.0 | 195.0 | 210.6 | 4,949.5 | 2,605.0 | 275.0 | 24,777 | 953 |
| 128³ | 68.2 | 201.0 | 375.4 | 172.9 | 341.8 | 540.5 | 41,264.8 | 21,060.8 | 1,684.5 | 30,730 | 1,245 |
| 256³ | 511.9 | 716.3 | 1,810.7 | 1,336.4 | 1,602.1 | 2,784.0 | 330,878.3 | 170,436.4 | 13,521.2 | 32,773 | 1,241 |

### Perlin

| Grid | Metal kernel | Metal resident | Metal read-back | MoltenVK kernel | MoltenVK resident | MoltenVK read-back | CPU scalar | CPU SIMD | CPU parallel | Metal kernel Msamples/s | Best CPU Msamples/s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 32² | 1.3 | 142.9 | 103.5 | 8.8 | 189.2 | 171.0 | 16.8 | 5.4 | 5.5 | 798 | 191 |
| 64² | 2.0 | 138.9 | 112.5 | 10.5 | 194.2 | 170.9 | 32.2 | 18.1 | 18.1 | 2,083 | 226 |
| 128² | 2.1 | 134.4 | 113.0 | 15.9 | 204.5 | 177.1 | 109.2 | 64.0 | 43.4 | 7,696 | 378 |
| 256² | 3.1 | 131.1 | 114.9 | 10.7 | 185.8 | 178.5 | 431.7 | 254.6 | 73.4 | 21,452 | 892 |
| 1024² | 30.0 | 162.0 | 216.2 | 36.9 | 189.5 | 264.0 | 6,931.1 | 4,053.0 | 372.5 | 35,003 | 2,815 |
| 2048² | 112.1 | 267.1 | 526.8 | 123.7 | 282.9 | 587.9 | 27,668.5 | 16,193.1 | 1,370.2 | 37,404 | 3,061 |
| 4096² | 425.5 | 591.6 | 1,744.3 | 462.8 | 727.3 | 1,883.6 | 110,784.5 | 64,728.4 | 5,422.9 | 39,432 | 3,094 |
| 16³ | 1.7 | 103.2 | 104.0 | 10.3 | 184.1 | 172.1 | 43.3 | 49.4 | 46.3 | 2,382 | 95 |
| 32³ | 3.2 | 130.0 | 110.8 | 10.5 | 191.1 | 168.7 | 343.9 | 303.5 | 99.6 | 10,359 | 329 |
| 64³ | 8.4 | 131.6 | 139.6 | 27.1 | 190.7 | 193.9 | 2,716.1 | 2,237.4 | 248.6 | 31,096 | 1,055 |
| 128³ | 55.9 | 211.9 | 344.4 | 151.5 | 309.0 | 493.4 | 21,637.3 | 17,152.0 | 1,413.1 | 37,500 | 1,484 |
| 256³ | 424.0 | 607.9 | 1,742.6 | 1,164.1 | 1,425.2 | 2,595.7 | 176,432.4 | 136,697.7 | 10,811.9 | 39,572 | 1,552 |

### Value

| Grid | Metal kernel | Metal resident | Metal read-back | MoltenVK kernel | MoltenVK resident | MoltenVK read-back | CPU scalar | CPU SIMD | CPU parallel | Metal kernel Msamples/s | Best CPU Msamples/s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 32² | 1.2 | 138.5 | 111.8 | 8.8 | 188.5 | 170.2 | 8.0 | 2.7 | 2.6 | 866 | 390 |
| 64² | 1.5 | 99.9 | 101.6 | 9.7 | 195.2 | 168.6 | 21.0 | 8.6 | 8.6 | 2,662 | 475 |
| 128² | 1.8 | 122.0 | 108.7 | 8.4 | 183.6 | 167.2 | 82.5 | 30.0 | 25.6 | 9,018 | 639 |
| 256² | 2.8 | 134.4 | 109.4 | 10.3 | 198.9 | 178.7 | 354.8 | 119.2 | 47.9 | 23,555 | 1,368 |
| 1024² | 29.4 | 167.4 | 219.7 | 32.3 | 183.5 | 261.0 | 5,657.1 | 1,875.1 | 210.2 | 35,620 | 4,987 |
| 2048² | 113.6 | 248.3 | 536.1 | 111.1 | 263.0 | 600.0 | 22,667.3 | 7,471.4 | 643.6 | 36,924 | 6,517 |
| 4096² | 429.4 | 636.3 | 1,743.0 | 417.6 | 645.4 | 1,775.9 | 90,741.8 | 29,883.1 | 2,444.0 | 39,072 | 6,865 |
| 16³ | 1.6 | 128.9 | 108.3 | 8.6 | 184.5 | 174.1 | 29.5 | 25.7 | 25.8 | 2,529 | 160 |
| 32³ | 3.1 | 133.8 | 114.6 | 9.8 | 178.9 | 176.8 | 236.4 | 133.5 | 55.9 | 10,672 | 586 |
| 64³ | 8.3 | 133.5 | 138.7 | 15.6 | 176.9 | 195.0 | 1,863.6 | 884.4 | 132.6 | 31,562 | 1,977 |
| 128³ | 55.4 | 204.5 | 354.1 | 72.6 | 232.7 | 394.6 | 14,838.6 | 6,262.9 | 549.5 | 37,879 | 3,816 |
| 256³ | 417.7 | 578.5 | 1,753.9 | 531.2 | 789.0 | 1,952.0 | 118,533.9 | 49,924.1 | 3,982.8 | 40,168 | 4,212 |

### Cellular

| Grid | Metal kernel | Metal resident | Metal read-back | MoltenVK kernel | MoltenVK resident | MoltenVK read-back | CPU scalar | CPU SIMD | CPU parallel | Metal kernel Msamples/s | Best CPU Msamples/s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 32² | 2.8 | 125.2 | 114.2 | 10.9 | 194.6 | 173.6 | 14.0 | 14.1 | 14.1 | 368 | 73 |
| 64² | 2.9 | 130.0 | 107.7 | 10.9 | 203.2 | 175.9 | 55.4 | 55.4 | 55.4 | 1,433 | 74 |
| 128² | 3.0 | 128.6 | 109.6 | 12.4 | 194.5 | 175.8 | 228.8 | 227.4 | 127.8 | 5,547 | 128 |
| 256² | 5.0 | 130.8 | 114.0 | 15.0 | 185.6 | 170.6 | 901.3 | 903.0 | 152.4 | 12,984 | 430 |
| 1024² | 47.0 | 184.5 | 275.5 | 99.3 | 279.2 | 356.6 | 15,132.7 | 15,127.1 | 1,322.0 | 22,308 | 793 |
| 2048² | 179.3 | 315.3 | 605.1 | 375.7 | 577.6 | 851.8 | 61,912.7 | 61,610.4 | 5,498.1 | 23,388 | 763 |
| 4096² | 689.1 | 889.4 | 1,973.7 | 1,474.2 | 1,733.7 | 2,857.2 | 245,629.8 | 247,564.5 | 22,693.9 | 24,345 | 739 |
| 16³ | 5.2 | 139.6 | 117.1 | 18.8 | 185.6 | 181.5 | 158.0 | 153.6 | 152.3 | 787 | 27 |
| 32³ | 7.5 | 136.3 | 127.7 | 18.4 | 173.1 | 172.9 | 1,207.6 | 1,208.5 | 336.8 | 4,369 | 97 |
| 64³ | 35.9 | 162.9 | 165.1 | 97.2 | 251.0 | 266.8 | 9,627.0 | 9,659.4 | 967.0 | 7,302 | 271 |
| 128³ | 256.0 | 413.4 | 560.5 | 700.2 | 949.4 | 1,143.2 | 79,215.5 | 79,163.9 | 6,911.6 | 8,192 | 303 |
| 256³ | 1,996.6 | 2,210.6 | 3,319.4 | 5,536.9 | 5,800.2 | 7,035.5 | 631,058.4 | 632,134.4 | 55,282.9 | 8,403 | 303 |

### OpenSimplex2 FBm 1

| Grid | Metal kernel | Metal resident | Metal read-back | MoltenVK kernel | MoltenVK resident | MoltenVK read-back | CPU scalar | CPU SIMD | CPU parallel | Metal kernel Msamples/s | Best CPU Msamples/s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 32² | 2.0 | 141.2 | 106.1 | 9.0 | 176.7 | 158.2 | 10.8 | 13.3 | 5.3 | 517 | 192 |
| 64² | 2.0 | 132.3 | 102.5 | 12.8 | 228.6 | 187.7 | 42.8 | 19.3 | 19.0 | 2,006 | 216 |
| 128² | 2.2 | 129.7 | 108.5 | 10.3 | 196.6 | 173.9 | 178.5 | 71.0 | 47.3 | 7,527 | 346 |
| 256² | 3.6 | 121.1 | 107.7 | 10.6 | 175.2 | 157.3 | 718.9 | 283.2 | 77.4 | 18,332 | 846 |
| 1024² | 30.3 | 160.6 | 221.4 | 55.9 | 214.1 | 297.5 | 11,541.8 | 4,546.3 | 434.9 | 34,559 | 2,411 |
| 2048² | 113.2 | 264.0 | 536.1 | 205.7 | 364.5 | 696.3 | 46,256.0 | 18,137.0 | 1,563.0 | 37,067 | 2,684 |
| 4096² | 425.1 | 590.3 | 1,751.6 | 793.3 | 1,051.5 | 2,198.4 | 185,631.1 | 72,554.4 | 6,091.2 | 39,469 | 2,754 |
| 16³ | 2.4 | 125.4 | 106.1 | 9.3 | 189.7 | 174.9 | 73.5 | 51.9 | 52.1 | 1,739 | 79 |
| 32³ | 4.2 | 128.8 | 119.1 | 11.8 | 205.8 | 181.1 | 653.5 | 344.5 | 108.8 | 7,842 | 301 |
| 64³ | 11.5 | 133.3 | 138.9 | 33.3 | 196.6 | 192.4 | 5,757.5 | 2,822.0 | 281.2 | 22,723 | 932 |
| 128³ | 76.1 | 221.8 | 376.4 | 192.4 | 354.5 | 540.5 | 47,691.8 | 21,949.9 | 1,725.4 | 27,557 | 1,215 |
| 256³ | 571.8 | 778.0 | 1,929.6 | 1,496.8 | 1,762.5 | 2,938.4 | 385,562.7 | 177,779.5 | 13,918.2 | 29,343 | 1,205 |

### OpenSimplex2 FBm 4

| Grid | Metal kernel | Metal resident | Metal read-back | MoltenVK kernel | MoltenVK resident | MoltenVK read-back | CPU scalar | CPU SIMD | CPU parallel | Metal kernel Msamples/s | Best CPU Msamples/s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 32² | 3.6 | 134.7 | 106.1 | 10.4 | 182.9 | 164.7 | 31.5 | 16.2 | 16.2 | 288 | 63 |
| 64² | 3.4 | 119.6 | 108.0 | 10.8 | 186.9 | 172.1 | 133.1 | 61.0 | 61.3 | 1,194 | 67 |
| 128² | 3.5 | 133.4 | 108.6 | 14.9 | 194.1 | 178.9 | 548.1 | 240.7 | 138.6 | 4,735 | 118 |
| 256² | 7.0 | 136.6 | 122.2 | 18.8 | 195.9 | 179.6 | 2,277.4 | 967.5 | 166.6 | 9,347 | 393 |
| 1024² | 77.4 | 223.8 | 297.2 | 183.4 | 366.2 | 482.2 | 37,139.2 | 15,484.5 | 1,318.5 | 13,553 | 795 |
| 2048² | 298.1 | 444.7 | 724.4 | 714.2 | 967.0 | 1,282.6 | 149,256.5 | 62,006.9 | 5,221.8 | 14,068 | 803 |
| 4096² | 1,166.6 | 1,366.2 | 2,477.3 | 2,827.6 | 3,095.7 | 4,243.3 | 596,670.0 | 247,142.6 | 20,897.7 | 14,381 | 803 |
| 16³ | 4.6 | 138.3 | 108.4 | 15.7 | 191.9 | 177.3 | 276.3 | 184.2 | 184.4 | 892 | 22 |
| 32³ | 8.5 | 129.4 | 110.1 | 22.3 | 180.2 | 181.1 | 2,760.1 | 1,331.0 | 360.2 | 3,874 | 91 |
| 64³ | 41.0 | 166.0 | 165.7 | 105.3 | 250.2 | 275.0 | 27,085.1 | 11,276.9 | 1,009.6 | 6,388 | 260 |
| 128³ | 291.7 | 447.8 | 589.7 | 785.8 | 1,030.5 | 1,227.5 | 226,780.1 | 85,095.7 | 6,679.8 | 7,188 | 314 |
| 256³ | 2,287.5 | 2,485.4 | 3,626.5 | 6,212.6 | 6,463.6 | 7,625.5 | 1,887,474.1 | 687,547.6 | 53,089.7 | 7,334 | 316 |

### OpenSimplex2 FBm 8

| Grid | Metal kernel | Metal resident | Metal read-back | MoltenVK kernel | MoltenVK resident | MoltenVK read-back | CPU scalar | CPU SIMD | CPU parallel | Metal kernel Msamples/s | Best CPU Msamples/s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 32² | 5.3 | 132.3 | 114.2 | 15.0 | 201.0 | 177.8 | 53.1 | 30.9 | 31.2 | 192 | 33 |
| 64² | 5.2 | 126.5 | 93.8 | 12.1 | 178.7 | 163.9 | 299.5 | 118.4 | 122.3 | 785 | 35 |
| 128² | 5.3 | 129.5 | 113.2 | 12.7 | 186.0 | 172.5 | 1,374.1 | 468.4 | 251.3 | 3,116 | 65 |
| 256² | 14.2 | 136.4 | 130.6 | 30.1 | 178.9 | 183.9 | 6,186.0 | 1,875.5 | 283.5 | 4,603 | 231 |
| 1024² | 147.7 | 282.5 | 368.3 | 352.2 | 506.3 | 634.2 | 106,479.8 | 30,123.4 | 2,529.4 | 7,099 | 415 |
| 2048² | 576.5 | 781.3 | 1,098.7 | 1,388.3 | 1,632.6 | 1,965.6 | 431,832.6 | 119,682.1 | 10,021.5 | 7,276 | 419 |
| 4096² | 2,273.6 | 2,478.8 | 3,591.5 | 5,514.8 | 5,789.6 | 6,920.5 | 1,728,064.6 | 478,736.5 | 40,065.5 | 7,379 | 419 |
| 16³ | 7.9 | 129.7 | 109.9 | 24.4 | 171.2 | 174.9 | 695.0 | 392.9 | 396.5 | 519 | 10 |
| 32³ | 16.4 | 152.5 | 126.8 | 41.0 | 193.3 | 191.5 | 8,256.0 | 2,906.1 | 762.4 | 1,994 | 43 |
| 64³ | 82.2 | 223.6 | 252.0 | 215.6 | 369.7 | 396.6 | 68,606.3 | 23,793.5 | 2,099.9 | 3,188 | 125 |
| 128³ | 607.5 | 806.4 | 993.5 | 1,639.7 | 1,890.9 | 2,084.9 | 545,760.9 | 173,119.5 | 13,383.0 | 3,452 | 157 |
| 256³ | 4,807.9 | 5,008.6 | 6,151.8 | 13,012.2 | 13,345.0 | 14,478.5 | 4,215,640.8 | 1,388,236.2 | 104,390.5 | 3,490 | 161 |

### Warped OpenSimplex2 FBm 4

| Grid | Metal kernel | Metal resident | Metal read-back | MoltenVK kernel | MoltenVK resident | MoltenVK read-back | CPU scalar | CPU SIMD | CPU parallel | Metal kernel Msamples/s | Best CPU Msamples/s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 32² | 4.2 | 130.7 | 116.9 | 12.5 | 185.6 | 176.9 | 52.2 | 46.8 | 60.2 | 241 | 22 |
| 64² | 4.1 | 123.6 | 103.4 | 10.1 | 181.2 | 179.2 | 193.5 | 198.7 | 71.7 | 988 | 57 |
| 128² | 4.0 | 127.5 | 108.3 | 12.2 | 182.2 | 187.4 | 839.8 | 836.5 | 131.5 | 4,048 | 125 |
| 256² | 8.5 | 128.9 | 114.0 | 22.3 | 200.1 | 188.0 | 3,574.9 | 3,591.1 | 356.4 | 7,687 | 184 |
| 1024² | 94.0 | 231.6 | 316.0 | 237.1 | 426.0 | 515.7 | 60,835.4 | 60,634.9 | 5,283.9 | 11,158 | 198 |
| 2048² | 365.5 | 526.2 | 802.5 | 926.1 | 1,180.9 | 1,515.8 | 242,162.7 | 243,128.7 | 20,788.3 | 11,475 | 202 |
| 4096² | 1,432.5 | 1,634.3 | 2,780.9 | 3,676.3 | 3,949.6 | 5,083.5 | 982,863.8 | 969,344.7 | 84,114.2 | 11,712 | 199 |

## Specialized against generic kernels

| Backend | Configuration | 2048² specialized | 2048² generic | 128³ specialized | 128³ generic |
|---|---|---|---|---|---|
| Metal | Value | 113.2 µs | 110.1 µs | 55.0 µs | 57.1 µs |
| Metal | Cellular | 179.9 µs | 210.7 µs | 255.6 µs | 282.1 µs |
| Metal | OpenSimplex2 FBm 4 | 298.4 µs | 368.4 µs | 291.3 µs | 329.7 µs |
| MoltenVK | Value | 115.1 µs | 117.5 µs | 74.3 µs | 107.4 µs |
| MoltenVK | Cellular | 375.8 µs | 415.0 µs | 699.3 µs | 825.4 µs |
| MoltenVK | OpenSimplex2 FBm 4 | 712.8 µs | 818.3 µs | 782.8 µs | 933.0 µs |

Specialization sped up Cellular and four-octave FBm in both dimensions on both backends. On Metal, the generic
Value kernel was faster at 2048² (110.1 µs versus 113.2 µs). On MoltenVK, specializing 3D Value reduced 128³
kernel time from 107.4 µs to 74.3 µs.
[Metal specialization timings](https://github.com/ljramones/DynamicGPU/blob/evidence-1.15/docs/evidence/benchmarks-noise-1.15.0/ablation-METAL.csv) · [MoltenVK specialization timings](https://github.com/ljramones/DynamicGPU/blob/evidence-1.15/docs/evidence/benchmarks-noise-1.15.0/ablation-VULKAN.csv)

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
- The device buffer-fill control wrote 64 MiB in 307 µs on Metal (219 GB/s) and 106 µs on MoltenVK
  (633 GB/s). The MoltenVK figure exceeds the M4 Max’s DRAM bandwidth and likely includes cache effects.
  The 4096² Value noise kernel took about 0.43 ms on Metal.
