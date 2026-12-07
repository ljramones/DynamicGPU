# M4 Max LDR mip generation, 2026-12-07

Native Metal generated full Q24 mip chains from seeded RGBA8 sRGB images with alpha weighting and
clamped edges. BOX reached 56% of measured streaming-read bandwidth using the minimum traffic of the
implemented passes. KAISER reached 34–36% and missed the 50% target. Counting only the source and
the returned levels, the corresponding rates were 16% and 10%.

## Times

| Square side | Filter | Upload, host ms | Compute, GPU ms | Readback, host ms | DynamisTexture CPU, host ms |
|---:|---|---:|---:|---:|---:|
| 4096 | BOX | 4.3305 | 5.8038 | 11.8667 | 172.2180 |
| 4096 | KAISER | 4.5388 | 9.0238 | 11.9704 | 254.9537 |
| 8192 | BOX | 18.3330 | 23.1486 | 47.5046 | 599.0343 |
| 8192 | KAISER | 17.8003 | 38.5007 | 47.1080 | 1,053.3213 |

Each value is the median of five rounds after an untimed warm-up. Each timed round accumulated at
least 20 ms. For compute, the test batched complete chains into one command submission and divided
its GPU time by the batch size. The generator reused its plan, pipelines, output levels and scratch.
Upload measures allocation and copying the source into mapped shared memory. Readback measures
allocation and copying every Q24 level into the caller's arena. One-time generator setup is outside
these three measurements. The CPU column measures the complete released `MipGenerator.generate`
call with all 16 available processors. All four GPU chains matched their CPU chains byte for byte.

## Bandwidth denominator and traffic

The same locked invocation first streamed **1,073,741,824 bytes per dispatch** through a test kernel.
Each of 4,096 groups reads contiguous 16-byte vectors, reduces uint32 sums and writes one four-byte
checksum. The test filled the input and verified every checksum. The median was **2.3295 ms, or
460.931 GB/s**. The historical 256 MiB row-sum measurement was 507 GB/s on Metal and 494 GB/s on
MoltenVK. [DynamisGPU 1.14.1 measurements](../benchmarks-1.14.1.md)

| Side | Filter | Minimum pass traffic, GB/s | Share of stream | Source + returned levels, GB/s | Share of stream |
|---:|---|---:|---:|---:|---:|
| 4096 | BOX | 258.237 | 56.02% | 73.232 | 15.89% |
| 4096 | KAISER | 166.090 | 36.03% | 47.100 | 10.22% |
| 8192 | BOX | 258.981 | 56.19% | 73.443 | 15.93% |
| 8192 | KAISER | 155.713 | 33.78% | 44.157 | 9.58% |

The minimum pass count includes the RGBA8 input, the Q24 base write, one read of the preceding Q24
level per reduction, a write and a read of each 32-byte weighted horizontal intermediate, and the
reduced Q24 level write. This gives 1,498,764,560 bytes at 4096² and 5,995,058,448 at 8192².
Source plus returned levels gives 425,022,800 and 1,700,091,216 bytes. Both rates use the entire
unprofiled submission time. Repeated tap reads, table lookups, and the effect of cache hits on
physical DRAM traffic are outside the byte model.

## Where KAISER spends time

For these exact halvings, each BOX axis has two taps and each KAISER axis has twelve. Both perform
the same number of dispatches, use the same intermediate layout, and do signed 64-bit weighted
accumulations. KAISER reads and processes six times as many tap entries per output per axis.
In a separate profiled 8192² submission, the first horizontal pass took 5.05 ms for BOX and
9.74 ms for KAISER. The first vertical pass took 6.62 and 14.36 ms respectively. Those are individual
dispatch durations. The timing table uses submission timestamps. These colour workloads have
coverage disabled and execute no normal square roots.

A test-only RGBA8 base specialization read all channels from one word and replaced the linear-alpha
division with its exact integer multiply and carry. The matched 4096² stage took **0.958 ms** versus
**1.987 ms** for generic conversion, with identical output. The four full-chain measurements above
use the production generic conversion. The largest measured KAISER cost was its vertical filter.

## Reproduction

The benchmark uses the digest-pinned DynamisTexture 0.2.1 bundle and native Metal on the M4 Max.

```sh
python3 scripts/with-benchmark-lock.py -- mvn -pl dynamis-gpu-texture -am \
  -Pmetal-native,metal-hardware -Dtexture.benchmark=true \
  -Dtest=MetalMipBenchmarkTest -Dsurefire.failIfNoSpecifiedTests=false test
```

Inputs use `SplittableRandom(42)` and full-range RGBA bytes. The test prints the five samples for
each median, the stream denominator, the first three profiled dispatches and both byte counts.
Rebuild the test probes with `sh dynamis-gpu-texture/scripts/build-test-kernels.sh` after editing
their Slang or the included production math.
