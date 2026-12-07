# DynamisTexture GPU connector

`dynamis-gpu-texture` decodes one BC7 UNORM or BC7 sRGB level to RGBA8. The reference is
`BlockDecoder.decode` from DynamisTexture 0.2.0. The contract is fixed order and exact bytes.
The kernel interpolates stored component codes with 32-bit integer arithmetic. A reserved block
decodes to transparent black. [BC7 format specification](https://registry.khronos.org/DataFormat/specs/1.3/dataformat.1.3.html#BPTC)

## Using the decoder

Create a `GpuTexture` on the compute device's owner thread. The input is one level of 16-byte
blocks in KTX2 order, with x varying fastest. Each block covers 4×4 texels. Partial right and
bottom blocks occupy the full 16 input bytes.

- `decode(format, blocks, width, height)` accepts a `MemorySegment` of exactly the encoded size.
  It submits the decode, waits, and returns a tightly packed DynamisTexture `Image`. Each texel
  holds four bytes in RGBA order. The format determines the image's linear or sRGB label.
- `encodeDecode(encoder, format, blocks, width, height, out, outOffset, rowStride)` records into a
  caller's encoder. Bind one storage buffer or view at the start of the compressed level and a
  separate writable output. Offset and row stride are in RGBA texels. The kernel dispatches 8×8
  threads per group, writes one in-bounds texel per thread, and preserves row padding and margins.
  Keep the decoder and buffers alive through submission.

The conformance suite runs both formats on the four versioned DDS inputs, 100,000 seed-42
blocks checked for all eight modes and the reserved prefix, and 1×1, 5×3 and 13×7 levels.
Each device run compares the entire padded allocation with the CPU bytes and sentinel guards.
The tight-image checks also compare dimensions, stride, pixel format and colour space.
[Fixture paths and digests](../dynamis-gpu-texture/src/test/resources/bc7/README.md)

## Ground check for GPU-1 and GPU-2

The following observations use DynamisGPU main at `67b190e`.

| Topic | Finding |
|---|---|
| Connector | The noise connector still uses `KernelLibrary`, reflected parameter blocks, device pipelines and separate encode and readback entry points. |
| Build wiring | The general kernel module is now `dynamis-gpu-kernels`. An adapter owns its Slang list, SPIR-V, MSL and manifest. Register it in the root reactor, full shader build, reproducibility test, dependency guard and CI. |
| Bindings | Compute dispatch binds buffers by slot. `ImageDescriptor` describes one mip and one layer. BC7 needs two storage slots and a 16-byte parameter block. |
| Accuracy | `api.compute.kit.AccuracyContract` carries order, bound and reference. `GpuTexture.BC7_CONTRACT` names `BlockDecoder.decode` with `Order.FIXED` and `Bound.exact()`. |
| Capabilities | `INT64` is a data type. `ATOMIC_INT64` is a separate feature. BC7 requires only `INT32`. GPU-2's Q24 arithmetic will require `INT64`. |
| CI lanes | Linux runs lavapipe. The self-hosted M4 Max runs native Metal and MoltenVK. Each has fidelity and validation coverage. CI runs on main pushes and PRs, with Apple hardware restricted to same-repository PRs and pushes. |
| Tests | Hardware subclasses select a provider through `compute.metal.required` or `compute.vulkan.required`. The mock implements only `vector_add`. The texture suite compares against the released CPU library on each real driver. |
| Benchmarks | Use the machine-wide benchmark lock and submission GPU timestamps. The measurement convention is a warm-up and five rounds of at least 20 ms, reported by median. The brief's `GemmF16Conformance.decodeBandwidth` is absent from this reactor. The historical M4 Max streaming-read measurement remains in the [1.14.1 report](benchmarks-1.14.1.md). |

### INT64 conformance

`CapabilityTierConformance.int64ArithmeticWraps` checks the wrapped 64-bit multiply, add, shift
and XOR results. The hardware suite logs below each contain `tier INT64: ran int64_arith` and
passed the element checks. [Baseline main CI, including fidelity and validation](https://github.com/ljramones/DynamicGPU/actions/runs/47685224824)

| Driver | Reported data type | Fidelity | Validation |
|---|---|---|---|
| Native Metal, Apple M4 Max | INT64 | Passed | Passed |
| MoltenVK, Apple M4 Max | INT64 | Passed | Passed |
| Mesa lavapipe, Linux | INT64 | Passed | Passed |

The CPU specification for the next chunk defines Q24 level storage, the order of filtering and
rounding, integer normalization, coverage and quantization. [DynamisTexture v0.2.0 mip arithmetic](https://github.com/ljramones/DynamisTexture/blob/v0.2.0/docs/mip-arithmetic.md)
