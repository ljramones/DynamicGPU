# Integer mip and quantization conformance, 2026-12-07

The reference was DynamisTexture 0.2.1 from its digest-verified release bundle. Each run verified the
SHA-256 of the v0.2.0 corpus manifest and of every prepared PNG before decoding. The inputs were twelve
2048×2048 images. [Manifest, licenses and prepared-image digests](https://github.com/ljramones/DynamisTexture/blob/v0.2.0/tools/corpus/corpus.tsv)

| Corpus category | Images | Input interpretation |
|---|---:|---|
| Albedo | 4 | sRGB colour |
| Cutout | 2 | sRGB colour, alpha weighting and coverage at 0.5 |
| Smooth alpha | 2 | sRGB colour with alpha weighting |
| Normal | 2 | Linear tangent-space normals, renormalized at every level |
| Data | 2 | Linear independent channels |

Each image ran with BOX and KAISER and clamped edges. Every chain included the base and all reductions
through 1×1. The test compared the source-sized Q24 result and each subsequent Q24 level, then eight
packed outputs per level: linear and sRGB RGBA8, both RGBA8 binary-alpha transfers at 0.5, and linear
R8, RG8, R8_SNORM and RG8_SNORM. It checked dimensions, format, transfer, stride and every byte.
Counts below include all nine representations.

| Local driver | Images | Chains | Mip levels | Level comparisons | Bytes compared | Mismatches |
|---|---:|---:|---:|---:|---:|---:|
| Native Metal, M4 Max | 12 | 24 | 288 | 2,592 | 5,100,273,360 | 0 |
| MoltenVK, M4 Max | 12 | 24 | 288 | 2,592 | 5,100,273,360 | 0 |
| Mesa lavapipe, Linux arm64, LLVM 20.1.2 | 12 | 24 | 288 | 2,592 | 5,100,273,360 | 0 |

To reproduce, run the texture module's Metal or Vulkan hardware profile with
`-Dtest=MetalMipTest#corpus` or `-Dtest=VulkanMipTest#corpus`,
`-Dsurefire.failIfNoSpecifiedTests=false`, `-Dtexture.corpus=/path/to/prepared/pngs` and
`-Dtexture.corpus.manifest=/path/to/v0.2.0/corpus.tsv`. The files for this run were in
`/private/tmp/dynamis-bc7-linux/corpus`. CI runs the seeded shape, conversion, coverage, quantization,
root-boundary, guarded-buffer and refusal cases without downloading the corpus.
