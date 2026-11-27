# Paged KV copy-on-write lifetime

This independent branch is based on Step 8 commit `0d7c7f5`. The moving decode harness prompted a source review of `PagedKvCache.reserve`. When a child appends to a shared, partially filled page, the method creates source and destination slice handles for both K and V in every layer. The encoder holds the backing storage independently. The old method left the four slice handles per layer open, keeping both K/V pools alive after the cache closed on a still-open device.

The production change in `1be961f` closes the temporary views as soon as the encoder records both copies. The independent qualification commit is `f379e1e`. Both are included in `kv-cow-lifetime.patch`, in `git am` order from `0d7c7f5`. The timed Step 9 harness uses its original source revision.

## Reproduction

`PagedKvCacheTest.copyOnWriteReleasesThePoolsWhenTheRecordedCopiesComplete` opens a mock device, creates a two-layer cache and writes a different 32-bit pattern into each of four pools. A child forks a one-token sequence and appends on the shared partial page. The test checks that the child gets a distinct physical page, closes both sequences and the cache before submission, downloads and verifies every copied word, and reads the driver's release count before closing the device. The four pools hold 1,024 bytes in total. Four 128-byte pages are copied.

The identical test at the production-fix commit ran against both the parent and corrected cache implementations. `baseline.log` records one executed test and the expected failure, with zero of four buffers released. `fixed.log` records one executed test passing, including the four-of-four release assertion. `fixed-confirm.log` repeats the passing mock test at the qualification commit, which also asserts that the encoder still retains all four labelled pools before it submits.

The logs came from JUnit Platform using JDK 25, compiling the affected classes against the cached reactor test classpath. The standard reactor entry point for the mock test is:

```sh
mvn -o -B -pl dynamis-gpu-primitives -am -Dtest=PagedKvCacheTest -Dsurefire.failIfNoSpecifiedTests=false test
```

## Native qualification

The same fork/copy/readback fixture runs in `MetalAttentionTest#pagedCopyOnWriteReleasesPools` and `VulkanAttentionTest#pagedCopyOnWriteReleasesPools`. It checks all four live pool labels after cache close and before submit, verifies 512 copied bytes after execution, and checks that the open device's labelled allocation map returns to its starting value. The Vulkan method is executed independently on MoltenVK and lavapipe. The Step 9 runner adds the three serial stages when a clean detached checkout and its pinned SHA are supplied as `lifetime` and `lifetime.ready` in the run directory. The manifest records their source revisions and driver-specific commands.

The three device runs each executed the focused test once with zero skips and returned success. The native Metal and MoltenVK runs identified the Apple M4 Max. The lavapipe run identified llvmpipe with LLVM 20.1.2. [Checked commands, logs and device identifiers](hardware.csv)
