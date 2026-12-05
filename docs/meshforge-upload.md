# MeshForge vertex and index upload

A cache hit in MeshForge 1.1.0 returns packed geometry in read-only heap buffers.
The 1.15.0 benchmark adapter made a full heap copy to own the plan. The Vulkan executor
copied that plan into a reusable direct buffer, then into the mapped staging allocation.
The optional connector can borrow the payload. Vulkan now copies either heap or direct
input straight into staging. Applications that need an owned plan can retain the snapshot.

## Apple M4 Max, MoltenVK via Vulkan SDK 1.4.341.0

Median wall-clock milliseconds per indexed mesh. Upload runs through fence completion on
the blocking `OPTIMIZED` executor. Each total is the median of paired preparation and
upload times. Asset import, cache reads, resource validation and release are outside the timer.

| Packed mesh | Connector | Prepare (ms) | Upload (ms) | Total (ms) |
| --- | --- | ---: | ---: | ---: |
| Lucy, 1,399,612 bytes | 1.15.0 baseline | 0.123 | 0.309 | 0.430 |
| Lucy | Snapshot | 0.123 | 0.283 | 0.417 |
| Lucy | Borrowed | 0.011 | 0.279 | 0.292 |
| RevitHouse, 24,820,308 bytes | 1.15.0 baseline | 0.541 | 1.329 | 1.949 |
| RevitHouse | Snapshot | 0.534 | 0.815 | 1.354 |
| RevitHouse | Borrowed | 0.010 | 0.787 | 0.805 |

Two fresh JVMs per variant ran 24 warmups and 40 measured uploads per fixture each, in
baseline, borrowed, snapshot, snapshot, borrowed, baseline order under the host benchmark lock.
Both fixtures had a 16-byte vertex stride and one draw. Lucy used 16-bit indices and RevitHouse
used 32-bit indices. All variants produced identical layout metadata and input
SHA-256 values. Each upload checked the resulting GPU buffer sizes, layout, index type and ranges.
A separate Vulkan readback checked every staged byte for heap and direct buffer views with nonzero source offsets, including an aligned arena suballocation. The timings cover warm, blocking uploads on this device. [Raw samples](https://github.com/ljramones/DynamicGPU/blob/evidence-1.15/docs/evidence/meshforge-upload/samples.csv)

## Native Metal, Vulkan and standalone activation

The December 3 cross-backend run covered nine MeshForge fixtures. For each fixture the CPU endpoint is a ready host payload. The native Metal and Vulkan endpoints include completed private-buffer uploads. Both consume the same adapter's borrowed or snapshotted plan. Each source/ownership/backend configuration ran in two fresh JVMs, with 30 timed samples per fork for geometry cache hits and nine for forced OBJ rebuilds. Packed lengths and SHA-256 hashes matched in all 3,510 samples. [Median and p95 by stage](https://github.com/ljramones/DynamicGPU/blob/evidence-1.15/docs/evidence/meshforge-upload/m4max-backends-summary.csv) · [Raw samples](https://github.com/ljramones/DynamicGPU/blob/evidence-1.15/docs/evidence/meshforge-upload/m4max-backends.csv.gz)

With both optimizations enabled, median RevitHouse cache-hit activation took 4.884 ms on CPU, 5.731 ms on Vulkan and 5.728 ms on Metal. The borrowed upload stages took 1.374 ms on Vulkan and 1.370 ms on Metal. The matrix covers nine meshes and 3,510 samples. [Production stage medians and p95](https://github.com/ljramones/DynamicGPU/blob/evidence-1.15/docs/evidence/meshforge-upload/m4max-retired-backends-summary.csv) · [Production raw samples](https://github.com/ljramones/DynamicGPU/blob/evidence-1.15/docs/evidence/meshforge-upload/m4max-retired-backends.csv.gz)

### Destination reuse on Metal

The Vulkan executor keeps a timed-out upload pending. Collect it again, drain it, or retry closing
the executor after the fence signals. Leased destination buffers can outlive the executor. Keep
the Vulkan device alive until the last mesh closes. Closing a leased mesh waits for device work to
finish before recycling or destroying its buffers. Applications sharing raw Vulkan queues must
externally synchronize their queue submissions with this device-idle operation.

The Metal executor retains shared staging and can reuse a dedicated private destination after its mesh resource is closed. A live mesh keeps its own destination until its owner releases it after the last draw completes. The default policy retains one vertex buffer and one index buffer of up to 64 MiB each. A smaller upload can use the leading range of a larger retired buffer. Set the constructor's per-stream limit to zero to disable destination retention. Closing the executor releases its idle buffers. Live meshes can outlast the executor.

For the direct comparison, the benchmark prepared the same bytes once and interleaved three configurations on the M4 Max. Each median covers 120 completed uploads across two JVMs. The last column counts fresh native Metal block allocations in the two Metal configurations.

| Mesh | Metal, retention disabled (ms) | Metal, default (ms) | Vulkan (ms) | Metal allocations, disabled → default |
|---|---:|---:|---:|---:|
| Lucy | 0.194 | 0.196 | 0.235 | 0 → 0 |
| Dragon | 0.268 | 0.270 | 0.320 | 0 → 0 |
| RevitHouse | 1.302 | 0.833 | 0.906 | 120 → 0 |

The smaller meshes fit in the normal Metal allocator pool. RevitHouse's 19.9 MB vertex buffer exceeds its 16 MiB threshold. Hardware tests verified separate contents for simultaneous live meshes, reuse for a smaller mesh, and release after executor shutdown. [Production benchmark](https://github.com/ljramones/DynamicGPU/blob/evidence-1.15/docs/evidence/meshforge-upload/MetalDestinationControl.java) · [Raw measurements](https://github.com/ljramones/DynamicGPU/blob/evidence-1.15/docs/evidence/meshforge-upload/m4max-production-destinations.csv.gz) · [Original allocation experiment](https://github.com/ljramones/DynamicGPU/blob/ee1e458/docs/meshforge-upload.md#destination-reuse-control)

### MGI and direct packing on the M4 Max

The current matrix times two paths on CPU, Metal and Vulkan. The `mgi` rows start at the first read of a cooked file. The `pack` rows start at OBJ import and include direct realtime-fast packing. Both paths end at the completed upload on GPU. Cooking the distributable MGI happens before the measurement. The historical cache-hit and cache-rebuild figures above used the retired sidecar loader.

Median elapsed milliseconds on the M4 Max under the shared benchmark lock, across two JVM forks per configuration. CPU ends when the packed bytes are ready. Metal and MoltenVK include the borrowed-plan upload through completion. The 3,510 measured samples also covered snapshot uploads. The payload byte counts and hashes agreed on each of the nine meshes.

| Fixture | MGI CPU | MGI Metal | MGI Vulkan | OBJ CPU | OBJ Metal | OBJ Vulkan |
|---|---:|---:|---:|---:|---:|---:|
| RevitHouse | 5.107 | 6.867 | 6.653 | 145.088 | 149.109 | 158.107 |
| beast | 0.426 | 0.799 | 0.729 | 17.093 | 18.669 | 18.198 |
| cow | 0.112 | 0.399 | 0.323 | 1.061 | 1.644 | 1.518 |
| lucy | 0.351 | 0.644 | 0.612 | 14.917 | 14.655 | 14.783 |
| nefertiti | 0.340 | 0.605 | 0.631 | 13.557 | 12.715 | 12.861 |
| stanford-bunny | 0.262 | 0.508 | 0.520 | 9.279 | 8.775 | 8.870 |
| suzanne | 0.028 | 0.206 | 0.215 | 0.307 | 0.647 | 0.596 |
| teapot | 0.053 | 0.245 | 0.239 | 0.994 | 1.301 | 1.288 |
| xyzrgb_dragon | 1.111 | 1.572 | 1.554 | 31.843 | 35.110 | 35.633 |

Set `fixtures` to the MeshForge baseline OBJ directory and `cooked` to an output directory. With the published AssetPipeline 1.1.0-alpha.1 CLI and its runtime dependencies on `cooker_cp`, prepare one matching MGI per OBJ. The runner checks the vertex and index payload hash across all paths. Set `VULKAN_SDK` and `VK_DRIVER_FILES` for MoltenVK. The Python runner takes the shared benchmark lock.

```sh
for obj in "$fixtures"/*.obj; do
  name=$(basename "$obj" .obj)
  java --enable-preview --add-modules jdk.incubator.vector -cp "$cooker_cp" \
    org.dynamisengine.assetpipeline.cli.MeshCookCli --assetId "$name" --source "$obj" \
    --outDir "$cooked" --manifest "$cooked/manifest.json" --profile fast
done
mvn -pl dynamis-gpu-bench -am -Pmetal-native test
python3 scripts/benchmark-meshforge-backends.py "$fixtures" /tmp/backend-samples.csv.gz --cooked "$cooked"
```

For the destination control, use the class path from the benchmark module's Surefire report and launch the supplied Java source with the same JVM options. Run once in the order shown and once in reverse fixture order. The control starts native Metal and Vulkan in the same process.

```sh
python3 scripts/with-benchmark-lock.py -- java -Xms1g -Xmx2g --enable-preview \
  --enable-native-access=ALL-UNNAMED --add-modules jdk.incubator.vector -cp "$cp_gpu" \
  docs/evidence/meshforge-upload/MetalDestinationControl.java \
  "$fixtures/lucy.obj" "$fixtures/xyzrgb_dragon.obj" "$fixtures/RevitHouse.obj"
```

The Vulkan ingestion runs completed for all three supported modes and all three of their fixtures. The repeated, batched and scheduling suites produced 40 scenario results. The optional meshlet rendering smoke test reported no `VK_EXT_mesh_shader` on this MoltenVK device. Its entry points now live in `dynamis-gpu-bench`. [Vulkan ingestion and scheduling measurements](https://github.com/ljramones/DynamicGPU/blob/evidence-1.15/docs/evidence/meshforge-upload/m4max-vulkan-scenarios.txt)

## Reproduce

Use JDK 25, the MeshForge `fixtures/baseline` directory, and a working Vulkan driver.
For the baseline, build DynamisGPU at `b9d8ace` (the measured adapter and executor match
`v1.15.0`). For the other variants, build the feature branch. In each checkout run
`mvn -pl dynamis-gpu-bench -am clean test` with the locally installed dependencies.
Extract the runtime class path from the resulting benchmark module's Surefire report.

```sh
cp_gpu=$(python3 - <<'PYTHON'
from pathlib import Path
from xml.etree import ElementTree
reports = Path("dynamis-gpu-bench/target/surefire-reports")
suite = ElementTree.parse(next(reports.glob("TEST-*.xml")))
print(suite.find(".//property[@name='java.class.path']").get("value"))
PYTHON
)
```

Set `probe` to the supplied Java source, `fixtures` to the MeshForge fixtures directory,
and `variant` to `baseline`, `snapshot`, or `borrowed` for the corresponding checkout.
On macOS set `VULKAN_SDK` and `VK_DRIVER_FILES` to the SDK and its MoltenVK ICD manifest.
[Comparison harness](https://github.com/ljramones/DynamicGPU/blob/evidence-1.15/docs/evidence/meshforge-upload/UploadComparison.java)

```sh
python3 scripts/with-benchmark-lock.py -- java -Xms1g -Xmx1g --enable-preview \
  --enable-native-access=ALL-UNNAMED --add-modules jdk.incubator.vector \
  -cp "$cp_gpu" "$probe" "$variant" "$fixtures/lucy.obj" "$fixtures/RevitHouse.obj"
```
