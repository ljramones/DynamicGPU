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
A separate Vulkan readback checked every staged byte for heap and direct buffer views with nonzero source offsets, including an aligned arena suballocation. The timings cover warm, blocking uploads on this device. [Raw samples](evidence/meshforge-upload/samples.csv)

## Native Metal, Vulkan and standalone activation

The December 3 cross-backend run covered nine MeshForge fixtures. For each fixture the CPU endpoint is a ready host payload. The native Metal and Vulkan endpoints include completed private-buffer uploads. Both consume the same adapter's borrowed or snapshotted plan. Each source/ownership/backend configuration ran in two fresh JVMs, with 30 timed samples per fork for geometry cache hits and nine for forced OBJ rebuilds. Packed lengths and SHA-256 hashes matched in all 3,510 samples. [Median and p95 by stage](evidence/meshforge-upload/m4max-backends-summary.csv) · [Raw samples](evidence/meshforge-upload/m4max-backends.csv.gz)

On RevitHouse (24.82 MB), median cache-hit activation took 4.259 ms for a CPU payload, 5.661 ms for Vulkan and 6.150 ms for native Metal with borrowed input. The initial Metal implementation is recorded at `6007c09`. The updated executor retains its staging allocations. This reduced its upload stage on this mesh from 3.227 ms to 1.819 ms. Its private destination crosses the 16 MiB dedicated-allocation threshold. [Before staging reuse](evidence/meshforge-upload/m4max-before-staging-reuse.csv.gz) · [Threshold probe](evidence/meshforge-upload/MetalAllocationProbe.java) · [Allocation counters](evidence/meshforge-upload/m4max-metal-allocations.csv)

### Destination reuse control

The allocation-only control ran the same Metal uploader with fresh or reusable private destinations, interleaved with Vulkan on a prepared plan. RevitHouse measured 1.225 ms on Metal with a new destination, 0.769 ms with a reusable destination and 0.838 ms on Vulkan (median of 120 uploads per configuration). The control waits for release before reusing the destinations. [Probe source](evidence/meshforge-upload/MetalDestinationControl.java) · [Control samples](evidence/meshforge-upload/m4max-metal-destination-control.csv.gz)

With JDK 25 and native Metal and Vulkan available, set `fixtures` to MeshForge's `fixtures/baseline` directory. Set `VULKAN_SDK` and `VK_DRIVER_FILES` to the macOS SDK and its MoltenVK manifest. Run these commands in the DynamisGPU checkout. The matrix runner reads the benchmark class path from Surefire and checks every fixture's payload hash.

```sh
mvn -pl dynamis-gpu-bench -am -Pmetal-native test
python3 scripts/with-benchmark-lock.py -- python3 scripts/benchmark-meshforge-backends.py "$fixtures" /tmp/backend-samples.csv.gz
```

For the destination control, use the class path from the benchmark module's Surefire report and launch the supplied Java source with the same JVM options. Run once in the order shown and once in reverse fixture order. The control starts native Metal and Vulkan in the same process.

```sh
python3 scripts/with-benchmark-lock.py -- java -Xms1g -Xmx2g --enable-preview \
  --enable-native-access=ALL-UNNAMED --add-modules jdk.incubator.vector -cp "$cp_gpu" \
  docs/evidence/meshforge-upload/MetalDestinationControl.java \
  "$fixtures/lucy.obj" "$fixtures/xyzrgb_dragon.obj" "$fixtures/RevitHouse.obj"
```

The Vulkan ingestion runs completed for all three supported modes and all three of their fixtures. The repeated, batched and scheduling suites produced 40 scenario results. The optional meshlet rendering smoke test reported no `VK_EXT_mesh_shader` on this MoltenVK device. Its entry points now live in `dynamis-gpu-bench`. [Vulkan ingestion and scheduling measurements](evidence/meshforge-upload/m4max-vulkan-scenarios.txt)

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
[Comparison harness](evidence/meshforge-upload/UploadComparison.java)

```sh
python3 scripts/with-benchmark-lock.py -- java -Xms1g -Xmx1g --enable-preview \
  --enable-native-access=ALL-UNNAMED --add-modules jdk.incubator.vector \
  -cp "$cp_gpu" "$probe" "$variant" "$fixtures/lucy.obj" "$fixtures/RevitHouse.obj"
```
