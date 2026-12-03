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
