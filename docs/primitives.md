# General compute kernels

The `dynamis-gpu-kernels` module provides elementwise arithmetic, reductions, scans, gather, scatter and type conversion for Metal and Vulkan. NNJava maintains the neural-network primitives and their hardware benchmarks. [NNJava primitive reference](https://github.com/ljramones/NNJava/blob/main/docs/primitives.md)

### `Logic` and `Cast`

Both work on the bits in integer arithmetic, so every result is bit for bit its Java reference on every device,
subnormals included (devices flush subnormals in float arithmetic, not in integer).
- **Masks:** uint32 words, 1 or 0; an input mask is true when nonzero. A BOOL tensor on the GPU is a word per element.
- **`Logic`:**
  - `compare` (EQUAL, NOT_EQUAL, LESS, LESS_EQUAL, GREATER, GREATER_EQUAL) on FP32 or INT32 words gives a mask. FP32
    follows Java: NaN is unequal to everything, -0 equals +0.
  - `logical` (AND, OR, XOR) and `not` combine masks; `classify` gives IS_FINITE, IS_NAN or IS_INF masks of FP32.
  - `integer` does int32 ADD, SUB, MUL, MIN and MAX, wrapping as Java's int.
  - `select(mask, a, b)` picks 32-bit words of any type, so a NaN in the unselected input never reaches the output.
  - Inputs broadcast as `Elementwise`'s do.
- **`Cast`:** FP32, FP16, BF16, INT32 and BOOL, every pair.
  - FP32 to FP16 and BF16 round to nearest even; FP16 and BF16 widen exactly; FP32 to INT32 is Java's `(int)`
    (toward zero, saturating, NaN to 0); INT32 to FP32 rounds to nearest even.
  - Other pairs go through FP32 (one rounding between FP16 and BF16; INT32 to FP16 rounds twice, as
    `Float.floatToFloat16((float) i)`).
  - 16-bit elements are two to a word, little-endian. A 16-bit output must be contiguous; it is written a word per
    thread, keeping a half outside the view.

### `Reduce` along any axis

- **`axis` and `argmaxAxis`:** reduce along any dimension by moving it last in the view (no copy), with the same fixed
  tree as `rows`, so the result is bit for bit `Reduce.reference` on that view.
- **`MEAN`:** that sum divided by the row length (within 2.5 ULP of the correctly rounded quotient on Vulkan,
  correctly rounded on Metal). `Scan` refuses it.
- **`maxBackward`:** routes each row's gradient to the index `argmaxAxis` chose (the first largest, the first NaN)
  and writes +0 elsewhere.

### `Gather`

- **`gather`:** `y[.., j, ..] = x[.., indices[j], ..]` along any dimension, 32-bit elements copied exactly, indices
  (uint32) on the GPU.
- **`scatterAdd`:** its gradient: `dx[.., k, ..] (+)= sum of dy[.., j, ..] over indices[j] == k`, the rows of a
  repeated index added in increasing j.
  - **How:** integer-atomic counts of each index (exact in any order), then one group per row k that walks the
    indices in chunks of 256, lists its matches with a fixed scan, and adds them in order. It stops once it has seen
    all of k's matches; a k no index names only writes zeros.
  - **Result:** bit for bit `Gather.referenceScatterAdd` on every device. The embedding's backward pass is
    `scatterAdd` along the table's rows.
- **Errors:** an index out of range fails the submission with `KERNEL_ERROR`.

## GPU noise (`dynamis-gpu-noise`)

`GpuNoise` (module `org.dynamisengine.gpu.noise`) fills grids of FastNoiseLite noise on the GPU. It runs FastNoiseLite
Nouveau's Slang port of the `FastNoiseLite` facade, and supports every 2D and 3D mode of the facade:
- **Noise:** OpenSimplex2, OpenSimplex2S, Perlin, Value, ValueCubic and Cellular (four distance functions, seven
  return types, jitter).
- **Fractals:** FBm, Ridged, PingPong, Billow and HybridMulti, with weighted strength.
- **3D rotations.**
- **Domain warp:** single, progressive and independent warps, for every warp type.

It is the only module that depends on `com.cognitivedynamics:fastnoiselitenouveau` (1.3.0). The library's own docs describe the shader: `docs/SHADERS.md` in fastnoiselitenouveau.

```java
FastNoiseLite noise = new FastNoiseLite(1337);
noise.SetFractalType(FastNoiseLite.FractalType.FBm);
try (GpuDevice device = new MetalProvider().adapters().getFirst().open();
     GpuNoise gpu = GpuNoise.create(device, noise)) {              // snapshots the facade's settings
    var grid = new GpuNoise.Grid2D(1024, 1024, 0f, 0f, 1f, 1f);     // width, height, origin, step
    float[] heights = gpu.fill2D(grid);                             // run, wait, read back

    GpuBuffer field = device.allocate(new BufferDescriptor(4 * grid.count(),
            EnumSet.of(BufferUsage.STORAGE), Placement.PRIVATE));
    try (var encoder = device.encoder()) {                          // or keep the result on the GPU
        gpu.encode2D(encoder, grid, field, 0);
        device.queue().submit(encoder).await(Duration.ofSeconds(10));
    }
}
```

- **Grid kernels**
  - `noise_grid_2d` and `noise_grid_3d` (`encode2D`, `encode3D`);
  - `noise_warp_grid_2d` and the new `noise_warp_grid_3d` use separate warp and sampling settings.
    Create either with `GpuNoise.createWarped(device, warpFacade, noiseFacade)`. Call `encode3D` to write a warped
    volume directly into a device buffer, or `fill3D` to read it into a Java array. The warp and the sampled field
    each use their own 3D rotation. The 3D warped fill is in development after 1.15.0.
- **Grid points:** point `(x, y[, z])` is at `origin + float(index) * step` per axis, computed in float. Outputs are
  FP32: 2D grids are row-major; 3D grids have x fastest, then y, then z.
- **Convenience fills:** `fill2D`/`fill3D` encode into a shared buffer that the instance reuses, wait, and copy out
  through a mapping.
- Plain fills pack the facade's 16 settings words (`NoiseShaders.settingsWords`) followed by grid dimensions,
  offset, origins and steps. Both warped blocks use 124 bytes. The 3D warp packs
  13 sampling words, 9 warp words including rotation, and 9 grid words. The dispatch supplies the exact depth.
- **Dispatch:** groups of 64 threads, `(ceil(width / 64), height, depth)` groups. The kernels guard the last partial
  group.
- **Specialization:** each instance compiles its pipeline on first use, with the noise type and fractal type (and the
  warp's mode and type) as specialization constants. This is up to 1.24 times faster than one generic kernel on
  Metal and up to 1.43 times faster on MoltenVK (see the
  [benchmarks](benchmarks-noise.md#specialized-against-generic-kernels)).
- **Limits** (checked on the host):
  - each grid dimension is at most `2^24`, so every index is an exact float;
  - `offset + count` fits 32-bit indices;
  - the group counts fit the device;
  - `2 |coordinate| frequency lacunarity^(octaves - 1) < 2^30`, because the GPU's lattice cells are 32-bit ints.
- **The mock backend** runs only its `vector_add` kernel, as for every primitive. `MockGpuNoiseTest` covers the
  argument checks and the refusal of the pipeline. The kernels run in `MetalGpuNoiseTest` and `VulkanGpuNoiseTest`.

### Analytic value and gradients

A plain `GpuNoise` computes the field and its derivative at the same world position in one dispatch. Use this for terrain slopes that should agree at a point sampled at different levels of detail. All six noise sources, all five noise fractals, cellular settings and 3D rotations follow the Java `NoiseDerivatives` conventions. For a warped or previously modified scalar grid, `GpuGridDerivatives` computes slopes from adjacent samples.

```java
var tile = new GpuNoise.Grid2D(257, 257, -32, -32, 0.25f, 0.25f);
try (var gpu = GpuNoise.create(device, noise)) {
    float[] samples = gpu.fillWithGradient2D(tile);
    int index = 3 * (y * tile.width() + x);
    float height = samples[index], dx = samples[index + 1], dy = samples[index + 2];
    gpu.encodeWithGradient2D(encoder, tile, outputBuffer, floatOffset);
}
```

`fillWithGradient3D` and `encodeWithGradient3D` write four floats per point in the order value, dx, dy, dz. Both grid types write x fastest. Readback overloads accept a reusable array and an offset in floats. On a prepared `GpuWorldNoise` window, `fillWithGradient(seed)` and `encodeWithGradient(encoder, seed, buffer, floatOffset)` reuse the window’s double-coordinate lattice table. An overlap between separately prepared windows has the same derivatives at shared global indices.

Derivatives include frequency, skew or rotation, octave scaling, and changes to amplitude from fractal weighting. At a cellular tie, absolute-value crease or ping-pong fold the shader follows the branch selected by the Java analytic sampler. Ordinary grids transform coordinates in FP32, so rounding near a branch boundary can select a different one-sided slope. Prepared windows select their lattice cells in Java double precision. On an M4 Max, the native Metal and MoltenVK suites each compared 137,808 value and derivative components against Java, with a largest absolute difference of 7.63e-6 on the tested grids. [Analytic and sampled-gradient benchmarks](benchmarks-noise.md#analytic-value-and-gradients)

### Large-world terrain grids

`GpuWorldNoise` prepares a 2D tile or 3D volume from double-precision coordinates. Use it when terrain features must survive far from the origin or independently generated chunks must share samples along their boundary. Java prepares the lattice geometry once. Each GPU dispatch evaluates the configured field at those cells with a caller-selected seed. This API is on the development branch after DynamisGPU 1.15.0.

```java
import org.dynamisengine.gpu.noise.GpuWorldNoise;
import org.dynamisengine.gpu.noise.GpuWorldNoise.Axis;

var noise = new FastNoiseLite(1337);
noise.SetNoiseType(FastNoiseLite.NoiseType.Perlin);
var y = new Axis(-1.0e12, -0.25, 0);
try (var west = GpuWorldNoise.prepare2D(device, noise, 257, 257, new Axis(1.0e12, 0.25, 0), y);
     var east = GpuWorldNoise.prepare2D(device, noise, 257, 257, new Axis(1.0e12, 0.25, 256), y)) {
    float[] a = west.fill();
    float[] b = east.fill();              // a[row * 257 + 256] equals b[row * 257]
    west.fill(42, a, 0);                  // reuse the window and destination with another seed
}
```

Each axis evaluates `origin + (double)(first + localIndex) * step`. Adjacent windows use the same origin and step and choose signed 64-bit first indices. This gives both windows the same arithmetic for every shared point, including non-binary and negative steps. The limits are Java double precision, valid signed 64-bit sample indices and signed 64-bit lattice cells at each octave. Beyond the precision of a double, adjacent inputs can coincide even on the CPU.

`prepare3D(device, noise, width, height, depth, x, y, z)` accepts three axes. `encode(encoder, seed, out, offset)` writes x-fastest FP32 values starting at a float-element offset. The result can feed a gradient or normal pass on the same encoder. Keep the window open until submission completes. `fill(seed, dest, offset)` waits and copies to Java. Settings are captured when preparing the window.

| Coordinate storage | Bytes |
|---|---:|
| Independent axes (Perlin, Value, ValueCubic, Cellular in 2D or unrotated 3D) | 8 × sampled octaves × sum of axis lengths |
| Skewed or rotated grid with explicit octave coordinates | 8 × sampled octaves × dimensions × points |
| Skewed or rotated grid with exactly representable power-of-two octaves | 8 × dimensions × points |

`coordinateBytes()` reports the actual table size, excluding output. For growing power-of-two lacunarity the compact form shifts an integer cell and 31 exact fractional bits. If any coordinate needs more fractional bits, the window uses explicit octave tables. The device storage limit and Java's mapped-buffer size limit apply. Splitting a large grid into smaller windows with the same axis definitions preserves seams.

All six facade sources, the five noise fractals, 3D rotations and cellular modes use the Java 1.3.0 lattice convention. Java selects the cell before rounding its local offset to FP32. The shader hashes the cell's low word, as the Java generators do. The Metal and MoltenVK suites on the M4 Max matched all 25,819 direct Java comparisons bit for bit, including negative origins, wrapping hash words, half-cell ties and a 62-bit octave shift. Across the four benchmark grids, all 1,048,576 outputs on each backend matched Java’s parallel bulk fill bit for bit. The tests also checked every overlap of eight independently prepared subvolumes. Domain-warped grids, compiled graphs and 4D slices retain their existing coordinate APIs. [Setup, one-shot and reused-window timings](benchmarks-noise.md#large-world-terrain-grids)

### Animated 4D slices

A plain `GpuNoise` instance samples the four-dimensional field into one x-fastest FP32 volume. Pass the fourth coordinate in world units for each frame. The same pipeline and output buffer can serve the entire animation. This API is in development after DynamisGPU 1.15.0.

```java
var noise = new FastNoiseLite(1337);
noise.SetNoiseType(FastNoiseLite.NoiseType.Perlin);
var grid = GpuNoise.Grid3D.cube(128, -64, -64, -64);
try (var gpu = GpuNoise.create(device, noise); var encoder = device.encoder()) {
    float[] frame = gpu.fill4D(grid, 0.0f);
    gpu.fill4D(grid, 0.25f, frame, 0);                // reuse a Java array
    gpu.encode4D(encoder, grid, 0.5f, density, 0);    // record a fill into a storage buffer
    try (var done = device.queue().submit(encoder)) {
        if (!done.await(Duration.ofMinutes(1))) throw new IllegalStateException("GPU frame timed out");
    }
}
```

Volume element `(z * height + y) * width + x` samples `(originX + x * stepX, originY + y * stepY, originZ + z * stepZ, w)`. Both offsets count floats. `encode4D` can feed a subsequent `GpuGridDerivatives` dispatch on the same encoder. The `noise_slice_4d` kernel takes one writable storage buffer and 108 bytes of parameters.

Perlin, Value, ValueCubic and Cellular use their four-dimensional lattices. OpenSimplex2 and OpenSimplex2S share the Java 4D simplex field. All five noise fractals, cellular distance functions and cellular return types follow the Java facade. The two domain-warp fractal enum values select single-octave sampling, as in Java. Warp composition via `createWarped` and compiled node graphs support 2D and 3D grids.

Java `fillGrid4D` keeps world coordinates in double. The GPU evaluates coordinates, simplex skew and octave scaling in FP32. On M4 Max, all 48 source/fractal combinations on a 67 × 3 × 2 volume at `w = -2.375` agreed with Java within 1.52e-6 on both native Metal and MoltenVK. A separate sweep over every cellular distance and return mode with zero and nonzero jitter matched Java exactly, including half-cell ties. These measurements apply to the tested coordinates. Large coordinates lose fractional precision, and a rounded coordinate near a cellular boundary can select a different cell. The host checks all four axes against the 32-bit lattice limit, including the simplex skew and highest octave. [4D slice timings](benchmarks-noise.md#animated-4d-slices)

### Compiled noise graphs

`GpuNoiseGraph.compile(device, root)` takes a FastNoiseLite Nouveau 1.3.0 `NoiseNode` from the ordinary fluent graph API. The bridge builds and uploads the program once. Each call supplies its own seed, shape and world coordinates. Each GPU thread evaluates one point. Shared node instances run once at that point, and the result is a scalar FP32 grid with X varying fastest. This API is in development after DynamisGPU 1.15.0.

| Graph nodes | Supported operations |
|---|---|
| Sources | Constant, Perlin, Value, ValueCubic, Cellular, OpenSimplex2 and OpenSimplex2S with their 3D rotations |
| Configured facade | `fastNoiseLite(settings)` with its configured sampling fractal, cellular settings and rotation. The call's evaluation seed overrides the stored seed. |
| Arithmetic | Add, subtract, multiply, min, max, absolute value, invert, clamp and three-input blend. Blend uses the control value directly and supports extrapolation. |

```java
NoiseGraph g = NoiseGraph.create();
NoiseNode field = g.perlin().frequency(0.03125)
        .add(g.value().frequency(0.0625).multiply(0.375)).clamp(-0.75, 0.75);
var grid = GpuNoise.Grid3D.cube(128, -64, -64, -64);
try (var graph = GpuNoiseGraph.compile(device, field);
     var derivatives = new GpuGridDerivatives(device);
     var encoder = device.encoder()) {
    // density and normals are caller-owned storage buffers of 4 and 12 bytes per point.
    graph.encode3D(encoder, 1337, grid, density, 0);
    derivatives.encodeSurfaceNormals3D(encoder, grid, density, 0, normals, 0);
    try (var submission = device.queue().submit(encoder)) {
        if (!submission.await(Duration.ofSeconds(30))) throw new IllegalStateException("GPU timed out");
    }
}
```

Use `fill2D(seed, grid)` or `fill3D(seed, grid)` for synchronous Java readback. Both have overloads accepting a destination array and float offset. `encode2D` and `encode3D` take a device buffer and float offset. All paths reuse the compiled program. Use each instance on one thread and close it after use.

Compilation rejects unsupported nodes such as coordinate transforms, seed offsets, warp nodes, standalone fractal nodes, 4D or user-defined generators. It also rejects constants and bounds that overflow finite FP32, and graphs requiring more than 32 simultaneously live values in dependency order. Slots are reused after last use, so long chains can fit. Each source is subject to the regular GPU lattice reach check at dispatch.

**Precision.** Source nodes follow the FP32 noise contract below. Constants, frequencies and clamp limits round to float. Arithmetic rounds at each node, and errors from a source can propagate or grow along the graph. The Java graph evaluates coordinates and combiners in double. In the M4 Max suite, all 11,792 source samples per backend matched the independent FP32 reference bit for bit. The largest observed difference against the Java graph was 0.00107 at a 3D simplex branch boundary. The shared-subgraph arithmetic test matched its independent FP32 expression on both backends. [Measured graph throughput](benchmarks-noise.md#compiled-noise-graphs)

### Gradients and normals from device buffers

`GpuGridDerivatives` takes a scalar grid already in device memory and writes one packed vector per sample. It works with a plain noise fill, a warped fill, or any producer with the same FP32 layout. This pass is in development after 1.15.0.

| Method | Floats per sample | Output |
|---|---:|---|
| `encodeGradients2D` | 2 | World-space slopes dx, dy |
| `encodeHeightNormals2D` | 3 | Unit XYZ normal to z = heightScale × value |
| `encodeGradients3D` | 3 | World-space slopes dx, dy, dz |
| `encodeSurfaceNormals3D` | 3 | Unit gradient toward increasing density, or (0, 1, 0) for length below 0.0001 |

Both offsets count individual floats. Input and output storage bindings must be disjoint. The signed spacing on each axis determines the derivative. Interior samples use centered differences, the two edges use one-sided differences, and a singleton axis has slope zero. For tile boundaries that need to match an adjoining tile, include a one-sample border and use the interior. Use finite field values and representable FP32 slopes. Devices can flush subnormal floats.

```java
var grid = GpuNoise.Grid3D.cube(128, -64, -64, -64);
var storage = EnumSet.of(BufferUsage.STORAGE);
try (var noise = GpuNoise.createWarped(device, warp, field);
     var derivatives = new GpuGridDerivatives(device);
     var density = device.allocate(new BufferDescriptor(4L * grid.count(), storage, Placement.PRIVATE));
     var normals = device.allocate(new BufferDescriptor(12L * grid.count(), storage, Placement.PRIVATE));
     var encoder = device.encoder()) {
    noise.encode3D(encoder, grid, density, 0);
    derivatives.encodeSurfaceNormals3D(encoder, grid, density, 0, normals, 0);
    // Record the consumer of normals here.
    try (var submission = device.queue().submit(encoder)) {
        if (!submission.await(Duration.ofSeconds(30))) throw new IllegalStateException("GPU timed out");
    }
}
```

The `grid_derivatives` kernel uses two storage bindings and 44 bytes of parameters. Its result measures the slope at the supplied grid resolution. [Timings for resident results and Java readback](benchmarks-noise.md#gradients-and-normals-of-sampled-grids)

### Where the shader comes from, and rebuilding it

- **The source:** `dynamis-gpu-noise/src/main/slang/fastnoiselite.slang` is fastnoiselitenouveau 1.3.0's
  `NoiseShaders.slangSource()`, copied byte for byte. `NoiseSlangSourceTest` fails, naming the first differing line,
  when it differs from the library jar on the class path.
- **The kernels:** `noise_common.slang` (the flattened settings and the specialization constants),
  `noise_grid_2d.slang`, `noise_grid_3d.slang`, `noise_warp_grid_2d.slang` and `noise_warp_grid_3d.slang`, listed in `kernels.list`. They
  `#include` the module.
- The large-world kernels consume local offsets and integer cell indices. The rebuild script runs `scripts/gen-noise-lattice.py` to derive their generator entry points from the pinned Slang source. CI checks that the generated include matches.
- **After updating the library** (bump `fastnoiselitenouveau.version` in the root POM):

  ```sh
  unzip -p ~/.m2/repository/com/cognitivedynamics/fastnoiselitenouveau/<version>/fastnoiselitenouveau-<version>.jar \
    com/cognitivedynamics/noisegen/shaders/fastnoiselite.slang > dynamis-gpu-noise/src/main/slang/fastnoiselite.slang
  sh scripts/build-slang-kernels.sh          # all libraries; the noise kernels go to
                                             # dynamis-gpu-noise/src/main/resources/org/dynamisengine/gpu/noise/kernels
  mvn -pl dynamis-gpu-metal,dynamis-gpu-noise -am -Pmetal-native,metal-hardware test
  ```

  Then commit the source and the regenerated kernels. `ShaderBuildTest` (dynamis-gpu-shaders) rebuilds them and
  checks the manifest's source hash, so stale kernels fail.

### Accuracy

The GPU computes in float. The Java facade keeps world coordinates in double until it reaches the lattice. The
contract is `GpuNoise.contract()`, with two statements for every element:

1. **The float pipeline, exact up to the device's division and square root.**
   - **The reference:** `GpuNoiseReference` replays the kernels' coordinate pipeline in Java float arithmetic: grid
     point, frequency, 2D skew, 3D rotation, octave scaling and the 2D or 3D warp. It evaluates the facade's own generator
     classes on the result.
   - **The bound:** `|gpu - reference| <= 2^-100 + k (8 + 4 octaves) 2^-24 (1 + |v|)`, where `k = 1` if a device
     division or `sqrt` is evaluated (fractal bounding, the warp, Euclidean cellular, `Distance2Div`) and `k = 0`
     otherwise. The `2^-100` term allows for subnormals that Apple GPUs flush to zero.
   - **Measured on the M4 Max:** about 9.0 million elements per backend, on native Metal and MoltenVK. All are bit for
     bit; the worst error / bound is 0. Ninety-four OpenSimplex2 3D outputs are -0 where the reference is +0, with
     equal values; that is consistent with Slang folding `0.0f + v`.
   - **Apple GPUs only:** the bound holds on devices that round unmarked multiplies as written, as Apple GPUs do
     (native and through MoltenVK). `ShaderBuild` marks additions `NoContraction` but not multiplies, and other Vulkan
     drivers may reassociate or fuse them. The noise suite therefore runs on the Apple GPU CI jobs, not on lavapipe.
   - **Checking the reference:** where no coordinate rounds (power-of-two frequency and lacunarity, exactly
     representable points, no skew or rotation), the reference equals the facade bit for bit
     (`GpuNoiseReferenceTest`, 80 configurations and the BasicGrid warp).
2. **Against the facade:** `FastNoiseLite.fillGrid2D/3D`, or `DomainWarp` followed by `GetNoise`.
   - **What differs:** the float coordinate rounding, times the field's slope. The tests check
     `|gpu - facade| <= |reference - facade| + bound` for every element.
   - **Measured maximum `|gpu - facade|`:**

     | Field | \|x\| <= 1e3 | \|x\| <= 1e4 |
     |---|---|---|
     | OpenSimplex2 | 0.0114 | 0.00357 |
     | OpenSimplex2S | 1.1e-4 | 1.4e-3 |
     | Cellular | 3.9e-5 | 4.5e-4 |
     | Perlin | 2.7e-5 | 3.2e-4 |
     | ValueCubic | 1.2e-5 | 2.5e-4 |
     | Value | 2.4e-5 | 3.2e-4 |

     The settings are f = 0.0231 with 5 octaves, lacunarity 1.87, gain 0.6, weighted strength 0.35 and ping-pong
     strength 2.5, over None, FBm, Ridged and PingPong, on 100² and 22³ grids. Most points fall within
     fastnoiselitenouveau's documented 5.2e-5 (1e3) and 4.2e-4 (1e4).
   - **The OpenSimplex2 outliers:** they are single points on a **discontinuity of the facade's own 3D OpenSimplex2
     field**. On the CPU, octave 0 jumps by 0.003 between facade samples 1e-7 apart, and PingPong amplifies the
     jump. The float and double pipelines land on opposite sides of it.
   - **Cellular `CellValue`** is discontinuous at cell borders in the same way.
   - **Large worlds.** The FP32 path loses resolution as `|coordinate * frequency|` grows. For double-coordinate 2D and 3D sampling use [large-world terrain grids](#large-world-terrain-grids).

### Measured

The M4 Max measurements below use DynamisGPU 1.15.0 with native Metal. Each speedup compares against the fastest
of scalar, SIMD and all-core CPU fills at the same grid size. [GPU noise benchmarks](benchmarks-noise.md)

- On the largest grids, OpenSimplex2, Perlin, Value and one-octave FBm reach 29 to 40 Gsamples/s of GPU kernel
  throughput. Eight-octave FBm reaches 7.4 Gsamples/s in 2D and 3.5 in 3D.
- Across the 15 largest-grid cases, kernel speedups range from 5.7× to 58.7×. Including read-back into a
  Java `float[]`, speedups range from 1.4× to 30.2×.
- Metal first beats the CPU including read-back at 1024² for 2D OpenSimplex2 and Perlin, 2048² for Value,
  128² for Cellular and four-octave FBm, and 64² for eight-octave FBm.

## Kit primitives: `Elementwise`, `Reduce`, `Scan`, `NanCheck` (1.7.0)

They take kit `StridedView`s of rank up to 4 over FP32 buffers, so dense, sliced, transposed, batched and
interleaved data need no copies. The operation is a specialization constant, so each one compiles to its own folded
pipeline on first use.

```java
try (var ew = Elementwise.create(device); var reduce = Reduce.create(device)) {
    var x = StridedView.matrix(0, rows, cols, ld);                       // a sliced matrix
    ew.binary(e, Elementwise.Binary.ADD, a, x, bias, StridedView.contiguous(cols), y, StridedView.matrix(rows, cols));
    reduce.rows(e, Reduce.Op.MAX, y, StridedView.matrix(rows, cols), m, StridedView.contiguous(rows));
}
```

- **`Elementwise`:**
  - **Unary:** COPY, NEG, ABS, SQUARE, RELU, SQRT, EXP, LOG, RECIPROCAL.
  - **Binary:** ADD, SUB, MUL, DIV, MAX, MIN.
  - **Broadcasting:** inputs broadcast along extent-1 dimensions, aligned at the last dimension as in NumPy.
  - **Accuracy:**
    - **Exact:** the exact operations, plus ADD, SUB, MUL, MAX and MIN, match `Elementwise.apply` bit for bit.
      MAX and MIN follow Java's `Math.max` and `Math.min` (NaN propagates; max(-0, +0) = +0) on every device,
      not the hardware's.
    - **Device functions:** SQRT, EXP, LOG, RECIPROCAL and DIV use the device's own functions, within the Vulkan
      and Metal precision requirements: 5, max(4, 3 + 2|x|), 4 (or 2^-21 absolute near 1), 2.5 and 2.5 ULP.
  - **Measured worst error:**

    | Device | SQRT | DIV | RECIPROCAL | EXP | LOG |
    |---|---|---|---|---|---|
    | M4 Max (Metal and MoltenVK) | 0 | 0 | 0 | 1 | 2 |
    | lavapipe | 0 | 0 | 0 | 7 | 8 (inside [0.5, 2]) |
- **`Reduce`:** sum, max and min along the last dimension, and argmax (the first largest; NaN counts as the largest).
  - **The order:** one group of 256 threads per row. Thread `t` folds columns `t, t + 256, ...`, then the partials
    combine in a fixed tree.
  - **Exactness:** the result is the same bits on every device, and `Reduce.reference` reproduces it on the CPU.
  - **Against the exact sum:** `|err| <= (ceil(n / 256) + 8) u sum |x|`.
- **`Scan`:** inclusive sum, max and min scans along the last dimension.
  - **The order:** blocks of 256 are scanned in a fixed Blelloch tree and combined with the carry of the blocks
    before them.
  - **Exactness:** the same bits on every device, reproduced by `Scan.reference`.
  - **Against the exact prefix sum:** `|err_j| <= (18 + ceil((j + 1) / 256)) u sum_{i <= j} |x_i|`.
- **`NanCheck`:** it reports every NaN and infinity of a view, with code `NanCheck.NONFINITE` and the smallest
  row-major index in the view.
  - **`tripwire`:** it resets the error buffer, checks the view and records `checkErrors`. The submission then fails
    with `KERNEL_ERROR` if the dispatch before it produced a non-finite value, with no readback.
- **The Slang side:** these kernels are written on the kit's Slang library, which ShaderBuild bundles:
  - views (`dg_at`, `dg_coords`, `dg_row`, broadcasting);
  - fixed-tree reductions and scans (`DG_GROUP_REDUCE`, `DG_GROUP_SCAN_EXCLUSIVE`);
  - Java-semantics `dg_max` and `dg_min`;
  - classification by bits (`dg_is_nan`);
  - `dg_report_error`.

  Any kernel built with ShaderBuild gets them through `#include "dynamis/kit.slang"`.

## Debug builds and reproducible mode (1.7.0)

- **Debug builds:** `-Ddynamisgpu.kernels.debug=true`, or `new KitOptions(false, true).call(() -> Reduce.create(device))`
  for one primitive. The kit primitives then compile with their bounds checks.
  - **Checks:** every buffer access is checked against the buffer's length.
  - **Out-of-range accesses:** they are skipped and reported with code 1 (`DG_ERROR_INDEX`) and the thread or row
    index. The submission fails with `KERNEL_ERROR`.
  - **Why:** buffers share pooled blocks, so an out-of-range write would otherwise corrupt a neighbouring buffer.
  - **Normal builds:** the checks are compiled out through a specialization constant.
  - **Kernel authors:** guard accesses with `dg_in_range(errors, index, length, at)` from `dynamis/kit.slang`.
- **Reproducible mode:** `-Ddynamisgpu.reproducible=true`, or `new KitOptions(true, false)`. Primitives that have a
  fixed-order algorithm choose it: `GemmF16` and `AttentionF16` use `TILED`. Results are then the same bits on every
  device, as their contracts state (`contract().reproducible()`).
- **The cross-backend harness:** `org.dynamisengine.gpu.test.compute.CrossBackend` runs an operation on two devices
  and compares the results under its contract.
  - **EXACT:** the same bits.
  - **ULPS:** within twice the bound.
  - **FORMULA:** a per-element tolerance.

  It reports the first element beyond the contract.

