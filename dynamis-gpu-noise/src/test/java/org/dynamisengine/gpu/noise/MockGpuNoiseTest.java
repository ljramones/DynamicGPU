package org.dynamisengine.gpu.noise;

import static org.junit.jupiter.api.Assertions.*;

import com.cognitivedynamics.noisegen.FastNoiseLite;
import java.util.EnumSet;
import org.dynamisengine.gpu.api.compute.*;
import org.dynamisengine.gpu.noise.GpuNoise.Grid2D;
import org.dynamisengine.gpu.noise.GpuNoise.Grid3D;
import org.dynamisengine.gpu.test.compute.MockComputeProvider;
import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;

/**
 * GpuNoise on the mock backend. The mock executes only its vector_add conformance kernel (as for every primitive), so
 * this covers what runs before a kernel does: argument checks against the device's limits, and the refusal of a
 * pipeline the backend cannot run. The kernels themselves run in MetalGpuNoiseTest and VulkanGpuNoiseTest.
 */
class MockGpuNoiseTest {
    GpuDevice device;
    GpuBuffer out;

    @BeforeEach void open() {
        device = new MockComputeProvider().adapters().getFirst().open();
        out = device.allocate(new BufferDescriptor(4 * 1024, EnumSet.of(BufferUsage.STORAGE), Placement.PRIVATE));
    }

    @AfterEach void close() { out.close(); device.close(); }

    @Test void checksArgumentsBeforeDispatch() {
        try (var gpu = GpuNoise.create(device, new FastNoiseLite()); var e = device.encoder()) {
            var g = new Grid2D(32, 32, 0, 0, 1, 1);
            assertThrows(IllegalArgumentException.class, () -> gpu.encode2D(e, g, out, 1));          // 1024 + 1 > 1024 floats
            assertThrows(IllegalArgumentException.class, () -> gpu.encode2D(e, g, out, -1));
            assertThrows(IllegalArgumentException.class, () -> gpu.encode2D(e, new Grid2D(2, 1, 0, 0, 1, 1), out, 0xFFFF_FFFFL));
            assertThrows(IllegalArgumentException.class, () -> gpu.encode3D(e, new Grid3D(16, 8, 9, 0, 0, 0, 1, 1, 1), out, 0));
            // the mock allows 65535 groups per dimension: 65536 rows is one too many
            assertThrows(IllegalArgumentException.class, () -> gpu.encode2D(e, new Grid2D(1, 65536, 0, 0, 1, 1), out, 0));
            // lattice reach: 2 * 1e11 * frequency 0.01 = 2e9 > 2^30
            assertThrows(IllegalArgumentException.class, () -> gpu.encode2D(e, new Grid2D(2, 2, 1e11f, 0, 1, 1), out, 0));
            assertThrows(IllegalArgumentException.class, () -> gpu.encode2D(e, g, null, 0));   // Checks.notNull
        }
    }

    @Test void warpedInstancesValidateVolumesBeforeDispatch() {
        try (var gpu = GpuNoise.createWarped(device, new FastNoiseLite(), new FastNoiseLite()); var e = device.encoder()) {
            assertTrue(gpu.warped());
            var error = assertThrows(ComputeException.class, () -> gpu.encode3D(e, Grid3D.cube(2, 0, 0, 0), out, 0));
            assertEquals(ComputeException.Code.NATIVE_ERROR, error.code());
            var amp = new FastNoiseLite(); amp.SetDomainWarpAmp(3e8f);   // a warp of up to 4 * 3e8 * 3 octaves, at frequency 1, is over 2^30
            amp.SetFrequency(1f);
            try (var far = GpuNoise.createWarped(device, amp, amp)) {
                assertThrows(IllegalArgumentException.class, () -> far.encode3D(e, Grid3D.cube(2, 0, 0, 0), out, 0));
                assertThrows(IllegalArgumentException.class, () -> far.encode2D(e, new Grid2D(2, 2, 0, 0, 1, 1), out, 0));
            }
        }
    }

    @Test void sliceValidatesTimeRangeDestinationAndInstance() {
        var n = new FastNoiseLite();
        n.SetFrequency(1f);
        var grid = Grid3D.cube(2, 0, 0, 0);
        try (var gpu = GpuNoise.create(device, n); var warped = GpuNoise.createWarped(device, n, n);
             var e = device.encoder()) {
            assertThrows(IllegalArgumentException.class, () -> gpu.encode4D(e, grid, Float.NaN, out, 0));
            assertThrows(IllegalArgumentException.class, () -> gpu.fill4D(grid, Float.POSITIVE_INFINITY));
            assertThrows(IllegalArgumentException.class, () -> gpu.encode4D(e, grid, 0x1p29f, out, 0));
            assertThrows(IllegalArgumentException.class, () -> gpu.encode4D(e, grid, 1, out, Long.MAX_VALUE));
            assertThrows(IllegalArgumentException.class, () -> gpu.fill4D(grid, 1, new float[8], 1));
            assertThrows(IllegalStateException.class, () -> warped.fill4D(grid, 1));
            gpu.close();
            assertThrows(IllegalStateException.class, () -> gpu.encode4D(e, grid, 1, out, 0));
        }
    }

    @Test void analyticChecksPackedRangesAndLifetime() {
        var n = new FastNoiseLite();
        var tile = new Grid2D(8, 8, 0, 0, -1, 0);
        var volume = Grid3D.cube(4, 1, 2, 3);
        var a = new GpuWorldNoise.Axis(0, 1);
        try (var e = device.encoder(); var gpu = GpuNoise.create(device, n);
             var warped = GpuNoise.createWarped(device, n, n); var world = GpuWorldNoise.prepare2D(device, n, 8, 8, a, a)) {
            assertThrows(IllegalArgumentException.class, () -> gpu.encodeWithGradient2D(e, tile, out, 833));
            assertThrows(IllegalArgumentException.class, () -> gpu.encodeWithGradient3D(e, volume, out, 769));
            assertThrows(IllegalArgumentException.class, () -> gpu.fillWithGradient2D(tile, new float[192], 1));
            assertThrows(IllegalArgumentException.class, () -> gpu.fillWithGradient3D(Grid3D.cube(1024, 0, 0, 0)));
            assertThrows(IllegalArgumentException.class, () -> world.encodeWithGradient(e, 7, out, 833));
            assertThrows(IllegalArgumentException.class, () -> world.fillWithGradient(7, new float[192], 1));
            assertThrows(IllegalStateException.class, () -> warped.fillWithGradient3D(volume));
            world.close(); gpu.close();
            assertThrows(IllegalStateException.class, world::fillWithGradient);
            assertThrows(IllegalStateException.class, () -> gpu.fillWithGradient2D(tile));
        }
    }

    @Test void worldWindowRejectsInvalidIndicesCoordinatesAndDestinations() {
        var n = new FastNoiseLite();
        n.SetFrequency(1);
        var a = new GpuWorldNoise.Axis(0, 1);
        assertThrows(IllegalArgumentException.class, () -> new GpuWorldNoise.Axis(0, Double.NaN));
        assertThrows(IllegalArgumentException.class, () -> GpuWorldNoise.prepare2D(device, n, 0, 1, a, a));
        assertThrows(IllegalArgumentException.class, () -> GpuWorldNoise.prepare2D(device, n, 2, 2,
                new GpuWorldNoise.Axis(0, 1, Long.MAX_VALUE), a));
        assertThrows(IllegalArgumentException.class, () -> GpuWorldNoise.prepare2D(device, n, 1, 1,
                new GpuWorldNoise.Axis(0x1p63, 0), a));
        assertThrows(IllegalArgumentException.class, () -> GpuWorldNoise.prepare3D(device, n, 1024, 1024, 256, a, a, a));
        n.SetFractalType(FastNoiseLite.FractalType.FBm);
        n.SetFractalOctaves(3);
        n.SetFractalLacunarity(17);
        assertThrows(IllegalArgumentException.class, () -> GpuWorldNoise.prepare2D(device, n, 2, 2,
                new GpuWorldNoise.Axis(0x1p58, 1), a));
        try (var world = GpuWorldNoise.prepare2D(device, n, 8, 9, a, a); var e = device.encoder()) {
            assertEquals(72, world.count());
            assertEquals(8 * 2 * 72 * 3, world.coordinateBytes());
            assertThrows(IllegalArgumentException.class, () -> world.encode(e, 13, out, Long.MAX_VALUE));
            assertThrows(IllegalArgumentException.class, () -> world.fill(3, new float[72], 1));
            world.close();
            assertThrows(IllegalStateException.class, world::fill);
        }
    }

    @Test void theMockRefusesThePipeline() {
        try (var gpu = GpuNoise.create(device, new FastNoiseLite()); var e = device.encoder()) {
            var ex = assertThrows(ComputeException.class, () -> gpu.encode2D(e, new Grid2D(8, 8, 0, 0, 1, 1), out, 0));
            // The mock runs vector_add only and refuses other kernels with NATIVE_ERROR ("Mock supports vector_add only").
            assertEquals(ComputeException.Code.NATIVE_ERROR, ex.code());
            assertTrue(ex.getMessage().contains("vector_add"), ex.getMessage());
        }
        var gpu = GpuNoise.create(device, new FastNoiseLite());
        gpu.close();
        assertThrows(IllegalStateException.class, () -> gpu.fill2D(new Grid2D(1, 1, 0, 0, 1, 1)));
    }

    @Test void graphValidatesBeforeDispatchAndCanBeClosedTwice() {
        var graph = com.cognitivedynamics.noisegen.graph.NoiseGraph.create();
        var tile = new Grid2D(33, 32, 0, 0, 1, 1);
        try (var gpu = GpuNoiseGraph.compile(device, graph.perlin().frequency(2)); var e = device.encoder()) {
            assertThrows(IllegalArgumentException.class, () -> gpu.encode2D(e, 2, tile, out, 0));
            assertThrows(IllegalArgumentException.class, () -> gpu.encode3D(e, 2, Grid3D.cube(1, 0, 0, 0), out, Long.MAX_VALUE));
            assertThrows(IllegalArgumentException.class, () -> gpu.encode2D(e, 2, new Grid2D(1, 1, 1e10f, 0, 1, 1), out, 0));
            assertThrows(IllegalArgumentException.class, () -> gpu.fill2D(2, tile, new float[10], 0));
            gpu.close();
            assertThrows(IllegalStateException.class, () -> gpu.fill3D(2, Grid3D.cube(1, 0, 0, 0)));
        }
    }

    @Test void theParameterBlocksFitThePortableMinimum() {
        for (String k : GpuNoise.KERNELS.kernels()) {
            assertTrue(GpuNoise.KERNELS.parameterBytes(k) <= 128, k + " has " + GpuNoise.KERNELS.parameterBytes(k) + " parameter bytes");
            assertEquals(64, GpuNoise.KERNELS.localSize(k).x());
        }
        assertEquals(14, GpuNoise.KERNELS.kernels().size());
        assertEquals(68, GpuNoise.KERNELS.parameterBytes("noise_world_2d"));
        assertEquals(68, GpuNoise.KERNELS.parameterBytes("noise_world_3d"));
        assertEquals(108, GpuNoise.KERNELS.parameterBytes(GpuNoise.SLICE_4D));
        assertEquals(36, GpuNoise.KERNELS.parameterBytes("noise_graph_2d"));
        assertEquals(44, GpuNoise.KERNELS.parameterBytes("noise_graph_3d"));
        assertEquals(44, GpuNoise.KERNELS.parameterBytes("grid_derivatives"));
        assertEquals(124, GpuNoise.KERNELS.parameterBytes(GpuNoise.WARP_3D));
    }
}
