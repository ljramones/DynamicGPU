package org.dynamisengine.gpu.noise;

import com.cognitivedynamics.noisegen.FastNoiseLite.NoiseType;
import com.cognitivedynamics.noisegen.FastNoiseLite.RotationType3D;
import com.cognitivedynamics.noisegen.NoiseUtils;
import com.cognitivedynamics.noisegen.generators.SimplexNoiseGen;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import org.dynamisengine.gpu.api.compute.kit.Checks;
import org.dynamisengine.gpu.noise.GpuNoise.Settings;
import org.dynamisengine.gpu.noise.GpuWorldNoise.Axis;

/** Seed-independent lattice cells and local offsets for an immutable window of the world grid. */
final class WorldCoordinates {
    final int width, height, depth, dimensions, octaves, stride, octaveShift;
    final long points, bytes;
    final boolean separateAxes;
    private final Axis[] axes;
    private final Settings settings;
    private final boolean nearest;
    private final RotationType3D rotation;

    WorldCoordinates(Settings settings, int[] sizes, boolean tryPacking, Axis... axes) {
        this.settings = settings;
        this.axes = axes;
        dimensions = axes.length;
        long count = 1;
        for (int i = 0; i < dimensions; i++) {
            int n = sizes[i];
            if (n < 1 || n > GpuNoise.MAX_DIMENSION || count > (Checks.MAX_INDEX + 1) / n) {
                throw new IllegalArgumentException("world grid dimension or sample count exceeds the supported range");
            }
            var axis = Checks.notNull(axes[i], "axis");
            scaled(axis, 0);
            scaled(axis, n - 1);
            count *= n;
        }
        points = count;
        width = sizes[0];
        height = sizes[1];
        depth = dimensions == 3 ? sizes[2] : 1;
        var type = settings.noiseType();
        boolean simplex = type == NoiseType.OpenSimplex2 || type == NoiseType.OpenSimplex2S;
        rotation = settings.rotationType3D();
        separateAxes = !simplex && (dimensions == 2 || rotation == RotationType3D.None);
        nearest = type == NoiseType.Cellular || (dimensions == 3 && type == NoiseType.OpenSimplex2);
        octaves = settings.noiseFractal() ? settings.octaves() : 1;
        long pairs = separateAxes ? (long) width + height + (dimensions == 3 ? depth : 0) : points * dimensions;
        // For growing power-of-two octaves the shader can shift an exact fixed-point lattice coordinate.
        // A near-origin grid can need more fractional bits. write() detects that and requests the full table.
        float lacunarity = settings.lacunarity();
        int exponent = Math.getExponent(lacunarity);
        octaveShift = tryPacking && !separateAxes && octaves > 1 && exponent >= 0
                && lacunarity == Math.scalb(1f, exponent) && (long) exponent * (octaves - 1) <= 62 ? exponent : -1;
        int storedOctaves = octaveShift < 0 ? octaves : 1;
        // One mapped ByteBuffer, with two 32-bit words per pair. Check before any allocation or multiplication.
        if (pairs > Integer.MAX_VALUE / (8L * storedOctaves)) {
            throw new IllegalArgumentException("world coordinate table exceeds the Java mapping limit; use a smaller grid window");
        }
        stride = (int) pairs;
        bytes = pairs * storedOctaves * 8;
    }

    private double scaled(Axis axis, int local) {
        double value = axis.coordinate(local) * settings.frequency();
        if (!(value >= -0x1p63 && value < 0x1p63)) {
            throw new IllegalArgumentException("world coordinate times frequency is outside the signed 64-bit lattice: " + value);
        }
        return value;
    }

    private interface Store { boolean put(double coordinate); }

    boolean write(ByteBuffer buffer) {
        buffer.order(ByteOrder.LITTLE_ENDIAN);
        if (octaveShift >= 0) {
            double finalScale = Math.scalb(1.0, octaveShift * (octaves - 1));
            return writeTransformed(value -> putFixed(buffer, value, finalScale), 1);
        }
        Store split = value -> { put(buffer, value); return true; };
        double scale = 1;
        for (int octave = 0; octave < octaves; octave++) {
            if (separateAxes) {
                for (int axis = 0; axis < dimensions; axis++) {
                    int size = axis == 0 ? width : axis == 1 ? height : depth;
                    for (int i = 0; i < size; i++) put(buffer, scaled(axes[axis], i) * scale);
                }
            } else {
                writeTransformed(split, scale);
            }
            scale *= settings.lacunarity();
        }
        return true;
    }

    private boolean writeTransformed(Store store, double scale) {
        for (int k = 0; k < depth; k++) {
            double z = dimensions == 3 ? scaled(axes[2], k) : 0;
            for (int j = 0; j < height; j++) {
                double y = scaled(axes[1], j);
                for (int i = 0; i < width; i++) {
                    double x = scaled(axes[0], i);
                    if (dimensions == 2) {
                        double skew = SimplexNoiseGen.skew2D(x, y);
                        if (!store.put((x + skew) * scale) || !store.put((y + skew) * scale)) return false;
                    } else if (!putRotated(store, x, y, z, scale)) {
                        return false;
                    }
                }
            }
        }
        return true;
    }

    // Use the facade's evaluation order. Reassociating at a large origin can choose a different lattice cell.
    private boolean putRotated(Store store, double x, double y, double z, double scale) {
        switch (rotation) {
            case ImproveXYPlanes -> {
                double xy = x + y;
                double s2 = xy * -0.211324865405187;
                z *= 0.577350269189626;
                x += s2 - z;
                y = y + s2 - z;
                z += xy * 0.577350269189626;
            }
            case ImproveXZPlanes -> {
                double xz = x + z;
                double s2 = xz * -0.211324865405187;
                y *= 0.577350269189626;
                x += s2 - y;
                z += s2 - y;
                y += xz * 0.577350269189626;
            }
            case None -> { // The unrotated nonsimplex fields use separate axis tables.
                double r = SimplexNoiseGen.rotation3D(x, y, z);
                x = r - x; y = r - y; z = r - z;
            }
        }
        return store.put(x * scale) && store.put(y * scale) && store.put(z * scale);
    }

    private static boolean putFixed(ByteBuffer buffer, double value, double finalScale) {
        long floor = NoiseUtils.floorCell(value);
        NoiseUtils.floorCell(value * finalScale); // all intermediate power-of-two octaves lie within these bounds
        double units = value * 0x1p31;
        if (units != Math.rint(units)) return false;
        int fraction = (int) (long) ((value - floor) * 0x1p32);
        // Bit zero is free. Preserve the true sign for nearest-cell half ties even across 32-bit wrap.
        buffer.putInt((int) floor).putInt(fraction | (value < 0 ? 1 : 0));
        return true;
    }

    private void put(ByteBuffer buffer, double value) {
        long cell = nearest ? NoiseUtils.roundLattice(value) : NoiseUtils.floorCell(value);
        // The 2D/3D generators hash the low word of the cell, but subtract the full cell for interpolation.
        buffer.putInt((int) cell).putFloat((float) (value - cell));
    }
}
