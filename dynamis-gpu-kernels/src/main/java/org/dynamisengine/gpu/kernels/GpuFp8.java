/*
 * The MIT License
 *
 * Copyright (c) 2026 Vectrix
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 * copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in
 * all copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
 * THE SOFTWARE.
 */
package org.dynamisengine.gpu.kernels;

import org.dynamisengine.gpu.api.compute.kit.KernelDispatch;

import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.Set;

import org.dynamisengine.gpu.api.compute.Access;
import org.dynamisengine.gpu.api.compute.Dimensions;
import org.dynamisengine.gpu.api.compute.GpuBuffer;
import org.dynamisengine.gpu.api.compute.GpuCommandEncoder;
import org.dynamisengine.gpu.api.compute.GpuComputePipeline;
import org.dynamisengine.gpu.api.compute.GpuDevice;

/** FP8 E4M3 and E5M2 conversion over little-endian packed buffers. */
public final class GpuFp8 implements AutoCloseable {

    /** The parameter block of the FP8 encoder (checked against the compiled kernel). */
    static final String[] PARAMS_TO_FP8 = {"xOff", "cOff", "n", "e5m2", "saturate", "gridX"};

    /** The parameter block of the FP8 decoder (checked against the compiled kernel). */
    static final String[] PARAMS_FROM_FP8 = {"cOff", "xOff", "n", "e5m2", "gridX"};

    private static final int GROUP = 64;
    private static final Set<String> TYPES = Set.of("INT32", "FP32");

    private final GpuDevice device;

    private final List<GpuComputePipeline> pipelines = new ArrayList<>();

    private final GpuComputePipeline toFp8;

    private final GpuComputePipeline fromFp8;

    /**
     * Compiles the kernels on {@code device}.
     *
     * @param device the device to run on
     * @throws IllegalArgumentException if {@code device} is null
     * @throws org.dynamisengine.gpu.api.compute.ComputeException if the device cannot create the pipelines
     */
    public GpuFp8(GpuDevice device) {
        KernelDispatch.notNull(device, "device");
        try {
            toFp8 = add(device, "to_fp8", GROUP, PARAMS_TO_FP8, Access.READ, Access.READ_WRITE);
            fromFp8 = add(device, "from_fp8", GROUP, PARAMS_FROM_FP8, Access.READ, Access.WRITE);
        } catch (RuntimeException e) {
            close();
            throw e;
        }
        this.device = device;
    }

    private GpuComputePipeline add(GpuDevice d, String name, int group, String[] params, Access... slots) {
        GpuComputePipeline p = KernelDispatch.pipeline(GeneralKernels.LIBRARY, d, name, new Dimensions(group, 1, 1), params, TYPES, slots);
        pipelines.add(p);
        return p;
    }

    /**
     * Encodes each input float as an OCP E4M3 "FN" code, rounding to nearest, ties to even; NaN gives {@code 0x7f}, and values beyond the range give
     * NaN ({@code 0x7f} with the sign), or ±448 when saturating. {@code codes} holds four codes per word. Nothing is
     * recorded when {@code n} is 0.
     *
     * @param encoder the encoder to record into
     * @param x the floats
     * @param xOff the element index of the first float
     * @param codes receives the codes, packed four per word
     * @param cOff the code index of the first result (any value; a partly covered word keeps its other codes)
     * @param n the number of values, {@code >= 0}
     * @param saturate whether values beyond the range give ±448 instead of NaN
     * @return {@code encoder}
     * @throws IllegalArgumentException if {@code n} or an offset is negative, a buffer is too small, {@code codes} is
     *         {@code x}, or an argument is null
     * @throws org.dynamisengine.gpu.api.compute.ComputeException if the dispatch exceeds the device's limits
     */
    public GpuCommandEncoder toE4M3(GpuCommandEncoder encoder, GpuBuffer x, long xOff, GpuBuffer codes, long cOff,
            int n, boolean saturate) {
        return toFp8(encoder, x, xOff, codes, cOff, n, false, saturate);
    }

    /**
     * Records {@code x[xOff + i] = Formats.fromE4M3(codes[cOff + i])} for {@code i} in {@code [0, n)}, exactly; codes
     * {@code 0x7f} and {@code 0xff} give NaN ({@code 0x7FC00000}). {@code codes} holds four codes per word. Nothing
     * is recorded when {@code n} is 0.
     *
     * @param encoder the encoder to record into
     * @param codes the E4M3 codes, packed four per word
     * @param cOff the code index of the first value
     * @param x receives the floats
     * @param xOff the element index of the first result
     * @param n the number of values, {@code >= 0}
     * @return {@code encoder}
     * @throws IllegalArgumentException if {@code n} or an offset is negative, a buffer is too small, {@code x} is
     *         {@code codes}, or an argument is null
     * @throws org.dynamisengine.gpu.api.compute.ComputeException if the dispatch exceeds the device's limits
     */
    public GpuCommandEncoder fromE4M3(GpuCommandEncoder encoder, GpuBuffer codes, long cOff, GpuBuffer x, long xOff,
            int n) {
        return fromFp8(encoder, codes, cOff, x, xOff, n, false);
    }

    /**
     * Records {@code codes[cOff + i] = Formats.toE5M2(x[xOff + i], saturate)} for {@code i} in {@code [0, n)}: the
     * E5M2 code, rounding to nearest, ties to even; NaN gives {@code 0x7f}, and values beyond the range give
     * ±infinity, or ±57344 when saturating. {@code codes} holds four codes per word. Nothing is recorded when
     * {@code n} is 0.
     *
     * @param encoder the encoder to record into
     * @param x the floats
     * @param xOff the element index of the first float
     * @param codes receives the codes, packed four per word
     * @param cOff the code index of the first result (any value; a partly covered word keeps its other codes)
     * @param n the number of values, {@code >= 0}
     * @param saturate whether values beyond the range give ±57344 instead of ±infinity
     * @return {@code encoder}
     * @throws IllegalArgumentException if {@code n} or an offset is negative, a buffer is too small, {@code codes} is
     *         {@code x}, or an argument is null
     * @throws org.dynamisengine.gpu.api.compute.ComputeException if the dispatch exceeds the device's limits
     */
    public GpuCommandEncoder toE5M2(GpuCommandEncoder encoder, GpuBuffer x, long xOff, GpuBuffer codes, long cOff,
            int n, boolean saturate) {
        return toFp8(encoder, x, xOff, codes, cOff, n, true, saturate);
    }

    /**
     * Records {@code x[xOff + i] = Formats.fromE5M2(codes[cOff + i])} for {@code i} in {@code [0, n)}, exactly,
     * infinities included; every NaN code gives {@code 0x7FC00000}. {@code codes} holds four codes per word. Nothing
     * is recorded when {@code n} is 0.
     *
     * @param encoder the encoder to record into
     * @param codes the E5M2 codes, packed four per word
     * @param cOff the code index of the first value
     * @param x receives the floats
     * @param xOff the element index of the first result
     * @param n the number of values, {@code >= 0}
     * @return {@code encoder}
     * @throws IllegalArgumentException if {@code n} or an offset is negative, a buffer is too small, {@code x} is
     *         {@code codes}, or an argument is null
     * @throws org.dynamisengine.gpu.api.compute.ComputeException if the dispatch exceeds the device's limits
     */
    public GpuCommandEncoder fromE5M2(GpuCommandEncoder encoder, GpuBuffer codes, long cOff, GpuBuffer x, long xOff,
            int n) {
        return fromFp8(encoder, codes, cOff, x, xOff, n, true);
    }

    private GpuCommandEncoder toFp8(GpuCommandEncoder encoder, GpuBuffer x, long xOff, GpuBuffer codes, long cOff,
            int n, boolean e5m2, boolean saturate) {
        KernelDispatch.notNull(encoder, "encoder");
        KernelDispatch.range(x, xOff, n, "x");
        packed(codes, cOff, n, 4, "codes");
        distinct(codes, "codes", x, "x");
        if (n == 0) {
            return encoder;
        }
        Dimensions groups = KernelDispatch.grid(device.capabilities(), groups(words(cOff, n, 4), GROUP));
        byte[] params = new KernelDispatch.Params(PARAMS_TO_FP8).u32(xOff).u32(cOff).u32(n).u32(e5m2 ? 1 : 0)
                .u32(saturate ? 1 : 0).u32(groups.x()).bytes();
        return KernelDispatch.dispatch(encoder, toFp8, Map.of(0, x, 1, codes), params, groups);
    }

    private GpuCommandEncoder fromFp8(GpuCommandEncoder encoder, GpuBuffer codes, long cOff, GpuBuffer x, long xOff,
            int n, boolean e5m2) {
        KernelDispatch.notNull(encoder, "encoder");
        packed(codes, cOff, n, 4, "codes");
        KernelDispatch.range(x, xOff, n, "x");
        distinct(x, "x", codes, "codes");
        if (n == 0) {
            return encoder;
        }
        Dimensions groups = KernelDispatch.grid(device.capabilities(), groups(n, GROUP));
        byte[] params = new KernelDispatch.Params(PARAMS_FROM_FP8).u32(cOff).u32(xOff).u32(n).u32(e5m2 ? 1 : 0)
                .u32(groups.x()).bytes();
        return KernelDispatch.dispatch(encoder, fromFp8, Map.of(0, codes, 1, x), params, groups);
    }
    @Override
    public void close() {
        RuntimeException first = null;
        for (GpuComputePipeline p : pipelines) {
            try {
                p.close();
            } catch (RuntimeException e) {
                if (first == null) {
                    first = e;
                }
            }
        }
        if (first != null) {
            throw first;
        }
    }

    /**
     * Checks that {@code n} packed elements, {@code perWord} to a 32-bit word, fit {@code buffer} from element
     * {@code off}, with 32-bit element indices.
     */
    private static void packed(GpuBuffer buffer, long off, long n, int perWord, String name) {
        KernelDispatch.notNull(buffer, name);
        long capacity = KernelDispatch.elements(buffer) * perWord;
        if (n < 0 || off < 0 || off > capacity - n || off + n - 1 > org.dynamisengine.gpu.api.compute.kit.Checks.MAX_INDEX) {
            throw new IllegalArgumentException(name + " must hold " + n + " packed values from offset " + off
                    + " (has " + capacity + ", " + perWord + " per word)");
        }
    }

    private static void distinct(GpuBuffer out, String outName, GpuBuffer in, String inName) {
        if (out == in) {
            throw new IllegalArgumentException(outName + " must be a different buffer from " + inName);
        }
    }

    /** The number of words holding packed elements {@code [off, off + n)}, {@code perWord} to a word; n >= 1. */
    private static long words(long off, long n, int perWord) {
        return (off + n - 1) / perWord - off / perWord + 1;
    }

    private static long groups(long work, int perGroup) {
        return (work + perGroup - 1) / perGroup;
    }
}
