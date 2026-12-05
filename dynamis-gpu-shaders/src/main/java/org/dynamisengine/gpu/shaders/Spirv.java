package org.dynamisengine.gpu.shaders;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.HashSet;
import java.util.List;
import java.util.Set;

/**
 * SPIR-V post-processing: decorates every OpFAdd, OpFSub and GLSL.std.450 Fma result NoContraction, so no driver
 * fuses a product into an add or rewrites an fma (Mesa otherwise merges fma(k, a, fma(k, b, c)) into
 * fma(k, a + b, c)). Multiplies are left unmarked: SPIRV-Cross (MoltenVK) turns a NoContraction multiply into
 * fma(a, b, 0), which loses the sign of -0.
 */
public final class Spirv {
    static final int MAGIC = 0x07230203;
    private static final int OP_CAPABILITY = 17, OP_EXTENSION = 10, OP_ENTRY_POINT = 15, OP_EXECUTION_MODE = 16;
    private static final int PRESERVE_CAPABILITY = 4466, PRESERVE_MODE = 4461;
    private static final String FLOAT_CONTROLS = "SPV_KHR_float_controls";
    private static final int OP_DECORATE = 71;
    private static final int NO_CONTRACTION = 42;
    private static final int OP_EXT_INST_IMPORT = 11;
    private static final int OP_EXT_INST = 12;
    private static final int OP_FADD = 129;
    private static final int OP_FSUB = 131;
    private static final int GLSL_FMA = 50;
    /** Capabilities, extensions, imports, memory model, entry points, execution modes, debug and annotations. */
    private static final Set<Integer> LEADING = Set.of(17, 10, 11, 14, 15, 16, 330, 331, 2, 3, 4, 5, 6, 7, 8, 12, 71, 72,
            73, 74, 75, 332, 5632, 5633);

    private Spirv() { }

    /** Preserve FP32 signed zero, infinity and NaN on every entry point and prevent contraction of adds, subtracts and FMA. */
    public static byte[] noContraction(byte[] spv) {
        var w = new IntBufferView(spv);
        List<int[]> insts = instructions(w);
        preserveFloat32(insts);
        Set<Integer> marked = new HashSet<>();
        Set<Integer> glsl = new HashSet<>();
        for (int[] inst : insts) {
            int op = inst[0] & 0xFFFF;
            if (op == OP_DECORATE && inst[2] == NO_CONTRACTION) marked.add(inst[1]);
            if (op == OP_EXT_INST_IMPORT && "GLSL.std.450".equals(string(inst, 2))) glsl.add(inst[1]);
        }
        List<Integer> targets = new ArrayList<>();
        for (int[] inst : insts) {
            int op = inst[0] & 0xFFFF;
            if (op == OP_FADD || op == OP_FSUB) targets.add(inst[2]);
        }
        for (int[] inst : insts) {
            if ((inst[0] & 0xFFFF) == OP_EXT_INST && glsl.contains(inst[3]) && inst[4] == GLSL_FMA) targets.add(inst[2]);
        }
        targets.removeIf(marked::contains);
        int at = 0;
        while (at < insts.size() && LEADING.contains(insts.get(at)[0] & 0xFFFF)) at++;
        List<int[]> out = new ArrayList<>(insts.subList(0, at));
        for (int t : targets) out.add(new int[] {(3 << 16) | OP_DECORATE, t, NO_CONTRACTION});
        out.addAll(insts.subList(at, insts.size()));
        return encode(w, out);
    }

    /** Apply the same float controls to a module compiled outside Slang, preserving its arithmetic decorations. */
    public static byte[] withFloat32Preservation(byte[] spv) {
        var w = new IntBufferView(spv);
        var instructions = instructions(w);
        preserveFloat32(instructions);
        return encode(w, instructions);
    }

    /** Reject a module if any declared entry point lacks SignedZeroInfNanPreserve for 32-bit arithmetic. */
    public static void requireFloat32Preservation(byte[] spv) {
        var entries = new HashSet<Integer>();
        var preserved = new HashSet<Integer>();
        boolean capable = false;
        for (int[] inst : instructions(new IntBufferView(spv))) {
            switch (inst[0] & 0xffff) {
                case OP_CAPABILITY -> capable |= inst.length == 2 && inst[1] == PRESERVE_CAPABILITY;
                case OP_ENTRY_POINT -> entries.add(inst[2]);
                case OP_EXECUTION_MODE -> {
                    if (inst.length == 4 && inst[2] == PRESERVE_MODE && inst[3] == 32) preserved.add(inst[1]);
                }
            }
        }
        if (entries.isEmpty()) throw new IllegalArgumentException("no SPIR-V entry point");
        entries.removeAll(preserved);
        if (!capable || !entries.isEmpty()) {
            throw new IllegalArgumentException("missing SignedZeroInfNanPreserve 32 capability or entry-point modes " + entries);
        }
    }

    private static List<int[]> instructions(IntBufferView w) {
        if (w.words.length < 5 || w.words[0] != MAGIC) throw new IllegalArgumentException("not little-endian SPIR-V");
        List<int[]> insts = new ArrayList<>();
        for (int i = 5; i < w.words.length; ) {
            int count = w.words[i] >>> 16;
            if (count == 0 || i + count > w.words.length) throw new IllegalArgumentException("malformed SPIR-V at word " + i);
            int[] inst = new int[count];
            System.arraycopy(w.words, i, inst, 0, count);
            insts.add(inst);
            i += count;
        }
        return insts;
    }

    private static byte[] encode(IntBufferView w, List<int[]> out) {
        int total = 5;
        for (int[] inst : out) total += inst.length;
        ByteBuffer b = ByteBuffer.allocate(total * 4).order(ByteOrder.LITTLE_ENDIAN);
        for (int k = 0; k < 5; k++) b.putInt(w.words[k]);
        for (int[] inst : out) for (int v : inst) b.putInt(v);
        return b.array();
    }

    private static void preserveFloat32(List<int[]> instructions) {
        List<Integer> entries = new ArrayList<>();
        Set<Integer> preserved = new HashSet<>();
        int capabilityEnd = 0, extensionEnd = 0, modeEnd = 0;
        boolean hasCapability = false, hasExtension = false;
        for (int i = 0; i < instructions.size(); i++) {
            int[] inst = instructions.get(i);
            int op = inst[0] & 0xFFFF;
            if (op == OP_CAPABILITY) {
                capabilityEnd = i + 1;
                hasCapability |= inst[1] == PRESERVE_CAPABILITY;
            } else if (op == OP_EXTENSION) {
                extensionEnd = i + 1;
                hasExtension |= FLOAT_CONTROLS.equals(string(inst, 1));
            } else if (op == OP_ENTRY_POINT) {
                entries.add(inst[2]);
                modeEnd = i + 1;
            } else if (op == OP_EXECUTION_MODE || op == 331) { // OpExecutionModeId
                modeEnd = i + 1;
                if (op == OP_EXECUTION_MODE && inst.length == 4 && inst[2] == PRESERVE_MODE && inst[3] == 32) preserved.add(inst[1]);
            }
        }
        if (entries.isEmpty()) throw new IllegalArgumentException("no SPIR-V entry point");
        for (int entry : entries) if (!preserved.contains(entry)) {
            instructions.add(modeEnd++, new int[] {(4 << 16) | OP_EXECUTION_MODE, entry, PRESERVE_MODE, 32});
        }
        if (!hasExtension) {
            byte[] bytes = FLOAT_CONTROLS.getBytes(StandardCharsets.US_ASCII);
            int[] extension = new int[1 + (bytes.length + 4) / 4];
            ByteBuffer string = ByteBuffer.allocate((extension.length - 1) * 4).order(ByteOrder.LITTLE_ENDIAN);
            string.put(bytes).rewind();
            string.asIntBuffer().get(extension, 1, extension.length - 1);
            extension[0] = (extension.length << 16) | OP_EXTENSION;
            instructions.add(Math.max(capabilityEnd, extensionEnd), extension);
        }
        if (!hasCapability) instructions.add(capabilityEnd, new int[] {(2 << 16) | OP_CAPABILITY, PRESERVE_CAPABILITY});
    }

    /** The nul-terminated string stored from word {@code from} of an instruction. */
    private static String string(int[] inst, int from) {
        ByteBuffer b = ByteBuffer.allocate((inst.length - from) * 4).order(ByteOrder.LITTLE_ENDIAN);
        for (int k = from; k < inst.length; k++) b.putInt(inst[k]);
        byte[] bytes = b.array();
        int n = 0;
        while (n < bytes.length && bytes[n] != 0) n++;
        return new String(bytes, 0, n, StandardCharsets.UTF_8);
    }

    private static final class IntBufferView {
        final int[] words;

        IntBufferView(byte[] bytes) {
            if (bytes.length % 4 != 0) throw new IllegalArgumentException("SPIR-V length is not a multiple of 4");
            words = new int[bytes.length / 4];
            ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN).asIntBuffer().get(words);
        }
    }
}
