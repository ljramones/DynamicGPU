package org.dynamisengine.gpu.noise;

import com.cognitivedynamics.noisegen.FastNoiseLite;
import com.cognitivedynamics.noisegen.graph.NoiseNode;
import com.cognitivedynamics.noisegen.graph.nodes.combiner.*;
import com.cognitivedynamics.noisegen.graph.nodes.modifier.*;
import com.cognitivedynamics.noisegen.graph.nodes.source.*;
import com.cognitivedynamics.noisegen.shaders.NoiseShaders;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.BitSet;
import java.util.IdentityHashMap;
import java.util.List;
import org.dynamisengine.gpu.api.compute.kit.Checks;

/** Compiles a graph in dependency order and assigns reusable per-point float slots. */
final class GraphProgram {
    static final int SLOTS = 32;
    private static final int WORDS = 5;

    // The opcodes match noise_graph_body.slang. operands counts references in the first operand words.
    private enum Op {
        SOURCE(0, 0), CONSTANT(1, 0), ADD(2, 2), SUBTRACT(3, 2), MULTIPLY(4, 2), MIN(5, 2), MAX(6, 2),
        ABS(7, 1), INVERT(8, 1), CLAMP(9, 1), BLEND(10, 3);

        final int code, operands;
        Op(int code, int operands) { this.code = code; this.operands = operands; }
    }

    private static Op operation(NoiseNode node) {
        return switch (node) {
            case SimplexSourceNode n -> Op.SOURCE;
            case PerlinSourceNode n -> Op.SOURCE;
            case ValueSourceNode n -> Op.SOURCE;
            case CellularSourceNode n -> Op.SOURCE;
            case SettingsSourceNode n -> Op.SOURCE;
            case ConstantNode n -> Op.CONSTANT;
            case AddNode n -> Op.ADD;
            case SubtractNode n -> Op.SUBTRACT;
            case MultiplyNode n -> Op.MULTIPLY;
            case MinNode n -> Op.MIN;
            case MaxNode n -> Op.MAX;
            case AbsoluteNode n -> Op.ABS;
            case InvertNode n -> Op.INVERT;
            case ClampNode n -> Op.CLAMP;
            case BlendNode n -> Op.BLEND;
            default -> throw new IllegalArgumentException("Unsupported GPU graph node: " + node.getClass().getName());
        };
    }

    private static final class Frame {
        final NoiseNode node;
        final Op op;
        final List<NoiseNode> children;
        int next;

        Frame(NoiseNode node) {
            this.node = node;
            op = operation(node);
            children = switch (node) {
                case CombinerNode n -> List.of(n.getInputA(), n.getInputB());
                case BlendNode n -> List.of(n.getInputA(), n.getInputB(), n.getControl());
                case ModifierNode n -> List.of(n.getSource());
                default -> List.of();
            };
        }
    }

    private record Instruction(Op op, int[] args) { }

    private final int[] words;
    private final List<GpuNoise.Settings> sources;
    final int instructions;

    private GraphProgram(List<Instruction> steps, List<GpuNoise.Settings> sources) {
        this.sources = List.copyOf(sources);
        instructions = steps.size();
        int table = Math.multiplyExact(instructions, WORDS);
        words = new int[Math.addExact(table, Math.multiplyExact(sources.size(), NoiseShaders.SETTINGS_WORDS))];
        int[] slots = new int[instructions];
        int[] uses = new int[instructions];
        for (var s : steps) {
            for (int j = 0; j < s.op.operands; j++) uses[s.args[j]]++;
        }
        var available = new BitSet(SLOTS);
        available.set(0, SLOTS);
        for (int i = 0; i < instructions; i++) {
            var s = steps.get(i);
            int pos = i * WORDS;
            words[pos] = s.op.code;
            System.arraycopy(s.args, 0, words, pos + 2, 3);
            for (int j = 0; j < s.op.operands; j++) {
                int child = s.args[j];
                words[pos + 2 + j] = slots[child];
                if (--uses[child] == 0) available.set(slots[child]);
            }
            if (s.op == Op.SOURCE) words[pos + 2] = table + s.args[0] * NoiseShaders.SETTINGS_WORDS;
            int slot = available.nextSetBit(0);
            if (slot < 0) throw new IllegalArgumentException("GPU graph needs more than " + SLOTS + " simultaneously live values");
            available.clear(slot);
            slots[i] = slot;
            words[pos + 1] = slot;
        }
        for (var source : sources) {
            int[] settings = source.words();
            System.arraycopy(settings, 0, words, table, settings.length);
            table += settings.length;
        }
    }

    static GraphProgram compile(NoiseNode root) {
        Checks.notNull(root, "root");
        var indices = new IdentityHashMap<NoiseNode, Integer>();
        var steps = new ArrayList<Instruction>();
        var sources = new ArrayList<GpuNoise.Settings>();
        var stack = new ArrayDeque<Frame>();
        stack.push(new Frame(root));
        indices.put(root, -1);
        while (!stack.isEmpty()) {
            Frame f = stack.peek();
            if (f.next < f.children.size()) {
                NoiseNode child = f.children.get(f.next++);
                Integer id = indices.putIfAbsent(child, -1);
                if (id == null) stack.push(new Frame(child));
                else if (id == -1) throw new IllegalArgumentException("Cycle in GPU noise graph");
                continue;
            }
            stack.pop();
            int[] args = new int[3];
            for (int i = 0; i < f.children.size(); i++) args[i] = indices.get(f.children.get(i));
            switch (f.op) {
                case SOURCE -> {
                    args[0] = sources.size();
                    sources.add(settings(f.node));
                }
                case CONSTANT -> args[0] = bits(((ConstantNode) f.node).getValue(), "constant");
                case CLAMP -> {
                    var clamp = (ClampNode) f.node;
                    args[1] = bits(clamp.getMin(), "clamp minimum");
                    args[2] = bits(clamp.getMax(), "clamp maximum");
                }
                default -> { }
            }
            indices.put(f.node, steps.size());
            steps.add(new Instruction(f.op, args));
        }
        return new GraphProgram(steps, sources);
    }

    private static GpuNoise.Settings settings(NoiseNode node) {
        if (node instanceof SettingsSourceNode n) return GpuNoise.Settings.of(n.getSettings().toNoise());
        var noise = new FastNoiseLite();
        noise.SetFrequency(fp32(((SourceNode) node).getFrequency(), "source frequency"));
        switch (node) {
            case SimplexSourceNode n -> {
                noise.SetNoiseType(n.isSmooth() ? FastNoiseLite.NoiseType.OpenSimplex2S : FastNoiseLite.NoiseType.OpenSimplex2);
                noise.SetRotationType3D(FastNoiseLite.RotationType3D.valueOf(n.getRotation().name()));
            }
            case PerlinSourceNode n -> noise.SetNoiseType(FastNoiseLite.NoiseType.Perlin);
            case ValueSourceNode n -> noise.SetNoiseType(n.isCubic() ? FastNoiseLite.NoiseType.ValueCubic : FastNoiseLite.NoiseType.Value);
            case CellularSourceNode n -> {
                noise.SetNoiseType(FastNoiseLite.NoiseType.Cellular);
                noise.SetCellularDistanceFunction(FastNoiseLite.CellularDistanceFunction.valueOf(n.getDistanceFunction().name()));
                noise.SetCellularReturnType(FastNoiseLite.CellularReturnType.valueOf(n.getReturnType().name()));
                noise.SetCellularJitter(fp32(n.getJitterModifier(), "cellular jitter"));
            }
            default -> throw new AssertionError(node.getClass());
        }
        return GpuNoise.Settings.of(noise);
    }

    private static float fp32(double value, String name) {
        float result = (float) value;
        if (!Float.isFinite(result)) throw new IllegalArgumentException(name + " exceeds finite FP32: " + value);
        return result;
    }

    private static int bits(double value, String name) { return Float.floatToRawIntBits(fp32(value, name)); }

    void checkReach(double maxAbs) {
        for (var source : sources) GpuNoise.checkLattice(source, maxAbs, "graph source");
    }

    long bytes() { return (long) words.length * Integer.BYTES; }

    void write(ByteBuffer target) {
        target.order(ByteOrder.LITTLE_ENDIAN).asIntBuffer().put(words);
    }
}
