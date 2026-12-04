package org.dynamisengine.gpu.api.compute.spi;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.HashMap;
import java.util.Map;

/**
 * Facts read from a SPIR-V module without a driver: the group-shared memory it declares.
 *
 * @since 1.7.0
 */
public final class SpirvModule {
    private static final int MAGIC = 0x07230203;
    private static final int OP_TYPE_BOOL = 20, OP_TYPE_INT = 21, OP_TYPE_FLOAT = 22, OP_TYPE_VECTOR = 23,
            OP_TYPE_MATRIX = 24, OP_TYPE_ARRAY = 28, OP_TYPE_STRUCT = 30, OP_TYPE_POINTER = 32, OP_CONSTANT = 43,
            OP_SPEC_CONSTANT = 50, OP_VARIABLE = 59;
    private static final int WORKGROUP = 4;

    private final Map<Integer, Long> alignment = new HashMap<>();
    private final Map<Integer, Long> sizes = new HashMap<>(), constants = new HashMap<>();
    private final Map<Integer, int[]> types = new HashMap<>(), expressions = new HashMap<>();
    private final Map<Integer, Integer> specIds = new HashMap<>(), strides = new HashMap<>();
    private record Member(int type, int index) {}
    private final Map<Member, Integer> offsets = new HashMap<>(), matrixStrides = new HashMap<>();
    private final java.util.Set<Member> rowMajor = new java.util.HashSet<>();
    private final Map<Integer, Integer> specialization;

    private SpirvModule(Map<Integer, Integer> specialization) { this.specialization = specialization; }

    /**
     * The bytes of the module's Workgroup-storage variables (Slang {@code groupshared}): scalars at their width (bools
     * as 4 bytes), explicit layout offsets and strides where present, otherwise naturally aligned array elements
     * and structure members. This overload uses the default specialization constants.
     */
    public static long workgroupBytes(byte[] spirv) {
        return workgroupBytes(spirv, Map.of());
    }

    /** Workgroup storage with specialization values keyed by SpecId, as supplied to VkSpecializationInfo. */
    public static long workgroupBytes(byte[] spirv, Map<Integer, Integer> specialization) {
        return new SpirvModule(specialization).read(spirv);
    }

    private long read(byte[] spirv) {
        if (spirv.length < 20 || spirv.length % 4 != 0) throw new IllegalArgumentException("not a SPIR-V module");
        ByteBuffer b = ByteBuffer.wrap(spirv).order(ByteOrder.LITTLE_ENDIAN);
        if (b.getInt(0) != MAGIC) {
            b.order(ByteOrder.BIG_ENDIAN);
            if (b.getInt(0) != MAGIC) throw new IllegalArgumentException("not a SPIR-V module");
        }
        Map<Integer, Integer> pointee = new HashMap<>();
        long total = 0;
        boolean explicitLayout = false;
        java.util.List<Integer> workgroupPointers = new java.util.ArrayList<>();
        for (int at = 20; at < spirv.length;) {
            int word = b.getInt(at), count = word >>> 16, op = word & 0xFFFF;
            if (count == 0 || at + count * 4 > spirv.length) throw new IllegalArgumentException("truncated SPIR-V instruction at " + at);
            int[] w = new int[count];
            for (int i = 0; i < count; i++) w[i] = b.getInt(at + 4 * i);
            switch (op) {
                case 17 -> { if (w[1] == 4428) explicitLayout = true; } // WorkgroupMemoryExplicitLayoutKHR
                case 71 -> { // OpDecorate
                    if (w[2] == 1) specIds.put(w[1], w[3]);
                    if (w[2] == 6) strides.put(w[1], w[3]);
                }
                case 72 -> { // OpMemberDecorate
                    var member = new Member(w[1], w[2]);
                    if (w[3] == 35) offsets.put(member, w[4]);
                    if (w[3] == 7) matrixStrides.put(member, w[4]);
                    if (w[3] == 4) rowMajor.add(member);
                }
                case OP_TYPE_BOOL -> sizes.put(w[1], 4L);
                case OP_TYPE_INT, OP_TYPE_FLOAT -> sizes.put(w[1], (long) w[2] / 8);
                case OP_TYPE_VECTOR, OP_TYPE_MATRIX, OP_TYPE_ARRAY, OP_TYPE_STRUCT -> types.put(w[1], w);
                case 41, 42, OP_CONSTANT, 48, 49, OP_SPEC_CONSTANT, 52 -> expressions.put(w[2], w);
                case OP_TYPE_POINTER -> { if (w[2] == WORKGROUP) pointee.put(w[1], w[3]); }
                case OP_VARIABLE -> { if (w[3] == WORKGROUP) workgroupPointers.add(w[1]); }
                default -> { }
            }
            at += count * 4;
        }
        for (int pointer : workgroupPointers) {
            Integer type = pointee.get(pointer);
            if (type == null) throw new IllegalArgumentException("Workgroup variable of unknown pointer type %" + pointer);
            long bytes = size(type);
            total = explicitLayout ? Math.max(total, bytes) : Math.addExact(total, bytes);
        }
        return total;
    }

    private long size(int type) {
        Long known = sizes.get(type);
        if (known != null) return known;
        int[] w = types.get(type);
        if (w == null) throw new IllegalArgumentException("Unsized Workgroup type %" + type);
        long bytes = switch (w[0] & 0xffff) {
            case OP_TYPE_VECTOR -> Math.multiplyExact(size(w[2]), Integer.toUnsignedLong(w[3]));
            case OP_TYPE_MATRIX -> Math.multiplyExact(arrayStride(w[2]), Integer.toUnsignedLong(w[3]));
            case OP_TYPE_ARRAY -> Math.multiplyExact(strides.containsKey(type) ? Integer.toUnsignedLong(strides.get(type))
                    : arrayStride(w[2]), length(w[3]));
            case OP_TYPE_STRUCT -> {
                long end = 0;
                for (int i = 2; i < w.length; i++) {
                    Member member = new Member(type, i - 2);
                    long at = offsets.containsKey(member) ? Integer.toUnsignedLong(offsets.get(member)) : roundUp(end, alignment(w[i]));
                    long memberSize = matrixStrides.containsKey(member) ? matrixSize(w[i], member) : size(w[i]);
                    end = Math.max(end, Math.addExact(at, memberSize));
                }
                yield end;
            }
            default -> throw new IllegalArgumentException("Unsupported Workgroup type %" + type);
        };
        sizes.put(type, bytes);
        return bytes;
    }

    private static long roundUp(long bytes, long multiple) {
        return Math.multiplyExact(Math.ceilDiv(bytes, multiple), multiple);
    }

    private long arrayStride(int type) { return roundUp(size(type), alignment(type)); }

    private long alignment(int type) {
        Long cached = alignment.get(type);
        if (cached != null) return cached;
        int[] w = types.get(type);
        if (w == null) return size(type);
        long a = switch (w[0] & 0xffff) {
            case OP_TYPE_VECTOR -> Math.multiplyExact(size(w[2]), w[3] == 3 ? 4 : w[3]);
            case OP_TYPE_ARRAY, OP_TYPE_MATRIX -> alignment(w[2]);
            default -> {
                long max = 1;
                for (int i = 2; i < w.length; i++) max = Math.max(max, alignment(w[i]));
                yield max;
            }
        };
        alignment.put(type, a);
        return a;
    }

    private long matrixSize(int type, Member member) {
        int[] w = types.get(type);
        if (w == null) throw new IllegalArgumentException("Unsized matrix %" + type);
        if ((w[0] & 0xffff) == OP_TYPE_ARRAY && strides.containsKey(type)) return size(type);
        if ((w[0] & 0xffff) != OP_TYPE_MATRIX) throw new IllegalArgumentException("Unknown matrix layout %" + type);
        int count = rowMajor.contains(member) ? types.get(w[2])[3] : w[3];
        return Math.multiplyExact(Integer.toUnsignedLong(count), Integer.toUnsignedLong(matrixStrides.get(member)));
    }

    private long length(int id) {
        long n = constant(id);
        if (n <= 0) throw new IllegalArgumentException("Workgroup array length must fit a positive long");
        return n;
    }

    private long constant(int id) {
        Long cached = constants.get(id);
        if (cached != null) return cached;
        int[] w = expressions.get(id);
        if (w == null) throw new IllegalArgumentException("Unknown Workgroup array length expression %" + id);
        int width = Math.toIntExact(8 * size(w[1]));
        Integer specId = specIds.get(id);
        Integer override = specId == null ? null : specialization.get(specId);
        long value;
        if (override != null) {
            value = Integer.toUnsignedLong(override);
        } else {
            value = switch (w[0] & 0xffff) {
                case 41, 48 -> 1;
                case 42, 49 -> 0;
                case OP_CONSTANT, OP_SPEC_CONSTANT -> Integer.toUnsignedLong(w[3]) | (width == 64 ? (long) w[4] << 32 : 0);
                case 52 -> operation(w);
                default -> throw new IllegalArgumentException("Unsupported array bound %" + id);
            };
        }
        value = width < 64 ? value & ((1L << width) - 1) : value;
        constants.put(id, value);
        return value;
    }

    private long signed(int id, long value) {
        int shift = 64 - Math.toIntExact(8 * size(expressions.get(id)[1]));
        return (value << shift) >> shift;
    }

    // Integer and boolean OpSpecConstantOp expressions that can size a Workgroup array.
    // An unsupported expression makes the requirement unknown and excludes that staging variant.
    private long operation(int[] w) {
        long a = constant(w[4]);
        long b = w.length > 5 ? constant(w[5]) : 0;
        return switch (w[3]) {
            case 113, 124 -> a; // UConvert, Bitcast
            case 114 -> signed(w[4], a);
            case 126 -> -a;
            case 128 -> a + b;
            case 130 -> a - b;
            case 132 -> a * b;
            case 134 -> Long.divideUnsigned(a, b);
            case 135 -> signed(w[4], a) / signed(w[5], b);
            case 137 -> Long.remainderUnsigned(a, b);
            case 138 -> signed(w[4], a) % signed(w[5], b);
            case 139 -> Math.floorMod(signed(w[4], a), signed(w[5], b));
            case 164, 170 -> a == b ? 1 : 0;
            case 165, 171 -> a != b ? 1 : 0;
            case 166 -> a != 0 || b != 0 ? 1 : 0;
            case 167 -> a != 0 && b != 0 ? 1 : 0;
            case 168 -> a == 0 ? 1 : 0;
            case 169 -> a != 0 ? b : constant(w[6]);
            case 172 -> Long.compareUnsigned(a, b) > 0 ? 1 : 0;
            case 173 -> signed(w[4], a) > signed(w[5], b) ? 1 : 0;
            case 174 -> Long.compareUnsigned(a, b) >= 0 ? 1 : 0;
            case 175 -> signed(w[4], a) >= signed(w[5], b) ? 1 : 0;
            case 176 -> Long.compareUnsigned(a, b) < 0 ? 1 : 0;
            case 177 -> signed(w[4], a) < signed(w[5], b) ? 1 : 0;
            case 178 -> Long.compareUnsigned(a, b) <= 0 ? 1 : 0;
            case 179 -> signed(w[4], a) <= signed(w[5], b) ? 1 : 0;
            case 194 -> a >>> b;
            case 195 -> signed(w[4], a) >> b;
            case 196 -> a << b;
            case 197 -> a | b;
            case 198 -> a ^ b;
            case 199 -> a & b;
            case 200 -> ~a;
            default -> throw new IllegalArgumentException("Unsupported Workgroup specialization operation " + w[3]);
        };
    }
}
