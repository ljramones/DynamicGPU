package org.dynamisengine.gpu.shaders;

import java.util.ArrayList;
import java.util.Comparator;
import java.util.List;
import java.util.Map;
import java.util.Set;

/**
 * A kernel's ABI from slangc's reflection: storage buffers by slot, the push-constant parameter block and the group
 * size.
 *
 * @param buffers the storage buffers in slot order
 * @param parameterName the name of the push-constant parameter block, or null when the kernel has none
 * @param parameters the block's fields in declaration order
 * @param localSize the fixed group size
 */
public record KernelAbi(List<Buffer> buffers, String parameterName, List<Parameter> parameters, int[] localSize,
        List<Constant> constants) {
    /** A storage buffer binding. */
    public record Buffer(String name, int slot) { }

    /** A field of the parameter block. */
    public record Parameter(String name, int offset, String scalarType) { }
    /** A specialization constant: Vulkan {@code constant_id} and Metal {@code function_constant} index (1.7.0). */
    public record Constant(String name, int id, String scalarType) { }

    /**
     * The parameter-block field types the runtime ABI supports: 32-bit scalars. {@code KernelLibrary} sizes the block
     * as four bytes per field, so a struct, vector, 64-bit or {@code bool} field (one byte in Metal) would give a
     * wrong block size or layout.
     */
    static final Set<String> PARAMETER_TYPES = Set.of("uint32", "int32", "float32");

    @SuppressWarnings("unchecked")
    static KernelAbi fromReflection(String json, String entry) {
        Map<String, Object> r = (Map<String, Object>) Json.parse(json);
        List<Buffer> buffers = new ArrayList<>();
        List<Parameter> params = new ArrayList<>();
        List<Constant> constants = new ArrayList<>();
        String paramName = null;
        for (Object o : (List<Object>) r.get("parameters")) {
            Map<String, Object> p = (Map<String, Object>) o;
            Map<String, Object> binding = (Map<String, Object>) p.get("binding");
            String kind = (String) binding.get("kind");
            if ("specializationConstant".equals(kind)) {
                Map<String, Object> type = (Map<String, Object>) p.get("type");
                constants.add(new Constant((String) p.get("name"), ((Double) binding.get("index")).intValue(),
                        (String) type.get("scalarType")));
            } else if ("descriptorTableSlot".equals(kind)) {
                buffers.add(new Buffer((String) p.get("name"), ((Double) binding.get("index")).intValue()));
            } else if ("pushConstantBuffer".equals(kind)) {
                paramName = (String) p.get("name");
                Map<String, Object> type = (Map<String, Object>) p.get("type");
                Map<String, Object> element = (Map<String, Object>) type.get("elementType");
                for (Object f : (List<Object>) element.get("fields")) {
                    Map<String, Object> field = (Map<String, Object>) f;
                    Map<String, Object> fb = (Map<String, Object>) field.get("binding");
                    Map<String, Object> ft = (Map<String, Object>) field.get("type");
                    String scalarType = (String) ft.get("scalarType");
                    if (!"scalar".equals(ft.get("kind")) || !PARAMETER_TYPES.contains(scalarType)) {
                        throw new IllegalArgumentException(entry + ": parameter block " + paramName + " field "
                                + field.get("name") + " is " + describe(ft) + "; parameter fields must be 32-bit scalars "
                                + PARAMETER_TYPES.stream().sorted().toList() + ". Flatten structs and vectors into "
                                + "scalar fields, and pass booleans as uint32.");
                    }
                    params.add(new Parameter((String) field.get("name"), ((Double) fb.get("offset")).intValue(),
                            scalarType));
                }
            }
        }
        buffers.sort(Comparator.comparingInt(Buffer::slot));
        for (Object o : (List<Object>) r.get("entryPoints")) {
            Map<String, Object> ep = (Map<String, Object>) o;
            if (entry.equals(ep.get("name"))) {
                List<Object> size = (List<Object>) ep.get("threadGroupSize");
                int[] local = new int[size.size()];
                for (int k = 0; k < local.length; k++) local[k] = ((Double) size.get(k)).intValue();
                return new KernelAbi(List.copyOf(buffers), paramName, List.copyOf(params), local,
                        constants.stream().sorted(Comparator.comparingInt(Constant::id)).toList());
            }
        }
        throw new IllegalArgumentException("entry point " + entry + " not in the reflection");
    }

    /** A reflected type, for error messages: {@code scalar float64}, {@code vector of 3 float32}, {@code struct}. */
    @SuppressWarnings("unchecked")
    private static String describe(Map<String, Object> type) {
        Object kind = type.get("kind");
        if ("scalar".equals(kind)) return "scalar " + type.get("scalarType");
        if ("vector".equals(kind) && type.get("elementType") instanceof Map<?, ?> element) {
            Object count = type.get("elementCount");
            String n = count instanceof Double d ? String.valueOf(d.intValue()) : String.valueOf(count);
            return "vector of " + n + " " + ((Map<String, Object>) element).get("scalarType");
        }
        return String.valueOf(kind);
    }
}
