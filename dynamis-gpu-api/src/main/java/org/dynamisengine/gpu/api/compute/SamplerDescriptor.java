package org.dynamisengine.gpu.api.compute;

import java.util.Objects;

public record SamplerDescriptor(Filter min, Filter mag, Address u, Address v, Address w) {
    public enum Filter { NEAREST, LINEAR }
    public enum Address { CLAMP, REPEAT }
    public SamplerDescriptor {
        Objects.requireNonNull(min); Objects.requireNonNull(mag);
        Objects.requireNonNull(u); Objects.requireNonNull(v); Objects.requireNonNull(w);
    }
    public static SamplerDescriptor nearestClamp() {
        return new SamplerDescriptor(Filter.NEAREST, Filter.NEAREST, Address.CLAMP, Address.CLAMP, Address.CLAMP);
    }
    public static SamplerDescriptor linearClamp() {
        return new SamplerDescriptor(Filter.LINEAR, Filter.LINEAR, Address.CLAMP, Address.CLAMP, Address.CLAMP);
    }
}
