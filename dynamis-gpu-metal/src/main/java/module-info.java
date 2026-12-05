module org.dynamisengine.gpu.metal {
    requires transitive org.dynamisengine.gpu.api;
    exports org.dynamisengine.gpu.metal;
    provides org.dynamisengine.gpu.api.compute.GpuProvider with org.dynamisengine.gpu.metal.MetalProvider;
}
