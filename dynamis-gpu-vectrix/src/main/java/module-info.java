/** GPU data written from Vectrix types: transform layouts and writers, and instance submission. */
module org.dynamisengine.gpu.vectrix {
    requires transitive org.dynamisengine.vectrix;
    requires transitive org.dynamisengine.vectrix.render;
    requires transitive org.dynamisengine.gpu.api;
    opens org.dynamisengine.gpu.vectrix.kernels to org.dynamisengine.gpu.api;
    exports org.dynamisengine.gpu.vectrix;
}
