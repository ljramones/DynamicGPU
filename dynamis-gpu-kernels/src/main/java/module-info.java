/** General data-parallel algorithms on the public compute API. */
module org.dynamisengine.gpu.kernels {
    requires transitive org.dynamisengine.gpu.api;
    exports org.dynamisengine.gpu.kernels;
    opens org.dynamisengine.gpu.kernels.kernels to org.dynamisengine.gpu.api;
}
