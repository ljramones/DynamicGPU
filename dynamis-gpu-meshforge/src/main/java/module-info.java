/** Translates MeshForge geometry for the DynamisGPU graphics upload API. */
module org.dynamisengine.gpu.meshforge {
    requires transitive org.dynamisengine.gpu.api;
    requires transitive org.dynamisengine.meshforge.gpu;
    requires org.dynamisengine.meshforge;

    exports org.dynamisengine.gpu.meshforge;
}
