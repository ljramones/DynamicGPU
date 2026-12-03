/** Converts MeshForge runtime payloads into DynamisGPU upload plans. */
module org.dynamisengine.gpu.meshforge {
    requires transitive org.dynamisengine.gpu.api;
    requires transitive org.dynamisengine.meshforge.runtime;
    requires org.dynamisengine.meshforge;

    exports org.dynamisengine.gpu.meshforge;
}
