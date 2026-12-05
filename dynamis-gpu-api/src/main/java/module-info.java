module org.dynamisengine.gpu.api {
    requires static org.dynamisengine.vectrix;
    exports org.dynamisengine.gpu.api;
    exports org.dynamisengine.gpu.api.compute;
    exports org.dynamisengine.gpu.api.compute.kit;
    exports org.dynamisengine.gpu.api.compute.spi;
    exports org.dynamisengine.gpu.api.buffer;
    exports org.dynamisengine.gpu.api.error;
    exports org.dynamisengine.gpu.api.gpu;
    exports org.dynamisengine.gpu.api.layout;
    exports org.dynamisengine.gpu.api.resource;
    exports org.dynamisengine.gpu.api.upload;
}
