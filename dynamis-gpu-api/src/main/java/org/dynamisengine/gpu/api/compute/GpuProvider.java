package org.dynamisengine.gpu.api.compute;
import java.util.List;
import java.util.ServiceLoader;
/** Discovery is explicit: constructing an unused provider must not load native libraries. */
public interface GpuProvider {
    /** Installed compute providers. Discovery leaves native enumeration to the selected provider. */
    static List<GpuProvider> installed() {
        return ServiceLoader.load(GpuProvider.class).stream().map(ServiceLoader.Provider::get).toList();
    }

    Backend backend();
    List<GpuAdapter> adapters();
}
