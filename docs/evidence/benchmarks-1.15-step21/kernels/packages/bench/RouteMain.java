package org.dynamisengine.gpu.primitives;
public final class RouteMain {
    public static void main(String[] args) {
        AttentionF16.step21Route(3);
        var test = new DecodePipelineFallbackTest();
        test.cachesTheFixedTreeForOnlyTheUnsupportedTier();
        test.exactPagedDecodeChecksBoundsLayoutsAndCreationMode();
        test.exactPagedDecodeRespectsAdapterAndPipelineSupport();
        System.out.println("PASS 3 CPU-driver public-dispatch tests, including scope lifetime, range, FP32, masks, backend, core count, subgroup features, compiler failures and exact pipeline close");
    }
}
