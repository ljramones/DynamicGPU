package org.dynamisengine.gpu.primitives;
/** Runs only the replay regression against the sealed candidate classpath. */
public final class Step19ReplayMain {
    public static void main(String[] args) {
        var test = new PageAddressReplayTest();
        test.open();
        try { test.mutatedFullPartitionRecordingMatchesOrdinaryDecode(); }
        finally { test.close(); }
        System.out.println("PASS replay: eight parameter/grid combinations matched the ordinary FP32 split partials byte for byte");
    }
}
