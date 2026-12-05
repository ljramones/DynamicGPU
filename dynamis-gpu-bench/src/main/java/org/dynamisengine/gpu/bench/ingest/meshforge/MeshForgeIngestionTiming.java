package org.dynamisengine.gpu.bench.ingest.meshforge;

/**
 * End-to-end MeshForge -> upload timing segments.
 *
 * @param fixtureLoadNanos MGI decode or direct packing time
 * @param bridgeConversionNanos payload-to-plan conversion time
 * @param uploadExecutionNanos upload execution and validation time, or {@code -1} when unavailable
 * @param totalIngestionNanos total ingestion time
 */
public record MeshForgeIngestionTiming(
    long fixtureLoadNanos,
    long bridgeConversionNanos,
    long uploadExecutionNanos,
    long totalIngestionNanos) {
  public boolean hasUploadTiming() {
    return uploadExecutionNanos >= 0L;
  }
}
