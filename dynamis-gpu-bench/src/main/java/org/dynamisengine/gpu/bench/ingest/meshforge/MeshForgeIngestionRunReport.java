package org.dynamisengine.gpu.bench.ingest.meshforge;

import org.dynamisengine.gpu.bench.ingest.ValidationSummary;

/**
 * Report for one MeshForge fixture ingestion run.
 *
 * @param fixtureName fixture name
 * @param status run status
 * @param source input measured (mgi or pack)
 * @param timing segmented timings
 * @param validation upload validation summary
 * @param detail optional status detail (for example blocked or failure reason)
 */
public record MeshForgeIngestionRunReport(
    String fixtureName,
    MeshForgeIngestionStatus status,
    String source,
    MeshForgeIngestionTiming timing,
    ValidationSummary validation,
    String uploadMode,
    String completionMode,
    long uploadedBytes,
    Double uploadBandwidthGbps,
    String detail) {}
