package com.example.edge_translation.benchmark

import com.example.edge_translation.models.BenchmarkResult
import kotlinx.serialization.Serializable

// ─────────────────────────────────────────────────────────────────────────────
// Stage enumeration
// ─────────────────────────────────────────────────────────────────────────────

/**
 * Each stage in the OCR → Translation pipeline that is independently timed.
 *
 * [key] is the stable string identifier used in serialized output and CSV headers.
 * Do not change [key] values without a corresponding migration in the export layer.
 */
enum class InferenceStage(val key: String, val displayName: String) {
    PREPROCESS("preprocess", "Image Preprocess"),
    OCR_DETECTOR("ocr_detector", "OCR Detector"),
    OCR_RECOGNIZER("ocr_recognizer", "OCR Recognizer"),
    TRANSLATION_ENCODER("translation_encoder", "Translation Encoder"),
    TRANSLATION_DECODER("translation_decoder", "Translation Decoder"),
    POSTPROCESS("postprocess", "Postprocess");

    companion object {
        fun fromKey(key: String): InferenceStage? = entries.find { it.key == key }
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// Per-inference record
// ─────────────────────────────────────────────────────────────────────────────

/**
 * Single timing measurement for one [InferenceStage] within one inference run.
 *
 * Multiple [InferenceMetrics] with the same [runId] form a complete inference breakdown.
 * Use [LatencyBreakdown.from] to aggregate them into a human-readable summary.
 */
@Serializable
data class InferenceMetrics(
    val runId: String,
    val stage: InferenceStage,
    val durationMs: Long,
    val timestampMs: Long
)

// ─────────────────────────────────────────────────────────────────────────────
// Per-run breakdown (aggregated from InferenceMetrics)
// ─────────────────────────────────────────────────────────────────────────────

/**
 * Aggregated latency breakdown for one complete inference run.
 * Built from a list of [InferenceMetrics] that share the same [runId].
 */
@Serializable
data class LatencyBreakdown(
    val runId: String,
    val preprocessMs: Long = 0L,
    val ocrDetectorMs: Long = 0L,
    val ocrRecognizerMs: Long = 0L,
    val translationEncoderMs: Long = 0L,
    val translationDecoderMs: Long = 0L,
    val postprocessMs: Long = 0L
) {
    val totalMs: Long get() =
        preprocessMs + ocrDetectorMs + ocrRecognizerMs +
            translationEncoderMs + translationDecoderMs + postprocessMs

    companion object {
        fun from(metrics: List<InferenceMetrics>, runId: String): LatencyBreakdown {
            val forRun = metrics.filter { it.runId == runId }.associateBy { it.stage }
            return LatencyBreakdown(
                runId = runId,
                preprocessMs = forRun[InferenceStage.PREPROCESS]?.durationMs ?: 0L,
                ocrDetectorMs = forRun[InferenceStage.OCR_DETECTOR]?.durationMs ?: 0L,
                ocrRecognizerMs = forRun[InferenceStage.OCR_RECOGNIZER]?.durationMs ?: 0L,
                translationEncoderMs = forRun[InferenceStage.TRANSLATION_ENCODER]?.durationMs ?: 0L,
                translationDecoderMs = forRun[InferenceStage.TRANSLATION_DECODER]?.durationMs ?: 0L,
                postprocessMs = forRun[InferenceStage.POSTPROCESS]?.durationMs ?: 0L
            )
        }
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// Aggregate statistics across many runs of the same model
// ─────────────────────────────────────────────────────────────────────────────

/**
 * Statistical summary of [InferenceMetrics] for one (modelId, backend, stage) combination
 * across multiple runs. Produced by [ModelMetrics.from].
 */
@Serializable
data class ModelMetrics(
    val modelId: String,
    val backend: String,
    val stage: InferenceStage,
    val sampleCount: Int,
    val avgMs: Double,
    val minMs: Long,
    val maxMs: Long,
    val p50Ms: Long,
    val p95Ms: Long
) {
    companion object {
        /**
         * Computes statistics for a single [modelId] + [backend] + [stage] triple.
         * Returns null if no matching samples exist.
         */
        fun from(
            metrics: List<InferenceMetrics>,
            modelId: String,
            backend: String,
            stage: InferenceStage
        ): ModelMetrics? {
            val samples = metrics
                .filter { it.stage == stage }
                .map { it.durationMs }
                .sorted()
            if (samples.isEmpty()) return null
            return ModelMetrics(
                modelId = modelId,
                backend = backend,
                stage = stage,
                sampleCount = samples.size,
                avgMs = samples.average(),
                minMs = samples.first(),
                maxMs = samples.last(),
                p50Ms = samples[samples.size / 2],
                p95Ms = samples[(samples.size * 0.95).toInt().coerceAtMost(samples.size - 1)]
            )
        }
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// Session creation record
// ─────────────────────────────────────────────────────────────────────────────

/**
 * Records how long session creation took for a given model + backend combination.
 * High creation time (>500ms) typically indicates model loading from a slow storage path
 * rather than session compilation overhead. Compare across backends and devices.
 */
@Serializable
data class SessionMetrics(
    val modelId: String,
    val backend: String,
    val creationTimeMs: Long,
    val timestampMs: Long
)

// ─────────────────────────────────────────────────────────────────────────────
// Helpers to convert to BenchmarkResult (UI data class)
// ─────────────────────────────────────────────────────────────────────────────

/**
 * Converts a [LatencyBreakdown] to a [BenchmarkResult] for display in the Benchmark screen.
 * Memory usage is sampled separately and passed as [memoryUsageMb].
 */
fun LatencyBreakdown.toBenchmarkResult(
    backend: String,
    memoryUsageMb: Float = 0f,
    timestamp: Long = 0L
): BenchmarkResult = BenchmarkResult(
    backend = backend,
    ocrDetectorMs = ocrDetectorMs,
    ocrRecognizerMs = ocrRecognizerMs,
    translationEncoderMs = translationEncoderMs,
    translationDecoderMs = translationDecoderMs,
    inferenceTimeMs = ocrDetectorMs + ocrRecognizerMs + translationEncoderMs + translationDecoderMs,
    preprocessTimeMs = preprocessMs,
    postprocessTimeMs = postprocessMs,
    totalTimeMs = totalMs,
    memoryUsageMb = memoryUsageMb,
    timestamp = timestamp
)
