package com.example.edge_translation.benchmark

import android.util.Log

// ─────────────────────────────────────────────────────────────────────────────
// Interface
// ─────────────────────────────────────────────────────────────────────────────

/**
 * Callback interface for recording inference timing events.
 *
 * The pipeline calls these hooks at each stage boundary. The tracker implementation
 * accumulates the data for display in the Benchmark screen and for CSV / JSON export.
 *
 * ## Stage model
 * A complete translation from image involves these stages (each with a start/end pair):
 * ```
 * preprocess → ocr_detector → ocr_recognizer → translation_encoder → translation_decoder → postprocess
 * ```
 * Each stage corresponds to one of the [InferenceStage] values. Stages can be recorded
 * independently — not all stages are used in every inference path (e.g. direct text input
 * skips preprocess + detector + recognizer).
 */
interface PerformanceTracker {
    fun onStageStart(stage: InferenceStage, runId: String)
    fun onStageEnd(stage: InferenceStage, runId: String, durationMs: Long)
    fun onSessionCreated(modelId: String, backend: String, creationTimeMs: Long)
    fun onMemorySample(heapUsedMb: Float)
    fun getMetrics(): List<InferenceMetrics>
    fun getSessionMetrics(): List<SessionMetrics>
    fun getAverageRamMb(): Float
    fun getPeakRamMb(): Float
    fun reset()
}

// ─────────────────────────────────────────────────────────────────────────────
// Inline timer utility
// ─────────────────────────────────────────────────────────────────────────────

/**
 * Lightweight wall-clock timer backed by [System.nanoTime].
 * Not thread-safe — create one per inference stage.
 */
class InferenceTimer {
    private var startNs: Long = 0L

    fun start() {
        startNs = System.nanoTime()
    }

    fun elapsedMs(): Long = (System.nanoTime() - startNs) / 1_000_000L

    /** Measures the execution time of [block] in milliseconds. */
    inline fun <T> measure(block: () -> T): Pair<T, Long> {
        start()
        val result = block()
        return Pair(result, elapsedMs())
    }

    companion object {
        /** Creates a started timer. */
        fun started(): InferenceTimer = InferenceTimer().also { it.start() }
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// Default implementation — in-memory accumulator
// ─────────────────────────────────────────────────────────────────────────────

class DefaultPerformanceTracker : PerformanceTracker {

    private val tag = "PerformanceTracker"
    private val inferenceMetrics = mutableListOf<InferenceMetrics>()
    private val sessionMetrics   = mutableListOf<SessionMetrics>()
    private val ramSamplesMb     = mutableListOf<Float>()

    // Tracks ongoing stage timings until onStageEnd is called.
    private val pendingStages = mutableMapOf<String, Long>()   // key = "$runId:$stage"

    override fun onStageStart(stage: InferenceStage, runId: String) {
        pendingStages["$runId:${stage.key}"] = System.nanoTime()
    }

    override fun onStageEnd(stage: InferenceStage, runId: String, durationMs: Long) {
        pendingStages.remove("$runId:${stage.key}")
        val metric = InferenceMetrics(
            runId = runId,
            stage = stage,
            durationMs = durationMs,
            timestampMs = System.currentTimeMillis()
        )
        inferenceMetrics.add(metric)
        Log.d(tag, "[${stage.key}] $durationMs ms (run=$runId)")
    }

    override fun onSessionCreated(modelId: String, backend: String, creationTimeMs: Long) {
        val metric = SessionMetrics(
            modelId = modelId,
            backend = backend,
            creationTimeMs = creationTimeMs,
            timestampMs = System.currentTimeMillis()
        )
        sessionMetrics.add(metric)
        Log.i(tag, "Session created: $modelId / $backend in ${creationTimeMs}ms")
    }

    override fun onMemorySample(heapUsedMb: Float) {
        ramSamplesMb.add(heapUsedMb)
        Log.d(tag, "RAM sample: ${"%.1f".format(heapUsedMb)} MB")
    }

    override fun getMetrics(): List<InferenceMetrics> = inferenceMetrics.toList()

    override fun getSessionMetrics(): List<SessionMetrics> = sessionMetrics.toList()

    override fun getAverageRamMb(): Float =
        if (ramSamplesMb.isEmpty()) 0f else ramSamplesMb.average().toFloat()

    override fun getPeakRamMb(): Float =
        if (ramSamplesMb.isEmpty()) 0f else ramSamplesMb.max()

    override fun reset() {
        inferenceMetrics.clear()
        sessionMetrics.clear()
        pendingStages.clear()
        ramSamplesMb.clear()
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// No-op — used in production when benchmarking is disabled
// ─────────────────────────────────────────────────────────────────────────────

object NoOpPerformanceTracker : PerformanceTracker {
    override fun onStageStart(stage: InferenceStage, runId: String) {}
    override fun onStageEnd(stage: InferenceStage, runId: String, durationMs: Long) {}
    override fun onSessionCreated(modelId: String, backend: String, creationTimeMs: Long) {}
    override fun onMemorySample(heapUsedMb: Float) {}
    override fun getMetrics(): List<InferenceMetrics> = emptyList()
    override fun getSessionMetrics(): List<SessionMetrics> = emptyList()
    override fun getAverageRamMb(): Float = 0f
    override fun getPeakRamMb(): Float = 0f
    override fun reset() {}
}
