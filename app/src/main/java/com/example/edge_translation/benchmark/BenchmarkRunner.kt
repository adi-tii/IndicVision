package com.example.edge_translation.benchmark

import android.content.Context
import android.graphics.Bitmap
import android.os.Debug
import com.example.edge_translation.models.BackendType
import com.example.edge_translation.models.BenchmarkResult
import com.example.edge_translation.models.ModelManager
import com.example.edge_translation.ocr.EasyOcrEngine
import com.example.edge_translation.runtime.OrtRuntimeManager
import com.example.edge_translation.translation.IndicTransEngine
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext

interface BenchmarkRunner {
    suspend fun run(backend: BackendType): BenchmarkResult
    suspend fun runAll(): List<BenchmarkResult>
}

// ── Placeholder (returns zeros — used until real models are ready) ─────────

class PlaceholderBenchmarkRunner : BenchmarkRunner {
    override suspend fun run(backend: BackendType): BenchmarkResult =
        BenchmarkResult(
            backend = backend.name,
            inferenceTimeMs = 0L,
            preprocessTimeMs = 0L,
            postprocessTimeMs = 0L,
            totalTimeMs = 0L,
            memoryUsageMb = 0f
        )

    override suspend fun runAll(): List<BenchmarkResult> =
        BackendType.entries.map { run(it) }
}

// ── Real implementation ────────────────────────────────────────────────────

/**
 * Runs the full OCR + Translation pipeline with a live [DefaultPerformanceTracker] and
 * returns actual per-stage timings for the given [BackendType].
 *
 * ## Test inputs
 * - OCR: a 640×480 white bitmap. The CRAFT detector processes it fully (real inference timing)
 *   even though no text regions are returned. The recognizer stage will report 0 ms because
 *   no crops are produced — this is expected behaviour for a blank test image.
 * - Translation: "नमस्ते दुनिया" (Hindi "Hello World"). Exercises the full encoder → decoder loop.
 *
 * ## Warm-up
 * One warm-up pass is run before the timed measurement pass. The warm-up loads ONNX sessions
 * into memory (and copies large models to filesDir on first run) so the measurement reflects
 * pure inference latency rather than cold-start I/O.
 *
 * If model assets are missing, each stage silently returns 0 ms (sessions return null).
 */
class RealBenchmarkRunner(
    private val context: Context,
    private val modelManager: ModelManager,
    private val runtimeManager: OrtRuntimeManager
) : BenchmarkRunner {

    // A non-blank test bitmap: white background with a thin black horizontal bar.
    // This ensures CRAFT runs a real forward pass. Note: CRAFT rarely detects non-text
    // shapes, so recognizer time remains near-zero. For a true recognizer benchmark,
    // replace with an actual image asset (e.g. assets/benchmark/test_hindi.png).
    private val testBitmap: Bitmap by lazy {
        Bitmap.createBitmap(640, 100, Bitmap.Config.ARGB_8888).also { bmp ->
            bmp.eraseColor(android.graphics.Color.WHITE)
            val mid = bmp.height / 2
            for (x in 0 until bmp.width) {
                for (y in mid - 2..mid + 2) bmp.setPixel(x, y, android.graphics.Color.BLACK)
            }
        }
    }

    // "Good morning" in Hindi — short, clean, exercises encoder+decoder without looping.
    private val testText = "सुप्रभात"

    // Number of timed measurement passes. Min/max are trimmed; the middle passes are averaged.
    // Reduces variance from GC pauses, thermal throttling, and OS scheduling jitter.
    private val measurementPasses = 3

    override suspend fun run(backend: BackendType): BenchmarkResult = withContext(Dispatchers.IO) {
        val prevBackend = runtimeManager.getActiveBackend()
        runtimeManager.switchBackend(backend)

        try {
            val tracker = DefaultPerformanceTracker()
            val ocrEngine   = EasyOcrEngine(context, modelManager, tracker)
            val transEngine = IndicTransEngine(context, modelManager, tracker)

            // Warm-up: load sessions and let JIT stabilise; timings discarded
            runCatching { ocrEngine.extractText(testBitmap, "hi") }
            runCatching { transEngine.translate(testText, "hi", "en") }

            // Measurement passes — collect wall-clock times and per-stage metrics
            val wallTimes = LongArray(measurementPasses)
            val ramSamples = mutableListOf<Float>()
            var lastByStage = emptyMap<InferenceStage, InferenceMetrics>()

            for (pass in 0 until measurementPasses) {
                tracker.reset()
                val wallStart = System.currentTimeMillis()
                ramSamples.add(samplePssMb())
                runCatching { ocrEngine.extractText(testBitmap, "hi") }
                ramSamples.add(samplePssMb())
                runCatching { transEngine.translate(testText, "hi", "en") }
                ramSamples.add(samplePssMb())
                wallTimes[pass] = System.currentTimeMillis() - wallStart
                lastByStage = tracker.getMetrics().associateBy { it.stage }
            }

            // Trim min and max, average the rest (or just use the middle pass for 3 passes)
            val sortedTimes = wallTimes.sorted()
            val trimmed = if (sortedTimes.size > 2) sortedTimes.drop(1).dropLast(1) else sortedTimes
            val wallMs = trimmed.average().toLong()

            val heapMb = (Runtime.getRuntime().totalMemory() - Runtime.getRuntime().freeMemory()) /
                         (1024f * 1024f)
            val avgRamMb  = if (ramSamples.isEmpty()) 0f else ramSamples.average().toFloat()
            val peakRamMb = if (ramSamples.isEmpty()) 0f else ramSamples.max()

            val detectorMs    = lastByStage[InferenceStage.OCR_DETECTOR]?.durationMs        ?: 0L
            val recognizerMs  = lastByStage[InferenceStage.OCR_RECOGNIZER]?.durationMs      ?: 0L
            val preprocessMs  = lastByStage[InferenceStage.PREPROCESS]?.durationMs          ?: 0L
            val encoderMs     = lastByStage[InferenceStage.TRANSLATION_ENCODER]?.durationMs ?: 0L
            val decoderMs     = lastByStage[InferenceStage.TRANSLATION_DECODER]?.durationMs ?: 0L
            val postprocessMs = lastByStage[InferenceStage.POSTPROCESS]?.durationMs         ?: 0L

            BenchmarkResult(
                backend                = backend.name,
                ocrDetectorMs          = detectorMs,
                ocrRecognizerMs        = recognizerMs,
                translationEncoderMs   = encoderMs,
                translationDecoderMs   = decoderMs,
                inferenceTimeMs        = detectorMs + recognizerMs + encoderMs + decoderMs,
                preprocessTimeMs       = preprocessMs,
                postprocessTimeMs      = postprocessMs,
                totalTimeMs            = wallMs,
                memoryUsageMb          = heapMb,
                avgRamMb               = avgRamMb,
                peakRamMb              = peakRamMb,
                timestamp              = System.currentTimeMillis()
            )
        } finally {
            runtimeManager.switchBackend(prevBackend)
        }
    }

    private fun samplePssMb(): Float {
        val info = Debug.MemoryInfo()
        Debug.getMemoryInfo(info)
        return info.totalPss / 1024f
    }

    override suspend fun runAll(): List<BenchmarkResult> =
        BackendType.entries.map { run(it) }
}
