package com.example.edge_translation.ocr

import android.content.Context
import android.graphics.Bitmap
import android.util.Log
import com.example.edge_translation.benchmark.InferenceStage
import com.example.edge_translation.benchmark.NoOpPerformanceTracker
import com.example.edge_translation.benchmark.PerformanceTracker
import com.example.edge_translation.models.ModelManager
import com.example.edge_translation.models.OcrResult
import com.example.edge_translation.models.TextBoundingBox

interface OcrEngine {
    /**
     * @param bitmap        Source image (any size; engine handles resizing internally).
     * @param languageCode  ISO 639-1 source language code: "hi", "mr", "bn", "kn", or "ta".
     */
    suspend fun extractText(bitmap: Bitmap, languageCode: String): OcrResult

    fun isReady(): Boolean
    fun release()
}

// ── Placeholder (no-op, used before models are available) ─────────────────

class PlaceholderOcrEngine : OcrEngine {
    override suspend fun extractText(bitmap: Bitmap, languageCode: String): OcrResult =
        OcrResult(detectedText = "", confidence = 0f, processingTimeMs = 0L)

    override fun isReady(): Boolean = false
    override fun release() {}
}

// ── Real implementation ────────────────────────────────────────────────────

/**
 * Full EasyOCR-based OCR engine using INT8-quantized CRAFT detector + language-specific recognizer.
 *
 * Pipeline:
 *   bitmap
 *     → [CraftDetector]: CRAFT INT8 ONNX → bounding boxes (original-image coords)
 *     → [mergeToLines]: group character-level boxes into text lines, then merge adjacent
 *                       boxes within each line into word-level regions
 *     → [TextRecognizer]: per merged-box crop → EasyOCR recognizer INT8 ONNX → CTC decode → text
 *     → confidence filter: discard recognitions below [MIN_RECOGNITION_CONFIDENCE]
 *   aggregated text + boxes → [OcrResult]
 *
 * Session lifecycle: sessions are owned by [ModelManager] / [OrtSessionFactory] and are
 * never closed here. Call [ModelManager.releaseAll] from the Application on shutdown.
 */
class EasyOcrEngine(
    private val context: Context,
    private val modelManager: ModelManager,
    private val tracker: PerformanceTracker = NoOpPerformanceTracker
) : OcrEngine {

    private val tag = "EasyOcrEngine"

    // TextRecognizer is cheap to construct (just loads a text file); cache per language.
    private val recognizerCache = mutableMapOf<String, TextRecognizer>()

    companion object {
        // Avg max-logit threshold for CTC confidence. Recognitions below this are discarded
        // as likely garbage (noise crops, partial characters, mixed-script fragments).
        // Value is in raw logit space (pre-softmax); tune empirically per model.
        private const val MIN_RECOGNITION_CONFIDENCE = -6.0f
    }

    override fun isReady(): Boolean = true  // sessions load lazily; missing models log warnings

    override suspend fun extractText(bitmap: Bitmap, languageCode: String): OcrResult {
        val startTotal = System.currentTimeMillis()

        // ── Stage 1: CRAFT detection ──────────────────────────────────────
        val detectorSession = modelManager.getOcrDetectorSession()
            ?: return OcrResult(
                detectedText = "",
                confidence = 0f,
                processingTimeMs = System.currentTimeMillis() - startTotal
            ).also { Log.w(tag, "CRAFT detector session unavailable — model asset missing") }

        val runId = startTotal.toString()
        tracker.onStageStart(InferenceStage.OCR_DETECTOR, runId)
        val t0 = System.currentTimeMillis()
        val regions = CraftDetector.detect(bitmap, detectorSession)
        val detMs = System.currentTimeMillis() - t0
        tracker.onStageEnd(InferenceStage.OCR_DETECTOR, runId, detMs)
        Log.d(tag, "CRAFT found ${regions.size} region(s) in $detMs ms")

        if (regions.isEmpty()) {
            return OcrResult(
                detectedText = "",
                confidence = 0f,
                processingTimeMs = System.currentTimeMillis() - startTotal
            )
        }

        // ── Stage 2: per-region recognition ──────────────────────────────
        val recognizerSession = modelManager.getOcrRecognizerSession(languageCode)
            ?: return OcrResult(
                detectedText = "",
                confidence = 0f,
                processingTimeMs = System.currentTimeMillis() - startTotal
            ).also { Log.w(tag, "Recognizer session unavailable for lang=$languageCode") }

        val recognizer = recognizerCache.getOrPut(languageCode) {
            TextRecognizer(context, languageCode)
        }

        val boxes = mutableListOf<TextBoundingBox>()
        val fullText = StringBuilder()

        // Merge character-level CRAFT boxes into word-level regions before recognition.
        // This prevents "नमस्ते" from being split into ["ते", "नमस्त"] (two separate crops).
        val mergedRegions = mergeToLines(regions)
        Log.d(tag, "After line merge: ${regions.size} raw → ${mergedRegions.size} merged regions")

        tracker.onStageStart(InferenceStage.OCR_RECOGNIZER, runId)
        val t1 = System.currentTimeMillis()
        for (region in mergedRegions) {
            val crop = safeCrop(bitmap, region) ?: continue
            if (crop.width < 5 || crop.height < 5) {
                Log.d(tag, "Skipping tiny crop: ${crop.width}x${crop.height}")
                continue
            }
            val (text, confidence) = recognizer.recognize(crop, recognizerSession)
            if (confidence < MIN_RECOGNITION_CONFIDENCE) {
                Log.d(tag, "Low confidence (${"%.2f".format(confidence)}) — discarding: \"$text\"")
                continue
            }
            if (text.isNotBlank()) {
                boxes.add(
                    TextBoundingBox(
                        text   = text,
                        left   = region.left.toFloat(),
                        top    = region.top.toFloat(),
                        right  = region.right.toFloat(),
                        bottom = region.bottom.toFloat()
                    )
                )
                if (fullText.isNotEmpty()) fullText.append(' ')
                fullText.append(text)
            }
        }
        tracker.onStageEnd(InferenceStage.OCR_RECOGNIZER, runId, System.currentTimeMillis() - t1)

        val elapsed = System.currentTimeMillis() - startTotal
        Log.i(tag, "OCR complete: ${boxes.size} word(s) in ${elapsed} ms → \"${fullText.take(80)}\"")

        return OcrResult(
            detectedText     = fullText.toString(),
            confidence       = if (boxes.isNotEmpty()) 1f else 0f,
            processingTimeMs = elapsed,
            boundingBoxes    = boxes
        )
    }

    override fun release() {
        recognizerCache.clear()
    }

    // ── Helpers ────────────────────────────────────────────────────────────

    /**
     * Groups CRAFT bounding boxes into text lines, then merges horizontally adjacent boxes
     * within each line into word-level regions.
     *
     * CRAFT is a character-level detector — it often produces many small boxes per word.
     * Sending individual character boxes to the recognizer produces garbage (the CTC model
     * expects full words). Merging first gives the recognizer the whole word in one crop.
     *
     * Algorithm:
     *   1. Compute average box height; use it to define "same line" and "merge" thresholds.
     *   2. Group boxes by vertical center proximity (within 60% of avg height = same line).
     *   3. Within each line, sort by left coordinate, then merge consecutive boxes whose
     *      horizontal gap is smaller than avg box height (i.e. character-spacing, not word-gap).
     *   4. Return merged boxes sorted in reading order (top-to-bottom, left-to-right).
     */
    private fun mergeToLines(regions: List<DetectedRegion>): List<DetectedRegion> {
        if (regions.size <= 1) return regions

        val avgH = regions.map { it.bottom - it.top }.average().toFloat().coerceAtLeast(1f)
        val lineGapThresh  = avgH * 0.6f   // vertical center difference ≤ this → same line
        val mergeGapThresh = avgH * 1.0f   // horizontal gap ≤ this → merge boxes

        // Group into text lines by vertical proximity
        val lines = mutableListOf<MutableList<DetectedRegion>>()
        for (region in regions.sortedBy { it.top }) {
            val centerY = (region.top + region.bottom) / 2f
            val matchingLine = lines.firstOrNull { line ->
                val lineCenter = line.map { (it.top + it.bottom) / 2f }.average().toFloat()
                kotlin.math.abs(centerY - lineCenter) < lineGapThresh
            }
            if (matchingLine != null) matchingLine.add(region)
            else                      lines.add(mutableListOf(region))
        }

        // Within each line, merge adjacent boxes whose gap is within mergeGapThresh
        val merged = mutableListOf<DetectedRegion>()
        for (line in lines) {
            val sorted = line.sortedBy { it.left }
            var cur = sorted[0]
            for (i in 1 until sorted.size) {
                val next = sorted[i]
                val gap  = next.left - cur.right
                cur = if (gap <= mergeGapThresh) {
                    DetectedRegion(
                        left   = minOf(cur.left,   next.left),
                        top    = minOf(cur.top,    next.top),
                        right  = maxOf(cur.right,  next.right),
                        bottom = maxOf(cur.bottom, next.bottom),
                        score  = maxOf(cur.score,  next.score)
                    )
                } else {
                    merged.add(cur); next
                }
            }
            merged.add(cur)
        }

        return merged.sortedWith(compareBy({ (it.top + it.bottom) / 2 }, { it.left }))
    }

    private fun safeCrop(bitmap: Bitmap, region: DetectedRegion): Bitmap? {
        val l = region.left.coerceAtLeast(0)
        val t = region.top.coerceAtLeast(0)
        val r = region.right.coerceAtMost(bitmap.width)
        val b = region.bottom.coerceAtMost(bitmap.height)
        if (r <= l || b <= t) return null
        return try {
            Bitmap.createBitmap(bitmap, l, t, r - l, b - t)
        } catch (e: Exception) {
            Log.w(tag, "Crop failed for region $region: ${e.message}")
            null
        }
    }
}
