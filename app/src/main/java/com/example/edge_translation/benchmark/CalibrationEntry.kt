package com.example.edge_translation.benchmark

import kotlinx.serialization.Serializable

/**
 * Result of running the full OCR + Translation pipeline on one calibration image.
 *
 * Error codes in [errors]:
 *   FILE_LOAD         — image could not be read from disk
 *   OCR_NO_REGIONS    — CRAFT found 0 text regions (blank/unreadable image)
 *   OCR_EMPTY         — CTC decode produced blank text (regions found but no chars)
 *   TRANS_EMPTY       — translation returned an empty string
 *   TRANS_WRONG_LANG  — translation output contains Indic script (should be English)
 *   TRANS_REPETITION  — same token repeated 3+ times (decoder loop despite guard)
 *   EXCEPTION         — unhandled exception during inference
 */
@Serializable
data class CalibrationEntry(
    val imageFile: String,          // "hello_hin.png"
    val languageCode: String,       // "hi"
    val languageFolder: String,     // "Hindi"
    val backend: String,            // "CPU" or "NNAPI (GPU/NPU)"
    val regionsDetected: Int,       // CRAFT bounding-box count
    val ocrText: String,            // text after CTC decode, space-joined
    val translatedText: String,     // English output
    val detectorMs: Long,
    val recognizerMs: Long,
    val encoderMs: Long,
    val decoderMs: Long,
    val totalMs: Long,
    val inputTokenCount: Int = 0,   // SPM tokens fed to encoder (0 if translation skipped)
    val outputTokenCount: Int = 0,  // decoder output tokens (0 if translation skipped)
    val errors: List<String>,       // empty list = all checks passed
    // Text quality scores (0.0 when no ground truth available for this image)
    val cerScore: Double = 0.0,
    val werScore: Double = 0.0,
    val bleuScore: Double = 0.0,
    val chrfScore: Double = 0.0,
    // RAM usage sampled around this image's inference (PSS-based)
    val avgRamMb: Float = 0f,
    val peakRamMb: Float = 0f,
    val timestamp: Long = System.currentTimeMillis()
) {
    val isSuccess: Boolean get() = errors.isEmpty()
    val hasOcrError: Boolean get() = errors.any { it.startsWith("OCR") || it.startsWith("FILE") }
    val hasTranslationError: Boolean get() = errors.any { it.startsWith("TRANS") }
    val displayName: String get() = imageFile.substringBeforeLast('.')
    val hasGroundTruth: Boolean get() = cerScore > 0.0 || werScore > 0.0 || bleuScore > 0.0 || chrfScore > 0.0
}

/**
 * Cross-backend discrepancy found when comparing the same image run on two different backends.
 */
@Serializable
data class CalibrationMismatch(
    val imageFile: String,
    val languageCode: String,
    val backendA: String,
    val backendB: String,
    val ocrA: String,
    val ocrB: String,
    val translationA: String,
    val translationB: String,
    val ocrMatch: Boolean,
    val translationMatch: Boolean,
    val description: String
)

/**
 * Aggregated statistics for one backend's run over the full calibration set.
 */
data class CalibrationSummary(
    val backend: String,
    val totalImages: Int,
    val successCount: Int,
    val ocrErrorCount: Int,
    val translationErrorCount: Int,
    val avgDetectorMs: Double,
    val avgRecognizerMs: Double,
    val avgEncoderMs: Double,
    val avgDecoderMs: Double,
    val avgTotalMs: Double,
    val errorsByCode: Map<String, Int>,    // error code → count
    // Text quality (macro-average over images that had ground truth)
    val avgCer: Double = 0.0,
    val avgWer: Double = 0.0,
    val avgBleu: Double = 0.0,
    val avgChrf: Double = 0.0,
    val groundTruthCount: Int = 0,         // how many images had ground truth
    // RAM (PSS-based)
    val avgRamMb: Float = 0f,
    val peakRamMb: Float = 0f
) {
    val successRate: Float get() = if (totalImages > 0) successCount.toFloat() / totalImages else 0f
    val avgFps: Double get() = if (avgTotalMs > 0) 1000.0 / avgTotalMs else 0.0
}
