package com.example.edge_translation.models

import kotlinx.serialization.Serializable

enum class BackendType(val label: String) {
    CPU("CPU"),
    NNAPI("NNAPI (GPU/NPU)")
}

enum class AppTheme(val label: String) {
    SYSTEM("System Default"),
    LIGHT("Light"),
    DARK("Dark")
}

data class Language(
    val code: String,
    val displayName: String
)

// Source languages supported by the OCR + IndicTrans2 pipeline (Indic → English only)
val SUPPORTED_LANGUAGES = listOf(
    Language("hi", "Hindi"),
    Language("mr", "Marathi"),
    Language("bn", "Bengali"),
    Language("kn", "Kannada"),
    Language("ta", "Tamil")
)

@Serializable
data class BenchmarkResult(
    val id: Long = 0L,
    val backend: String,
    val ocrDetectorMs: Long = 0L,
    val ocrRecognizerMs: Long = 0L,
    val translationEncoderMs: Long = 0L,
    val translationDecoderMs: Long = 0L,
    val inferenceTimeMs: Long,
    val preprocessTimeMs: Long,
    val postprocessTimeMs: Long,
    val totalTimeMs: Long,
    val memoryUsageMb: Float,           // JVM heap used (existing field)
    val avgRamMb: Float = 0f,           // PSS average across measurement passes
    val peakRamMb: Float = 0f,          // PSS peak across measurement passes
    val timestamp: Long = 0L
) {
    val fps: Double get() = if (totalTimeMs > 0) 1000.0 / totalTimeMs else 0.0
}

data class OcrResult(
    val detectedText: String,
    val confidence: Float,
    val processingTimeMs: Long,
    val boundingBoxes: List<TextBoundingBox> = emptyList()
)

data class TextBoundingBox(
    val text: String,
    val left: Float,
    val top: Float,
    val right: Float,
    val bottom: Float
)

data class TranslationResult(
    val originalText: String,
    val translatedText: String,
    val sourceLanguage: String,
    val targetLanguage: String,
    val translationTimeMs: Long,
    val inputTokenCount: Int = 0,   // SPM tokens fed to the encoder
    val outputTokenCount: Int = 0   // decoder output tokens (excluding EOS)
)

data class PerformanceMetrics(
    val ocrTimeMs: Long,
    val translationTimeMs: Long,
    val totalTimeMs: Long,
    val backend: BackendType,
    val fps: Double = 0.0,
    val ramUsageMb: Float = 0f,
    val peakRamMb: Float = 0f
)
