package com.example.edge_translation.models

/**
 * Represents the functional role of a model file in the pipeline.
 *
 * OCR pipeline:   image → [OCR_DETECTOR] → bounding boxes → [OCR_RECOGNIZER] → raw text
 * Translation:    raw text → [TRANSLATION_ENCODER] → hidden states → [TRANSLATION_DECODER] → translated text
 */
enum class ModelCategory {
    OCR_DETECTOR,
    OCR_RECOGNIZER,
    TRANSLATION_ENCODER,
    TRANSLATION_DECODER,
    TRANSLATION_DECODER_WITH_PAST
}

/**
 * Immutable descriptor for a single ONNX model file (INT8/quantized).
 *
 * @param filename       Bare filename (e.g. "detector_int8.onnx"). Used for display and logging.
 * @param version        Semantic version string. Increment when model weights change.
 * @param languageCode   ISO 639-1 code for language-specific models (recognizers).
 *                       Null for language-agnostic models (detector, encoder, decoder).
 * @param category       Functional role in the pipeline.
 * @param assetPath      Relative path inside the Android assets folder, e.g.
 *                       "models/ocr/detector_int8.onnx". Must match the actual asset location.
 * @param expectedSizeBytes Approximate uncompressed size for download planning / integrity checks.
 *                       Set to 0 when the actual model file is not yet available.
 */
data class ModelEntry(
    val filename: String,
    val version: String,
    val languageCode: String?,
    val category: ModelCategory,
    val assetPath: String,
    val expectedSizeBytes: Long = 0L
) {
    /** Human-readable key for logging and cache lookups. */
    val id: String get() = buildString {
        append(category.name.lowercase())
        languageCode?.let { append("_$it") }
    }
}
