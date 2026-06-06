package com.example.edge_translation.models

/**
 * Immutable catalog of all INT8-quantized ONNX model files used by this application.
 *
 * ## Supported languages
 * Hindi (hi), Marathi (mr), Bengali (bn), Kannada (kn), Tamil (ta).
 * The OCR detector is shared across all languages (CRAFT architecture is language-agnostic).
 * Each language has its own EasyOCR recognizer (language-specific character set + LSTM weights).
 * The IndicTrans2 encoder and decoder are shared (translate Indic → English for all 5 languages).
 *
 * ## Asset layout
 * ```
 * app/src/main/assets/
 * └── models/
 *     ├── ocr/
 *     │   ├── detector_int8.onnx
 *     │   ├── recognizer_hi_int8.onnx
 *     │   ├── recognizer_mr_int8.onnx
 *     │   ├── recognizer_bn_int8.onnx
 *     │   ├── recognizer_kn_int8.onnx
 *     │   └── recognizer_ta_int8.onnx
 *     └── translation/
 *         ├── encoder_int8.onnx
 *         ├── decoder_int8.onnx            — first decoding step (outputs past_key_values)
 *         └── decoder_with_past_int8.onnx  — subsequent steps (KV-cache, O(1) per token)
 * ```
 */
object ModelRegistry {

    private const val OCR_DIR = "models/ocr"
    private const val TRANSLATION_DIR = "models/translation"

    // ── Supported recognizer languages ────────────────────────────────────

    val RECOGNIZER_LANGUAGES = listOf("hi", "mr", "bn", "kn", "ta")

    // ── Full model catalog (INT8 only) ─────────────────────────────────────

    val ALL_MODELS: List<ModelEntry> = buildList {

        // CRAFT text detector — shared across all 5 languages
        add(
            ModelEntry(
                filename = "detector_int8.onnx",
                version = "1.0.0",
                languageCode = null,
                category = ModelCategory.OCR_DETECTOR,
                assetPath = "$OCR_DIR/detector_int8.onnx"
            )
        )

        // EasyOCR language-specific recognizers
        RECOGNIZER_LANGUAGES.forEach { lang ->
            add(
                ModelEntry(
                    filename = "recognizer_${lang}_int8.onnx",
                    version = "1.0.0",
                    languageCode = lang,
                    category = ModelCategory.OCR_RECOGNIZER,
                    assetPath = "$OCR_DIR/recognizer_${lang}_int8.onnx"
                )
            )
        }

        // IndicTrans2 encoder (Indic → English, shared)
        add(
            ModelEntry(
                filename = "encoder_int8.onnx",
                version = "1.0.0",
                languageCode = null,
                category = ModelCategory.TRANSLATION_ENCODER,
                assetPath = "$TRANSLATION_DIR/encoder_int8.onnx"
            )
        )

        // IndicTrans2 decoder — first decoding step (outputs logits + past_key_values)
        add(
            ModelEntry(
                filename = "decoder_int8.onnx",
                version = "2.0.0",
                languageCode = null,
                category = ModelCategory.TRANSLATION_DECODER,
                assetPath = "$TRANSLATION_DIR/decoder_int8.onnx"
            )
        )

        // IndicTrans2 decoder with past — subsequent steps using KV cache (O(1) per token)
        // Optional: when present, decoder inference drops from O(n²) to O(n).
        // If missing, IndicTransDecoder falls back to the no-cache first-step decoder.
        add(
            ModelEntry(
                filename = "decoder_with_past_int8.onnx",
                version = "2.0.0",
                languageCode = null,
                category = ModelCategory.TRANSLATION_DECODER_WITH_PAST,
                assetPath = "$TRANSLATION_DIR/decoder_with_past_int8.onnx"
            )
        )
    }

    // ── Lookup API ─────────────────────────────────────────────────────────

    fun getOcrDetector(): ModelEntry? =
        ALL_MODELS.find { it.category == ModelCategory.OCR_DETECTOR }

    fun getOcrRecognizer(languageCode: String): ModelEntry? =
        ALL_MODELS.find { it.category == ModelCategory.OCR_RECOGNIZER && it.languageCode == languageCode }

    fun getTranslationEncoder(): ModelEntry? =
        ALL_MODELS.find { it.category == ModelCategory.TRANSLATION_ENCODER }

    fun getTranslationDecoder(): ModelEntry? =
        ALL_MODELS.find { it.category == ModelCategory.TRANSLATION_DECODER }

    /** KV-cache decoder for subsequent decoding steps. Returns null if not yet exported. */
    fun getTranslationDecoderWithPast(): ModelEntry? =
        ALL_MODELS.find { it.category == ModelCategory.TRANSLATION_DECODER_WITH_PAST }

    /** All models needed to run the full pipeline for a given language. */
    fun getPipelineModels(languageCode: String): List<ModelEntry> =
        listOfNotNull(
            getOcrDetector(),
            getOcrRecognizer(languageCode),
            getTranslationEncoder(),
            getTranslationDecoder()
        )

    /** All models that do not change with language (detector + encoder + decoder). */
    fun getSharedModels(): List<ModelEntry> =
        ALL_MODELS.filter { it.languageCode == null }
}
