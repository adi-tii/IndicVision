package com.example.edge_translation.translation

import android.content.Context
import android.util.Log
import com.example.edge_translation.benchmark.InferenceStage
import com.example.edge_translation.benchmark.NoOpPerformanceTracker
import com.example.edge_translation.benchmark.PerformanceTracker
import com.example.edge_translation.models.ModelManager
import com.example.edge_translation.models.TranslationResult

interface TranslationEngine {
    /**
     * Translates [text] from [sourceLanguage] (ISO 639-1 code: hi/mr/bn/kn/ta) to English.
     * [targetLanguage] is always "en" for this pipeline.
     */
    suspend fun translate(
        text: String,
        sourceLanguage: String,
        targetLanguage: String
    ): TranslationResult

    /**
     * Pre-loads the encoder, decoder, and decoder_with_past ORT sessions from the on-device
     * file cache so the first [translate] call has zero session-creation overhead.
     *
     * Safe to call on any dispatcher — runs its I/O on [Dispatchers.IO] internally.
     * No-ops if the model files are not yet cached on device (first install before copy).
     * Idempotent — calling it multiple times only creates sessions once.
     */
    suspend fun warmUpSessions()

    fun isReady(): Boolean
    fun release()
}

// ── Placeholder ────────────────────────────────────────────────────────────

class PlaceholderTranslationEngine : TranslationEngine {
    override suspend fun translate(text: String, sourceLanguage: String, targetLanguage: String) =
        TranslationResult(
            originalText = text,
            translatedText = "",
            sourceLanguage = sourceLanguage,
            targetLanguage = targetLanguage,
            translationTimeMs = 0L
        )
    override suspend fun warmUpSessions() = Unit
    override fun isReady(): Boolean = false
    override fun release() {}
}

// ── Real implementation ─────────────────────────────────────────────────────

/**
 * IndicTrans2 INT8 translation engine (Indic → English).
 *
 * Pipeline:
 *   text
 *     → [IndicPreprocessor]: NFC + punctuation/numeral normalization + ICU4J transliteration
 *     → [TextSegmenter]: split at sentence boundaries; each segment translated independently
 *     → [IndicTransTokenizer]: SentencePiece Unigram encode → input_ids + attention_mask
 *     → [IndicTransEncoder]: INT8 ONNX encoder → encoder_hidden_states (1, S, 512)
 *     → [IndicTransDecoder]: greedy autoregressive loop with KV-cache → output token IDs
 *     → [IndicTransTokenizer.decode]: SentencePiece decode via dict.TGT.json → English string
 */
class IndicTransEngine(
    private val context: Context,
    private val modelManager: ModelManager,
    private val tracker: PerformanceTracker = NoOpPerformanceTracker
) : TranslationEngine {

    private val tag = "IndicTransEngine"

    private val preprocessor = IndicPreprocessor()
    private val tokenizer by lazy { IndicTransTokenizer(context) }
    private val decoderLoader = DecoderModelLoader(context)

    override fun isReady(): Boolean = tokenizer.isReady

    override suspend fun translate(
        text: String,
        sourceLanguage: String,
        targetLanguage: String
    ): TranslationResult {
        val startMs = System.currentTimeMillis()
        val runId = startMs.toString()

        if (text.isBlank()) {
            return emptyResult(text, sourceLanguage, targetLanguage, 0L)
        }

        // ── Stage PREPROCESS ──────────────────────────────────────────────
        tracker.onStageStart(InferenceStage.PREPROCESS, runId)
        val t0 = System.currentTimeMillis()
        val processedText = preprocessor.preprocess(text, sourceLanguage)
        val floresSrc = FLORES_CODES[sourceLanguage] ?: run {
            Log.w(tag, "Unknown sourceLanguage '$sourceLanguage', defaulting to hin_Deva")
            "hin_Deva"
        }
        val segments = TextSegmenter.split(processedText, sourceLanguage)
        tracker.onStageEnd(InferenceStage.PREPROCESS, runId, System.currentTimeMillis() - t0)

        // ── Load sessions once — shared across all segments ───────────────
        val encoderFilePath = decoderLoader.getEncoderFilePath()
            ?: return unavailableResult(text, sourceLanguage, targetLanguage, startMs, "encoder file")

        val encoderSession = modelManager.getTranslationEncoderSessionFromFile(encoderFilePath)
            ?: return unavailableResult(text, sourceLanguage, targetLanguage, startMs, "encoder session")

        val decoderFilePath = decoderLoader.getDecoderFilePath()
            ?: return unavailableResult(text, sourceLanguage, targetLanguage, startMs, "decoder file")

        val decoderSession = modelManager.getTranslationDecoderSessionFromFile(decoderFilePath)
            ?: return unavailableResult(text, sourceLanguage, targetLanguage, startMs, "decoder session")

        // KV-cache decoder is optional: null means fall back to no-cache decode
        val decoderWithPastSession = decoderLoader.getDecoderWithPastFilePath()?.let {
            modelManager.getTranslationDecoderWithPastSessionFromFile(it)
        }
        if (decoderWithPastSession != null) {
            Log.d(tag, "KV-cache decoder available — using O(n) decode path")
        } else {
            Log.d(tag, "KV-cache decoder unavailable — using O(n²) no-cache fallback")
        }

        // ── Multi-segment path ────────────────────────────────────────────
        if (segments.size > 1) {
            Log.d(tag, "Translating ${segments.size} segments from '${processedText.take(60)}'")
            val translatedParts = mutableListOf<String>()

            for (segment in segments) {
                val segInput = tokenizer.encode(segment, floresSrc)

                if (segInput.inputIds.size < 5) {
                    Log.d(tag, "Skipping short segment: '${segment.take(30)}'")
                    continue
                }
                if (segInput.unkRate > 0.5f) {
                    Log.w(tag, "Skipping segment — UNK rate ${"%.0f".format(segInput.unkRate * 100)}% exceeds 50% threshold (likely garbage OCR)")
                    continue
                }

                val segEncoderOutput = IndicTransEncoder.encode(
                    session  = encoderSession,
                    inputIds = segInput.inputIds,
                    attnMask = segInput.attentionMask
                ) ?: continue

                val dynamicMaxTokens = minOf(tokenizer.maxTargetPositions, segInput.inputIds.size * 3)
                val outputIds = IndicTransDecoder.decode(
                    firstStepSession = decoderSession,
                    withPastSession  = decoderWithPastSession,
                    encoderOutput    = segEncoderOutput,
                    encoderMask      = segInput.attentionMask,
                    eosId            = tokenizer.eosId,
                    decoderStartId   = tokenizer.decoderStartId,
                    maxNewTokens     = dynamicMaxTokens
                )
                val part = tokenizer.decode(outputIds)
                if (part.isNotBlank()) translatedParts.add(part)
            }

            val joined = translatedParts.joinToString(" ")
            val elapsed = System.currentTimeMillis() - startMs
            Log.i(tag, "Translation complete (${segments.size} segments) in ${elapsed}ms: \"${joined.take(80)}\"")
            return TranslationResult(
                originalText      = text,
                translatedText    = joined,
                sourceLanguage    = sourceLanguage,
                targetLanguage    = targetLanguage,
                translationTimeMs = elapsed
                // token counts omitted for multi-segment (sum across segments not tracked here)
            )
        }

        // ── Single-segment path ───────────────────────────────────────────
        val encoderInput = tokenizer.encode(processedText, floresSrc)
        Log.d(tag, "Preprocessed: '${processedText.take(60)}' → ${encoderInput.inputIds.size} tokens")

        if (encoderInput.inputIds.size < 5) {
            Log.d(tag, "Skipping segment — too short (${encoderInput.inputIds.size} tokens)")
            return emptyResult(text, sourceLanguage, targetLanguage, System.currentTimeMillis() - startMs)
        }
        if (encoderInput.unkRate > 0.5f) {
            Log.w(tag, "Skipping segment — UNK rate ${"%.0f".format(encoderInput.unkRate * 100)}% exceeds 50% threshold (likely garbage OCR)")
            return emptyResult(text, sourceLanguage, targetLanguage, System.currentTimeMillis() - startMs)
        }

        // ── Stage TRANSLATION_ENCODER ─────────────────────────────────────
        tracker.onStageStart(InferenceStage.TRANSLATION_ENCODER, runId)
        val t1 = System.currentTimeMillis()
        val encoderOutput = IndicTransEncoder.encode(
            session  = encoderSession,
            inputIds = encoderInput.inputIds,
            attnMask = encoderInput.attentionMask
        ) ?: return unavailableResult(text, sourceLanguage, targetLanguage, startMs, "encoder inference")
        tracker.onStageEnd(InferenceStage.TRANSLATION_ENCODER, runId, System.currentTimeMillis() - t1)

        // Cap maxNewTokens at 3× source length to limit loop budget.
        // Clean translations rarely exceed 2× the source token count.
        val dynamicMaxTokens = minOf(tokenizer.maxTargetPositions, encoderInput.inputIds.size * 3)

        // ── Stage TRANSLATION_DECODER ─────────────────────────────────────
        tracker.onStageStart(InferenceStage.TRANSLATION_DECODER, runId)
        val t2 = System.currentTimeMillis()
        val outputIds = IndicTransDecoder.decode(
            firstStepSession = decoderSession,
            withPastSession  = decoderWithPastSession,
            encoderOutput    = encoderOutput,
            encoderMask      = encoderInput.attentionMask,
            eosId            = tokenizer.eosId,
            decoderStartId   = tokenizer.decoderStartId,
            maxNewTokens     = dynamicMaxTokens
        )
        tracker.onStageEnd(InferenceStage.TRANSLATION_DECODER, runId, System.currentTimeMillis() - t2)

        // ── Stage POSTPROCESS ─────────────────────────────────────────────
        tracker.onStageStart(InferenceStage.POSTPROCESS, runId)
        val t3 = System.currentTimeMillis()
        val translatedText = tokenizer.decode(outputIds)
        tracker.onStageEnd(InferenceStage.POSTPROCESS, runId, System.currentTimeMillis() - t3)

        val elapsed = System.currentTimeMillis() - startMs
        Log.i(tag, "Translation complete in ${elapsed}ms: \"${translatedText.take(80)}\"")

        return TranslationResult(
            originalText      = text,
            translatedText    = translatedText,
            sourceLanguage    = sourceLanguage,
            targetLanguage    = targetLanguage,
            translationTimeMs = elapsed,
            inputTokenCount   = encoderInput.inputIds.size,
            outputTokenCount  = outputIds.size
        )
    }

    override suspend fun warmUpSessions() {
        // Only warm from files already on-device. If files aren't cached yet (first install),
        // this is a silent no-op — first translate() will do the copy + load instead.
        val encPath  = decoderLoader.getEncoderFilePath()      ?: return
        val decPath  = decoderLoader.getDecoderFilePath()      ?: return
        val dwpPath  = decoderLoader.getDecoderWithPastFilePath()   // nullable — ok if missing

        Log.i(tag, "Warming up translation sessions on CPU…")
        modelManager.getTranslationEncoderSessionFromFile(encPath)
        modelManager.getTranslationDecoderSessionFromFile(decPath)
        dwpPath?.let { modelManager.getTranslationDecoderWithPastSessionFromFile(it) }
        Log.i(tag, "Translation session warmup complete")
    }

    override fun release() {}

    // ── Helpers ────────────────────────────────────────────────────────────

    private fun emptyResult(text: String, src: String, tgt: String, elapsed: Long) =
        TranslationResult(
            originalText      = text,
            translatedText    = "",
            sourceLanguage    = src,
            targetLanguage    = tgt,
            translationTimeMs = elapsed
        )

    private fun unavailableResult(text: String, src: String, tgt: String, startMs: Long, reason: String) =
        TranslationResult(
            originalText      = text,
            translatedText    = "",
            sourceLanguage    = src,
            targetLanguage    = tgt,
            translationTimeMs = System.currentTimeMillis() - startMs
        ).also { Log.w(tag, "Translation skipped — $reason unavailable. Run export script to generate model assets.") }

    companion object {
        private val FLORES_CODES = mapOf(
            "hi" to "hin_Deva",
            "mr" to "mar_Deva",
            "bn" to "ben_Beng",
            "kn" to "kan_Knda",
            "ta" to "tam_Taml"
        )
    }
}
