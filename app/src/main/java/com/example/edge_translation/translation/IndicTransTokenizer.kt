package com.example.edge_translation.translation

import android.content.Context
import android.util.Log
import kotlinx.serialization.json.Json
import kotlinx.serialization.json.jsonObject
import kotlinx.serialization.json.jsonPrimitive
import kotlinx.serialization.json.int

/**
 * IndicTrans2 tokenizer for Indic → English translation.
 *
 * ## Two-stage tokenization (correct implementation)
 * 1. [SentencePieceProcessor] segments text into subword piece STRINGS using the
 *    Viterbi Unigram algorithm loaded from model.SRC. This matches the official
 *    Python sentencepiece library exactly.
 * 2. [srcPieceToId] (dict.SRC.json) maps those piece strings to the fairseq integer IDs
 *    that the ONNX encoder model expects.
 *
 * The fairseq dictionary IDs and the SPM model's internal IDs are DIFFERENT orderings;
 * both files are required and both must come from the same model checkpoint.
 *
 * ## Why the old max-munch approach was wrong
 * IndicTrans2 uses Unigram (not BPE) SentencePiece. Greedy max-munch finds the
 * LONGEST vocab match at each position. Unigram Viterbi finds the segmentation that
 * MAXIMISES Σ log(score). These diverge for complex Hindi words (e.g. conjuncts like
 * "स्त" in "नमस्ते"), causing the encoder to receive wrong token sequences and the
 * decoder to output Hindi/garbage instead of English.
 *
 * ## Input sequence format (encoder)
 * [BOS=0, src_lang_id, tgt_lang_id, piece_ids…, EOS=2]
 *
 * ## Decoder start
 * decoder_start_token_id = 2 (EOS sentinel, Fairseq convention).
 */
internal class IndicTransTokenizer(context: Context) {

    private val tag = "IndicTransTokenizer"

    // ── Special token IDs (Fairseq convention) ─────────────────────────────
    val bosId          = 0
    val padId          = 1
    val eosId          = 2
    val unkId          = 3
    val decoderStartId = 2   // EOS used as decoder-start (standard Fairseq seq2seq)

    val maxSourcePositions = 210
    val maxTargetPositions = 210

    // ── SentencePiece segmenter (model.SRC) ────────────────────────────────
    private val srcSpm = SentencePieceProcessor()

    // ── Fairseq vocabulary maps ────────────────────────────────────────────
    // dict.SRC.json: piece string → fairseq source ID
    private val srcPieceToId: Map<String, Int>

    // dict.TGT.json (inverted): fairseq target ID → piece string
    private val tgtIdToPiece: Map<Int, String>

    // FLORES-200 language token IDs from the source vocabulary
    private val langTokenIds: Map<String, Int>

    init {
        // 1. Load SentencePiece segmenter — MUST happen before any encode() call
        try {
            context.assets.open(SRC_SPM_ASSET).use { srcSpm.load(it) }
        } catch (e: Exception) {
            Log.e(tag, "Failed to load SentencePiece model from $SRC_SPM_ASSET: ${e.message}")
        }

        // 2. Load fairseq dictionaries for ID mapping
        srcPieceToId = loadDict(context, SRC_DICT_ASSET)
        val tgtDict  = loadDict(context, TGT_DICT_ASSET)
        tgtIdToPiece = tgtDict.entries.associate { (piece, id) -> id to piece }

        // 3. Resolve language token IDs from the live source dictionary
        langTokenIds = FLORES_CODES.associateWith { flores ->
            srcPieceToId[flores] ?: run {
                Log.w(tag, "Language token '$flores' not in dict.SRC.json — using hardcoded fallback")
                FLORES_FALLBACK_IDS[flores] ?: unkId
            }
        }

        Log.i(tag, "Tokenizer ready: srcVocab=${srcPieceToId.size}, tgtVocab=${tgtIdToPiece.size}, " +
            "spmLoaded=${srcSpm.isLoaded}, spmMaxPieceLen=${srcSpm.maxPieceLen}")
        Log.d(tag, "Language token IDs: $langTokenIds")
    }

    val isReady: Boolean get() = srcPieceToId.isNotEmpty() && tgtIdToPiece.isNotEmpty() && srcSpm.isLoaded

    // ── Encoding ───────────────────────────────────────────────────────────

    /**
     * Tokenizes [processedText] and wraps it in the Fairseq encoder sequence:
     *   [src_lang_id, tgt_lang_id, piece_ids…, EOS]
     *
     * No BOS token: IndicTrans2 (Fairseq multilingual seq2seq) does not use a BOS
     * at the encoder input. The src_lang token IS the first token. Adding BOS shifts
     * all positional embeddings by 1, causing incorrect cross-attention and garbled output.
     *
     * [processedText] must already have been through [IndicPreprocessor.preprocess].
     * [srcFlores] is the FLORES-200 language code (e.g. "hin_Deva").
     */
    fun encode(
        processedText: String,
        srcFlores: String,
        tgtFlores: String = "eng_Latn"
    ): EncoderInput {
        val srcLangId = langTokenIds[srcFlores] ?: unkId
        val tgtLangId = langTokenIds[tgtFlores] ?: unkId

        // SentencePiece space convention: prepend ▁, replace every space with ▁.
        // Trim first: leading whitespace would create a double-▁ prefix (▁▁word),
        // which is a different vocabulary entry than ▁word and causes a tokenizer miss.
        val spmText = SPM_SPACE + processedText.trim().replace(' ', SPM_SPACE)

        // Segment into piece strings using real SentencePiece Unigram Viterbi
        val pieces: List<String> = if (srcSpm.isLoaded) {
            srcSpm.encode(spmText)
        } else {
            // SPM model failed to load — fall back to max-munch (wrong but better than crash)
            Log.e(tag, "SentencePiece model not loaded! Falling back to max-munch (translation may be wrong).")
            maxMunch(spmText)
        }

        // Map piece strings → fairseq integer IDs
        val bodyIds = pieces.map { piece -> srcPieceToId[piece] ?: unkId }

        // Log UNK rate. High UNK means fragmented OCR text or unsupported script characters.
        // Translations with >30% UNK tend to produce decoder loops or wrong-language output.
        val unkCount = bodyIds.count { it == unkId }
        val unkRate  = if (bodyIds.isNotEmpty()) unkCount.toFloat() / bodyIds.size else 0f
        if (unkRate > 0.3f) {
            Log.w(tag, "High UNK rate: ${"%.0f".format(unkRate * 100)}% ($unkCount/${bodyIds.size} tokens) — translation quality may be poor")
        }

        Log.d(tag, "SPM encoded '${processedText.take(40)}': ${pieces.size} pieces, unkRate=${"%.0f".format(unkRate*100)}%")

        // Build encoder sequence: [src_lang, tgt_lang, body…, EOS] — no BOS.
        val raw = mutableListOf(srcLangId, tgtLangId)
        raw.addAll(bodyIds)
        raw.add(eosId)

        val truncated: IntArray = if (raw.size > maxSourcePositions) {
            Log.w(tag, "Truncating encoder input from ${raw.size} to $maxSourcePositions tokens")
            raw.take(maxSourcePositions - 1).toIntArray() + intArrayOf(eosId)
        } else {
            raw.toIntArray()
        }

        return EncoderInput(truncated, IntArray(truncated.size) { 1 }, unkRate)
    }

    // ── Decoding ───────────────────────────────────────────────────────────

    /**
     * Converts decoder output token IDs to English text.
     * Looks up each ID in the target vocabulary and joins pieces, replacing ▁ with spaces.
     *
     * Byte-level pieces (e.g. <0xC2> stored as U+00C2 "Â") are silently skipped.
     * These appear when the model generates confused non-English tokens; including them
     * produces garbled output like "Â Â" instead of an empty/short translation.
     * English output is always printable ASCII, so any non-ASCII piece is an artifact.
     */
    fun decode(ids: IntArray): String {
        val sb = StringBuilder()
        for (id in ids) {
            if (id == bosId || id == eosId || id == padId) continue
            val piece = tgtIdToPiece[id] ?: continue
            val text = piece.replace(SPM_SPACE, ' ')
            // Skip byte-level pieces and non-ASCII artifacts
            if (text.all { it == ' ' || it.code in 32..126 }) {
                sb.append(text)
            }
        }
        return sb.toString().trim()
    }

    // ── Max-munch fallback (only used if model.SRC fails to load) ──────────

    private fun maxMunch(text: String): List<String> {
        val pieces = mutableListOf<String>()
        val maxLen = srcPieceToId.keys.maxOfOrNull { it.length } ?: 32
        var i = 0
        while (i < text.length) {
            var found = false
            for (len in minOf(maxLen, text.length - i) downTo 1) {
                val candidate = text.substring(i, i + len)
                if (candidate in srcPieceToId) {
                    pieces.add(candidate)
                    i += len
                    found = true
                    break
                }
            }
            if (!found) {
                pieces.add(text.substring(i, i + 1))
                i++
            }
        }
        return pieces
    }

    // ── Dict loader ────────────────────────────────────────────────────────

    private fun loadDict(context: Context, assetPath: String): Map<String, Int> {
        return try {
            val text = context.assets.open(assetPath).bufferedReader(Charsets.UTF_8).readText()
            val json = Json.parseToJsonElement(text).jsonObject
            json.entries.associate { (key, value) -> key to value.jsonPrimitive.int }
                .also { Log.i(tag, "Loaded $assetPath: ${it.size} entries") }
        } catch (e: Exception) {
            Log.e(tag, "Cannot load dict '$assetPath': ${e.message}")
            emptyMap()
        }
    }

    // ── Data class ─────────────────────────────────────────────────────────

    data class EncoderInput(val inputIds: IntArray, val attentionMask: IntArray, val unkRate: Float)

    companion object {
        private const val SRC_SPM_ASSET  = "models/translation/tokenizer/model.SRC"
        private const val SRC_DICT_ASSET = "models/translation/tokenizer/dict.SRC.json"
        private const val TGT_DICT_ASSET = "models/translation/tokenizer/dict.TGT.json"

        private const val SPM_SPACE = '▁'

        private val FLORES_CODES = listOf(
            "hin_Deva", "mar_Deva", "ben_Beng", "kan_Knda", "tam_Taml", "eng_Latn"
        )

        // Fallback IDs confirmed from actual dict.SRC.json on device (logcat 2026-06-03).
        // Used only if dict.SRC.json is absent.
        private val FLORES_FALLBACK_IDS = mapOf(
            "eng_Latn" to 4,
            "hin_Deva" to 8,
            "ben_Beng" to 10,
            "kan_Knda" to 14,
            "tam_Taml" to 16,
            "mar_Deva" to 18
        )
    }
}
