package com.example.edge_translation.translation

import android.util.Log
import java.io.InputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder

/**
 * Pure-Kotlin SentencePiece Unigram tokenizer.
 *
 * Parses the binary protobuf format of model.SRC / model.TGT and implements the
 * Viterbi dynamic-programming segmentation algorithm for optimal subword tokenization —
 * the same algorithm used by the official C++ sentencepiece library.
 *
 * ## Why max-munch is wrong
 * IndicTrans2 uses Unigram SentencePiece, NOT BPE. Unigram picks the segmentation
 * that maximises Σ log(score(piece_i)) over all pieces in the path. Max-munch picks
 * the longest piece at each position without regard for downstream probabilities.
 * For many Hindi words these diverge, sending garbage IDs to the encoder and causing
 * the decoder to output looping / wrong-language tokens.
 *
 * ## Protocol buffer layout (SentencePiece ModelProto, field numbers)
 * ```
 * ModelProto {
 *   repeated SentencePiece pieces = 1;   ← we parse only this
 *   TrainerSpec  trainer_spec = 2;        ← skipped
 *   NormalizerSpec normalizer_spec = 3;   ← skipped
 * }
 * SentencePiece {
 *   string piece = 1;   wire-type 2
 *   float  score = 2;   wire-type 5 (32-bit LE)
 *   uint32 type  = 3;   wire-type 0 (varint)
 *     NORMAL=1, UNKNOWN=2, CONTROL=3, USER_DEFINED=4, BYTE=6
 * }
 * ```
 */
internal class SentencePieceProcessor {

    // piece string → log-probability score (negative floats; higher = more likely)
    private val vocab = HashMap<String, Float>(200_000)

    // Log-prob assigned to any character not found in the vocabulary.
    // Set to a very negative value from the model; single-char UNK fallback in Viterbi.
    private var unkScore = -1e10f

    // Longest piece length in the vocab — caps the inner loop in Viterbi.
    var maxPieceLen = 0
        private set

    val isLoaded: Boolean get() = vocab.isNotEmpty()

    // ── Public API ─────────────────────────────────────────────────────────

    /**
     * Loads the binary SentencePiece model from [stream].
     * Call once; parsing 3 MB model.SRC takes ~50 ms on device.
     */
    fun load(stream: InputStream) {
        val bytes = stream.readBytes()
        parseModelProto(bytes)
        // unkScore must be negative so that the UNK fallback path in Viterbi is
        // always less preferred than any real vocab piece (which has negative log-prob).
        // A score of 0.0 would make UNK appear more probable than real pieces (score < 0),
        // corrupting segmentation at positions where no length-1 piece exists.
        if (unkScore >= 0f) unkScore = -10f
        Log.i(TAG, "SPM loaded: ${vocab.size} pieces, maxPieceLen=$maxPieceLen, unkScore=$unkScore")
    }

    /**
     * Segments [text] into the optimal list of subword piece strings using Viterbi DP.
     *
     * The caller is responsible for the SentencePiece space convention BEFORE calling:
     *   - Prepend ▁ to the entire string
     *   - Replace every space with ▁
     *
     * e.g., "नमस्ते दुनिया" → "▁नमस्ते▁दुनिया" before passing here.
     */
    fun encode(text: String): List<String> {
        if (text.isEmpty()) return emptyList()
        return viterbi(text)
    }

    // ── Viterbi segmentation ───────────────────────────────────────────────

    private fun viterbi(text: String): List<String> {
        val n = text.length
        val NEG_INF = Float.NEGATIVE_INFINITY

        // dp[i]   = best total log-prob covering text[0..i)
        // back[i] = the piece that ends at position i in the optimal path
        val dp   = FloatArray(n + 1) { if (it == 0) 0f else NEG_INF }
        val back = arrayOfNulls<String>(n + 1)

        for (i in 0 until n) {
            if (dp[i] == NEG_INF) continue
            val limit = minOf(maxPieceLen, n - i)
            // Try all piece lengths from max down to 1 (longer first gives early termination
            // opportunity in future; functionally equivalent to any order)
            for (len in limit downTo 1) {
                val piece = text.substring(i, i + len)
                val score = vocab[piece] ?: continue
                val cand  = dp[i] + score
                if (cand > dp[i + len]) {
                    dp[i + len] = cand
                    back[i + len] = piece
                }
            }
            // UNK fallback: advance one character with UNK score so we never get stuck.
            // This is exercised only if no vocab piece starts at position i (rare for Indic).
            if (dp[i + 1] == NEG_INF) {
                dp[i + 1] = dp[i] + unkScore
                back[i + 1] = text.substring(i, i + 1)
            }
        }

        // Reconstruct path via backtracking
        val result = mutableListOf<String>()
        var pos = n
        while (pos > 0) {
            val piece = back[pos] ?: break
            result.add(piece)
            pos -= piece.length
        }
        result.reverse()
        return result
    }

    // ── Protobuf parsing ───────────────────────────────────────────────────

    private fun parseModelProto(bytes: ByteArray) {
        var i = 0
        while (i < bytes.size) {
            val (tagVal, i1) = readVarint(bytes, i); i = i1
            if (tagVal == 0L) break
            val fieldNum = (tagVal ushr 3).toInt()
            val wireType = (tagVal and 7L).toInt()
            if (fieldNum == 1 && wireType == 2) {
                // Repeated SentencePiece message (field 1, length-delimited)
                val (msgLen, i2) = readVarint(bytes, i); i = i2
                parsePiece(bytes, i, msgLen.toInt())
                i += msgLen.toInt()
            } else {
                // Skip trainer_spec, normalizer_spec, and any other fields
                i = skipField(bytes, i, wireType)
            }
        }
    }

    private fun parsePiece(bytes: ByteArray, start: Int, length: Int) {
        var i = start
        val end = start + length
        var piece = ""
        var score = 0f
        var type  = TYPE_NORMAL

        while (i < end) {
            val (tagVal, i1) = readVarint(bytes, i); i = i1
            val fieldNum = (tagVal ushr 3).toInt()
            val wireType = (tagVal and 7L).toInt()
            when {
                fieldNum == 1 && wireType == 2 -> {
                    // piece string
                    val (strLen, i2) = readVarint(bytes, i); i = i2
                    piece = String(bytes, i, strLen.toInt(), Charsets.UTF_8)
                    i += strLen.toInt()
                }
                fieldNum == 2 && wireType == 5 -> {
                    // score: 32-bit IEEE 754 float, little-endian
                    score = ByteBuffer.wrap(bytes, i, 4).order(ByteOrder.LITTLE_ENDIAN).float
                    i += 4
                }
                fieldNum == 3 && wireType == 0 -> {
                    val (typeVal, i2) = readVarint(bytes, i); i = i2
                    type = typeVal.toInt()
                }
                else -> i = skipField(bytes, i, wireType)
            }
        }

        if (piece.isEmpty()) return
        when (type) {
            TYPE_UNKNOWN  -> unkScore = score   // <unk> token: record its log-prob for fallback
            TYPE_CONTROL  -> { /* BOS/EOS/PAD — not used in segment path */ }
            TYPE_BYTE     -> { /* byte-level pieces — skip for text-level tokenization */ }
            else          -> {
                // TYPE_NORMAL and TYPE_USER_DEFINED go into the segmentation vocabulary
                vocab[piece] = score
                if (piece.length > maxPieceLen) maxPieceLen = piece.length
            }
        }
    }

    // ── Protobuf binary helpers ────────────────────────────────────────────

    /** Reads a base-128 varint. Returns (value, next_offset). */
    private fun readVarint(bytes: ByteArray, offset: Int): Pair<Long, Int> {
        var value = 0L
        var shift = 0
        var i     = offset
        while (i < bytes.size) {
            val b = bytes[i++].toLong() and 0xFF
            value = value or ((b and 0x7F) shl shift)
            if ((b and 0x80) == 0L) break
            shift += 7
        }
        return Pair(value, i)
    }

    /** Skips one field given its [wireType] and returns the offset after the field. */
    private fun skipField(bytes: ByteArray, offset: Int, wireType: Int): Int = when (wireType) {
        0 -> {  // varint: read and discard
            var i = offset
            while (i < bytes.size && (bytes[i].toInt() and 0x80) != 0) i++
            (i + 1).coerceAtMost(bytes.size)
        }
        1 -> offset + 8   // 64-bit fixed
        2 -> {            // length-delimited: skip [length] bytes
            val (len, start) = readVarint(bytes, offset)
            (start + len.toInt()).coerceAtMost(bytes.size)
        }
        5 -> offset + 4   // 32-bit fixed
        else -> offset + 1
    }

    companion object {
        private const val TAG          = "SentencePieceProc"
        private const val TYPE_NORMAL  = 1
        private const val TYPE_UNKNOWN = 2
        private const val TYPE_CONTROL = 3
        private const val TYPE_BYTE    = 6
    }
}
