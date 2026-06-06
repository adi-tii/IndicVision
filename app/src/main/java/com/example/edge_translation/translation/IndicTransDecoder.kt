package com.example.edge_translation.translation

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtSession
import android.util.Log
import com.example.edge_translation.runtime.OrtEnvironmentManager
import java.nio.FloatBuffer
import java.nio.LongBuffer

/**
 * Greedy autoregressive decoding for IndicTrans2.
 *
 * ## Two-model KV-cache path (preferred)
 * When [withPastSession] is provided (decoder_with_past_int8.onnx):
 *   Step 0 : [firstStepSession] — inputs: (decoder_input_ids=1×1, enc_hidden, enc_mask)
 *                                  outputs: logits(1,1,V) + past_key_values (N×4 tensors)
 *   Steps 1+: [withPastSession] — inputs: (decoder_input_ids=1×1, enc_mask, past_kv)
 *                                  note: encoder_hidden_states is absent — the ONNX tracer
 *                                  optimised it away since cross-attn KVs are pre-computed
 *                                  outputs: logits(1,1,V) + new_past_key_values
 *
 * decoder_input_ids is always (1,1) — STATIC shape in the with-past model, which allows
 * NNAPI to pre-compile it at session creation time.
 *
 * Complexity: O(n) total vs O(n²) for the no-cache decoder.
 *
 * ## No-cache fallback
 * When [withPastSession] is null (decoder_with_past_int8.onnx not yet exported):
 *   All steps use [firstStepSession] with the full growing sequence, exactly as before.
 *   This path is preserved for backward compatibility during the export transition.
 *
 * ## KV tensor naming convention
 * first-step outputs:  pkv_0, pkv_1, ..., pkv_{4N-1}
 * with-past inputs:    pkv_0, pkv_1, ..., pkv_{4N-1}   (same names)
 * with-past outputs:   new_pkv_0, ..., new_pkv_{4N-1}
 *
 * Slot order per layer i: [self_key, self_value, cross_key, cross_value]
 * Flat index: i*4 + slot (0-3)
 */
internal object IndicTransDecoder {

    private const val TAG = "IndicTransDecoder"

    private const val DECODER_INPUT_IDS_NAME      = "decoder_input_ids"
    private const val ENCODER_HIDDEN_STATES_NAME  = "encoder_hidden_states"
    private const val ENCODER_ATTENTION_MASK_NAME = "encoder_attention_mask"
    private const val LOGITS_NAME                 = "logits"

    // N-gram repetition guard: stop if the last `period` tokens equal the prior `period` tokens,
    // for any period in 1..NGRAM_MAX_PERIOD. Catches single-token loops (period=1) as well as
    // alternating patterns like Zi-Zi-Zi (period=2) and JAl-JAl-JAl (period=3/4).
    private const val NGRAM_MAX_PERIOD = 4

    // ── Public API ─────────────────────────────────────────────────────────────

    /**
     * @param firstStepSession   decoder_int8.onnx — used for step 0 (and all steps in no-cache mode)
     * @param withPastSession    decoder_with_past_int8.onnx — used for steps 1+ (null = no-cache)
     * @param maxNewTokens       upper bound on tokens generated (capped dynamically by source length)
     */
    fun decode(
        firstStepSession: OrtSession,
        withPastSession: OrtSession?,
        encoderOutput: IndicTransEncoder.EncoderOutput,
        encoderMask: IntArray,
        eosId: Int,
        decoderStartId: Int,
        maxNewTokens: Int = 210
    ): IntArray {
        return if (withPastSession != null) {
            decodeKvCache(firstStepSession, withPastSession, encoderOutput, encoderMask, eosId, decoderStartId, maxNewTokens)
        } else {
            decodeNoCache(firstStepSession, encoderOutput, encoderMask, eosId, decoderStartId, maxNewTokens)
        }
    }

    // ── KV-cache decode path ───────────────────────────────────────────────────

    private fun decodeKvCache(
        firstStepSession: OrtSession,
        withPastSession: OrtSession,
        encoderOutput: IndicTransEncoder.EncoderOutput,
        encoderMask: IntArray,
        eosId: Int,
        decoderStartId: Int,
        maxNewTokens: Int
    ): IntArray {
        // Infer number of KV tensor pairs from the with-past session's input count:
        //   with-past inputs = 2 standard (decoder_input_ids + encoder_attention_mask)
        //                    + 4 × numLayers KV tensors
        //   encoder_hidden_states is NOT an input of the with-past model — the tracer
        //   optimised it away because cross-attn KVs are already in pkv_{i*4+2/3}.
        val numKvTensors = withPastSession.inputNames.size - 2
        if (numKvTensors <= 0 || numKvTensors % 4 != 0) {
            Log.w(TAG, "Unexpected KV tensor count ($numKvTensors) in with-past session — falling back to no-cache")
            return decodeNoCache(firstStepSession, encoderOutput, encoderMask, eosId, decoderStartId, maxNewTokens)
        }

        val generated = mutableListOf<Int>()
        val encHiddenTensor = buildEncoderHiddenTensor(encoderOutput)
        val encMaskTensor   = buildEncoderMaskTensor(encoderMask)

        var pastKeyValues: List<OnnxTensor> = emptyList()

        try {
            // ── Step 0: first-step decoder ──────────────────────────────────
            val firstDecTensor = buildSingleTokenTensor(decoderStartId)
            val firstInputs = mapOf(
                DECODER_INPUT_IDS_NAME      to firstDecTensor,
                ENCODER_HIDDEN_STATES_NAME  to encHiddenTensor,
                ENCODER_ATTENTION_MASK_NAME to encMaskTensor
            )

            var lastToken: Int
            val firstResult = firstStepSession.run(firstInputs)
            try {
                firstDecTensor.close()
                val logits = firstResult.get(LOGITS_NAME).orElse(null) as? OnnxTensor
                    ?: return generated.toIntArray().also {
                        Log.e(TAG, "Logits not found in first-step output")
                    }
                lastToken = argmaxPosition0(logits)

                // Copy KV tensors out of the result before it is closed
                pastKeyValues = (0 until numKvTensors).map { i ->
                    val t = firstResult.get("pkv_$i").orElse(null) as? OnnxTensor
                        ?: return generated.toIntArray().also {
                            Log.e(TAG, "pkv_$i not found in first-step output")
                        }
                    copyFloatTensor(t)
                }
            } finally {
                firstResult.close()
            }

            if (lastToken == eosId) {
                Log.d(TAG, "EOS at step 0")
                return generated.toIntArray()
            }
            generated.add(lastToken)

            // ── Steps 1+: with-past decoder (processes one token at a time) ──
            var stepFailed = false
            var step = 1
            while (step < maxNewTokens && !stepFailed) {
                val decTensor = buildSingleTokenTensor(lastToken)
                val inputs    = buildWithPastInputs(decTensor, encMaskTensor, pastKeyValues)
                val result    = withPastSession.run(inputs)

                var nextToken = eosId
                var newPastKv: List<OnnxTensor> = emptyList()

                try {
                    decTensor.close()

                    val logits = result.get(LOGITS_NAME).orElse(null) as? OnnxTensor
                    if (logits == null) {
                        Log.e(TAG, "Logits not found at step $step")
                        stepFailed = true
                    } else {
                        nextToken = argmaxPosition0(logits)
                        var kvOk = true
                        val kvList = mutableListOf<OnnxTensor>()
                        for (i in 0 until numKvTensors) {
                            val t = result.get("new_pkv_$i").orElse(null) as? OnnxTensor
                            if (t == null) {
                                Log.e(TAG, "new_pkv_$i not found at step $step")
                                kvList.forEach { it.close() }
                                kvOk = false; stepFailed = true; break
                            }
                            kvList.add(copyFloatTensor(t))
                        }
                        if (kvOk) newPastKv = kvList
                    }
                } finally {
                    result.close()
                }

                if (stepFailed) break

                pastKeyValues.forEach { it.close() }
                pastKeyValues = newPastKv

                if (nextToken == eosId) {
                    Log.d(TAG, "EOS at step $step")
                    break
                }

                generated.add(nextToken)
                lastToken = nextToken

                if (trimNGramRepetition(generated)) {
                    Log.w(TAG, "N-gram repetition at step $step — trimmed and stopped")
                    break
                }
                step++
            }
        } catch (e: Exception) {
            Log.e(TAG, "KV-cache decode failed at step ${generated.size}: ${e.message}")
        } finally {
            encHiddenTensor.close()
            encMaskTensor.close()
            pastKeyValues.forEach { it.close() }
        }

        Log.d(TAG, "KV-cache decode: ${generated.size} token(s)")
        return generated.toIntArray()
    }

    // ── No-cache fallback (original O(n²) path) ────────────────────────────────

    private fun decodeNoCache(
        session: OrtSession,
        encoderOutput: IndicTransEncoder.EncoderOutput,
        encoderMask: IntArray,
        eosId: Int,
        decoderStartId: Int,
        maxNewTokens: Int
    ): IntArray {
        val generated = mutableListOf<Int>()
        val decInputIds = mutableListOf(decoderStartId)

        val encHiddenTensor = buildEncoderHiddenTensor(encoderOutput)
        val encMaskTensor   = buildEncoderMaskTensor(encoderMask)

        try {
            for (step in 0 until maxNewTokens) {
                val decLongs  = LongArray(decInputIds.size) { decInputIds[it].toLong() }
                val decShape  = longArrayOf(1L, decInputIds.size.toLong())
                val decTensor = OnnxTensor.createTensor(
                    OrtEnvironmentManager.env, LongBuffer.wrap(decLongs), decShape
                )

                val nextToken = try {
                    session.run(
                        mapOf(
                            DECODER_INPUT_IDS_NAME      to decTensor,
                            ENCODER_HIDDEN_STATES_NAME  to encHiddenTensor,
                            ENCODER_ATTENTION_MASK_NAME to encMaskTensor
                        )
                    ).use { result ->
                        decTensor.close()
                        val logits = result.get(LOGITS_NAME).orElse(null) as? OnnxTensor
                            ?: return generated.toIntArray().also {
                                Log.e(TAG, "Logits not found at step $step")
                            }
                        argmaxLastPosition(logits, decInputIds.size)
                    }
                } catch (e: Exception) {
                    decTensor.close()
                    Log.e(TAG, "Decoder step $step failed: ${e.message}")
                    break
                }

                if (nextToken == eosId) {
                    Log.d(TAG, "EOS at step $step")
                    break
                }

                generated.add(nextToken)
                decInputIds.add(nextToken)

                if (trimNGramRepetition(generated)) {
                    Log.w(TAG, "N-gram repetition at step $step — trimmed and stopped")
                    break
                }
            }
        } finally {
            encHiddenTensor.close()
            encMaskTensor.close()
        }

        Log.d(TAG, "No-cache decode: ${generated.size} token(s)")
        return generated.toIntArray()
    }

    // ── Tensor builders ────────────────────────────────────────────────────────

    private fun buildSingleTokenTensor(tokenId: Int): OnnxTensor {
        val shape = longArrayOf(1L, 1L)
        return OnnxTensor.createTensor(
            OrtEnvironmentManager.env,
            LongBuffer.wrap(longArrayOf(tokenId.toLong())),
            shape
        )
    }

    private fun buildEncoderHiddenTensor(output: IndicTransEncoder.EncoderOutput): OnnxTensor {
        val shape = longArrayOf(1L, output.seqLen.toLong(), output.hiddenSize.toLong())
        return OnnxTensor.createTensor(
            OrtEnvironmentManager.env,
            FloatBuffer.wrap(output.hiddenStates),
            shape
        )
    }

    private fun buildEncoderMaskTensor(mask: IntArray): OnnxTensor {
        val shape = longArrayOf(1L, mask.size.toLong())
        return OnnxTensor.createTensor(
            OrtEnvironmentManager.env,
            LongBuffer.wrap(LongArray(mask.size) { mask[it].toLong() }),
            shape
        )
    }

    private fun buildWithPastInputs(
        decTensor: OnnxTensor,
        encMaskTensor: OnnxTensor,
        pastKeyValues: List<OnnxTensor>
    ): Map<String, OnnxTensor> {
        val map = mutableMapOf(
            DECODER_INPUT_IDS_NAME      to decTensor,
            ENCODER_ATTENTION_MASK_NAME to encMaskTensor
        )
        pastKeyValues.forEachIndexed { i, t -> map["pkv_$i"] = t }
        return map
    }

    /** Copies a float OnnxTensor so it survives after its owning OrtSession.Result is closed. */
    private fun copyFloatTensor(src: OnnxTensor): OnnxTensor {
        val shape = src.info.shape
        val buf   = src.floatBuffer
        val data  = FloatArray(buf.remaining()).also { buf.get(it) }
        return OnnxTensor.createTensor(OrtEnvironmentManager.env, FloatBuffer.wrap(data), shape)
    }

    // ── Argmax helpers ─────────────────────────────────────────────────────────

    /** Argmax over vocab at position 0 of a (1, 1, V) logit tensor (KV-cache output). */
    private fun argmaxPosition0(tensor: OnnxTensor): Int {
        val V   = tensor.info.shape[2].toInt()
        val buf = tensor.floatBuffer
        var bestIdx = 0
        var bestVal = buf.get(0)
        for (v in 1 until V) {
            val x = buf.get(v)
            if (x > bestVal) { bestVal = x; bestIdx = v }
        }
        return bestIdx
    }

    /** Argmax at position (seqLen-1) of a (1, T, V) logit tensor (no-cache output). */
    private fun argmaxLastPosition(tensor: OnnxTensor, seqLen: Int): Int {
        val V      = tensor.info.shape[2].toInt()
        val buf    = tensor.floatBuffer
        val offset = (seqLen - 1) * V
        var bestIdx = 0
        var bestVal = buf.get(offset)
        for (v in 1 until V) {
            val x = buf.get(offset + v)
            if (x > bestVal) { bestVal = x; bestIdx = v }
        }
        return bestIdx
    }

    // ── Repetition guard ───────────────────────────────────────────────────────

    /**
     * Returns the smallest period p (1..NGRAM_MAX_PERIOD) for which the tail of [tokens]
     * shows a repeating n-gram, or 0 if no repetition is found.
     *
     * Catches: period 1 (A,A,…), period 2 (A,B,A,B,…), period 3/4 similarly.
     */
    private fun ngramRepetitionPeriod(tokens: List<Int>): Int {
        val n = tokens.size
        for (period in 1..minOf(NGRAM_MAX_PERIOD, n / 2)) {
            val matches = (0 until period).all { offset ->
                tokens[n - 1 - offset] == tokens[n - 1 - offset - period]
            }
            if (matches) return period
        }
        return 0
    }

    /**
     * Detects an n-gram repetition in [tokens] and, if found, removes the trailing [period]
     * tokens that form the duplicate — so the output ends before the loop starts.
     *
     * Returns true (and mutates [tokens]) when a repetition was trimmed.
     */
    private fun trimNGramRepetition(tokens: MutableList<Int>): Boolean {
        val period = ngramRepetitionPeriod(tokens)
        if (period == 0) return false
        repeat(period) { if (tokens.isNotEmpty()) tokens.removeAt(tokens.lastIndex) }
        return true
    }
}
