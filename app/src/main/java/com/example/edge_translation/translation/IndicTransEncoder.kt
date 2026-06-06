package com.example.edge_translation.translation

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtSession
import android.util.Log
import com.example.edge_translation.runtime.OrtEnvironmentManager
import java.nio.FloatBuffer
import java.nio.LongBuffer

/**
 * Runs the IndicTrans2 encoder ONNX session.
 *
 * Tensor spec (TRANSLATION_SETUP.md Section 5):
 *   Inputs : input_ids       (1, S) int64
 *            attention_mask  (1, S) int64
 *   Output : last_hidden_state (1, S, 512) float32
 *
 * S ≤ 210 (max_source_positions).
 */
internal object IndicTransEncoder {

    private const val TAG = "IndicTransEncoder"

    /**
     * Runs the encoder and returns the hidden state tensor as a flat FloatArray in
     * row-major order (S × 512 floats for batch size 1).
     *
     * @param session     The cached OrtSession for encoder_int8.onnx
     * @param inputIds    Token ID sequence (length S)
     * @param attnMask    Attention mask (length S, all 1s for single-batch inference)
     * @return            hidden states as FloatArray of length S × D_MODEL (S × 512)
     *                    or null if inference fails
     */
    fun encode(
        session: OrtSession,
        inputIds: IntArray,
        attnMask: IntArray
    ): EncoderOutput? {
        val S = inputIds.size
        require(attnMask.size == S) { "inputIds and attnMask length mismatch: $S vs ${attnMask.size}" }

        // Build int64 tensors from IntArray (ORT requires Long)
        val idLongs   = LongArray(S) { inputIds[it].toLong() }
        val maskLongs = LongArray(S) { attnMask[it].toLong() }

        val shape = longArrayOf(1L, S.toLong())
        val idTensor   = OnnxTensor.createTensor(OrtEnvironmentManager.env, LongBuffer.wrap(idLongs), shape)
        val maskTensor = OnnxTensor.createTensor(OrtEnvironmentManager.env, LongBuffer.wrap(maskLongs), shape)

        val inputs = mapOf(
            INPUT_IDS_NAME      to idTensor,
            ATTENTION_MASK_NAME to maskTensor
        )

        return try {
            session.run(inputs).use { result ->
                idTensor.close()
                maskTensor.close()

                val outputTensor = result.get(LAST_HIDDEN_STATE_NAME).orElse(null) as? OnnxTensor
                    ?: result.first().value as? OnnxTensor
                    ?: return null.also { Log.e(TAG, "Encoder output '$LAST_HIDDEN_STATE_NAME' not found") }

                // Shape: (1, S, 512) — copy flat float data
                val floatBuf = outputTensor.floatBuffer
                val hiddenSize = (outputTensor.info.shape[2]).toInt()
                val data = FloatArray(S * hiddenSize)
                floatBuf.get(data)

                EncoderOutput(hiddenStates = data, seqLen = S, hiddenSize = hiddenSize)
                    .also { Log.d(TAG, "Encoder done: seqLen=$S hiddenSize=$hiddenSize") }
            }
        } catch (e: Exception) {
            idTensor.close()
            maskTensor.close()
            Log.e(TAG, "Encoder inference failed: ${e.message}")
            null
        }
    }

    /** Holds the encoder's last_hidden_state as a flat FloatArray. */
    data class EncoderOutput(
        val hiddenStates: FloatArray,   // flat [S × hiddenSize]
        val seqLen: Int,
        val hiddenSize: Int
    )

    private const val INPUT_IDS_NAME       = "input_ids"
    private const val ATTENTION_MASK_NAME  = "attention_mask"
    private const val LAST_HIDDEN_STATE_NAME = "last_hidden_state"
}
