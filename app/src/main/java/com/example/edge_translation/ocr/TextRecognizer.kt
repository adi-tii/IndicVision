package com.example.edge_translation.ocr

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtSession
import android.content.Context
import android.graphics.Bitmap
import android.util.Log
import com.example.edge_translation.runtime.OrtEnvironmentManager
import java.io.BufferedReader
import java.io.InputStreamReader
import java.nio.FloatBuffer
import kotlin.math.ceil
import kotlin.math.max

/**
 * Runs EasyOCR-style recognition on cropped text-region bitmaps.
 *
 * Each instance is bound to one [languageCode] and loads the corresponding charset file on
 * construction. The charset maps CTC output class indices (1-based, class 0 = blank) to
 * Unicode characters. Charset files are stored in assets at:
 *   models/ocr/charsets/charset_<script>.txt
 *
 * Input tensor:  (1, 1, 64, W) float32 — grayscale, normalized to [-1, 1]
 * Output tensor: (T, 1, num_classes) float32 — CTC logits, greedy decoded
 *
 * Preprocessing matches EasyOCR's NormalizePAD:
 *   1. Resize to (resized_w, 64) preserving aspect ratio
 *   2. Normalize: pixel = (pixel / 255 - 0.5) / 0.5 → range [-1, 1]
 *   3. Right-pad with edge-replicated pixels to padded_w
 *
 * Contrast adjustment matches EasyOCR's adjust_contrast_grey:
 *   If contrast (p90 - p10) / max(10, p90 + p10) < 0.4, stretch to [25, 225].
 */
internal class TextRecognizer(context: Context, private val languageCode: String) {

    private val tag = "TextRecognizer[$languageCode]"

    companion object {
        private const val IMG_H = 64
        private const val CONTRAST_THRESHOLD = 0.4f
        private const val TARGET_CONTRAST = 0.4f
    }

    // charset[i] maps class index (i+1) to its character; class 0 is CTC blank (not in list)
    private val charset: List<String> = loadCharset(context)

    val isReady: Boolean get() = charset.isNotEmpty()

    // ── Public API ─────────────────────────────────────────────────────────

    /**
     * Recognizes text in [crop] (a bounding-box crop from the original image).
     * Returns (text, confidence) where confidence is average max-logit over non-blank
     * timesteps (proxy for CTC certainty; lower = less reliable).
     * Returns ("", Float.NEGATIVE_INFINITY) if charset unavailable or session fails.
     */
    fun recognize(crop: Bitmap, session: OrtSession): Pair<String, Float> {
        if (!isReady) {
            Log.w(tag, "Charset not loaded — skipping recognition")
            return Pair("", Float.NEGATIVE_INFINITY)
        }
        val tensor = preprocessBitmap(crop)
        val inputs = mapOf("input" to tensor)
        return try {
            session.run(inputs).use { result ->
                tensor.close()
                val outputTensor = result.get("output").orElse(null) as? OnnxTensor
                    ?: result.first().value as? OnnxTensor
                    ?: return Pair("", Float.NEGATIVE_INFINITY).also {
                        Log.e(tag, "output tensor not found")
                    }

                val shape = outputTensor.info.shape
                Log.d(tag, "Output shape: ${shape.toList()}, charset size: ${charset.size}")
                if (shape.size == 3 && shape[2].toInt() != charset.size + 1) {
                    Log.e(tag, "num_classes MISMATCH: model=${shape[2]}, charset=${charset.size + 1}")
                }

                ctcGreedyDecode(outputTensor)
            }
        } catch (e: Exception) {
            tensor.close()
            Log.e(tag, "Recognition failed: ${e.message}")
            Pair("", Float.NEGATIVE_INFINITY)
        }
    }

    // ── Preprocessing ──────────────────────────────────────────────────────

    /**
     * Preprocesses a bitmap crop for recognition, matching EasyOCR's pipeline:
     * 1. Convert to grayscale
     * 2. Apply contrast enhancement if needed
     * 3. Resize to height=64 preserving aspect ratio
     * 4. NormalizePAD: normalize to [-1,1] and right-pad with edge pixels
     */
    private fun preprocessBitmap(bmp: Bitmap): OnnxTensor {
        val srcW = bmp.width
        val srcH = bmp.height

        // Step 1: Bulk pixel read (one JNI call vs srcW×srcH individual calls)
        val argbPixels = IntArray(srcW * srcH)
        bmp.getPixels(argbPixels, 0, srcW, 0, 0, srcW, srcH)

        // Step 2: Convert ARGB → BT.601 luma in [0..255] (single pass, integer arithmetic)
        val grayPixels = IntArray(srcW * srcH)
        for (i in argbPixels.indices) {
            val px = argbPixels[i]
            // integer BT.601: (r*77 + g*150 + b*29) >> 8  ≈  r*0.299 + g*0.587 + b*0.114
            grayPixels[i] = ((px shr 16 and 0xFF) * 77 +
                             (px shr 8  and 0xFF) * 150 +
                             (px        and 0xFF) * 29) ushr 8
        }

        // Step 3: Contrast enhancement
        adjustContrastGrey(grayPixels, srcW, srcH)

        // Step 4: Resize to target height, preserving aspect ratio
        val ratio    = srcW.toFloat() / srcH.toFloat()
        val resizedW = max(1, ceil(IMG_H * ratio).toInt())
        val paddedW  = resizedW

        // Scale original bitmap to (resizedW, IMG_H) with bilinear interpolation,
        // then read pixels in bulk — avoids creating an intermediate grayscale Bitmap.
        val scaled       = Bitmap.createScaledBitmap(bmp, resizedW, IMG_H, true)
        val scaledPixels = IntArray(resizedW * IMG_H)
        scaled.getPixels(scaledPixels, 0, resizedW, 0, 0, resizedW, IMG_H)
        scaled.recycle()

        // Step 5: NormalizePAD — extract luma, normalize to [-1, 1], right-pad
        val floats = FloatArray(IMG_H * paddedW)
        for (y in 0 until IMG_H) {
            for (x in 0 until resizedW) {
                val px   = scaledPixels[y * resizedW + x]
                val luma = ((px shr 16 and 0xFF) * 77 +
                            (px shr 8  and 0xFF) * 150 +
                            (px        and 0xFF) * 29) ushr 8
                // EasyOCR: (pixel/255 - 0.5) / 0.5
                floats[y * paddedW + x] = (luma / 255f - 0.5f) / 0.5f
            }
            if (paddedW > resizedW) {
                val edgeVal = floats[y * paddedW + resizedW - 1]
                for (x in resizedW until paddedW) floats[y * paddedW + x] = edgeVal
            }
        }

        val shape = longArrayOf(1L, 1L, IMG_H.toLong(), paddedW.toLong())
        return OnnxTensor.createTensor(OrtEnvironmentManager.env, FloatBuffer.wrap(floats), shape)
    }

    /**
     * Port of EasyOCR's adjust_contrast_grey.
     * If image contrast is below threshold, stretches pixel values to improve visibility.
     */
    private fun adjustContrastGrey(pixels: IntArray, width: Int, height: Int) {
        if (pixels.isEmpty()) return

        // Compute p10 and p90 percentiles
        val sorted = pixels.copyOf()
        sorted.sort()
        val n = sorted.size
        val p10 = sorted[(n * 0.1f).toInt().coerceIn(0, n - 1)]
        val p90 = sorted[(n * 0.9f).toInt().coerceIn(0, n - 1)]

        val high = p90.toFloat()
        val low = p10.toFloat()
        val contrast = (high - low) / max(10f, high + low)

        if (contrast < TARGET_CONTRAST) {
            val rangeVal = max(10f, high - low)
            val ratio = 200f / rangeVal
            for (i in pixels.indices) {
                val v = ((pixels[i] - low + 25f) * ratio).toInt()
                pixels[i] = v.coerceIn(0, 255)
            }
            Log.d(tag, "Contrast adjusted: ${contrast} < $TARGET_CONTRAST (p10=$p10, p90=$p90)")
        }
    }

    // ── CTC decoding ───────────────────────────────────────────────────────

    /**
     * Greedy CTC decode from output tensor of shape (T, 1, num_classes).
     * Class 0 = blank; class i maps to charset[i-1].
     *
     * Returns (text, confidence) where confidence is the mean max-logit over non-blank
     * timesteps. Higher values (closer to 0 in log-space, or positive after softmax)
     * indicate more certain predictions. Values below MIN_CONFIDENCE indicate unreliable
     * output that the caller should discard.
     */
    private fun ctcGreedyDecode(tensor: OnnxTensor): Pair<String, Float> {
        val shape = tensor.info.shape   // [T, B, C]
        if (shape.size != 3) {
            Log.e(tag, "Unexpected recognizer output shape: ${shape.toList()}")
            return Pair("", Float.NEGATIVE_INFINITY)
        }
        val T   = shape[0].toInt()
        val C   = shape[2].toInt()
        val buf = tensor.floatBuffer

        val sb          = StringBuilder()
        var prevIdx     = 0
        var scoreSum    = 0f
        var nonBlankCnt = 0

        for (t in 0 until T) {
            val offset  = t * C
            var bestIdx = 0
            var bestVal = buf.get(offset)
            for (c in 1 until C) {
                val v = buf.get(offset + c)
                if (v > bestVal) { bestVal = v; bestIdx = c }
            }

            if (bestIdx != 0) {
                scoreSum    += bestVal
                nonBlankCnt++
            }

            if (bestIdx != 0 && bestIdx != prevIdx) {
                val charIdx = bestIdx - 1
                if (charIdx < charset.size) sb.append(charset[charIdx])
            }
            prevIdx = bestIdx
        }

        val confidence = if (nonBlankCnt > 0) scoreSum / nonBlankCnt else Float.NEGATIVE_INFINITY
        return Pair(sb.toString(), confidence)
    }

    // ── Charset loading ────────────────────────────────────────────────────

    private fun charsetAssetPath(): String = when (languageCode) {
        "hi", "mr" -> "models/ocr/charsets/charset_devanagari.txt"
        "bn"       -> "models/ocr/charsets/charset_bengali.txt"
        "kn"       -> "models/ocr/charsets/charset_kannada.txt"
        "ta"       -> "models/ocr/charsets/charset_tamil.txt"
        else       -> {
            Log.w(tag, "No charset mapping for '$languageCode', defaulting to devanagari")
            "models/ocr/charsets/charset_devanagari.txt"
        }
    }

    private fun loadCharset(context: Context): List<String> {
        val path = charsetAssetPath()
        return try {
            context.assets.open(path).use { stream ->
                val content = BufferedReader(InputStreamReader(stream, Charsets.UTF_8))
                    .readText()
                // Split on newlines, trim carriage returns, remove only trailing empty line
                val lines = content.split('\n')
                    .map { it.trimEnd('\r') }
                    .toMutableList()
                // Remove trailing empty line from final newline in file
                if (lines.isNotEmpty() && lines.last().isEmpty()) {
                    lines.removeAt(lines.lastIndex)
                }
                lines.toList()
            }.also { Log.i(tag, "Charset loaded from $path: ${it.size} characters") }
        } catch (e: Exception) {
            Log.e(tag, "Cannot load charset from $path: ${e.message}")
            emptyList()
        }
    }
}
