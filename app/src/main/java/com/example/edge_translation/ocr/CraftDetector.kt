package com.example.edge_translation.ocr

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtSession
import android.graphics.Bitmap
import android.util.Log
import com.example.edge_translation.runtime.OrtEnvironmentManager
import java.nio.FloatBuffer

internal data class DetectedRegion(
    val left: Int,
    val top: Int,
    val right: Int,
    val bottom: Int,
    val score: Float = 0f   // max heatmap score within the BFS component; used by NMS
)

internal object CraftDetector {

    private const val TAG = "CraftDetector"

    // Reduced from EasyOCR default of 2560 — 1280 balances accuracy vs mobile memory.
    private const val CANVAS_SIZE = 1280
    private const val SIZE_MULTIPLE = 32

    // EasyOCR uses low_text=0.4 for initial pixel discovery and text_threshold=0.7
    // as a secondary filter to reject weak components.
    private const val LOW_TEXT = 0.4f            // BFS flood-fill threshold (was 0.7, far too high)
    private const val TEXT_THRESHOLD = 0.7f      // secondary: reject component if max score < this
    private const val MIN_COMPONENT_AREA = 10    // heatmap pixels; filters noise

    // ImageNet normalization
    private val MEAN = floatArrayOf(0.485f, 0.456f, 0.406f)
    private val STD  = floatArrayOf(0.229f, 0.224f, 0.225f)

    private val DIRS = arrayOf(intArrayOf(-1, 0), intArrayOf(1, 0),
                               intArrayOf(0, -1), intArrayOf(0, 1))

    /**
     * Runs CRAFT detection on [bitmap] using the provided [session].
     * Returns bounding boxes in original-image coordinates.
     */
    fun detect(bitmap: Bitmap, session: OrtSession): List<DetectedRegion> {
        val (resized, scaleX, scaleY) = resizeForCraft(bitmap)
        val craftH = resized.height
        val craftW = resized.width
        Log.d(TAG, "CRAFT input: ${craftW}×${craftH}, scales x=$scaleX y=$scaleY")

        val inputTensor = bitmapToTensor(resized)
        val inputs = mapOf("input" to inputTensor)

        return try {
            session.run(inputs).use { result ->
                inputTensor.close()
                // Try known CRAFT output names before falling back.
                // Falling back to first() risks returning score_link instead of score_text.
                val scoreTensor = result.get("score_map").orElse(null) as? OnnxTensor
                    ?: result.get("score_text").orElse(null) as? OnnxTensor
                    ?: result.get("output").orElse(null) as? OnnxTensor
                    ?: result.first().value as? OnnxTensor
                    ?: return emptyList<DetectedRegion>().also {
                        Log.e(TAG, "score_map/score_text output not found")
                    }
                val scoreText = extractScoreText(scoreTensor, craftH / 2, craftW / 2)
                extractBoxes(scoreText, craftH / 2, craftW / 2, scaleX, scaleY)
            }
        } catch (e: Exception) {
            inputTensor.close()
            Log.e(TAG, "CRAFT inference failed: ${e.message}", e)
            emptyList()
        }
    }

    // ── Preprocessing ──────────────────────────────────────────────────────

    private fun resizeForCraft(src: Bitmap): Triple<Bitmap, Float, Float> {
        val origW = src.width.toFloat()
        val origH = src.height.toFloat()
        // Never upscale; shrink so neither dimension exceeds CANVAS_SIZE
        val scale = minOf(CANVAS_SIZE / origW, CANVAS_SIZE / origH, 1f)
        // Pad to multiples of SIZE_MULTIPLE (required by VGG-based CRAFT backbone)
        val tW = (((origW * scale).toInt() + SIZE_MULTIPLE - 1) / SIZE_MULTIPLE) * SIZE_MULTIPLE
        val tH = (((origH * scale).toInt() + SIZE_MULTIPLE - 1) / SIZE_MULTIPLE) * SIZE_MULTIPLE
        val resized = Bitmap.createScaledBitmap(src, tW, tH, true)
        return Triple(resized, origW / tW.toFloat(), origH / tH.toFloat())
    }

    private fun bitmapToTensor(bmp: Bitmap): OnnxTensor {
        val h = bmp.height
        val w = bmp.width
        val pixels = IntArray(h * w).also { bmp.getPixels(it, 0, w, 0, 0, w, h) }
        val floats = FloatArray(3 * h * w)
        val planeSize = h * w

        for (i in pixels.indices) {
            val px = pixels[i]
            val r = ((px shr 16) and 0xFF) / 255f
            val g = ((px shr 8)  and 0xFF) / 255f
            val b = (px          and 0xFF) / 255f
            // CHW layout — channel stride = planeSize
            floats[i]                  = (r - MEAN[0]) / STD[0]
            floats[planeSize + i]      = (g - MEAN[1]) / STD[1]
            floats[2 * planeSize + i]  = (b - MEAN[2]) / STD[2]
        }

        val shape = longArrayOf(1L, 3L, h.toLong(), w.toLong())
        return OnnxTensor.createTensor(OrtEnvironmentManager.env, FloatBuffer.wrap(floats), shape)
    }

    // ── Output parsing ─────────────────────────────────────────────────────

    /**
     * Reads the score_text channel from the CRAFT output tensor.
     * Handles both NHWC (1, H, W, 2) and NCHW (1, 2, H, W) layouts by inspecting shape.
     */
    private fun extractScoreText(
        tensor: OnnxTensor,
        heatH: Int,
        heatW: Int
    ): Array<FloatArray> {
        val shape = tensor.info.shape   // e.g. [1, H, W, 2] or [1, 2, H, W]
        val buf   = tensor.floatBuffer  // flat, row-major buffer — no copy
        val out   = Array(heatH) { FloatArray(heatW) }

        when {
            shape.size == 4 && shape[3] == 2L -> {
                // NHWC: (1, H, W, 2)  →  index = h*W*2 + w*2 + c
                for (r in 0 until heatH) {
                    for (c in 0 until heatW) {
                        out[r][c] = buf.get(r * heatW * 2 + c * 2 + 0)
                    }
                }
            }
            shape.size == 4 && shape[1] == 2L -> {
                // NCHW: (1, 2, H, W)  →  index = ch*H*W + h*W + w  (ch=0 = score_text)
                for (r in 0 until heatH) {
                    for (c in 0 until heatW) {
                        out[r][c] = buf.get(r * heatW + c)
                    }
                }
            }
            else -> Log.e(TAG, "Unexpected score_map shape: ${shape.toList()}")
        }

        // Diagnostic: log score stats
        var maxScore = 0f
        var above04 = 0
        for (r in 0 until heatH) {
            for (c in 0 until heatW) {
                val v = out[r][c]
                if (v > maxScore) maxScore = v
                if (v >= LOW_TEXT) above04++
            }
        }
        Log.d(TAG, "Heatmap ${heatW}x${heatH}: max_score=$maxScore, pixels>=${LOW_TEXT}: $above04")

        return out
    }

    // ── Box extraction ─────────────────────────────────────────────────────

    private fun extractBoxes(
        scoreText: Array<FloatArray>,
        heatH: Int,
        heatW: Int,
        scaleX: Float,
        scaleY: Float
    ): List<DetectedRegion> {
        val visited = Array(heatH) { BooleanArray(heatW) }
        val regions = mutableListOf<DetectedRegion>()

        for (startR in 0 until heatH) {
            for (startC in 0 until heatW) {
                if (visited[startR][startC] || scoreText[startR][startC] < LOW_TEXT) continue

                // BFS connected component at LOW_TEXT threshold
                var minR = startR; var maxR = startR
                var minC = startC; var maxC = startC
                var area = 0
                var maxScore = 0f
                val queue = ArrayDeque<Int>()  // encode (r, c) as r*heatW+c
                queue.add(startR * heatW + startC)
                visited[startR][startC] = true

                while (queue.isNotEmpty()) {
                    val encoded = queue.removeFirst()
                    val r = encoded / heatW
                    val c = encoded % heatW
                    area++
                    val s = scoreText[r][c]
                    if (s > maxScore) maxScore = s
                    if (r < minR) minR = r; if (r > maxR) maxR = r
                    if (c < minC) minC = c; if (c > maxC) maxC = c

                    for (d in DIRS) {
                        val nr = r + d[0]; val nc = c + d[1]
                        if (nr in 0 until heatH && nc in 0 until heatW
                            && !visited[nr][nc]
                            && scoreText[nr][nc] >= LOW_TEXT) {
                            visited[nr][nc] = true
                            queue.add(nr * heatW + nc)
                        }
                    }
                }

                // Filter 1: minimum area
                if (area < MIN_COMPONENT_AREA) continue

                // Filter 2: max text score must be above TEXT_THRESHOLD
                // (matches EasyOCR: np.max(textmap[labels==k]) < text_threshold → skip)
                if (maxScore < TEXT_THRESHOLD) continue

                // Calculate dilation-like expansion (matching EasyOCR's niter)
                val compW = maxC - minC + 1
                val compH = maxR - minR + 1
                val niter = (Math.sqrt((area.toDouble() * Math.min(compW, compH)) /
                                       (compW.toDouble() * compH)) * 2).toInt()
                val padding = Math.max(niter, 2)  // at least 2 heatmap pixels padding

                // Heatmap coords → original image coords
                val ox1 = ((minC - padding).coerceAtLeast(0) * 2 * scaleX).toInt()
                val oy1 = ((minR - padding).coerceAtLeast(0) * 2 * scaleY).toInt()
                val ox2 = ((maxC + 1 + padding).coerceAtMost(heatW) * 2 * scaleX).toInt()
                val oy2 = ((maxR + 1 + padding).coerceAtMost(heatH) * 2 * scaleY).toInt()

                Log.d(TAG, "Region: area=$area max=$maxScore niter=$niter box=($ox1,$oy1)-($ox2,$oy2)")
                regions.add(DetectedRegion(ox1, oy1, ox2, oy2, maxScore))
            }
        }

        Log.d(TAG, "Detected ${regions.size} text region(s) before NMS")
        return suppressOverlapping(regions)
    }

    // Greedy NMS: suppress lower-scored boxes that overlap a higher-scored box.
    // Sorted by score (descending) so that strong detections suppress weak ones,
    // not the other way around as area-based sorting incorrectly did.
    private fun suppressOverlapping(
        boxes: List<DetectedRegion>,
        iouThreshold: Float = 0.5f
    ): List<DetectedRegion> {
        if (boxes.size <= 1) return boxes
        val sorted = boxes.sortedByDescending { it.score }
        val keep = BooleanArray(sorted.size) { true }
        for (i in sorted.indices) {
            if (!keep[i]) continue
            for (j in i + 1 until sorted.size) {
                if (keep[j] && iou(sorted[i], sorted[j]) > iouThreshold) keep[j] = false
            }
        }
        return sorted.filterIndexed { idx, _ -> keep[idx] }
            .also { Log.d(TAG, "After NMS: ${it.size} region(s)") }
    }

    private fun iou(a: DetectedRegion, b: DetectedRegion): Float {
        val iL = maxOf(a.left, b.left).toFloat()
        val iT = maxOf(a.top,  b.top).toFloat()
        val iR = minOf(a.right, b.right).toFloat()
        val iB = minOf(a.bottom, b.bottom).toFloat()
        if (iR <= iL || iB <= iT) return 0f
        val inter = (iR - iL) * (iB - iT)
        val aArea = (a.right - a.left).toFloat() * (a.bottom - a.top)
        val bArea = (b.right - b.left).toFloat() * (b.bottom - b.top)
        return inter / (aArea + bArea - inter)
    }
}
