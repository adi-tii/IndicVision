package com.example.edge_translation.ui.screens.translate

import android.graphics.Bitmap
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.gestures.detectDragGestures
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.material3.Button
import androidx.compose.material3.FilledTonalButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Rect
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.layout.onSizeChanged
import androidx.compose.ui.unit.IntSize
import androidx.compose.ui.unit.dp
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min

private const val HANDLE_TOUCH_RADIUS = 40f   // px — touch target for corner handles
private const val MIN_CROP_SIZE = 60f          // px — minimum crop dimension

/** Which part of the crop rect the user is currently dragging. */
private enum class DragTarget { NONE, MOVE, TOP_LEFT, TOP_RIGHT, BOTTOM_LEFT, BOTTOM_RIGHT }

/**
 * Full-screen crop UI shown after the camera returns a photo.
 *
 * Displays [bitmap] with a draggable crop rectangle. The user adjusts the corners
 * to select the area they want to translate, then taps "Crop & Use" or "Skip" to
 * use the full image.
 */
@Composable
fun CropImageScreen(
    bitmap: Bitmap,
    onCropConfirmed: (Bitmap) -> Unit,
    onSkip: (Bitmap) -> Unit,
    onCancel: () -> Unit
) {
    // Canvas size in px — updated when the Box is measured
    var canvasSize by remember { mutableStateOf(IntSize.Zero) }

    // Scale/offset used to fit the bitmap into the canvas (letterbox)
    var drawScale  by remember { mutableStateOf(1f) }
    var drawOffset by remember { mutableStateOf(Offset.Zero) }  // top-left of drawn image

    // Crop rect in CANVAS coordinates (not bitmap coordinates)
    var cropRect by remember { mutableStateOf(Rect.Zero) }

    var dragTarget by remember { mutableStateOf(DragTarget.NONE) }
    // Starting point of the current drag gesture (canvas px)
    var dragStart  by remember { mutableStateOf(Offset.Zero) }
    var rectAtDragStart by remember { mutableStateOf(Rect.Zero) }

    Column(
        modifier = Modifier
            .fillMaxSize()
            .background(Color.Black)
    ) {
        // ── Image + crop overlay ──────────────────────────────────────────
        Box(
            modifier = Modifier
                .weight(1f)
                .fillMaxWidth()
                .onSizeChanged { size ->
                    canvasSize = size
                    // Compute letterbox scale and offset
                    val sx = size.width.toFloat() / bitmap.width
                    val sy = size.height.toFloat() / bitmap.height
                    drawScale = min(sx, sy)
                    val drawW = bitmap.width * drawScale
                    val drawH = bitmap.height * drawScale
                    drawOffset = Offset(
                        (size.width - drawW) / 2f,
                        (size.height - drawH) / 2f
                    )
                    // Default crop rect = 80% of the drawn image, centered
                    val margin = drawW * 0.1f
                    cropRect = Rect(
                        left   = drawOffset.x + margin,
                        top    = drawOffset.y + margin,
                        right  = drawOffset.x + drawW - margin,
                        bottom = drawOffset.y + drawH - margin
                    )
                }
        ) {
            Canvas(
                modifier = Modifier
                    .fillMaxSize()
                    .pointerInput(Unit) {
                        detectDragGestures(
                            onDragStart = { pos ->
                                dragStart = pos
                                rectAtDragStart = cropRect
                                dragTarget = hitTest(pos, cropRect)
                            },
                            onDrag = { change, _ ->
                                change.consume()
                                val delta = change.position - dragStart
                                cropRect = applyDrag(
                                    rect     = rectAtDragStart,
                                    delta    = delta,
                                    target   = dragTarget,
                                    bounds   = Rect(
                                        left   = drawOffset.x,
                                        top    = drawOffset.y,
                                        right  = drawOffset.x + bitmap.width * drawScale,
                                        bottom = drawOffset.y + bitmap.height * drawScale
                                    )
                                )
                            },
                            onDragEnd = { dragTarget = DragTarget.NONE }
                        )
                    }
            ) {
                if (canvasSize == IntSize.Zero || drawScale == 0f) return@Canvas

                // Draw the bitmap (letterboxed)
                drawImage(
                    image   = bitmap.asImageBitmap(),
                    topLeft = drawOffset
                )

                // Draw dimmed overlay outside crop rect
                val overlayColor = Color.Black.copy(alpha = 0.5f)
                drawRect(color = overlayColor, topLeft = Offset.Zero,
                    size = androidx.compose.ui.geometry.Size(size.width.toFloat(), cropRect.top))
                drawRect(color = overlayColor, topLeft = Offset(0f, cropRect.bottom),
                    size = androidx.compose.ui.geometry.Size(size.width.toFloat(), size.height - cropRect.bottom))
                drawRect(color = overlayColor,
                    topLeft = Offset(0f, cropRect.top),
                    size = androidx.compose.ui.geometry.Size(cropRect.left, cropRect.height))
                drawRect(color = overlayColor,
                    topLeft = Offset(cropRect.right, cropRect.top),
                    size = androidx.compose.ui.geometry.Size(size.width - cropRect.right, cropRect.height))

                // Crop border
                drawRect(
                    color   = Color.White,
                    topLeft = cropRect.topLeft,
                    size    = cropRect.size,
                    style   = Stroke(width = 2.dp.toPx())
                )

                // Rule-of-thirds grid lines
                val thirdW = cropRect.width / 3f
                val thirdH = cropRect.height / 3f
                val gridColor = Color.White.copy(alpha = 0.4f)
                for (i in 1..2) {
                    drawLine(gridColor, Offset(cropRect.left + thirdW * i, cropRect.top),
                        Offset(cropRect.left + thirdW * i, cropRect.bottom), strokeWidth = 1.dp.toPx())
                    drawLine(gridColor, Offset(cropRect.left, cropRect.top + thirdH * i),
                        Offset(cropRect.right, cropRect.top + thirdH * i), strokeWidth = 1.dp.toPx())
                }

                // Corner handles
                val handleRadius = 10.dp.toPx()
                val handleColor  = Color.White
                for (corner in listOf(cropRect.topLeft, cropRect.topRight,
                                      cropRect.bottomLeft, cropRect.bottomRight)) {
                    drawCircle(color = handleColor, radius = handleRadius, center = corner)
                }
            }
        }

        // ── Action buttons ─────────────────────────────────────────────────
        Row(
            modifier = Modifier
                .fillMaxWidth()
                .background(MaterialTheme.colorScheme.surface)
                .padding(horizontal = 8.dp, vertical = 10.dp),
            horizontalArrangement = Arrangement.spacedBy(6.dp),
            verticalAlignment = Alignment.CenterVertically
        ) {
            val btnPadding = androidx.compose.foundation.layout.PaddingValues(
                horizontal = 8.dp, vertical = 10.dp
            )
            FilledTonalButton(
                onClick = onCancel,
                modifier = Modifier.weight(1f),
                contentPadding = btnPadding
            ) {
                Text("Cancel", style = MaterialTheme.typography.labelMedium, maxLines = 1)
            }
            FilledTonalButton(
                onClick = { onSkip(bitmap) },
                modifier = Modifier.weight(1f),
                contentPadding = btnPadding
            ) {
                Text("Use Full", style = MaterialTheme.typography.labelMedium, maxLines = 1)
            }
            Button(
                onClick = {
                    if (drawScale > 0f && cropRect != Rect.Zero) {
                        onCropConfirmed(cropBitmap(bitmap, cropRect, drawOffset, drawScale))
                    }
                },
                modifier = Modifier.weight(1.2f),
                contentPadding = btnPadding
            ) {
                Text("Crop & Use", style = MaterialTheme.typography.labelMedium, maxLines = 1)
            }
        }
    }
}

// ── Helpers ────────────────────────────────────────────────────────────────

/** Returns which drag target was hit at [pos], or NONE. */
private fun hitTest(pos: Offset, rect: Rect): DragTarget {
    fun near(corner: Offset) = abs(pos.x - corner.x) < HANDLE_TOUCH_RADIUS &&
                               abs(pos.y - corner.y) < HANDLE_TOUCH_RADIUS
    return when {
        near(rect.topLeft)     -> DragTarget.TOP_LEFT
        near(rect.topRight)    -> DragTarget.TOP_RIGHT
        near(rect.bottomLeft)  -> DragTarget.BOTTOM_LEFT
        near(rect.bottomRight) -> DragTarget.BOTTOM_RIGHT
        rect.contains(pos)     -> DragTarget.MOVE
        else                   -> DragTarget.NONE
    }
}

/** Applies [delta] to [rect] for the given [target], clamped to [bounds]. */
private fun applyDrag(rect: Rect, delta: Offset, target: DragTarget, bounds: Rect): Rect {
    fun clampX(v: Float) = v.coerceIn(bounds.left, bounds.right)
    fun clampY(v: Float) = v.coerceIn(bounds.top, bounds.bottom)
    return when (target) {
        DragTarget.NONE -> rect
        DragTarget.MOVE -> {
            val newLeft  = clampX(rect.left  + delta.x)
            val newTop   = clampY(rect.top   + delta.y)
            val newRight = clampX(rect.right + delta.x)
            val newBot   = clampY(rect.bottom + delta.y)
            // Keep size — shift only if both edges fit inside bounds
            val finalLeft  = if (newLeft < bounds.left || newRight > bounds.right) rect.left  else newLeft
            val finalTop   = if (newTop  < bounds.top  || newBot   > bounds.bottom) rect.top  else newTop
            Rect(finalLeft, finalTop, finalLeft + rect.width, finalTop + rect.height)
        }
        DragTarget.TOP_LEFT -> Rect(
            left   = clampX(min(rect.right - MIN_CROP_SIZE, rect.left + delta.x)),
            top    = clampY(min(rect.bottom - MIN_CROP_SIZE, rect.top + delta.y)),
            right  = rect.right,
            bottom = rect.bottom
        )
        DragTarget.TOP_RIGHT -> Rect(
            left   = rect.left,
            top    = clampY(min(rect.bottom - MIN_CROP_SIZE, rect.top + delta.y)),
            right  = clampX(max(rect.left + MIN_CROP_SIZE, rect.right + delta.x)),
            bottom = rect.bottom
        )
        DragTarget.BOTTOM_LEFT -> Rect(
            left   = clampX(min(rect.right - MIN_CROP_SIZE, rect.left + delta.x)),
            top    = rect.top,
            right  = rect.right,
            bottom = clampY(max(rect.top + MIN_CROP_SIZE, rect.bottom + delta.y))
        )
        DragTarget.BOTTOM_RIGHT -> Rect(
            left   = rect.left,
            top    = rect.top,
            right  = clampX(max(rect.left + MIN_CROP_SIZE, rect.right + delta.x)),
            bottom = clampY(max(rect.top + MIN_CROP_SIZE, rect.bottom + delta.y))
        )
    }
}

/**
 * Crops [bitmap] to the region defined by [cropRect] (canvas coords), converting
 * back to bitmap pixel coordinates via [drawOffset] and [drawScale].
 */
private fun cropBitmap(
    bitmap: Bitmap,
    cropRect: Rect,
    drawOffset: Offset,
    drawScale: Float
): Bitmap {
    val bmpX = ((cropRect.left   - drawOffset.x) / drawScale).toInt().coerceIn(0, bitmap.width)
    val bmpY = ((cropRect.top    - drawOffset.y) / drawScale).toInt().coerceIn(0, bitmap.height)
    val bmpW = (cropRect.width  / drawScale).toInt().coerceIn(1, bitmap.width  - bmpX)
    val bmpH = (cropRect.height / drawScale).toInt().coerceIn(1, bitmap.height - bmpY)
    return Bitmap.createBitmap(bitmap, bmpX, bmpY, bmpW, bmpH)
}
