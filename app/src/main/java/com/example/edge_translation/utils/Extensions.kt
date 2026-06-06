package com.example.edge_translation.utils

import android.content.Context
import android.graphics.Bitmap
import android.graphics.ImageDecoder
import android.net.Uri

fun Uri.toBitmap(context: Context): Bitmap? = runCatching {
    val source = ImageDecoder.createSource(context.contentResolver, this)
    // Force software allocator — HARDWARE bitmaps throw on getPixel() which is used
    // by CraftDetector.bitmapToTensor() and TextRecognizer.preprocessBitmap().
    ImageDecoder.decodeBitmap(source) { decoder, _, _ ->
        decoder.allocator = ImageDecoder.ALLOCATOR_SOFTWARE
    }
}.getOrNull()

fun Long.formatDuration(): String = when {
    this < 1_000L -> "${this}ms"
    this < 60_000L -> "${"%.1f".format(this / 1_000f)}s"
    else -> "${this / 60_000}m ${(this % 60_000) / 1_000}s"
}

fun Float.formatMemory(): String = "${"%.1f".format(this)} MB"

fun Double.format1dp(): String = "%.1f".format(this)
fun Double.format2dp(): String = "%.2f".format(this)
