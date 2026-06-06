package com.example.edge_translation.translation

import android.content.Context
import android.util.Log
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import java.io.File

/**
 * Copies INT8-quantized ONNX translation models from APK assets to filesDir so ORT can
 * memory-map them via file path instead of loading them into the JVM heap.
 */
internal class DecoderModelLoader(private val context: Context) {

    private val tag = "TranslationModelLoader"

    suspend fun getDecoderFilePath(): String? = getModelFilePath(
        assetPath = DECODER_ASSET_PATH,
        cacheName  = DECODER_CACHE_NAME,
        label      = "Decoder"
    )

    suspend fun getEncoderFilePath(): String? = getModelFilePath(
        assetPath = ENCODER_ASSET_PATH,
        cacheName  = ENCODER_CACHE_NAME,
        label      = "Encoder"
    )

    /** Returns the with-past decoder path, or null if the asset doesn't exist yet. */
    suspend fun getDecoderWithPastFilePath(): String? {
        return try {
            context.assets.open(DECODER_WITH_PAST_ASSET_PATH).close()
            getModelFilePath(
                assetPath = DECODER_WITH_PAST_ASSET_PATH,
                cacheName  = DECODER_WITH_PAST_CACHE_NAME,
                label      = "DecoderWithPast"
            )
        } catch (_: Exception) {
            Log.d(tag, "decoder_with_past_int8.onnx not found — KV-cache disabled, using no-cache fallback")
            null
        }
    }

    fun isCached(): Boolean {
        val enc = File(context.filesDir, ENCODER_CACHE_NAME)
        val dec = File(context.filesDir, DECODER_CACHE_NAME)
        return enc.exists() && enc.length() > MIN_EXPECTED_BYTES &&
               dec.exists() && dec.length() > MIN_EXPECTED_BYTES
    }

    fun clearCache() {
        listOf(ENCODER_CACHE_NAME, DECODER_CACHE_NAME, DECODER_WITH_PAST_CACHE_NAME).forEach { name ->
            val f = File(context.filesDir, name)
            if (f.exists()) f.delete().also { Log.i(tag, "Cleared $name") }
        }
    }

    private suspend fun getModelFilePath(
        assetPath: String,
        cacheName: String,
        label: String
    ): String? = withContext(Dispatchers.IO) {
        val cacheFile = File(context.filesDir, cacheName)
        if (cacheFile.exists() && cacheFile.length() > MIN_EXPECTED_BYTES) {
            // Verify the cached file still matches the asset. ONNX files are stored
            // uncompressed (noCompress in build.gradle), so AssetFileDescriptor.length
            // gives the real byte count. If sizes differ the APK was updated — evict.
            val assetSize = try {
                context.assets.openFd(assetPath).use { it.length }
            } catch (_: Exception) {
                -1L   // compressed or missing — trust the cache
            }
            if (assetSize < 0L || cacheFile.length() == assetSize) {
                Log.d(tag, "$label cache hit: ${cacheFile.absolutePath} (${cacheFile.length()} bytes)")
                return@withContext cacheFile.absolutePath
            }
            Log.i(tag, "$label cache stale (cached=${cacheFile.length()}, asset=$assetSize) — refreshing")
            cacheFile.delete()
        }
        Log.i(tag, "$label not cached — copying from assets (may take 10-60 s on first launch)…")
        try {
            context.assets.open(assetPath).use { src ->
                cacheFile.outputStream().use { dst ->
                    src.copyTo(dst, bufferSize = COPY_BUFFER_BYTES)
                }
            }
            Log.i(tag, "$label copied to ${cacheFile.absolutePath} (${cacheFile.length()} bytes)")
            cacheFile.absolutePath
        } catch (e: Exception) {
            cacheFile.delete()
            Log.e(tag, "Failed to copy $label from assets: ${e.message}")
            null
        }
    }

    companion object {
        const val ENCODER_ASSET_PATH              = "models/translation/encoder_int8.onnx"
        const val DECODER_ASSET_PATH              = "models/translation/decoder_int8.onnx"
        const val DECODER_WITH_PAST_ASSET_PATH    = "models/translation/decoder_with_past_int8.onnx"
        const val ENCODER_CACHE_NAME              = "encoder_int8.onnx"
        const val DECODER_CACHE_NAME              = "decoder_int8.onnx"
        const val DECODER_WITH_PAST_CACHE_NAME    = "decoder_with_past_int8.onnx"
        private const val MIN_EXPECTED_BYTES      = 1_000_000L
        private const val COPY_BUFFER_BYTES       = 8 * 1024 * 1024
    }
}
