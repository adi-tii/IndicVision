package com.example.edge_translation.models

import android.content.Context
import android.util.Log
import java.io.IOException

/**
 * Resolves [ModelEntry] asset paths to raw bytes.
 *
 * Models live in the Android assets folder at [ModelEntry.assetPath]. They are read into
 * memory via [Context.assets] and passed directly to [OrtSessionFactory.getOrCreate] as
 * a [ByteArray] loader lambda — no intermediate file-system copies needed.
 *
 * ## Memory note
 * ONNX models for this project range from ~10MB (recognizers) to ~300MB (IndicTrans2).
 * [load] allocates the full model into heap. After passing the bytes to [OrtSession],
 * the byte array becomes eligible for GC — the session holds its own native copy.
 * Do not retain the byte array beyond the session creation call.
 *
 * ## Missing models
 * Models are not bundled with the initial APK — they must be placed in the assets folder
 * before building (development) or downloaded at first launch (future download manager).
 * [isAvailable] returns false for missing models without throwing. The [ModelManager] uses
 * this to skip session creation and log actionable warnings rather than crashing.
 */
class AssetResolver {

    private val tag = "AssetResolver"

    /**
     * Returns true if the asset at [entry.assetPath] exists and can be opened.
     * This is a lightweight check (opens and immediately closes the stream).
     */
    fun isAvailable(context: Context, entry: ModelEntry): Boolean = try {
        context.assets.open(entry.assetPath).use { true }
    } catch (e: IOException) {
        false
    }

    /**
     * Loads the full model into a [ByteArray].
     * Returns null and logs a warning if the asset is missing or unreadable.
     */
    fun load(context: Context, entry: ModelEntry): ByteArray? = try {
        context.assets.open(entry.assetPath).use { stream ->
            val bytes = stream.readBytes()
            Log.i(tag, "Loaded ${entry.filename} (${bytes.size.toHumanReadableSize()})")
            bytes
        }
    } catch (e: IOException) {
        Log.w(
            tag,
            "Model asset not found: ${entry.assetPath}. " +
                "Place the model file there before running inference. IOException: ${e.message}"
        )
        null
    }

    /**
     * Returns a map from every model in [ModelRegistry.ALL_MODELS] to its availability status.
     * Useful for showing a model readiness checklist in the Settings screen or at startup.
     */
    fun checkAllAvailable(context: Context): Map<ModelEntry, Boolean> =
        ModelRegistry.ALL_MODELS.associateWith { isAvailable(context, it) }.also { report ->
            val available = report.count { it.value }
            val total = report.size
            Log.i(tag, "Model availability: $available / $total assets present")
            report.filterValues { !it }.keys.forEach { missing ->
                Log.w(tag, "Missing model: ${missing.id} → ${missing.assetPath}")
            }
        }

    /**
     * Returns the subset of [models] that ARE present in assets.
     * Convenience function for loading only available models at startup.
     */
    fun filterAvailable(context: Context, models: List<ModelEntry>): List<ModelEntry> =
        models.filter { isAvailable(context, it) }

    private fun Int.toHumanReadableSize(): String = when {
        this >= 1_048_576 -> "${"%.1f".format(this / 1_048_576f)} MB"
        this >= 1_024 -> "${"%.1f".format(this / 1_024f)} KB"
        else -> "$this B"
    }
}
