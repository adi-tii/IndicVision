package com.example.edge_translation.models

import ai.onnxruntime.OrtSession
import android.content.Context
import android.util.Log
import com.example.edge_translation.runtime.OrtRuntimeManager
import com.example.edge_translation.runtime.SessionKey
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext

/**
 * High-level access point for all ONNX sessions used in the pipeline (INT8 models only).
 *
 * Each public method returns the [OrtSession] for a specific model role, creating it on first
 * access. Callers (OCR engine, translation engine) use the session to run inference — they do
 * NOT close it. Session lifecycle is managed exclusively by [OrtRuntimeManager.release] and
 * [OrtRuntimeManager.switchBackend].
 *
 * ## Why null return instead of throw
 * Model files must be placed in assets or downloaded. Returning null allows the UI to show a
 * "model not ready" state rather than crashing with an unhandled exception.
 *
 * ## Coroutines
 * All session creation methods are suspend functions and run on [Dispatchers.IO].
 */
class ModelManager(
    private val context: Context,
    private val runtimeManager: OrtRuntimeManager,
    private val registry: ModelRegistry = ModelRegistry,
    private val resolver: AssetResolver = AssetResolver()
) {

    private val tag = "ModelManager"

    // ── Session accessors ──────────────────────────────────────────────────

    /** CRAFT text detector session (INT8). Language-agnostic; shared across all 5 target languages. */
    suspend fun getOcrDetectorSession(): OrtSession? = withContext(Dispatchers.IO) {
        val entry = registry.getOcrDetector() ?: run {
            Log.e(tag, "OCR detector not registered")
            return@withContext null
        }
        loadSession(entry)
    }

    /** EasyOCR recognizer session (INT8) for [languageCode]. Supported: hi, mr, bn, kn, ta. */
    suspend fun getOcrRecognizerSession(languageCode: String): OrtSession? = withContext(Dispatchers.IO) {
        val entry = registry.getOcrRecognizer(languageCode) ?: run {
            Log.e(tag, "OCR recognizer not registered for lang=$languageCode")
            return@withContext null
        }
        loadSession(entry)
    }

    /** IndicTrans2 encoder session (INT8). Shared across all source languages. */
    suspend fun getTranslationEncoderSession(): OrtSession? = withContext(Dispatchers.IO) {
        val entry = registry.getTranslationEncoder() ?: run {
            Log.e(tag, "Translation encoder not registered")
            return@withContext null
        }
        loadSession(entry)
    }

    /**
     * IndicTrans2 encoder session loaded from a filesystem path (avoids large JVM heap allocation).
     * [modelFilePath] must be the absolute path produced by [DecoderModelLoader.getEncoderFilePath].
     */
    suspend fun getTranslationEncoderSessionFromFile(modelFilePath: String): OrtSession? =
        withContext(Dispatchers.IO) {
            val entry = registry.getTranslationEncoder() ?: run {
                Log.e(tag, "Translation encoder not registered")
                return@withContext null
            }
            try {
                // Always CPU: NNAPI is 3× slower for the encoder on this device class.
                runtimeManager.getOrCreateSessionFromFileOnCpu(
                    modelFilePath  = modelFilePath,
                    modelAssetPath = entry.assetPath
                )
            } catch (e: Exception) {
                Log.e(tag, "Encoder file session creation failed: ${e.message}")
                null
            }
        }

    /** IndicTrans2 decoder session (INT8). Load via byte-array (smaller INT8 fits in heap). */
    suspend fun getTranslationDecoderSession(): OrtSession? = withContext(Dispatchers.IO) {
        val entry = registry.getTranslationDecoder() ?: run {
            Log.e(tag, "Translation decoder not registered")
            return@withContext null
        }
        loadSession(entry)
    }

    /**
     * IndicTrans2 decoder session loaded from a filesystem path.
     * Use this for large decoders where byte-array loading risks OOM.
     */
    suspend fun getTranslationDecoderSessionFromFile(modelFilePath: String): OrtSession? =
        withContext(Dispatchers.IO) {
            val entry = registry.getTranslationDecoder() ?: run {
                Log.e(tag, "Translation decoder not registered")
                return@withContext null
            }
            try {
                // Always CPU: NNAPI adds 10× latency per KV-cache step due to
                // CPU↔accelerator tensor transfers (72 KV pairs × N decode steps).
                runtimeManager.getOrCreateSessionFromFileOnCpu(
                    modelFilePath  = modelFilePath,
                    modelAssetPath = entry.assetPath
                )
            } catch (e: Exception) {
                Log.e(tag, "Decoder file session creation failed: ${e.message}")
                null
            }
        }

    /**
     * KV-cache decoder session (decoder_with_past_int8.onnx) loaded from filesystem.
     * Returns null if the model hasn't been exported yet — IndicTransDecoder will then
     * fall back to the no-cache first-step decoder automatically.
     */
    suspend fun getTranslationDecoderWithPastSessionFromFile(modelFilePath: String): OrtSession? =
        withContext(Dispatchers.IO) {
            val entry = registry.getTranslationDecoderWithPast() ?: return@withContext null
            try {
                // Always CPU: same rationale as decoder above.
                runtimeManager.getOrCreateSessionFromFileOnCpu(
                    modelFilePath  = modelFilePath,
                    modelAssetPath = entry.assetPath
                )
            } catch (e: Exception) {
                Log.e(tag, "DecoderWithPast file session creation failed: ${e.message}")
                null
            }
        }

    // ── Utility ────────────────────────────────────────────────────────────

    /** Returns a map from every registered model to its asset-availability status. */
    suspend fun getModelAvailabilityReport(): Map<ModelEntry, Boolean> =
        withContext(Dispatchers.IO) { resolver.checkAllAvailable(context) }

    /**
     * Warms up sessions for all available models under the active backend.
     * Call during app startup to eliminate first-inference latency. Missing models are skipped.
     */
    suspend fun warmUpAvailableModels() {
        Log.i(tag, "Warming up sessions, backend=${runtimeManager.getActiveBackend()}")
        val available = withContext(Dispatchers.IO) {
            resolver.filterAvailable(context, ModelRegistry.ALL_MODELS)
        }
        available.forEach { entry -> loadSession(entry) }
        Log.i(tag, "Warm-up complete: ${available.size} session(s) loaded.")
    }

    /** Closes all cached sessions. Call when switching backends via Settings. */
    fun releaseAll() {
        runtimeManager.sessionFactory.closeAll()
    }

    // ── Internal ───────────────────────────────────────────────────────────

    private suspend fun loadSession(entry: ModelEntry): OrtSession? {
        if (!resolver.isAvailable(context, entry)) {
            Log.w(
                tag,
                "Skipping session creation for ${entry.id}: " +
                    "asset not found at ${entry.assetPath}. " +
                    "Add the model file to app/src/main/assets/${entry.assetPath}."
            )
            return null
        }
        return try {
            runtimeManager.sessionFactory.getOrCreate(
                key = SessionKey(entry.assetPath, runtimeManager.getActiveBackend()),
                modelLoader = {
                    resolver.load(context, entry)
                        ?: error("AssetResolver returned null for ${entry.assetPath} after isAvailable=true")
                }
            )
        } catch (e: Exception) {
            Log.e(tag, "Session creation failed for ${entry.id}: ${e.message}")
            null
        }
    }
}
