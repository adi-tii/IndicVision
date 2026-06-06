package com.example.edge_translation.runtime

import ai.onnxruntime.OrtException
import ai.onnxruntime.OrtSession
import android.util.Log
import com.example.edge_translation.models.BackendType
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock

/**
 * Identifies a cached session: the model's canonical asset path combined with the backend.
 * When the backend changes, all existing sessions are evicted and recreated lazily on first use.
 */
data class SessionKey(val modelAssetPath: String, val backend: BackendType)

/**
 * Creates [OrtSession] objects on demand and caches them for reuse.
 *
 * ## Invariants enforced here
 * - Sessions are NEVER created more than once per [SessionKey]. The [Mutex] ensures
 *   that even if two coroutines request the same model simultaneously, only one session
 *   is created and both callers receive the same cached instance.
 * - Sessions are NEVER recreated per inference. After the first creation, [getOrCreate]
 *   returns the cached session in O(1) without acquiring the lock.
 * - [OrtSession.SessionOptions] is closed immediately after session creation to free
 *   native memory. Sessions hold their own native state and do not need the options after creation.
 *
 * ## Backend switching
 * Call [closeAll] (e.g. from [OrtRuntimeManager.switchBackend]) to evict all cached sessions.
 * The next [getOrCreate] call will create fresh sessions with the new backend's options.
 *
 * ## Thread safety
 * - [OrtSession.run] is thread-safe — multiple coroutines can run inference concurrently
 *   on the same session. No locking is required at the inference call site.
 * - Session creation is guarded by a [Mutex] to prevent double-creation races.
 * - [closeAll] uses a synchronised read+clear on the cache; small race window exists if a
 *   creation is in-flight. Document: callers should not call [closeAll] and [getOrCreate]
 *   concurrently. This is naturally satisfied by the backend-switch flow.
 */
class OrtSessionFactory(private val optionsBuilder: SessionOptionsBuilder = SessionOptionsBuilder) {

    private val tag = "OrtSessionFactory"
    private val cache = mutableMapOf<SessionKey, OrtSession>()
    private val mutex = Mutex()

    /**
     * Returns an existing session for [key] if cached, otherwise creates one by invoking
     * [modelLoader] to obtain the raw model bytes.
     *
     * [modelLoader] is called at most once per [key]. It is executed inside the coroutine
     * that triggered the cache miss, on whatever dispatcher is active at the call site.
     * Callers should ensure it runs on [kotlinx.coroutines.Dispatchers.IO].
     *
     * @throws OrtException if session creation fails (e.g. model is malformed or EP is broken).
     */
    suspend fun getOrCreate(key: SessionKey, modelLoader: () -> ByteArray): OrtSession {
        // Fast path: return cached session without acquiring the lock.
        cache[key]?.let { return it }

        return mutex.withLock {
            // Re-check inside the lock in case another coroutine created the session
            // between the fast-path check and lock acquisition.
            cache[key]?.let {
                Log.d(tag, "Cache hit (post-lock) for ${key.modelAssetPath} / ${key.backend}")
                return@withLock it
            }

            createSession(key, modelLoader)
        }
    }

    /**
     * Returns an existing session for [key] if cached, otherwise creates one by loading
     * the ONNX model directly from [modelFilePath] on the device filesystem.
     *
     * Use this for models > ~500 MB (e.g. the decoder) where the JVM byte-array path fails.
     * The file must exist on the device filesystem before calling this method.
     *
     * @param key           Cache key — same semantics as [getOrCreate].
     * @param modelFilePath Absolute path to the .onnx file on the device filesystem.
     */
    suspend fun getOrCreateFromFile(key: SessionKey, modelFilePath: String): OrtSession {
        cache[key]?.let { return it }
        return mutex.withLock {
            cache[key]?.let { return@withLock it }
            createSessionFromFile(key, modelFilePath)
        }
    }

    /** Returns the cached session for [key], or null if it has not been created yet. */
    fun getExisting(key: SessionKey): OrtSession? = cache[key]

    /**
     * Closes and removes a single cached session.
     * Silently does nothing if [key] is not cached.
     */
    suspend fun closeSession(key: SessionKey) = mutex.withLock {
        cache.remove(key)?.closeQuietly(key.modelAssetPath)
    }

    /**
     * Closes all cached sessions and clears the cache.
     * Called by [OrtRuntimeManager.switchBackend] and [OrtRuntimeManager.release].
     *
     * Not a suspend function — safe to call from lifecycle callbacks or [runBlocking] in tests.
     */
    fun closeAll() {
        synchronized(cache) {
            if (cache.isEmpty()) return
            Log.i(tag, "Closing ${cache.size} cached ORT session(s).")
            cache.forEach { (key, session) -> session.closeQuietly(key.modelAssetPath) }
            cache.clear()
        }
    }

    // ── Internal ───────────────────────────────────────────────────────────

    private fun createSessionFromFile(key: SessionKey, modelFilePath: String): OrtSession {
        Log.i(tag, "Creating ORT session from file: $modelFilePath / ${key.backend.name}")
        val buildResult = optionsBuilder.build(key.backend)
        if (buildResult.actualBackend != key.backend) {
            Log.w(tag, "EP fallback: requested=${key.backend.name}, actual=${buildResult.actualBackend.name}")
        }
        val session: OrtSession = try {
            buildResult.options.use { opts ->
                OrtEnvironmentManager.env.createSession(modelFilePath, opts)
            }
        } catch (e: OrtException) {
            Log.e(tag, "ORT file session creation failed for $modelFilePath: ${e.message}")
            throw e
        }
        logSessionMetadata(session, key)
        cache[key] = session
        Log.i(tag, "File session cached: $modelFilePath / ${key.backend.name}")
        return session
    }

    private fun createSession(key: SessionKey, modelLoader: () -> ByteArray): OrtSession {
        Log.i(tag, "Creating ORT session: ${key.modelAssetPath} / ${key.backend.name}")

        val buildResult = optionsBuilder.build(key.backend)

        if (buildResult.actualBackend != key.backend) {
            Log.w(
                tag,
                "EP fallback detected at session creation: requested=${key.backend.name}, " +
                    "actual=${buildResult.actualBackend.name}. " +
                    "Warnings: ${buildResult.warnings}"
            )
        }

        val session: OrtSession = try {
            buildResult.options.use { opts ->
                val modelBytes = modelLoader()
                Log.d(tag, "Model bytes loaded: ${modelBytes.size} bytes")
                OrtEnvironmentManager.env.createSession(modelBytes, opts)
            }
        } catch (e: OrtException) {
            Log.e(tag, "ORT session creation failed for ${key.modelAssetPath}: ${e.message}")
            throw e
        }

        logSessionMetadata(session, key)
        cache[key] = session
        Log.i(tag, "Session cached: ${key.modelAssetPath} / ${key.backend.name}")
        return session
    }

    private fun logSessionMetadata(session: OrtSession, key: SessionKey) {
        try {
            val inputs = session.inputNames
            val outputs = session.outputNames
            Log.i(tag, "Session [${key.modelAssetPath}] inputs : $inputs")
            Log.i(tag, "Session [${key.modelAssetPath}] outputs: $outputs")
        } catch (e: Exception) {
            Log.w(tag, "Could not read session metadata for ${key.modelAssetPath}: ${e.message}")
        }
    }

    private fun OrtSession.closeQuietly(label: String) {
        try {
            close()
            Log.d(tag, "Session closed: $label")
        } catch (e: Exception) {
            Log.e(tag, "Error closing session $label: ${e.message}")
        }
    }
}
