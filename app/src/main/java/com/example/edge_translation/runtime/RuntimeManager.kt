package com.example.edge_translation.runtime

import ai.onnxruntime.OrtSession
import android.util.Log
import com.example.edge_translation.models.BackendType
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock

// ─────────────────────────────────────────────────────────────────────────────
// Interface (unchanged from architecture phase — keeps OCR/translation decoupled)
// ─────────────────────────────────────────────────────────────────────────────

interface RuntimeManager {
    fun initialize(backend: BackendType)
    fun getActiveBackend(): BackendType
    fun isBackendSupported(backend: BackendType): Boolean
    fun release()
}

// ─────────────────────────────────────────────────────────────────────────────
// Real implementation — replaces PlaceholderRuntimeManager
// ─────────────────────────────────────────────────────────────────────────────

/**
 * Wires together [OrtSessionFactory] and [BackendCapabilityChecker] into a single
 * entry point for the rest of the application.
 *
 * ## Ownership
 * [OrtRuntimeManager] owns the [OrtSessionFactory] — only this class calls
 * [OrtSessionFactory.closeAll]. All other layers obtain sessions by calling
 * [getOrCreateSession] and must NOT close the returned [OrtSession] themselves.
 *
 * ## Backend switching
 * Switching backend calls [OrtSessionFactory.closeAll], which evicts all cached sessions.
 * New sessions are created lazily on the next [getOrCreateSession] call.
 * This means the first inference after a backend switch incurs a one-time session creation cost.
 *
 * ## Initialisation
 * Call [initialize] once (e.g. from Application.onCreate or a splash ViewModel) to:
 * 1. Force OrtEnvironment initialisation (logs available providers).
 * 2. Run [BackendCapabilityChecker.generateReport] (logs device capabilities to logcat).
 * 3. Set the initial active backend.
 *
 * Initialise on a background thread / coroutine — OrtEnvironment creation may take ~100ms.
 */
class OrtRuntimeManager(
    val sessionFactory: OrtSessionFactory,
    private val capabilityChecker: BackendCapabilityChecker
) : RuntimeManager {

    private val tag = "OrtRuntimeManager"

    @Volatile
    private var activeBackend: BackendType = BackendType.CPU
    private val backendMutex = Mutex()

    // ── RuntimeManager interface ───────────────────────────────────────────

    override fun initialize(backend: BackendType) {
        // Force OrtEnvironment init (logs providers).
        OrtEnvironmentManager.env
        val report = capabilityChecker.generateReport()
        val capability = when (backend) {
            BackendType.CPU   -> report.cpu
            BackendType.NNAPI -> report.nnapi
        }
        val resolvedBackend = if (capability.isOrtSupported) backend else {
            Log.w(tag, "Requested backend ${backend.name} not supported by ORT binary. Using CPU.")
            BackendType.CPU
        }
        activeBackend = resolvedBackend
        Log.i(tag, "Runtime initialised. Active backend: ${activeBackend.name}")
    }

    override fun getActiveBackend(): BackendType = activeBackend

    override fun isBackendSupported(backend: BackendType): Boolean =
        capabilityChecker.check(backend).isOrtSupported

    override fun release() {
        sessionFactory.closeAll()
        Log.i(tag, "RuntimeManager released all sessions.")
    }

    // ── Extended API for session management ───────────────────────────────

    /**
     * Switches the active backend and evicts all cached sessions.
     * New sessions for the new backend are created lazily on first use.
     * Must be called from a coroutine (uses [Mutex] for atomicity).
     */
    suspend fun switchBackend(newBackend: BackendType) = backendMutex.withLock {
        if (newBackend == activeBackend) {
            Log.d(tag, "Backend unchanged: ${newBackend.name}")
            return@withLock
        }
        val capability = capabilityChecker.check(newBackend)
        if (!capability.isOrtSupported) {
            Log.w(tag, "Cannot switch to ${newBackend.name}: ${capability.details}")
            return@withLock
        }
        Log.i(tag, "Switching backend: ${activeBackend.name} → ${newBackend.name}")
        sessionFactory.closeAll()
        activeBackend = newBackend
    }

    /**
     * Retrieves or creates an [OrtSession] for the given model asset path using the
     * currently active backend.
     *
     * [modelLoader] must return the raw ONNX model bytes. It is called at most once per
     * (path, backend) pair. Run this on [kotlinx.coroutines.Dispatchers.IO].
     */
    suspend fun getOrCreateSession(
        modelAssetPath: String,
        modelLoader: () -> ByteArray
    ): OrtSession = sessionFactory.getOrCreate(
        key = SessionKey(modelAssetPath, activeBackend),
        modelLoader = modelLoader
    )

    /**
     * Creates or retrieves a cached [OrtSession] by loading the model from [modelFilePath]
     * on the device filesystem. Use for large models (> ~500 MB) where byte-array loading
     * via the JVM heap is unreliable. [modelAssetPath] is used only as the cache key.
     */
    suspend fun getOrCreateSessionFromFile(
        modelFilePath: String,
        modelAssetPath: String
    ): OrtSession = sessionFactory.getOrCreateFromFile(
        key = SessionKey(modelAssetPath, activeBackend),
        modelFilePath = modelFilePath
    )

    /**
     * Like [getOrCreateSessionFromFile] but always uses the CPU EP regardless of
     * [activeBackend]. Use for models where NNAPI is known to be harmful (e.g. the
     * IndicTrans2 translation decoders, where per-step CPU↔accelerator transfers
     * dominate and NNAPI is 10× slower than CPU).
     *
     * The session is cached under [SessionKey(modelAssetPath, CPU)] so it is independent
     * of the user's backend preference. Backend switches that call [sessionFactory.closeAll]
     * will still evict it — re-warmup is handled at app startup and can be retriggered
     * after a switch if needed.
     */
    suspend fun getOrCreateSessionFromFileOnCpu(
        modelFilePath: String,
        modelAssetPath: String
    ): OrtSession = sessionFactory.getOrCreateFromFile(
        key = SessionKey(modelAssetPath, BackendType.CPU),
        modelFilePath = modelFilePath
    )

    /**
     * Returns a [DeviceCapabilityReport] summarising what this device supports.
     * Useful for displaying in the Settings screen and for benchmarking setup.
     */
    fun getCapabilityReport(): DeviceCapabilityReport = capabilityChecker.generateReport()
}
