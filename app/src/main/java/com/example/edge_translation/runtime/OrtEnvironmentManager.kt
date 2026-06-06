package com.example.edge_translation.runtime

import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtException
import ai.onnxruntime.OrtLoggingLevel
import android.util.Log

/**
 * Singleton wrapper around [OrtEnvironment].
 *
 * OrtEnvironment is itself a native singleton — every call to [OrtEnvironment.getEnvironment]
 * returns the same underlying object. This wrapper ensures we initialize it exactly once with
 * the correct logging level and surfaces the available execution providers on startup.
 *
 * Lifecycle: the environment is intentionally never closed. It must outlive all [OrtSession]
 * objects. Closing sessions before app exit is handled by [OrtSessionFactory.closeAll].
 */
object OrtEnvironmentManager {

    private const val TAG = "OrtEnvironmentManager"
    private const val ENV_NAME = "EdgeTranslationRuntime"

    // OrtProvider.toString() in ORT 1.20.0 returns the enum constant name ("CPU", "NNAPI"),
    // NOT the full EP string ("CPUExecutionProvider"). Match accordingly.
    private val EXPECTED_PROVIDERS = setOf("CPU", "NNAPI")

    /**
     * The shared [OrtEnvironment]. Thread-safe — initialization is done inside [lazy] which
     * uses SYNCHRONIZED mode by default. All subsequent accesses are lock-free reads.
     *
     * Logging level is set to VERBOSE so that ORT logs EP partition decisions during session
     * creation. These messages appear in logcat under the "onnxruntime" tag and are the primary
     * mechanism to observe which operators were assigned to which execution provider.
     */
    val env: OrtEnvironment by lazy {
        try {
            OrtEnvironment.getEnvironment(OrtLoggingLevel.ORT_LOGGING_LEVEL_VERBOSE, ENV_NAME)
                .also { Log.i(TAG, "OrtEnvironment initialized: $ENV_NAME") }
        } catch (e: OrtException) {
            Log.e(TAG, "Failed to create OrtEnvironment with VERBOSE logging: ${e.message}")
            Log.i(TAG, "Retrying with default logging level")
            OrtEnvironment.getEnvironment()
        }.also {
            auditAvailableProviders()
        }
    }

    /**
     * Returns the set of execution provider names compiled into this ORT binary.
     *
     * IMPORTANT: This tells you what was compiled in, NOT whether the device hardware
     * supports a given provider. For hardware capability, see [BackendCapabilityChecker].
     *
     * Expected values in onnxruntime-android:
     *   "CPUExecutionProvider"   — always present
     *   "NNAPIExecutionProvider" — Android GPU/NPU via Android Neural Networks API
     */
    fun getCompiledProviders(): Set<String> = try {
        // OrtEnvironment.getAvailableProviders() returns Set<OrtProvider> (enum) in ORT 1.18+.
        // OrtProvider.toString() is overridden to return the full EP string e.g. "CPUExecutionProvider".
        OrtEnvironment.getAvailableProviders().map { it.toString() }.toSet()
    } catch (e: OrtException) {
        Log.e(TAG, "Failed to query ORT providers: ${e.message}")
        emptySet()
    }

    private fun auditAvailableProviders() {
        val found = getCompiledProviders()
        Log.i(TAG, "ORT compiled execution providers: $found")
        val missing = EXPECTED_PROVIDERS - found
        if (missing.isNotEmpty()) {
            Log.w(
                TAG,
                "Expected providers absent from ORT binary: $missing. " +
                    "Verify you are using 'onnxruntime-android', not 'onnxruntime-mobile'."
            )
        }
    }
}
