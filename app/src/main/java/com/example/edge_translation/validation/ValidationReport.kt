package com.example.edge_translation.validation

import com.example.edge_translation.models.BackendType

// ── Asset check ────────────────────────────────────────────────────────────

enum class AssetCategory(val displayLabel: String) {
    ONNX_MODEL("ONNX Model"),
    TOKENIZER_FILE("Tokenizer"),
    CHARSET_FILE("Charset")
}

/**
 * Result of a single file-existence check.
 *
 * @param sizeBytes  Actual byte count read from AssetManager.
 *                   0  = file absent.
 *                   -1 = present but size unavailable (compressed asset edge-case).
 */
data class AssetCheckResult(
    val displayName: String,
    val assetPath: String,
    val category: AssetCategory,
    val isPresent: Boolean,
    val sizeBytes: Long = 0L,
    val isMandatory: Boolean = true,
    val exportNote: String = ""   // which script / command produces this file
)

// ── Session check ──────────────────────────────────────────────────────────

enum class SessionCheckStatus {
    RUNNING,   // in-flight
    SUCCESS,   // OrtSession created without error
    FAILED,    // present but OrtSession creation threw
    SKIPPED    // asset missing or check deliberately deferred
}

data class SessionCheckResult(
    val modelName: String,
    val backend: BackendType,
    val status: SessionCheckStatus,
    val durationMs: Long = 0L,
    val errorMessage: String? = null
)

// ── Aggregated report ──────────────────────────────────────────────────────

data class ValidationReport(
    val assetChecks: List<AssetCheckResult>,
    val sessionChecks: List<SessionCheckResult>,
    val compiledProviders: Set<String>,
    /** Backend stored in DataStore (user's last selection). */
    val requestedBackend: BackendType,
    /** Backend currently active in OrtRuntimeManager. */
    val activeBackend: BackendType,
    /** Ready-to-paste shell commands for every missing asset. */
    val missingInstructions: String,
    val timestampMs: Long = System.currentTimeMillis()
) {
    // ── Typed slices ───────────────────────────────────────────────────────

    val onnxChecks: List<AssetCheckResult>
        get() = assetChecks.filter { it.category == AssetCategory.ONNX_MODEL }

    val tokenizerChecks: List<AssetCheckResult>
        get() = assetChecks.filter { it.category == AssetCategory.TOKENIZER_FILE }

    val charsetChecks: List<AssetCheckResult>
        get() = assetChecks.filter { it.category == AssetCategory.CHARSET_FILE }

    // ── Counts ─────────────────────────────────────────────────────────────

    val presentOnnxCount: Int get() = onnxChecks.count { it.isPresent }
    val presentTokenizerCount: Int get() = tokenizerChecks.count { it.isPresent }
    val presentCharsetCount: Int get() = charsetChecks.count { it.isPresent }

    // ── Readiness flags ────────────────────────────────────────────────────

    /** True when every mandatory asset is present and no session check failed. */
    val isFullyReady: Boolean
        get() = assetChecks.filter { it.isMandatory }.all { it.isPresent } &&
                sessionChecks.none { it.status == SessionCheckStatus.FAILED }

    val hasMissingOnnx: Boolean
        get() = onnxChecks.filter { it.isMandatory }.any { !it.isPresent }

    val hasMissingTokenizer: Boolean
        get() = tokenizerChecks.filter { it.isMandatory }.any { !it.isPresent }

    val hasMissingCharset: Boolean
        get() = charsetChecks.filter { it.isMandatory }.any { !it.isPresent }
}
