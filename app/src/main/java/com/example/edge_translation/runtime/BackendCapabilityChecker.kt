package com.example.edge_translation.runtime

import android.content.Context
import android.os.Build
import android.util.Log
import com.example.edge_translation.models.BackendType

// ─────────────────────────────────────────────────────────────────────────────
// Result types
// ─────────────────────────────────────────────────────────────────────────────

data class BackendCapability(
    val backend: BackendType,
    val isOrtSupported: Boolean,
    /** True when the device has hardware (GPU/NPU/DSP) backing this EP. */
    val isHardwareAccelerated: Boolean,
    val details: String,
    val warnings: List<String> = emptyList()
)

data class DeviceCapabilityReport(
    val cpu: BackendCapability,
    val nnapi: BackendCapability,
    val compiledOrtProviders: Set<String>
)

// ─────────────────────────────────────────────────────────────────────────────
// Checker
// ─────────────────────────────────────────────────────────────────────────────

/**
 * Reports device and ORT-binary capabilities for CPU and NNAPI backends.
 *
 * ## NNAPI — the Android GPU path
 * NNAPI is the ONLY mechanism for GPU/NPU acceleration with ORT on Android.
 * ORT's Android AAR does not include Vulkan, OpenCL, or Metal execution providers.
 *
 * Hardware support by chipset family (NNAPI 1.2+ = API 28+):
 * - Qualcomm Snapdragon 710+  → Adreno GPU + Hexagon DSP (strong INT8 support)
 * - Samsung Exynos 9820+      → Mali GPU + Exynos NPU
 * - Google Tensor / Pixel 6+  → Tensor Processing Unit (dedicated ML accelerator)
 * - MediaTek Dimensity 1000+  → MediaTek APU v4+
 *
 * ## Graph partitioning with NNAPI
 * ORT partitions the model graph at session creation:
 *   supported ops → NNAPI hardware
 *   unsupported ops → CPU EP fallback (silent)
 *
 * For our INT8 models:
 * - CRAFT detector (INT8 QDQ conv): NNAPI 1.2+ supports QUANT8_ASYMM conv → GPU acceleration
 * - EasyOCR recognizer (BiLSTM): BiLSTM is NOT in the NNAPI op set → CPU EP always
 * - IndicTrans2 (INT8 transformer): matmul/gemm → partial NNAPI; layer_norm → USE_FP16 on GPU
 *
 * ## Feature flag reliability
 * `android.hardware.neural_networks` is NOT reliably present even on devices with hardware
 * NNAPI drivers. Many OEMs don't declare this feature. The only definitive test is to run
 * inference and compare timing — if NNAPI is faster than CPU EP, hardware is engaged.
 */
class BackendCapabilityChecker(private val context: Context) {

    private val tag = "BackendCapabilityChecker"

    private val compiledProviders: Set<String> by lazy {
        OrtEnvironmentManager.getCompiledProviders().map { it.lowercase() }.toSet()
    }

    // ── Public API ─────────────────────────────────────────────────────────

    fun generateReport(): DeviceCapabilityReport {
        val report = DeviceCapabilityReport(
            cpu             = checkCpu(),
            nnapi           = checkNnapi(),
            compiledOrtProviders = compiledProviders
        )
        Log.i(tag, formatReport(report))
        return report
    }

    fun check(backend: BackendType): BackendCapability = when (backend) {
        BackendType.CPU   -> checkCpu()
        BackendType.NNAPI -> checkNnapi()
    }

    // ── Individual checks ──────────────────────────────────────────────────

    private fun checkCpu(): BackendCapability = BackendCapability(
        backend              = BackendType.CPU,
        isOrtSupported       = true,
        isHardwareAccelerated = false,
        details = "CPU EP — always available. " +
            "Uses $INTRA_OP_THREADS intra-op threads on ARM cores with ALL_OPT graph passes. " +
            "Full ONNX operator coverage. Reliable baseline for all models."
    )

    private fun checkNnapi(): BackendCapability {
        val warnings   = mutableListOf<String>()
        val inBinary   = "nnapi" in compiledProviders
        val apiLevel   = Build.VERSION.SDK_INT
        val nnapiSpec  = when {
            apiLevel >= 31 -> "NNAPI 1.3 (API 31+)"
            apiLevel >= 30 -> "NNAPI 1.3 (API 30)"
            else           -> "NNAPI 1.2 (API 29)"
        }

        if (!inBinary) {
            return BackendCapability(
                backend              = BackendType.NNAPI,
                isOrtSupported       = false,
                isHardwareAccelerated = false,
                details  = "NNAPIExecutionProvider absent from ORT binary. Use 'onnxruntime-android' AAR.",
                warnings = listOf("NNAPI EP not compiled in")
            )
        }

        // `android.hardware.neural_networks` is NOT a reliable hardware indicator.
        // Many devices with GPU NNAPI drivers don't advertise this feature.
        // We report it but note its unreliability.
        val hasFeatureFlag = context.packageManager
            .hasSystemFeature("android.hardware.neural_networks")

        // Try to infer likely hardware support from chipset (best-effort heuristic)
        val manufacturer  = Build.MANUFACTURER.lowercase()
        val model         = Build.MODEL.lowercase()
        val likelyHardware = hasFeatureFlag ||
            manufacturer.contains("google") ||
            manufacturer.contains("samsung") ||
            manufacturer.contains("qualcomm") ||
            model.contains("pixel")

        if (!hasFeatureFlag) {
            warnings.add(
                "Device does not advertise 'android.hardware.neural_networks' feature. " +
                    "This flag is UNRELIABLE — many devices with GPU NNAPI support omit it. " +
                    "Run the CPU and NNAPI benchmarks: if NNAPI is faster, hardware is engaged."
            )
        }

        warnings.add(
            "EasyOCR recognizer (BiLSTM): BiLSTM is not in the NNAPI op set → CPU EP fallback. " +
                "CRAFT detector (INT8 conv) and transformer matmul → NNAPI hardware where supported."
        )

        return BackendCapability(
            backend              = BackendType.NNAPI,
            isOrtSupported       = true,
            isHardwareAccelerated = likelyHardware,
            details = buildString {
                append("NNAPI EP — Android GPU/NPU acceleration path. ")
                append("Spec: $nnapiSpec. API level: $apiLevel. ")
                append("Feature flag: $hasFeatureFlag. ")
                append("ORT partitions graph: INT8 QDQ conv/matmul → GPU/DSP; ")
                append("unsupported ops (BiLSTM, unusual shapes) → CPU EP. ")
                append("USE_FP16 flag: residual FP32 ops run in FP16 on GPU. ")
                append("If NNAPI timing > CPU timing → device uses reference CPU driver (no hardware).")
            },
            warnings = warnings
        )
    }

    // ── Formatting ─────────────────────────────────────────────────────────

    private fun formatReport(r: DeviceCapabilityReport): String = buildString {
        appendLine("╔══════ Device Backend Capability Report ══════╗")
        appendLine("  ORT compiled providers : ${r.compiledOrtProviders}")
        appendLine("  CPU  : supported=true")
        appendLine("  NNAPI: supported=${r.nnapi.isOrtSupported}, likelyHwAccel=${r.nnapi.isHardwareAccelerated}")
        r.nnapi.warnings.forEach { appendLine("    ⚠ $it") }
        append("╚══════════════════════════════════════════════╝")
    }

    companion object {
        internal const val INTRA_OP_THREADS = 4
    }
}
