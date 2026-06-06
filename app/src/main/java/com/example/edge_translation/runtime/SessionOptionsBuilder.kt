package com.example.edge_translation.runtime

import ai.onnxruntime.OrtException
import ai.onnxruntime.OrtSession
import android.util.Log
import com.example.edge_translation.models.BackendType

/**
 * Builds [OrtSession.SessionOptions] for a given [BackendType].
 *
 * ## Execution providers in this project
 *
 * **CPU EP (default)**
 * Always present. Uses [INTRA_OP_THREADS] intra-op threads and ALL_OPT graph optimisations
 * (constant folding, operator fusion, layout transforms). Reliable baseline.
 *
 * **NNAPI EP — the Android GPU/NPU path**
 * NNAPI (Neural Networks API) is the ONLY path to GPU/NPU acceleration with ORT on Android.
 * ORT's Android AAR does not include Vulkan, OpenCL, or Metal EPs.
 *
 * On compatible hardware (Qualcomm Adreno, Samsung Exynos NPU, Google Tensor TPU,
 * MediaTek APU), NNAPI routes quantized INT8 ops to the GPU/DSP/NPU and achieves 3–10×
 * speedup over the CPU EP.
 *
 * ORT 1.20.0 uses `addNnapi()` with no flags (NnapiFlags enum removed in ORT 1.18+).
 * ORT handles graph partitioning internally: INT8 QDQ ops → NNAPI hardware where supported,
 * unsupported ops (BiLSTM, unusual shapes) → CPU EP fallback.
 *
 * On devices WITHOUT NNAPI hardware (emulators, devices without NNAPI drivers), NNAPI falls
 * back to an Android CPU reference driver which is SLOWER than ORT's CPU EP. The benchmark
 * screen will show this via higher timings than CPU.
 *
 * **XNNPACK EP — REMOVED**
 * XNNPACK only accelerates float32 operations. Every INT8 conv layer in our CRAFT detector
 * gets "unsupported Conv in/out data type: QUINT8→QINT8" and falls back to CPU — zero benefit.
 * XNNPACK also introduces an internal pthread pool that conflicts with ORT's thread pool.
 * Removed completely.
 *
 * ## Thread configuration
 * - [INTRA_OP_THREADS] = 4: parallelism within a single op.
 * - [INTER_OP_THREADS] = 1: sequential graph execution to avoid thermal throttling.
 * - SEQUENTIAL execution mode: prevents ORT from running independent nodes in parallel on mobile.
 */
object SessionOptionsBuilder {

    private const val TAG = "SessionOptionsBuilder"

    private const val INTRA_OP_THREADS = 4
    private const val INTER_OP_THREADS = 1

    data class BuildResult(
        val options: OrtSession.SessionOptions,
        val requestedBackend: BackendType,
        /** May differ from requested if EP addition failed (falls back to CPU). */
        val actualBackend: BackendType,
        val warnings: List<String>
    )

    fun build(backend: BackendType): BuildResult {
        val opts = OrtSession.SessionOptions()
        val warnings = mutableListOf<String>()

        opts.setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
        opts.setIntraOpNumThreads(INTRA_OP_THREADS)
        opts.setInterOpNumThreads(INTER_OP_THREADS)
        opts.setExecutionMode(OrtSession.SessionOptions.ExecutionMode.SEQUENTIAL)

        val actualBackend: BackendType = when (backend) {
            BackendType.CPU   -> {
                Log.i(TAG, "CPU EP: $INTRA_OP_THREADS intra-op threads, ALL_OPT graph passes")
                BackendType.CPU
            }
            BackendType.NNAPI -> configureNnapi(opts, warnings)
        }

        if (warnings.isNotEmpty()) Log.w(TAG, "Session option warnings for $backend: $warnings")

        return BuildResult(
            options          = opts,
            requestedBackend = backend,
            actualBackend    = actualBackend,
            warnings         = warnings
        )
    }

    // ── NNAPI ──────────────────────────────────────────────────────────────

    private fun configureNnapi(
        opts: OrtSession.SessionOptions,
        warnings: MutableList<String>
    ): BackendType {
        return try {
            // ep.nnapi.use_fp16: allow FP32 residual ops to run as FP16 on the GPU.
            // Without this, FP32 ops that survive dequantization (layer_norm, softmax) are
            // routed to the NNAPI reference CPU driver instead of Adreno/Mali GPU.
            opts.addConfigEntry("ep.nnapi.use_fp16", "1")

            // ep.nnapi.use_nchw: instruct NNAPI to use NCHW layout internally.
            // The default NHWC layout forces ORT to insert transpose ops at the CPU→NNAPI
            // boundary, adding latency that offsets some of the hardware speedup.
            opts.addConfigEntry("ep.nnapi.use_nchw", "1")

            // NnapiFlags enum removed in ORT 1.18+; addNnapi() with no args is correct for 1.20.0.
            // ORT partitions the graph: INT8 QDQ conv/matmul → NNAPI GPU/DSP; unsupported ops
            // (BiLSTM, dynamic shapes) → CPU EP fallback (silent).
            opts.addNnapi()

            Log.i(TAG, "NNAPI EP added (use_fp16=1, use_nchw=1). " +
                "INT8 static-shape ops → GPU/NPU. " +
                "BiLSTM + dynamic-shape decoder → CPU fallback. " +
                "Benchmark: if NNAPI total > CPU total → device uses reference CPU driver.")
            BackendType.NNAPI
        } catch (e: OrtException) {
            val msg = "NNAPI EP addition failed (${e.message}) — CPU EP fallback."
            Log.w(TAG, msg)
            warnings.add(msg)
            BackendType.CPU
        }
    }
}
