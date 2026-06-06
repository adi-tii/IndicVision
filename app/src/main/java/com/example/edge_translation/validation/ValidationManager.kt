package com.example.edge_translation.validation

import android.content.Context
import android.util.Log
import com.example.edge_translation.models.ModelRegistry
import com.example.edge_translation.runtime.OrtEnvironmentManager
import com.example.edge_translation.runtime.OrtRuntimeManager
import com.example.edge_translation.models.BackendType
import com.example.edge_translation.translation.DecoderModelLoader
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import java.io.File
import java.io.IOException

/**
 * Pre-flight validator for every asset the pipeline requires.
 *
 * ## Checks performed
 * - **ONNX models**  — 8 files from [ModelRegistry.ALL_MODELS]
 * - **Tokenizer files** — model.SRC / model.TGT / dict.SRC.json / generation_config.json / langs.json
 * - **Charset files** — 4 charset_*.txt files used by [TextRecognizer]
 *
 * All checks are file-existence + size probes (no byte-array loading, no ORT calls).
 * Session smoke-tests are run separately by [ValidationViewModel] using [ModelManager].
 *
 * ## Instruction generation
 * For every missing asset category [generateInstructions] emits ready-to-paste shell commands
 * based on the information in MODEL_SETUP.md / TRANSLATION_SETUP.md.
 */
class ValidationManager(
    private val context: Context,
    private val runtimeManager: OrtRuntimeManager
) {

    private val tag = "ValidationManager"

    // ── Tokenizer spec list ────────────────────────────────────────────────

    private val tokenizerSpecs = listOf(
        AssetSpec("model.SRC",              "models/translation/tokenizer/model.SRC",              true,  "huggingface-cli download",  3_260_000L),
        AssetSpec("model.TGT",              "models/translation/tokenizer/model.TGT",              true,  "huggingface-cli download",    759_000L),
        AssetSpec("dict.SRC.json",          "models/translation/tokenizer/dict.SRC.json",          true,  "huggingface-cli download",  3_390_000L),
        AssetSpec("dict.TGT.json",          "models/translation/tokenizer/dict.TGT.json",          true,  "huggingface-cli download",    644_000L),
        AssetSpec("generation_config.json", "models/translation/tokenizer/generation_config.json", true,  "huggingface-cli download",        163L),
        AssetSpec("langs.json",             "models/translation/tokenizer/langs.json",             true,  "Already present in repo",          0L)
    )

    // ── Charset spec list ──────────────────────────────────────────────────

    private val charsetSpecs = listOf(
        AssetSpec("charset_devanagari.txt", "models/ocr/charsets/charset_devanagari.txt", true, "export_recognizer.py --lang hi", 0L),
        AssetSpec("charset_bengali.txt",    "models/ocr/charsets/charset_bengali.txt",    true, "export_recognizer.py --lang bn", 0L),
        AssetSpec("charset_kannada.txt",    "models/ocr/charsets/charset_kannada.txt",    true, "export_recognizer.py --lang kn", 0L),
        AssetSpec("charset_tamil.txt",      "models/ocr/charsets/charset_tamil.txt",      true, "export_recognizer.py --lang ta", 0L)
    )

    // ── Public API ─────────────────────────────────────────────────────────

    /**
     * Runs all file-existence + size checks and returns a [ValidationReport].
     *
     * Session checks are populated with an empty list here; call
     * [ValidationViewModel.runSessionChecks] to fill them in afterward.
     *
     * Safe to call on any dispatcher — internally switches to [Dispatchers.IO].
     */
    suspend fun checkAssets(requestedBackend: BackendType): ValidationReport =
        withContext(Dispatchers.IO) {
            val checks = mutableListOf<AssetCheckResult>()

            // ── ONNX models ────────────────────────────────────────────────
            for (entry in ModelRegistry.ALL_MODELS) {
                val present = isPresent(entry.assetPath)
                checks.add(
                    AssetCheckResult(
                        displayName = friendlyModelName(entry.assetPath),
                        assetPath   = entry.assetPath,
                        category    = AssetCategory.ONNX_MODEL,
                        isPresent   = present,
                        sizeBytes   = if (present) sizeOf(entry.assetPath) else 0L,
                        isMandatory = true,
                        exportNote  = exportNoteForModel(entry.assetPath, entry.languageCode)
                    )
                )
            }

            // ── Tokenizer files ────────────────────────────────────────────
            for (spec in tokenizerSpecs) {
                val present = isPresent(spec.assetPath)
                checks.add(
                    AssetCheckResult(
                        displayName = spec.filename,
                        assetPath   = spec.assetPath,
                        category    = AssetCategory.TOKENIZER_FILE,
                        isPresent   = present,
                        sizeBytes   = if (present) sizeOf(spec.assetPath) else 0L,
                        isMandatory = spec.isMandatory,
                        exportNote  = spec.exportNote
                    )
                )
            }

            // ── Charset files ──────────────────────────────────────────────
            for (spec in charsetSpecs) {
                val present = isPresent(spec.assetPath)
                checks.add(
                    AssetCheckResult(
                        displayName = spec.filename,
                        assetPath   = spec.assetPath,
                        category    = AssetCategory.CHARSET_FILE,
                        isPresent   = present,
                        sizeBytes   = if (present) sizeOf(spec.assetPath) else 0L,
                        isMandatory = spec.isMandatory,
                        exportNote  = spec.exportNote
                    )
                )
            }

            val present = checks.count { it.isPresent }
            Log.i(tag, "Asset check: $present / ${checks.size} files present")

            ValidationReport(
                assetChecks          = checks,
                sessionChecks        = emptyList(),
                compiledProviders    = OrtEnvironmentManager.getCompiledProviders(),
                requestedBackend     = requestedBackend,
                activeBackend        = runtimeManager.getActiveBackend(),
                missingInstructions  = generateInstructions(checks)
            )
        }

    /**
     * Returns true when the mandatory encoder and first-step decoder are cached to filesDir.
     * The KV-cache decoder (decoder_with_past) is optional and not checked here.
     */
    fun isDecoderCached(): Boolean {
        val enc = File(context.filesDir, DecoderModelLoader.ENCODER_CACHE_NAME)
        val dec = File(context.filesDir, DecoderModelLoader.DECODER_CACHE_NAME)
        return enc.exists() && enc.length() > 1_000_000L &&
               dec.exists() && dec.length() > 1_000_000L
    }

    // ── Instruction generator ──────────────────────────────────────────────

    /**
     * Produces ready-to-paste shell commands for every missing asset group.
     * Returns a single-sentence confirmation when all assets are present.
     */
    fun generateInstructions(checks: List<AssetCheckResult>): String {
        val missingOcrModels        = checks.filter { it.category == AssetCategory.ONNX_MODEL && !it.isPresent && (it.assetPath.contains("detector") || it.assetPath.contains("recognizer")) }
        val missingTranslationModels = checks.filter { it.category == AssetCategory.ONNX_MODEL && !it.isPresent && (it.assetPath.contains("encoder") || it.assetPath.contains("decoder")) }
        val missingTokenizer        = checks.filter { it.category == AssetCategory.TOKENIZER_FILE && !it.isPresent && it.isMandatory && it.displayName != "langs.json" }
        val missingCharsets         = checks.filter { it.category == AssetCategory.CHARSET_FILE && !it.isPresent }

        if (missingOcrModels.isEmpty() && missingTranslationModels.isEmpty() &&
            missingTokenizer.isEmpty() && missingCharsets.isEmpty()) {
            return "All required assets are present."
        }

        val sb = StringBuilder()

        if (missingOcrModels.isNotEmpty()) {
            sb.appendLine("══ OCR MODELS — run on your development machine ══")
            sb.appendLine()
            sb.appendLine("pip install easyocr torch torchvision onnx")
            sb.appendLine()
            if (missingOcrModels.any { it.assetPath.contains("detector") }) {
                sb.appendLine("# CRAFT detector (~40 MB)")
                sb.appendLine("python scripts/export_craft.py \\")
                sb.appendLine("    --output app/src/main/assets/models/ocr/detector_int8.onnx")
                sb.appendLine()
            }
            val missingRec = missingOcrModels.filter { it.assetPath.contains("recognizer") }
            if (missingRec.isNotEmpty()) {
                sb.appendLine("# EasyOCR recognizers (~15-20 MB each)")
                for (r in missingRec) {
                    val lang = r.assetPath.substringAfter("recognizer_").substringBefore("_int8")
                    sb.appendLine("python scripts/export_recognizer.py --lang $lang \\")
                    sb.appendLine("    --output app/src/main/assets/${r.assetPath}")
                }
                sb.appendLine()
                sb.appendLine("# Charset files are generated alongside — copy them to:")
                sb.appendLine("# app/src/main/assets/models/ocr/charsets/")
            }
            sb.appendLine()
            sb.appendLine("Reference: MODEL_SETUP.md")
            sb.appendLine()
        }

        if (missingTranslationModels.isNotEmpty()) {
            sb.appendLine("══ TRANSLATION MODELS — run on your development machine ══")
            sb.appendLine()
            sb.appendLine("pip install transformers onnx optimum sentencepiece")
            sb.appendLine()
            sb.appendLine("python scripts/export_indictrans2_200m.py \\")
            sb.appendLine("    --output-dir app/src/main/assets/models/translation/")
            sb.appendLine()
            sb.appendLine("# Outputs (INT8-quantized):")
            sb.appendLine("#   encoder_int8.onnx  — encoder (copied to filesDir on first launch)")
            sb.appendLine("#   decoder_int8.onnx  — decoder (copied to filesDir on first launch)")
            sb.appendLine()
            sb.appendLine("Reference: TRANSLATION_SETUP.md")
            sb.appendLine()
        }

        if (missingTokenizer.isNotEmpty()) {
            sb.appendLine("══ TOKENIZER FILES — download from HuggingFace ══")
            sb.appendLine()
            sb.appendLine("pip install huggingface_hub")
            sb.appendLine()
            sb.appendLine("huggingface-cli download ai4bharat/indictrans2-indic-en-dist-200M \\")
            sb.appendLine("    model.SRC model.TGT dict.SRC.json dict.TGT.json \\")
            sb.appendLine("    generation_config.json tokenizer_config.json special_tokens_map.json \\")
            sb.appendLine("    --local-dir ./hf_tokenizer")
            sb.appendLine()
            sb.appendLine("# Copy mandatory files:")
            sb.appendLine("cp hf_tokenizer/model.SRC               app/src/main/assets/models/translation/tokenizer/")
            sb.appendLine("cp hf_tokenizer/model.TGT               app/src/main/assets/models/translation/tokenizer/")
            sb.appendLine("cp hf_tokenizer/dict.SRC.json           app/src/main/assets/models/translation/tokenizer/")
            sb.appendLine("cp hf_tokenizer/generation_config.json  app/src/main/assets/models/translation/tokenizer/")
            sb.appendLine()
        }

        if (missingCharsets.isNotEmpty() && missingOcrModels.none { it.assetPath.contains("recognizer") }) {
            sb.appendLine("══ CHARSET FILES — generated by recognizer export ══")
            sb.appendLine()
            sb.appendLine("# Re-run export_recognizer.py for each language to regenerate.")
            sb.appendLine("# Then copy the charset_*.txt files:")
            for (c in missingCharsets) {
                sb.appendLine("cp exported/${c.displayName}  app/src/main/assets/models/ocr/charsets/")
            }
            sb.appendLine()
        }

        return sb.toString().trimEnd()
    }

    // ── Helpers ────────────────────────────────────────────────────────────

    private fun isPresent(assetPath: String): Boolean = try {
        context.assets.open(assetPath).use { true }
    } catch (_: IOException) { false }

    private fun sizeOf(assetPath: String): Long = try {
        // Uncompressed assets (large ONNX files) expose their length via openFd.
        context.assets.openFd(assetPath).use { it.declaredLength }
    } catch (_: Exception) {
        // Compressed assets (small text files) — measure by reading stream.
        try {
            context.assets.open(assetPath).use { stream ->
                var total = 0L
                val buf = ByteArray(65_536)
                var n: Int
                while (stream.read(buf).also { n = it } != -1) total += n
                total
            }
        } catch (_: Exception) { -1L }
    }

    private fun friendlyModelName(assetPath: String): String = when {
        assetPath.contains("detector")            -> "CRAFT Detector"
        assetPath.contains("recognizer_hi")       -> "Recognizer (Hindi)"
        assetPath.contains("recognizer_mr")       -> "Recognizer (Marathi)"
        assetPath.contains("recognizer_bn")       -> "Recognizer (Bengali)"
        assetPath.contains("recognizer_kn")       -> "Recognizer (Kannada)"
        assetPath.contains("recognizer_ta")       -> "Recognizer (Tamil)"
        assetPath.contains("encoder")             -> "IndicTrans2 Encoder"
        assetPath.contains("decoder_with_past")   -> "IndicTrans2 Decoder (KV-cache)"
        assetPath.contains("decoder")             -> "IndicTrans2 Decoder (1st step)"
        else                                      -> assetPath.substringAfterLast("/")
    }

    private fun exportNoteForModel(assetPath: String, lang: String?): String = when {
        assetPath.contains("detector")          -> "export_craft.py"
        assetPath.contains("recognizer")        -> "export_recognizer.py --lang $lang"
        assetPath.contains("encoder")           -> "export_indictrans2_200m.py"
        assetPath.contains("decoder_with_past") -> "export_indictrans2_200m.py (optional — enables O(n) KV-cache decode)"
        assetPath.contains("decoder")           -> "export_indictrans2_200m.py"
        else                                    -> ""
    }

    // ── Internal spec ──────────────────────────────────────────────────────

    private data class AssetSpec(
        val filename: String,
        val assetPath: String,
        val isMandatory: Boolean,
        val exportNote: String,
        val expectedSizeBytes: Long
    )
}
