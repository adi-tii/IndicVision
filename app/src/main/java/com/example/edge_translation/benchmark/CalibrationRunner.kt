package com.example.edge_translation.benchmark

import android.content.Context
import android.graphics.Bitmap
import android.graphics.ImageDecoder
import android.os.Debug
import android.util.Log
import com.example.edge_translation.models.BackendType
import com.example.edge_translation.models.ModelManager
import com.example.edge_translation.ocr.EasyOcrEngine
import com.example.edge_translation.runtime.OrtRuntimeManager
import com.example.edge_translation.translation.IndicTransEngine
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.isActive
import kotlinx.coroutines.withContext
import java.io.File
import java.io.IOException

/**
 * Runs the full OCR + Translation pipeline on every image in the calibration dataset
 * for the requested backends, and performs per-image error analysis.
 *
 * ## Dataset layout
 * Images must be pushed to the app's external files directory before running:
 *   adb push D:\calibration\Hindi   /sdcard/Android/data/com.example.edge_translation/files/calibration/Hindi
 *   adb push D:\calibration\Bengali /sdcard/Android/data/com.example.edge_translation/files/calibration/Bengali
 *   (etc. for Kannada, Marathi, Tamil)
 *
 * ## Session strategy
 * One set of engine instances is created per backend. Sessions are cached across images,
 * so only the first image per backend incurs session-creation overhead. This mirrors
 * real-world usage where the user translates multiple images in a session.
 *
 * ## Error detection
 * Per-image errors are detected immediately and stored in [CalibrationEntry.errors]:
 *   FILE_LOAD, OCR_NO_REGIONS, OCR_EMPTY, TRANS_EMPTY, TRANS_WRONG_LANG,
 *   TRANS_REPETITION, EXCEPTION
 *
 * After all backends have run, [compareBackends] finds per-image discrepancies between
 * CPU and NNAPI outputs.
 */
class CalibrationRunner(
    private val context: Context,
    private val modelManager: ModelManager,
    private val runtimeManager: OrtRuntimeManager
) {

    private val tag = "CalibrationRunner"

    companion object {
        // Map from dataset folder name → ISO 639-1 language code used by the pipeline
        val FOLDER_TO_LANG = mapOf(
            "Hindi"   to "hi",
            "Bengali" to "bn",
            "Kannada" to "kn",
            "Marathi" to "mr",
            "Tamil"   to "ta"
        )
        private const val CALIBRATION_DIR = "calibration"
        // Asset path where calibration images are bundled in the APK
        private const val CALIBRATION_ASSET_DIR = "calibration"
    }

    // ── Dataset discovery ──────────────────────────────────────────────────

    val calibrationDir: File get() = File(context.getExternalFilesDir(null), CALIBRATION_DIR)

    val isDatasetAvailable: Boolean
        get() = calibrationDir.exists() &&
                FOLDER_TO_LANG.keys.any { File(calibrationDir, it).exists() }

    /**
     * Ensures the calibration dataset is available in [calibrationDir].
     *
     * If the directory is missing or empty, copies the bundled images from APK assets
     * (`assets/calibration/{Language}/`) automatically — no ADB push required after reinstall.
     *
     * Skips any language folder that already has files (allows partial updates without re-copying).
     * Must be called on a background thread (IO).
     *
     * @return true if the dataset is ready, false if assets are also missing.
     */
    suspend fun ensureDatasetAvailable(): Boolean = withContext(Dispatchers.IO) {
        if (isDatasetAvailable) return@withContext true

        Log.i(tag, "Calibration dataset not found in external storage — copying from APK assets…")
        var anyFound = false

        for (folder in FOLDER_TO_LANG.keys) {
            val destDir = File(calibrationDir, folder)
            // Skip if already populated
            if (destDir.exists() && (destDir.listFiles()?.isNotEmpty() == true)) {
                anyFound = true
                continue
            }

            val assetFolder = "$CALIBRATION_ASSET_DIR/$folder"
            val assetFiles = try {
                context.assets.list(assetFolder) ?: emptyArray()
            } catch (e: IOException) {
                Log.w(tag, "No bundled calibration images for $folder: ${e.message}")
                continue
            }

            if (assetFiles.isEmpty()) {
                Log.w(tag, "Asset folder $assetFolder is empty — skipping $folder")
                continue
            }

            destDir.mkdirs()
            var copied = 0
            for (fileName in assetFiles) {
                try {
                    context.assets.open("$assetFolder/$fileName").use { input ->
                        File(destDir, fileName).outputStream().use { output ->
                            input.copyTo(output)
                        }
                    }
                    copied++
                } catch (e: IOException) {
                    Log.e(tag, "Failed to copy $assetFolder/$fileName: ${e.message}")
                }
            }
            Log.i(tag, "Copied $copied/${assetFiles.size} images for $folder → ${destDir.absolutePath}")
            if (copied > 0) anyFound = true
        }

        if (anyFound) Log.i(tag, "Calibration dataset ready: ${datasetStats()}")
        else Log.w(tag, "No calibration images available (neither in external storage nor in assets)")
        anyFound
    }

    /** Returns all (langCode, imageFile) pairs found in the calibration directory. */
    fun collectTasks(): List<Pair<String, File>> {
        val tasks = mutableListOf<Pair<String, File>>()
        for ((folder, langCode) in FOLDER_TO_LANG) {
            val dir = File(calibrationDir, folder)
            if (!dir.exists()) { Log.w(tag, "Calibration folder missing: ${dir.absolutePath}"); continue }
            val images = dir.listFiles { f -> f.extension.lowercase() in setOf("jpg","jpeg","png","webp") }
                ?.sortedBy { it.name } ?: emptyList()
            images.forEach { tasks.add(Pair(langCode, it)) }
            Log.i(tag, "Found ${images.size} images in $folder (lang=$langCode)")
        }
        return tasks
    }

    fun datasetStats(): String {
        val tasks = collectTasks()
        val byLang = tasks.groupBy { it.first }
        return "Total: ${tasks.size} images — " +
               byLang.entries.joinToString(", ") { (code, list) -> "$code:${list.size}" }
    }

    // ── Main calibration run ───────────────────────────────────────────────

    /**
     * Runs all calibration images on each backend in [backends] and returns per-image results.
     *
     * [onProgress] is called before each image: (completedSoFar, total, "BACKEND/filename").
     * Runs on [Dispatchers.IO]. Coroutine cancellation is checked between images.
     */
    suspend fun runCalibration(
        backends: List<BackendType>,
        onProgress: (completed: Int, total: Int, label: String) -> Unit
    ): List<CalibrationEntry> = withContext(Dispatchers.IO) {
        ensureDatasetAvailable()
        val tasks  = collectTasks()
        val total  = tasks.size * backends.size
        var done   = 0
        val results = mutableListOf<CalibrationEntry>()

        val groundTruth = GroundTruthLoader.load(context)

        for (backend in backends) {
            if (!isActive) break
            Log.i(tag, "=== Calibration: switching to ${backend.name} (${tasks.size} images) ===")
            runtimeManager.switchBackend(backend)

            val tracker    = DefaultPerformanceTracker()
            val ocrEngine  = EasyOcrEngine(context, modelManager, tracker)
            val transEngine = IndicTransEngine(context, modelManager, tracker)

            for ((langCode, file) in tasks) {
                if (!isActive) break
                onProgress(done, total, "${backend.label}/${file.parentFile?.name}/${file.name}")
                Log.d(tag, "Running ${backend.label} / $langCode / ${file.name}")

                tracker.reset()
                val entry = runSingleImage(file, langCode, backend, tracker, ocrEngine, transEngine, groundTruth)
                results.add(entry)
                done++

                if (entry.isSuccess) {
                    Log.i(tag, "  ✓ ${file.name}: ocr='${entry.ocrText.take(40)}' → '${entry.translatedText.take(40)}' (${entry.totalMs}ms)")
                } else {
                    Log.w(tag, "  ✗ ${file.name}: errors=${entry.errors}")
                }
            }

            Log.i(tag, "=== ${backend.label} complete: ${results.count { it.backend == backend.label }} results ===")
        }

        results
    }

    // ── Single image ───────────────────────────────────────────────────────

    private suspend fun runSingleImage(
        file: File,
        langCode: String,
        backend: BackendType,
        tracker: DefaultPerformanceTracker,
        ocrEngine: EasyOcrEngine,
        transEngine: IndicTransEngine,
        groundTruth: Map<String, GroundTruthEntry>
    ): CalibrationEntry {
        val wallStart = System.currentTimeMillis()
        val errors    = mutableListOf<String>()
        var regions        = 0
        var ocrText        = ""
        var translated     = ""
        var inputTokens    = 0
        var outputTokens   = 0

        // ── Load bitmap ────────────────────────────────────────────────────
        val bitmap: Bitmap? = runCatching {
            ImageDecoder.decodeBitmap(
                ImageDecoder.createSource(file)
            ) { decoder, _, _ ->
                // Software allocator required: HARDWARE bitmaps throw on getPixel()
                // used by CraftDetector.bitmapToTensor()
                decoder.allocator = ImageDecoder.ALLOCATOR_SOFTWARE
            }
        }.getOrElse { e ->
            Log.e(tag, "Failed to load ${file.name}: ${e.message}")
            errors.add("FILE_LOAD: ${e.message?.take(80)}")
            null
        }

        if (bitmap == null) {
            return CalibrationEntry(
                imageFile = file.name, languageCode = langCode,
                languageFolder = file.parentFile?.name ?: "", backend = backend.label,
                regionsDetected = 0, ocrText = "", translatedText = "",
                detectorMs = 0, recognizerMs = 0, encoderMs = 0, decoderMs = 0,
                totalMs = System.currentTimeMillis() - wallStart, errors = errors
            )
        }

        // ── RAM sample 1: before OCR ───────────────────────────────────────
        tracker.onMemorySample(samplePssMb())

        // ── OCR ────────────────────────────────────────────────────────────
        runCatching {
            val ocrResult = ocrEngine.extractText(bitmap, langCode)
            regions  = ocrResult.boundingBoxes.size
            ocrText  = ocrResult.detectedText

            if (regions == 0)            errors.add("OCR_NO_REGIONS: CRAFT detected 0 text regions")
            else if (ocrText.isBlank())  errors.add("OCR_EMPTY: recognizer produced no text")
        }.onFailure { e ->
            Log.e(tag, "OCR exception on ${file.name}: ${e.message}")
            errors.add("EXCEPTION_OCR: ${e.message?.take(80)}")
        }

        // ── RAM sample 2: after OCR, before translation ────────────────────
        tracker.onMemorySample(samplePssMb())

        // ── Translation ────────────────────────────────────────────────────
        if (ocrText.isNotBlank()) {
            runCatching {
                val result = transEngine.translate(ocrText, langCode, "en")
                translated   = result.translatedText
                inputTokens  = result.inputTokenCount
                outputTokens = result.outputTokenCount
            }.onFailure { e ->
                Log.e(tag, "Translation exception on ${file.name}: ${e.message}")
                errors.add("EXCEPTION_TRANS: ${e.message?.take(80)}")
            }

            // Validate translation output
            if (!errors.any { it.startsWith("EXCEPTION_TRANS") }) {
                when {
                    translated.isBlank() ->
                        errors.add("TRANS_EMPTY: translation returned empty string")
                    containsIndicScript(translated) ->
                        errors.add("TRANS_WRONG_LANG: output contains Indic characters — '${translated.take(40)}'")
                    isRepetitive(translated) ->
                        errors.add("TRANS_REPETITION: same token repeated 3+ times — '${translated.take(60)}'")
                }
            }
        }

        // ── RAM sample 3: after translation ───────────────────────────────
        tracker.onMemorySample(samplePssMb())

        bitmap.recycle()

        val byStage      = tracker.getMetrics().associateBy { it.stage }
        val detectorMs   = byStage[InferenceStage.OCR_DETECTOR]?.durationMs        ?: 0L
        val recognizerMs = byStage[InferenceStage.OCR_RECOGNIZER]?.durationMs      ?: 0L
        val encoderMs    = byStage[InferenceStage.TRANSLATION_ENCODER]?.durationMs ?: 0L
        val decoderMs    = byStage[InferenceStage.TRANSLATION_DECODER]?.durationMs ?: 0L

        // ── Text quality metrics ───────────────────────────────────────────
        val folder = file.parentFile?.name ?: ""
        val gtKey  = "$folder/${file.name}"
        val gt     = groundTruth[gtKey]
        val cerScore  = gt?.let { computeCer(ocrText, it.ocrText) }     ?: 0.0
        val werScore  = gt?.let { computeWer(ocrText, it.ocrText) }     ?: 0.0
        val bleuScore = gt?.let { computeSentenceBleu(translated, it.translation) } ?: 0.0
        val chrfScore = gt?.let { computeChrf(translated, it.translation) }         ?: 0.0

        return CalibrationEntry(
            imageFile        = file.name,
            languageCode     = langCode,
            languageFolder   = folder,
            backend          = backend.label,
            regionsDetected  = regions,
            ocrText          = ocrText,
            translatedText   = translated,
            detectorMs       = detectorMs,
            recognizerMs     = recognizerMs,
            encoderMs        = encoderMs,
            decoderMs        = decoderMs,
            totalMs          = System.currentTimeMillis() - wallStart,
            inputTokenCount  = inputTokens,
            outputTokenCount = outputTokens,
            errors           = errors,
            cerScore         = cerScore,
            werScore         = werScore,
            bleuScore        = bleuScore,
            chrfScore        = chrfScore,
            avgRamMb         = tracker.getAverageRamMb(),
            peakRamMb        = tracker.getPeakRamMb()
        )
    }

    private fun samplePssMb(): Float {
        val info = Debug.MemoryInfo()
        Debug.getMemoryInfo(info)
        return info.totalPss / 1024f   // KB → MB
    }

    // ── Error detectors ────────────────────────────────────────────────────

    private fun containsIndicScript(text: String): Boolean {
        var indicCount = 0
        for (ch in text) {
            val code = ch.code
            if (code in 0x0900..0x097F ||   // Devanagari (Hindi, Marathi)
                code in 0x0980..0x09FF ||   // Bengali
                code in 0x0B80..0x0BFF ||   // Tamil
                code in 0x0C80..0x0CFF) {   // Kannada
                indicCount++
                if (indicCount > 2) return true  // more than 2 Indic chars = definitely wrong
            }
        }
        return false
    }

    private fun isRepetitive(text: String): Boolean {
        val words = text.trim().split("\\s+".toRegex()).filter { it.isNotBlank() }
        if (words.size < 4) return false
        var run = 1
        for (i in 1 until words.size) {
            run = if (words[i].lowercase() == words[i - 1].lowercase()) run + 1 else 1
            if (run >= 3) return true
        }
        return false
    }

    // ── Backend comparison ─────────────────────────────────────────────────

    /**
     * Compares per-image results between two backends (e.g. CPU vs NNAPI).
     * Returns mismatches where OCR text or translation differs.
     */
    fun compareBackends(
        results: List<CalibrationEntry>,
        backendA: String,
        backendB: String
    ): List<CalibrationMismatch> {
        val byImage = results.groupBy { it.imageFile }
        val mismatches = mutableListOf<CalibrationMismatch>()

        for ((imageFile, entries) in byImage) {
            val a = entries.find { it.backend == backendA } ?: continue
            val b = entries.find { it.backend == backendB } ?: continue

            val ocrMatch   = a.ocrText.trim() == b.ocrText.trim()
            val transMatch = a.translatedText.trim() == b.translatedText.trim()

            if (!ocrMatch || !transMatch) {
                val desc = buildString {
                    if (!ocrMatch) append("OCR differs; ")
                    if (!transMatch) append("Translation differs")
                }
                mismatches.add(
                    CalibrationMismatch(
                        imageFile     = imageFile,
                        languageCode  = a.languageCode,
                        backendA      = backendA,
                        backendB      = backendB,
                        ocrA          = a.ocrText,
                        ocrB          = b.ocrText,
                        translationA  = a.translatedText,
                        translationB  = b.translatedText,
                        ocrMatch      = ocrMatch,
                        translationMatch = transMatch,
                        description   = desc
                    )
                )
            }
        }
        return mismatches
    }

    // ── Summary statistics ─────────────────────────────────────────────────

    fun summarise(results: List<CalibrationEntry>, backend: String): CalibrationSummary {
        val entries = results.filter { it.backend == backend }
        if (entries.isEmpty()) return CalibrationSummary(backend, 0, 0, 0, 0, 0.0, 0.0, 0.0, 0.0, 0.0, emptyMap())

        val errors = entries.flatMap { it.errors }
        val errorsByCode = errors
            .map { it.substringBefore(':') }
            .groupingBy { it }.eachCount()

        val gtEntries = entries.filter { it.hasGroundTruth }

        return CalibrationSummary(
            backend               = backend,
            totalImages           = entries.size,
            successCount          = entries.count { it.isSuccess },
            ocrErrorCount         = entries.count { it.hasOcrError },
            translationErrorCount = entries.count { it.hasTranslationError },
            avgDetectorMs         = entries.map { it.detectorMs }.average(),
            avgRecognizerMs       = entries.map { it.recognizerMs }.average(),
            avgEncoderMs          = entries.map { it.encoderMs }.average(),
            avgDecoderMs          = entries.map { it.decoderMs }.average(),
            avgTotalMs            = entries.map { it.totalMs }.average(),
            errorsByCode          = errorsByCode,
            avgCer                = if (gtEntries.isEmpty()) 0.0 else gtEntries.map { it.cerScore }.average(),
            avgWer                = if (gtEntries.isEmpty()) 0.0 else gtEntries.map { it.werScore }.average(),
            avgBleu               = if (gtEntries.isEmpty()) 0.0 else gtEntries.map { it.bleuScore }.average(),
            avgChrf               = if (gtEntries.isEmpty()) 0.0 else gtEntries.map { it.chrfScore }.average(),
            groundTruthCount      = gtEntries.size,
            avgRamMb              = if (entries.isEmpty()) 0f else entries.map { it.avgRamMb }.average().toFloat(),
            peakRamMb             = if (entries.isEmpty()) 0f else entries.maxOf { it.peakRamMb }
        )
    }
}
