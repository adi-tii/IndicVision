package com.example.edge_translation.utils

import com.example.edge_translation.benchmark.CalibrationEntry
import com.example.edge_translation.benchmark.CalibrationMismatch
import com.example.edge_translation.models.BenchmarkResult
import kotlinx.serialization.encodeToString
import kotlinx.serialization.json.Json
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale

object CsvExporter {

    private val json = Json { prettyPrint = true }
    private val tsFmt = SimpleDateFormat("yyyy-MM-dd HH:mm:ss", Locale.US)

    // ── Synthetic benchmark ────────────────────────────────────────────────

    fun exportCsv(results: List<BenchmarkResult>): String {
        val header = "Backend,OCR Detector(ms),OCR Recognizer(ms),Encoder(ms),Decoder(ms)," +
                     "Inference(ms),Preprocess(ms),Postprocess(ms),Total(ms),FPS," +
                     "Heap(MB),RAM avg PSS(MB),RAM peak PSS(MB),Timestamp"
        val rows = results.joinToString("\n") { r ->
            "${r.backend},${r.ocrDetectorMs},${r.ocrRecognizerMs}," +
                "${r.translationEncoderMs},${r.translationDecoderMs}," +
                "${r.inferenceTimeMs},${r.preprocessTimeMs}," +
                "${r.postprocessTimeMs},${r.totalTimeMs},${"%.2f".format(r.fps)}," +
                "${r.memoryUsageMb},${r.avgRamMb},${r.peakRamMb},${r.timestamp}"
        }
        return "$header\n$rows"
    }

    fun exportJson(results: List<BenchmarkResult>): String = json.encodeToString(results)

    // ── Calibration full results ───────────────────────────────────────────

    fun exportCalibrationCsv(entries: List<CalibrationEntry>): String {
        val header = "ImageFile,Language,Folder,Backend,Regions," +
                     "InputTokens,OutputTokens," +
                     "DetectorMs,RecognizerMs,EncoderMs,DecoderMs,TotalMs," +
                     "CER,WER,BLEU,chrF," +
                     "RAM avg PSS(MB),RAM peak PSS(MB)," +
                     "Success,Errors,OcrText,TranslatedText,Timestamp"
        val rows = entries.joinToString("\n") { e ->
            listOf(
                csv(e.imageFile),
                e.languageCode,
                e.languageFolder,
                csv(e.backend),
                e.regionsDetected.toString(),
                e.inputTokenCount.toString(),
                e.outputTokenCount.toString(),
                e.detectorMs.toString(),
                e.recognizerMs.toString(),
                e.encoderMs.toString(),
                e.decoderMs.toString(),
                e.totalMs.toString(),
                "%.4f".format(e.cerScore),
                "%.4f".format(e.werScore),
                "%.4f".format(e.bleuScore),
                "%.4f".format(e.chrfScore),
                "%.2f".format(e.avgRamMb),
                "%.2f".format(e.peakRamMb),
                e.isSuccess.toString(),
                csv(e.errors.joinToString("; ")),
                csv(e.ocrText),
                csv(e.translatedText),
                tsFmt.format(Date(e.timestamp))
            ).joinToString(",")
        }
        return "$header\n$rows"
    }

    fun exportCalibrationJson(entries: List<CalibrationEntry>): String =
        json.encodeToString(entries)

    // ── Backend mismatch export ────────────────────────────────────────────

    fun exportMismatchCsv(mismatches: List<CalibrationMismatch>): String {
        val header = "ImageFile,Language,BackendA,BackendB,OcrMatch,TranslationMatch," +
                     "OcrA,OcrB,TranslationA,TranslationB,Description"
        val rows = mismatches.joinToString("\n") { m ->
            listOf(
                csv(m.imageFile),
                m.languageCode,
                csv(m.backendA),
                csv(m.backendB),
                m.ocrMatch.toString(),
                m.translationMatch.toString(),
                csv(m.ocrA),
                csv(m.ocrB),
                csv(m.translationA),
                csv(m.translationB),
                csv(m.description)
            ).joinToString(",")
        }
        return "$header\n$rows"
    }

    // ── CSV cell escape ────────────────────────────────────────────────────

    /** Wraps a cell in quotes and escapes internal quotes for RFC 4180 CSV. */
    private fun csv(value: String): String =
        "\"${value.replace("\"", "\"\"")}\""
}
