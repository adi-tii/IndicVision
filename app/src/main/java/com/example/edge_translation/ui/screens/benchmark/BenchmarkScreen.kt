package com.example.edge_translation.ui.screens.benchmark

import android.content.Intent
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.FilterChip
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Scaffold
import androidx.compose.material3.Text
import androidx.compose.material3.TopAppBar
import androidx.compose.material3.TopAppBarDefaults
import androidx.compose.runtime.Composable
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.unit.dp
import androidx.lifecycle.viewmodel.compose.viewModel
import com.example.edge_translation.EdgeTranslationApp
import com.example.edge_translation.benchmark.CalibrationEntry
import com.example.edge_translation.benchmark.CalibrationMismatch
import com.example.edge_translation.benchmark.CalibrationSummary
import com.example.edge_translation.models.BackendType
import com.example.edge_translation.models.BenchmarkResult
import com.example.edge_translation.ui.components.EmptyStateMessage
import com.example.edge_translation.ui.components.MetricRow
import com.example.edge_translation.ui.components.SectionCard
import com.example.edge_translation.utils.format1dp
import com.example.edge_translation.utils.format2dp
import com.example.edge_translation.utils.formatDuration
import com.example.edge_translation.utils.formatMemory

@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun BenchmarkScreen() {
    val app     = LocalContext.current.applicationContext as EdgeTranslationApp
    val context = LocalContext.current
    val viewModel: BenchmarkViewModel = viewModel(
        factory = BenchmarkViewModel.factory(app.benchmarkRepository, app.calibrationRunner)
    )
    val benchState by viewModel.benchState.collectAsState()
    val calState   by viewModel.calState.collectAsState()

    Scaffold(
        topBar = {
            TopAppBar(
                title = { Text("Benchmark") },
                colors = TopAppBarDefaults.topAppBarColors(
                    containerColor      = MaterialTheme.colorScheme.primaryContainer,
                    titleContentColor   = MaterialTheme.colorScheme.onPrimaryContainer
                )
            )
        }
    ) { padding ->
        Column(
            modifier = Modifier
                .fillMaxSize()
                .padding(padding)
                .padding(horizontal = 16.dp)
                .verticalScroll(rememberScrollState()),
            verticalArrangement = Arrangement.spacedBy(12.dp)
        ) {
            Spacer(Modifier.height(4.dp))

            // ━━ SECTION 1: Synthetic benchmark ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

            SectionCard(title = "Synthetic Benchmark") {
                Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                    BackendType.entries.forEach { backend ->
                        FilterChip(
                            selected = benchState.selectedBackend == backend,
                            onClick  = { viewModel.onBackendSelected(backend) },
                            label    = { Text(backend.label) }
                        )
                    }
                }
                Spacer(Modifier.height(8.dp))
                Button(
                    onClick  = viewModel::onRunBenchmark,
                    modifier = Modifier.fillMaxWidth(),
                    enabled  = !benchState.isRunning && !calState.isRunning
                ) {
                    if (benchState.isRunning) {
                        CircularProgressIndicator(Modifier.size(18.dp), strokeWidth = 2.dp,
                            color = MaterialTheme.colorScheme.onPrimary)
                    } else {
                        Text("Run Benchmark")
                    }
                }
            }

            benchState.errorMessage?.let { SectionCard(title = "Error") {
                Text(it, color = MaterialTheme.colorScheme.error,
                    style = MaterialTheme.typography.bodyMedium)
            }}

            if (benchState.results.isNotEmpty()) {
                SectionCard(title = "Synthetic Results") {
                    Column(verticalArrangement = Arrangement.spacedBy(4.dp)) {
                        benchState.results.forEach { SyntheticResultRow(it) }
                    }
                }
                Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                    OutlinedButton(
                        onClick  = { shareText(context, viewModel.exportCsv(), "text/csv", "Benchmark CSV") },
                        modifier = Modifier.weight(1f)
                    ) { Text("Export CSV") }
                    OutlinedButton(
                        onClick  = { shareText(context, viewModel.exportJson(), "application/json", "Benchmark JSON") },
                        modifier = Modifier.weight(1f)
                    ) { Text("Export JSON") }
                }
                OutlinedButton(onClick = viewModel::onClearBenchResults,
                    modifier = Modifier.fillMaxWidth()) { Text("Clear") }
            }

            // ━━ SECTION 2: Calibration benchmark ━━━━━━━━━━━━━━━━━━━━━━━━━━

            SectionCard(title = "Calibration Benchmark - 75 real images × CPU + NNAPI") {
                when {
                    calState.isPreparingDataset -> {
                        Row(
                            horizontalArrangement = Arrangement.spacedBy(8.dp),
                            verticalAlignment     = androidx.compose.ui.Alignment.CenterVertically
                        ) {
                            CircularProgressIndicator(Modifier.size(16.dp), strokeWidth = 2.dp)
                            Text(
                                "Preparing dataset…",
                                style = MaterialTheme.typography.bodySmall,
                                color = MaterialTheme.colorScheme.onSurfaceVariant
                            )
                        }
                    }
                    calState.isDatasetAvailable -> Text(
                        "Dataset ready - 75 images × 5 languages. " +
                        "Runs CPU first, then NNAPI. ~8–15 min total on device.",
                        style = MaterialTheme.typography.bodySmall,
                        color = MaterialTheme.colorScheme.onSurfaceVariant
                    )
                    else -> {
                        Text(
                            "Dataset unavailable. Tap Prepare to copy from APK.",
                            style = MaterialTheme.typography.bodySmall,
                            color = MaterialTheme.colorScheme.error
                        )
                        Spacer(Modifier.height(6.dp))
                        OutlinedButton(
                            onClick  = viewModel::prepareDataset,
                            modifier = Modifier.fillMaxWidth()
                        ) { Text("Prepare Dataset") }
                    }
                }
                Spacer(Modifier.height(8.dp))

                if (calState.isRunning) {
                    Text(
                        text  = calState.currentLabel,
                        style = MaterialTheme.typography.bodySmall,
                        color = MaterialTheme.colorScheme.onSurfaceVariant
                    )
                    Spacer(Modifier.height(4.dp))
                    LinearProgressIndicator(
                        progress = { calState.progressFraction },
                        modifier = Modifier.fillMaxWidth()
                    )
                    Spacer(Modifier.height(4.dp))
                    Text(
                        "${calState.completedImages} / ${calState.totalImages} images",
                        style = MaterialTheme.typography.labelSmall
                    )
                    Spacer(Modifier.height(8.dp))
                    OutlinedButton(
                        onClick  = viewModel::onCancelCalibration,
                        modifier = Modifier.fillMaxWidth()
                    ) { Text("Cancel") }
                } else {
                    Button(
                        onClick  = viewModel::onRunCalibration,
                        modifier = Modifier.fillMaxWidth(),
                        enabled  = !calState.isPreparingDataset && !benchState.isRunning,
                        colors   = ButtonDefaults.buttonColors(
                            containerColor = MaterialTheme.colorScheme.secondary)
                    ) { Text("Run Calibration Benchmark") }
                }
            }

            calState.errorMessage?.let { SectionCard(title = "Error") {
                Text(it, color = MaterialTheme.colorScheme.error,
                    style = MaterialTheme.typography.bodyMedium)
            }}

            // ── Calibration results ────────────────────────────────────────

            if (calState.hasResults) {

                // Summary per backend
                calState.cpuSummary?.let   { CalibrationSummaryCard("CPU Results",   it, isGood = true) }
                calState.nnapiSummary?.let { CalibrationSummaryCard("NNAPI Results", it, isGood = null) }

                // Backend comparison (timing)
                val cpu   = calState.cpuSummary
                val nnapi = calState.nnapiSummary
                if (cpu != null && nnapi != null) {
                    SectionCard(title = "CPU vs NNAPI Comparison") {
                        // ratio = NNAPI / CPU: >1 means NNAPI is slower, <1 means NNAPI is faster
                        val ratio = if (cpu.avgTotalMs > 0) nnapi.avgTotalMs / cpu.avgTotalMs else 0.0
                        val summary = when {
                            ratio < 1.0  -> "NNAPI is ${((1.0 - ratio) * 100).toInt()}% faster than CPU"
                            ratio > 1.0  -> "NNAPI is ${((ratio - 1.0) * 100).toInt()}% slower than CPU"
                            else         -> "CPU and NNAPI are the same speed"
                        }
                        Text(
                            "$summary  (NNAPI/CPU ratio = ${"%.2f".format(ratio)}×)",
                            style = MaterialTheme.typography.bodyMedium,
                            color = if (ratio <= 1.0) MaterialTheme.colorScheme.primary
                                    else MaterialTheme.colorScheme.error
                        )
                        Spacer(Modifier.height(8.dp))
                        MetricRow("CPU avg total",   "${cpu.avgTotalMs.toLong().formatDuration()} / image")
                        MetricRow("NNAPI avg total", "${nnapi.avgTotalMs.toLong().formatDuration()} / image")
                        MetricRow("CPU detector",    "${cpu.avgDetectorMs.toLong().formatDuration()}")
                        MetricRow("NNAPI detector",  "${nnapi.avgDetectorMs.toLong().formatDuration()}")
                        MetricRow("CPU encoder",     "${cpu.avgEncoderMs.toLong().formatDuration()}")
                        MetricRow("NNAPI encoder",   "${nnapi.avgEncoderMs.toLong().formatDuration()}")
                        MetricRow("CPU decoder",     "${cpu.avgDecoderMs.toLong().formatDuration()}")
                        MetricRow("NNAPI decoder",   "${nnapi.avgDecoderMs.toLong().formatDuration()}")
                    }
                }

                // Backend mismatches
                if (calState.mismatches.isNotEmpty()) {
                    SectionCard(title = "⚠ Backend Mismatches (${calState.mismatches.size})") {
                        Text(
                            "These images produced different OCR text or translations on CPU vs NNAPI.",
                            style = MaterialTheme.typography.bodySmall,
                            color = MaterialTheme.colorScheme.onSurfaceVariant
                        )
                        Spacer(Modifier.height(8.dp))
                        calState.mismatches.take(10).forEach { MismatchRow(it) }
                        if (calState.mismatches.size > 10)
                            Text("…and ${calState.mismatches.size - 10} more. Export CSV to see all.",
                                style = MaterialTheme.typography.bodySmall)
                    }
                }

                // Error list
                if (calState.errorEntries.isNotEmpty()) {
                    SectionCard(title = "✗ Failed Images (${calState.errorEntries.size} / ${calState.entries.size})") {
                        calState.errorEntries.take(20).forEach { ErrorEntryRow(it) }
                        if (calState.errorEntries.size > 20)
                            Text("…and ${calState.errorEntries.size - 20} more. Export CSV to see all.",
                                style = MaterialTheme.typography.bodySmall)
                    }
                }

                // Export
                Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                    OutlinedButton(
                        onClick  = { shareText(context, viewModel.exportCalibrationCsv(),
                            "text/csv", "Calibration Results") },
                        modifier = Modifier.weight(1f)
                    ) { Text("Export Results CSV") }
                    if (calState.mismatches.isNotEmpty()) {
                        OutlinedButton(
                            onClick  = { shareText(context, viewModel.exportMismatchCsv(),
                                "text/csv", "Backend Mismatches") },
                            modifier = Modifier.weight(1f)
                        ) { Text("Export Mismatches") }
                    }
                }
                OutlinedButton(onClick = viewModel::onClearCalibration,
                    modifier = Modifier.fillMaxWidth()) { Text("Clear Calibration Results") }
            }

            Spacer(Modifier.height(16.dp))
        }
    }
}

// ── Component composables ─────────────────────────────────────────────────

@Composable
private fun SyntheticResultRow(result: BenchmarkResult) {
    SectionCard(title = result.backend) {
        if (result.ocrDetectorMs > 0)
            MetricRow("OCR Detector",      result.ocrDetectorMs.formatDuration())
        if (result.ocrRecognizerMs > 0)
            MetricRow("OCR Recognizer",    result.ocrRecognizerMs.formatDuration())
        if (result.translationEncoderMs > 0)
            MetricRow("Encoder",           result.translationEncoderMs.formatDuration())
        if (result.translationDecoderMs > 0)
            MetricRow("Decoder",           result.translationDecoderMs.formatDuration())
        MetricRow("Total Inference",       result.inferenceTimeMs.formatDuration())
        MetricRow("Wall Time",             result.totalTimeMs.formatDuration())
        MetricRow("FPS",                   "${result.fps.format1dp()} fps")
        MetricRow("Heap Used",             result.memoryUsageMb.formatMemory())
        if (result.avgRamMb > 0f) MetricRow("RAM (avg PSS)",  result.avgRamMb.formatMemory())
        if (result.peakRamMb > 0f) MetricRow("RAM (peak PSS)", result.peakRamMb.formatMemory())
    }
}

@Composable
private fun CalibrationSummaryCard(title: String, s: CalibrationSummary, isGood: Boolean?) {
    val successColor = if (s.successRate >= 0.8f) MaterialTheme.colorScheme.primary
                       else MaterialTheme.colorScheme.error
    SectionCard(title = title) {
        MetricRow("Success rate", "${"%.0f".format(s.successRate * 100)}% (${s.successCount}/${s.totalImages})",
            valueColor = successColor)
        MetricRow("OCR errors",         s.ocrErrorCount.toString())
        MetricRow("Translation errors", s.translationErrorCount.toString())
        Spacer(Modifier.height(4.dp))
        MetricRow("Avg detector",   s.avgDetectorMs.toLong().formatDuration())
        MetricRow("Avg recognizer", s.avgRecognizerMs.toLong().formatDuration())
        MetricRow("Avg encoder",    s.avgEncoderMs.toLong().formatDuration())
        MetricRow("Avg decoder",    s.avgDecoderMs.toLong().formatDuration())
        MetricRow("Avg total",      s.avgTotalMs.toLong().formatDuration())
        MetricRow("Avg FPS",        "${s.avgFps.format1dp()} fps")
        Spacer(Modifier.height(4.dp))
        MetricRow("RAM avg (PSS)",  s.avgRamMb.formatMemory())
        MetricRow("RAM peak (PSS)", s.peakRamMb.formatMemory())
        if (s.groundTruthCount > 0) {
            Spacer(Modifier.height(4.dp))
            MetricRow("Text quality (${s.groundTruthCount} images)", "")
            MetricRow("  Avg CER",  s.avgCer.format2dp())
            MetricRow("  Avg WER",  s.avgWer.format2dp())
            MetricRow("  Avg BLEU", s.avgBleu.format2dp())
            MetricRow("  Avg chrF", s.avgChrf.format2dp())
        }
        if (s.errorsByCode.isNotEmpty()) {
            Spacer(Modifier.height(4.dp))
            s.errorsByCode.forEach { (code, count) ->
                MetricRow(code, count.toString(),
                    valueColor = MaterialTheme.colorScheme.error)
            }
        }
    }
}

@Composable
private fun ErrorEntryRow(entry: CalibrationEntry) {
    Column(modifier = Modifier
        .fillMaxWidth()
        .padding(vertical = 4.dp)
        .background(MaterialTheme.colorScheme.errorContainer.copy(alpha = 0.3f))
        .padding(8.dp)) {
        Text(
            "${entry.backend} / ${entry.languageFolder} / ${entry.imageFile}",
            style  = MaterialTheme.typography.labelSmall,
            color  = MaterialTheme.colorScheme.onSurface
        )
        entry.errors.forEach { error ->
            Text(
                "  ✗ $error",
                style  = MaterialTheme.typography.bodySmall,
                color  = MaterialTheme.colorScheme.error
            )
        }
        if (entry.ocrText.isNotBlank())
            Text("  OCR: ${entry.ocrText.take(60)}",
                style = MaterialTheme.typography.bodySmall)
        if (entry.translatedText.isNotBlank())
            Text("  Trans: ${entry.translatedText.take(60)}",
                style = MaterialTheme.typography.bodySmall)
    }
}

@Composable
private fun MismatchRow(m: CalibrationMismatch) {
    Column(modifier = Modifier
        .fillMaxWidth()
        .padding(vertical = 4.dp)
        .background(MaterialTheme.colorScheme.tertiaryContainer.copy(alpha = 0.3f))
        .padding(8.dp)) {
        Text(
            "${m.languageCode} / ${m.imageFile}",
            style = MaterialTheme.typography.labelSmall
        )
        if (!m.ocrMatch) {
            Text("  OCR-A: ${m.ocrA.take(50)}", style = MaterialTheme.typography.bodySmall)
            Text("  OCR-B: ${m.ocrB.take(50)}", style = MaterialTheme.typography.bodySmall)
        }
        if (!m.translationMatch) {
            Text("  Trans-A: ${m.translationA.take(50)}", style = MaterialTheme.typography.bodySmall)
            Text("  Trans-B: ${m.translationB.take(50)}", style = MaterialTheme.typography.bodySmall)
        }
    }
}

// ── Helpers ───────────────────────────────────────────────────────────────

@Composable
private fun MetricRow(label: String, value: String, valueColor: Color = Color.Unspecified) {
    Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.SpaceBetween) {
        Text(label, style = MaterialTheme.typography.bodyMedium,
            color = MaterialTheme.colorScheme.onSurfaceVariant)
        Text(value, style = MaterialTheme.typography.bodyMedium,
            color = if (valueColor == Color.Unspecified) MaterialTheme.colorScheme.onSurface else valueColor)
    }
}

private fun shareText(context: android.content.Context, text: String, mime: String, subject: String) {
    context.startActivity(
        Intent.createChooser(
            Intent(Intent.ACTION_SEND).apply {
                type = mime
                putExtra(Intent.EXTRA_SUBJECT, subject)
                putExtra(Intent.EXTRA_TEXT, text)
            },
            "Export $subject"
        )
    )
}
