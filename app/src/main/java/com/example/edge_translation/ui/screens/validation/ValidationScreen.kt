package com.example.edge_translation.ui.screens.validation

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
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.text.selection.SelectionContainer
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.Cancel
import androidx.compose.material.icons.filled.CheckCircle
import androidx.compose.material.icons.filled.HourglassEmpty
import androidx.compose.material.icons.filled.RemoveCircleOutline
import androidx.compose.material3.Button
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.Icon
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Scaffold
import androidx.compose.material3.Text
import androidx.compose.material3.TopAppBar
import androidx.compose.material3.TopAppBarDefaults
import androidx.compose.runtime.Composable
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.lifecycle.viewmodel.compose.viewModel
import com.example.edge_translation.EdgeTranslationApp
import com.example.edge_translation.ui.components.MetricRow
import com.example.edge_translation.ui.components.SectionCard
import com.example.edge_translation.models.BackendType
import com.example.edge_translation.validation.AssetCategory
import com.example.edge_translation.validation.AssetCheckResult
import com.example.edge_translation.validation.SessionCheckResult
import com.example.edge_translation.validation.SessionCheckStatus
import com.example.edge_translation.validation.ValidationReport

// ── Semantic status colours (not in M3 palette — define locally) ──────────
private val Green500  = Color(0xFF4CAF50)
private val Amber600  = Color(0xFFFFB300)

@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun ValidationScreen(onContinue: () -> Unit) {
    val app = LocalContext.current.applicationContext as EdgeTranslationApp
    val viewModel: ValidationViewModel = viewModel(
        factory = ValidationViewModel.factory(
            validationManager = app.validationManager,
            modelManager      = app.modelManager,
            runtimeManager    = app.runtimeManager,
            settingsRepository = app.settingsRepository
        )
    )
    val uiState by viewModel.uiState.collectAsState()

    Scaffold(
        topBar = {
            TopAppBar(
                title = { Text("Startup Diagnostics") },
                colors = TopAppBarDefaults.topAppBarColors(
                    containerColor      = MaterialTheme.colorScheme.primaryContainer,
                    titleContentColor   = MaterialTheme.colorScheme.onPrimaryContainer
                )
            )
        }
    ) { padding ->
        if (uiState.isCheckingAssets) {
            // ── Initial loading splash ─────────────────────────────────────
            Box(
                modifier = Modifier
                    .fillMaxSize()
                    .padding(padding),
                contentAlignment = Alignment.Center
            ) {
                Column(horizontalAlignment = Alignment.CenterHorizontally) {
                    CircularProgressIndicator()
                    Spacer(modifier = Modifier.height(16.dp))
                    Text("Checking assets…", style = MaterialTheme.typography.bodyLarge)
                }
            }
            return@Scaffold
        }

        val report = uiState.report ?: return@Scaffold

        LazyColumn(
            modifier = Modifier
                .fillMaxSize()
                .padding(padding)
                .padding(horizontal = 16.dp),
            verticalArrangement = Arrangement.spacedBy(12.dp)
        ) {
            item { Spacer(modifier = Modifier.height(4.dp)) }

            // ── Overall status banner ──────────────────────────────────────
            item { OverallStatusBanner(report, uiState.isCheckingSessions) }

            // ── ONNX Models ────────────────────────────────────────────────
            item {
                SectionCard(title = "ONNX Models  (${report.presentOnnxCount} / ${report.onnxChecks.size})") {
                    report.onnxChecks.forEachIndexed { i, check ->
                        if (i > 0) HorizontalDivider(modifier = Modifier.padding(vertical = 4.dp))
                        AssetRow(check)
                    }
                }
            }

            // ── Tokenizer Files ────────────────────────────────────────────
            item {
                SectionCard(title = "Tokenizer Files  (${report.presentTokenizerCount} / ${report.tokenizerChecks.size})") {
                    report.tokenizerChecks.forEachIndexed { i, check ->
                        if (i > 0) HorizontalDivider(modifier = Modifier.padding(vertical = 4.dp))
                        AssetRow(check)
                    }
                }
            }

            // ── Charset Files ──────────────────────────────────────────────
            item {
                SectionCard(title = "Charset Files  (${report.presentCharsetCount} / ${report.charsetChecks.size})") {
                    report.charsetChecks.forEachIndexed { i, check ->
                        if (i > 0) HorizontalDivider(modifier = Modifier.padding(vertical = 4.dp))
                        AssetRow(check)
                    }
                }
            }

            // ── Session Smoke Tests ────────────────────────────────────────
            item {
                SectionCard(title = "Session Smoke Tests") {
                    if (uiState.isCheckingSessions) {
                        Column {
                            Text(
                                text  = "Creating ORT sessions for available models…",
                                style = MaterialTheme.typography.bodySmall,
                                color = MaterialTheme.colorScheme.onSurfaceVariant
                            )
                            Spacer(modifier = Modifier.height(8.dp))
                            LinearProgressIndicator(modifier = Modifier.fillMaxWidth())
                        }
                    } else if (report.sessionChecks.isEmpty()) {
                        Text(
                            text  = "No session checks completed.",
                            style = MaterialTheme.typography.bodySmall,
                            color = MaterialTheme.colorScheme.onSurfaceVariant
                        )
                    } else {
                        report.sessionChecks.forEachIndexed { i, check ->
                            if (i > 0) HorizontalDivider(modifier = Modifier.padding(vertical = 4.dp))
                            SessionRow(check)
                        }
                    }
                }
            }

            // ── Runtime Diagnostics ────────────────────────────────────────
            item {
                SectionCard(title = "Runtime Diagnostics") {
                    MetricRow("Backend (settings)", report.requestedBackend.label)
                    MetricRow("Backend (active)",   report.activeBackend.label)
                    val backendMismatch = report.requestedBackend != report.activeBackend
                    if (backendMismatch) {
                        Spacer(modifier = Modifier.height(4.dp))
                        Text(
                            text  = "⚠ Mismatch: requested EP not supported — runtime fell back to ${report.activeBackend.label}.",
                            style = MaterialTheme.typography.bodySmall,
                            color = MaterialTheme.colorScheme.error
                        )
                        Spacer(modifier = Modifier.height(4.dp))
                    }
                    MetricRow("ORT providers", report.compiledProviders.joinToString(", "))
                    Spacer(modifier = Modifier.height(4.dp))
                    // Model sizes for present assets
                    Text(
                        text  = "Model sizes",
                        style = MaterialTheme.typography.labelMedium,
                        color = MaterialTheme.colorScheme.onSurfaceVariant
                    )
                    Spacer(modifier = Modifier.height(4.dp))
                    report.onnxChecks.filter { it.isPresent }.forEach { check ->
                        MetricRow(check.displayName, check.sizeBytes.toHumanSize())
                    }
                    report.tokenizerChecks.filter { it.isPresent }.forEach { check ->
                        MetricRow(check.displayName, check.sizeBytes.toHumanSize())
                    }
                }
            }

            // ── Inference Routing ──────────────────────────────────────────
            item { InferenceRoutingCard(report.activeBackend) }

            // ── Fix Instructions (only when something is missing) ──────────
            if (report.missingInstructions != "All required assets are present.") {
                item {
                    SectionCard(title = "Fix Instructions") {
                        Text(
                            text  = "Copy and run the commands below to add missing assets.",
                            style = MaterialTheme.typography.bodySmall,
                            color = MaterialTheme.colorScheme.onSurfaceVariant
                        )
                        Spacer(modifier = Modifier.height(8.dp))
                        SelectionContainer {
                            Text(
                                text       = report.missingInstructions,
                                style      = MaterialTheme.typography.bodySmall,
                                fontFamily = FontFamily.Monospace,
                                modifier   = Modifier
                                    .fillMaxWidth()
                                    .background(
                                        color = MaterialTheme.colorScheme.surface,
                                        shape = RoundedCornerShape(4.dp)
                                    )
                                    .padding(8.dp)
                            )
                        }
                    }
                }
            }

            // ── Continue button ────────────────────────────────────────────
            item {
                Button(
                    onClick  = onContinue,
                    modifier = Modifier.fillMaxWidth()
                ) {
                    Text(if (report.isFullyReady) "Continue to App" else "Continue Anyway")
                }
                Spacer(modifier = Modifier.height(24.dp))
            }
        }
    }
}

// ── Banner ─────────────────────────────────────────────────────────────────

@Composable
private fun OverallStatusBanner(report: ValidationReport, sessionsRunning: Boolean) {
    val (bgColor, headline, sub) = when {
        sessionsRunning ->
            Triple(Amber600, "Checking sessions…", "Session smoke tests in progress")
        report.isFullyReady ->
            Triple(Green500, "Ready", "All assets present, sessions healthy")
        report.hasMissingOnnx || report.hasMissingTokenizer || report.hasMissingCharset ->
            Triple(MaterialTheme.colorScheme.error, "Assets Missing",
                buildString {
                    if (report.hasMissingOnnx)      append("ONNX models  ")
                    if (report.hasMissingTokenizer)  append("Tokenizer files  ")
                    if (report.hasMissingCharset)    append("Charset files")
                }.trim()
            )
        else ->
            Triple(Amber600, "Partial", "Some optional assets missing")
    }

    Box(
        modifier = Modifier
            .fillMaxWidth()
            .background(color = bgColor, shape = RoundedCornerShape(8.dp))
            .padding(16.dp)
    ) {
        Column {
            Text(
                text       = headline,
                style      = MaterialTheme.typography.titleMedium,
                fontWeight = FontWeight.Bold,
                color      = Color.White
            )
            Text(
                text  = sub,
                style = MaterialTheme.typography.bodySmall,
                color = Color.White
            )
        }
    }
}

// ── Asset row ──────────────────────────────────────────────────────────────

@Composable
private fun AssetRow(check: AssetCheckResult) {
    Row(
        modifier  = Modifier.fillMaxWidth(),
        verticalAlignment = Alignment.Top
    ) {
        StatusIcon(present = check.isPresent, mandatory = check.isMandatory)
        Spacer(modifier = Modifier.width(8.dp))
        Column(modifier = Modifier.weight(1f)) {
            Text(
                text       = check.displayName,
                style      = MaterialTheme.typography.bodyMedium,
                fontWeight = FontWeight.Medium
            )
            Text(
                text  = check.assetPath,
                style = MaterialTheme.typography.bodySmall,
                color = MaterialTheme.colorScheme.onSurfaceVariant,
                fontFamily = FontFamily.Monospace
            )
            if (check.isPresent) {
                Text(
                    text  = check.sizeBytes.toHumanSize(),
                    style = MaterialTheme.typography.labelSmall,
                    color = MaterialTheme.colorScheme.onSurfaceVariant
                )
            } else if (check.exportNote.isNotBlank()) {
                Text(
                    text  = "Generate: ${check.exportNote}",
                    style = MaterialTheme.typography.labelSmall,
                    color = MaterialTheme.colorScheme.error
                )
            }
        }
    }
}

// ── Session row ────────────────────────────────────────────────────────────

@Composable
private fun SessionRow(check: SessionCheckResult) {
    val (icon, tint) = when (check.status) {
        SessionCheckStatus.SUCCESS  -> Icons.Default.CheckCircle to Green500
        SessionCheckStatus.FAILED   -> Icons.Default.Cancel      to MaterialTheme.colorScheme.error
        SessionCheckStatus.SKIPPED  -> Icons.Default.RemoveCircleOutline to MaterialTheme.colorScheme.outline
        SessionCheckStatus.RUNNING  -> Icons.Default.HourglassEmpty to Amber600
    }
    Row(
        modifier  = Modifier.fillMaxWidth(),
        verticalAlignment = Alignment.Top
    ) {
        Icon(imageVector = icon, contentDescription = null, tint = tint, modifier = Modifier.size(20.dp))
        Spacer(modifier = Modifier.width(8.dp))
        Column(modifier = Modifier.weight(1f)) {
            Row(horizontalArrangement = Arrangement.SpaceBetween, modifier = Modifier.fillMaxWidth()) {
                Text(check.modelName,  style = MaterialTheme.typography.bodyMedium, fontWeight = FontWeight.Medium)
                if (check.durationMs > 0L) {
                    Text("${check.durationMs} ms", style = MaterialTheme.typography.labelSmall,
                        color = MaterialTheme.colorScheme.onSurfaceVariant)
                }
            }
            Text(
                text  = "${check.backend.label} · ${check.status.name.lowercase().replaceFirstChar { it.uppercase() }}",
                style = MaterialTheme.typography.bodySmall,
                color = MaterialTheme.colorScheme.onSurfaceVariant
            )
            check.errorMessage?.let { msg ->
                Text(
                    text  = msg,
                    style = MaterialTheme.typography.labelSmall,
                    color = MaterialTheme.colorScheme.error
                )
            }
        }
    }
}

// ── Inference routing card ─────────────────────────────────────────────────

/**
 * Table showing exactly which execution provider each pipeline stage runs on,
 * and why. Helps distinguish user-controlled backend (OCR) from forced-CPU
 * stages (Translation) where NNAPI was measured to be significantly slower.
 */
@Composable
private fun InferenceRoutingCard(activeBackend: BackendType) {
    SectionCard(title = "Inference Routing") {

        // Header row
        Row(Modifier.fillMaxWidth().padding(bottom = 4.dp)) {
            Text("Stage",   Modifier.weight(2.2f), style = MaterialTheme.typography.labelSmall,
                fontWeight = FontWeight.Bold, color = MaterialTheme.colorScheme.onSurfaceVariant)
            Text("Backend", Modifier.weight(1.4f), style = MaterialTheme.typography.labelSmall,
                fontWeight = FontWeight.Bold, color = MaterialTheme.colorScheme.onSurfaceVariant)
            Text("Note",    Modifier.weight(2.4f), style = MaterialTheme.typography.labelSmall,
                fontWeight = FontWeight.Bold, color = MaterialTheme.colorScheme.onSurfaceVariant)
        }
        HorizontalDivider()
        Spacer(Modifier.height(4.dp))

        data class RouteRow(val stage: String, val backend: String, val note: String, val forced: Boolean = false)

        val rows = listOf(
            RouteRow("OCR Detector",      activeBackend.label, "User setting"),
            RouteRow("OCR Recognizer",    activeBackend.label, "User setting"),
            RouteRow("Encoder",           "CPU", "Forced",  forced = true),
            RouteRow("Decoder step-0",    "CPU", "Forced", forced = true),
            RouteRow("Decoder KV-cache",  "CPU", "Forced", forced = true),
        )

        rows.forEachIndexed { i, row ->
            if (i > 0) HorizontalDivider(modifier = Modifier.padding(vertical = 3.dp),
                thickness = 0.5.dp)
            Row(
                modifier = Modifier.fillMaxWidth().padding(vertical = 3.dp),
                verticalAlignment = Alignment.CenterVertically
            ) {
                Text(row.stage, Modifier.weight(2.2f),
                    style = MaterialTheme.typography.bodySmall)
                val backendColor = if (row.forced) MaterialTheme.colorScheme.primary
                                   else if (activeBackend == BackendType.CPU) MaterialTheme.colorScheme.primary
                                   else MaterialTheme.colorScheme.tertiary
                Text(row.backend, Modifier.weight(1.4f),
                    style = MaterialTheme.typography.labelSmall,
                    fontWeight = FontWeight.SemiBold,
                    color = backendColor)
                Text(row.note, Modifier.weight(2.4f),
                    style = MaterialTheme.typography.labelSmall,
                    color = if (row.forced) MaterialTheme.colorScheme.primary.copy(alpha = 0.7f)
                            else MaterialTheme.colorScheme.onSurfaceVariant)
            }
        }

        Spacer(Modifier.height(4.dp))
        Text(
            "Translation is pinned to CPU regardless of the backend setting above.",
            style = MaterialTheme.typography.labelSmall,
            color = MaterialTheme.colorScheme.onSurfaceVariant
        )
    }
}

// ── Status icon ────────────────────────────────────────────────────────────

@Composable
private fun StatusIcon(present: Boolean, mandatory: Boolean) {
    val (icon, tint) = when {
        present              -> Icons.Default.CheckCircle      to Green500
        mandatory            -> Icons.Default.Cancel           to MaterialTheme.colorScheme.error
        else                 -> Icons.Default.RemoveCircleOutline to MaterialTheme.colorScheme.outline
    }
    Icon(imageVector = icon, contentDescription = null, tint = tint,
        modifier = Modifier.size(20.dp))
}

// ── Size formatter ─────────────────────────────────────────────────────────

private fun Long.toHumanSize(): String = when {
    this <= 0L    -> "—"
    this >= 1_048_576L -> "${"%.1f".format(this / 1_048_576.0)} MB"
    this >= 1_024L     -> "${"%.1f".format(this / 1_024.0)} KB"
    else               -> "$this B"
}
