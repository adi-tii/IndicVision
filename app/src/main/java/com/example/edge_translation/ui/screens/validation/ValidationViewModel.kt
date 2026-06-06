package com.example.edge_translation.ui.screens.validation

import androidx.lifecycle.ViewModel
import androidx.lifecycle.ViewModelProvider
import androidx.lifecycle.viewModelScope
import androidx.lifecycle.viewmodel.initializer
import androidx.lifecycle.viewmodel.viewModelFactory
import com.example.edge_translation.data.repository.SettingsRepository
import com.example.edge_translation.models.ModelManager
import com.example.edge_translation.runtime.OrtRuntimeManager
import com.example.edge_translation.validation.SessionCheckResult
import com.example.edge_translation.validation.SessionCheckStatus
import com.example.edge_translation.validation.ValidationManager
import com.example.edge_translation.validation.ValidationReport
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.first
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.launch

data class ValidationUiState(
    val isCheckingAssets: Boolean = true,
    val isCheckingSessions: Boolean = false,
    val report: ValidationReport? = null
)

class ValidationViewModel(
    private val validationManager: ValidationManager,
    private val modelManager: ModelManager,
    private val runtimeManager: OrtRuntimeManager,
    private val settingsRepository: SettingsRepository
) : ViewModel() {

    private val _uiState = MutableStateFlow(ValidationUiState())
    val uiState: StateFlow<ValidationUiState> = _uiState.asStateFlow()

    init {
        viewModelScope.launch {
            // ── Phase 1: fast asset existence checks ──────────────────────
            val requestedBackend = settingsRepository.backend.first()
            val report = validationManager.checkAssets(requestedBackend)
            _uiState.update {
                it.copy(
                    isCheckingAssets   = false,
                    isCheckingSessions = true,
                    report             = report
                )
            }

            // ── Phase 2: session smoke tests ─────────────────────────────
            val sessionResults = runSessionSmokeTests(report)
            _uiState.update {
                it.copy(
                    isCheckingSessions = false,
                    report             = report.copy(sessionChecks = sessionResults)
                )
            }
        }
    }

    // ── Session smoke tests ────────────────────────────────────────────────

    private suspend fun runSessionSmokeTests(report: ValidationReport): List<SessionCheckResult> {
        val results = mutableListOf<SessionCheckResult>()
        val backend = runtimeManager.getActiveBackend()

        // ── CRAFT detector (INT8) — quick smoke test ──────────────────────
        val detectorPresent = report.onnxChecks
            .any { it.assetPath == "models/ocr/detector_int8.onnx" && it.isPresent }

        if (detectorPresent) {
            val t0 = System.currentTimeMillis()
            val session = runCatching { modelManager.getOcrDetectorSession() }.getOrNull()
            results.add(
                SessionCheckResult(
                    modelName  = "CRAFT Detector (INT8)",
                    backend    = backend,
                    status     = if (session != null) SessionCheckStatus.SUCCESS else SessionCheckStatus.FAILED,
                    durationMs = System.currentTimeMillis() - t0,
                    errorMessage = if (session == null) "OrtSession creation returned null — check logcat for OrtException" else null
                )
            )
        } else {
            results.add(
                SessionCheckResult(
                    modelName    = "CRAFT Detector (INT8)",
                    backend      = backend,
                    status       = SessionCheckStatus.SKIPPED,
                    errorMessage = "detector_int8.onnx missing from assets"
                )
            )
        }

        // ── IndicTrans2 encoder + decoder (INT8) — file-cache check only ──
        // Loading 400+ MB via byte array risks OOM; actual session creation happens on
        // first translate. Validation only checks whether the files have been copied.
        val encoderPresent = report.onnxChecks
            .any { it.assetPath == "models/translation/encoder_int8.onnx" && it.isPresent }
        val decoderPresent = report.onnxChecks
            .any { it.assetPath == "models/translation/decoder_int8.onnx" && it.isPresent }
        val translationCached = validationManager.isDecoderCached()

        results.add(
            SessionCheckResult(
                modelName  = "IndicTrans2 Encoder (INT8, file cache)",
                backend    = backend,
                status     = when {
                    !encoderPresent    -> SessionCheckStatus.SKIPPED
                    translationCached  -> SessionCheckStatus.SUCCESS
                    else               -> SessionCheckStatus.SKIPPED
                },
                errorMessage = when {
                    !encoderPresent    -> "encoder_int8.onnx missing from assets"
                    !translationCached -> "Not yet copied to filesDir — copy happens on first Translate"
                    else               -> null
                }
            )
        )

        results.add(
            SessionCheckResult(
                modelName  = "IndicTrans2 Decoder (INT8, file cache)",
                backend    = backend,
                status     = when {
                    !decoderPresent   -> SessionCheckStatus.SKIPPED
                    translationCached -> SessionCheckStatus.SUCCESS
                    else              -> SessionCheckStatus.SKIPPED
                },
                errorMessage = when {
                    !decoderPresent    -> "decoder_int8.onnx missing from assets"
                    !translationCached -> "Not yet copied to filesDir — copy happens on first Translate"
                    else               -> null
                }
            )
        )

        return results
    }

    companion object {
        fun factory(
            validationManager: ValidationManager,
            modelManager: ModelManager,
            runtimeManager: OrtRuntimeManager,
            settingsRepository: SettingsRepository
        ): ViewModelProvider.Factory = viewModelFactory {
            initializer {
                ValidationViewModel(
                    validationManager,
                    modelManager,
                    runtimeManager,
                    settingsRepository
                )
            }
        }
    }
}
