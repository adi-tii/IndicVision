package com.example.edge_translation.ui.screens.translate

import android.graphics.Bitmap
import android.os.Debug
import androidx.lifecycle.ViewModel
import androidx.lifecycle.ViewModelProvider
import androidx.lifecycle.viewModelScope
import androidx.lifecycle.viewmodel.initializer
import androidx.lifecycle.viewmodel.viewModelFactory
import com.example.edge_translation.data.repository.SettingsRepository
import com.example.edge_translation.data.repository.TranslationRepository
import com.example.edge_translation.models.BackendType
import com.example.edge_translation.models.OcrResult
import com.example.edge_translation.models.PerformanceMetrics
import com.example.edge_translation.models.TranslationResult
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.launch

data class TranslateUiState(
    val isLoading: Boolean = false,
    val selectedImage: Bitmap? = null,
    // Non-null while the crop screen is showing; null at all other times.
    val pendingCropBitmap: Bitmap? = null,
    val inputText: String = "",
    val ocrResult: OcrResult? = null,
    val translationResult: TranslationResult? = null,
    val performanceMetrics: PerformanceMetrics? = null,
    val errorMessage: String? = null,
    val sourceLanguage: String = "hi",
    val targetLanguage: String = "en",
    val selectedBackend: BackendType = BackendType.CPU
)

class TranslateViewModel(
    private val repository: TranslationRepository,
    private val settingsRepository: SettingsRepository
) : ViewModel() {

    private val _uiState = MutableStateFlow(TranslateUiState())
    val uiState: StateFlow<TranslateUiState> = _uiState.asStateFlow()

    init {
        // Sync source language, backend, and model from persisted settings.
        // Target is always "en" — the pipeline is strictly Indic → English.
        viewModelScope.launch {
            settingsRepository.sourceLanguage.collect { lang ->
                _uiState.update { it.copy(sourceLanguage = lang) }
            }
        }
        viewModelScope.launch {
            settingsRepository.backend.collect { backend ->
                _uiState.update { it.copy(selectedBackend = backend) }
            }
        }
    }

    /** Called when the camera returns a full-res bitmap — shows the crop screen. */
    fun onCameraImageCaptured(bitmap: Bitmap) {
        _uiState.update { it.copy(pendingCropBitmap = bitmap, errorMessage = null) }
    }

    /** Called when the user confirms a crop region (or taps "Skip"). */
    fun onCropConfirmed(croppedBitmap: Bitmap) {
        _uiState.update {
            it.copy(
                pendingCropBitmap = null,
                selectedImage = croppedBitmap,
                ocrResult = null,
                translationResult = null,
                errorMessage = null
            )
        }
    }

    /** Called when the user dismisses the crop screen without cropping. */
    fun onCropCancelled() {
        _uiState.update { it.copy(pendingCropBitmap = null) }
    }

    fun onImageSelected(bitmap: Bitmap) {
        _uiState.update { it.copy(selectedImage = bitmap, ocrResult = null, translationResult = null, errorMessage = null) }
    }

    fun onImageDismissed() {
        _uiState.update { it.copy(selectedImage = null, ocrResult = null, translationResult = null, performanceMetrics = null, errorMessage = null) }
    }

    fun onInputTextChanged(text: String) {
        _uiState.update { it.copy(inputText = text) }
    }

    fun onSourceLanguageChanged(code: String) {
        _uiState.update { it.copy(sourceLanguage = code) }
        viewModelScope.launch { settingsRepository.updateSourceLanguage(code) }
    }

    fun onTranslate() {
        val state = _uiState.value
        val bitmap = state.selectedImage
        val text = state.inputText

        if (bitmap == null && text.isBlank()) {
            _uiState.update { it.copy(errorMessage = "Select an image or enter text to translate") }
            return
        }

        _uiState.update { it.copy(isLoading = true, errorMessage = null) }

        viewModelScope.launch {
            runCatching {
                if (bitmap != null) {
                    val ramBefore = samplePssMb()
                    val (ocrResult, translationResult) = repository.processImage(
                        bitmap = bitmap,
                        sourceLanguage = state.sourceLanguage,
                        targetLanguage = state.targetLanguage,
                        backend = state.selectedBackend
                    )
                    val ramAfter = samplePssMb()
                    val totalMs = ocrResult.processingTimeMs + translationResult.translationTimeMs
                    _uiState.update {
                        it.copy(
                            isLoading = false,
                            ocrResult = ocrResult,
                            translationResult = translationResult,
                            performanceMetrics = PerformanceMetrics(
                                ocrTimeMs = ocrResult.processingTimeMs,
                                translationTimeMs = translationResult.translationTimeMs,
                                totalTimeMs = totalMs,
                                backend = state.selectedBackend,
                                fps = if (totalMs > 0) 1000.0 / totalMs else 0.0,
                                ramUsageMb = (ramBefore + ramAfter) / 2f,
                                peakRamMb = maxOf(ramBefore, ramAfter)
                            )
                        )
                    }
                } else {
                    val ramBefore = samplePssMb()
                    val translationResult = repository.translateText(
                        text = text,
                        sourceLanguage = state.sourceLanguage,
                        targetLanguage = state.targetLanguage
                    )
                    val ramAfter = samplePssMb()
                    val totalMs = translationResult.translationTimeMs
                    _uiState.update {
                        it.copy(
                            isLoading = false,
                            translationResult = translationResult,
                            performanceMetrics = PerformanceMetrics(
                                ocrTimeMs = 0L,
                                translationTimeMs = totalMs,
                                totalTimeMs = totalMs,
                                backend = state.selectedBackend,
                                fps = if (totalMs > 0) 1000.0 / totalMs else 0.0,
                                ramUsageMb = (ramBefore + ramAfter) / 2f,
                                peakRamMb = maxOf(ramBefore, ramAfter)
                            )
                        )
                    }
                }
            }.onFailure { e ->
                _uiState.update {
                    it.copy(isLoading = false, errorMessage = e.message ?: "Translation failed")
                }
            }
        }
    }

    fun onClearError() {
        _uiState.update { it.copy(errorMessage = null) }
    }

    private fun samplePssMb(): Float {
        val info = Debug.MemoryInfo()
        Debug.getMemoryInfo(info)
        return info.totalPss / 1024f
    }

    companion object {
        fun factory(
            repository: TranslationRepository,
            settingsRepository: SettingsRepository
        ): ViewModelProvider.Factory = viewModelFactory {
            initializer { TranslateViewModel(repository, settingsRepository) }
        }
    }
}
