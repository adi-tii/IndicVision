package com.example.edge_translation.ui.screens.settings

import androidx.lifecycle.ViewModel
import androidx.lifecycle.ViewModelProvider
import androidx.lifecycle.viewModelScope
import androidx.lifecycle.viewmodel.initializer
import androidx.lifecycle.viewmodel.viewModelFactory
import com.example.edge_translation.data.repository.SettingsRepository
import com.example.edge_translation.models.AppTheme
import com.example.edge_translation.models.BackendType
import com.example.edge_translation.runtime.OrtRuntimeManager
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.launch

data class SettingsUiState(
    val theme: AppTheme = AppTheme.SYSTEM,
    val sourceLanguage: String = "hi",
    val targetLanguage: String = "en",
    val backend: BackendType = BackendType.CPU
)

class SettingsViewModel(
    private val repository: SettingsRepository,
    private val runtimeManager: OrtRuntimeManager
) : ViewModel() {

    private val _uiState = MutableStateFlow(SettingsUiState())
    val uiState: StateFlow<SettingsUiState> = _uiState.asStateFlow()

    init {
        // Hydrate UI from persisted DataStore values.
        viewModelScope.launch { repository.theme.collect { v -> _uiState.update { it.copy(theme = v) } } }
        viewModelScope.launch { repository.sourceLanguage.collect { v -> _uiState.update { it.copy(sourceLanguage = v) } } }
        viewModelScope.launch { repository.targetLanguage.collect { v -> _uiState.update { it.copy(targetLanguage = v) } } }
        viewModelScope.launch { repository.backend.collect { v -> _uiState.update { it.copy(backend = v) } } }
    }

    fun onThemeChanged(theme: AppTheme) {
        viewModelScope.launch { repository.updateTheme(theme) }
    }

    fun onSourceLanguageChanged(code: String) {
        viewModelScope.launch { repository.updateSourceLanguage(code) }
    }

    fun onTargetLanguageChanged(code: String) {
        viewModelScope.launch { repository.updateTargetLanguage(code) }
    }

    fun onBackendChanged(backend: BackendType) {
        viewModelScope.launch {
            repository.updateBackend(backend)
            // Evict all cached sessions and rebuild with new EP on first inference.
            runtimeManager.switchBackend(backend)
        }
    }

    companion object {
        fun factory(
            repository: SettingsRepository,
            runtimeManager: OrtRuntimeManager
        ): ViewModelProvider.Factory = viewModelFactory {
            initializer { SettingsViewModel(repository, runtimeManager) }
        }
    }
}
