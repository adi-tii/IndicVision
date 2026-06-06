package com.example.edge_translation.data.repository

import com.example.edge_translation.data.preferences.AppPreferences
import com.example.edge_translation.models.AppTheme
import com.example.edge_translation.models.BackendType
import kotlinx.coroutines.flow.Flow

class SettingsRepository(private val prefs: AppPreferences) {

    val theme: Flow<AppTheme> = prefs.theme
    val sourceLanguage: Flow<String> = prefs.sourceLanguage
    val targetLanguage: Flow<String> = prefs.targetLanguage
    val backend: Flow<BackendType> = prefs.backend

    suspend fun updateTheme(theme: AppTheme) = prefs.setTheme(theme)
    suspend fun updateSourceLanguage(code: String) = prefs.setSourceLanguage(code)
    suspend fun updateTargetLanguage(code: String) = prefs.setTargetLanguage(code)
    suspend fun updateBackend(backend: BackendType) = prefs.setBackend(backend)
}
