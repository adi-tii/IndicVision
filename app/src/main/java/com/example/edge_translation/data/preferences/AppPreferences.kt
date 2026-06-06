package com.example.edge_translation.data.preferences

import android.content.Context
import androidx.datastore.core.DataStore
import androidx.datastore.preferences.core.Preferences
import androidx.datastore.preferences.core.edit
import androidx.datastore.preferences.core.stringPreferencesKey
import androidx.datastore.preferences.preferencesDataStore
import com.example.edge_translation.models.AppTheme
import com.example.edge_translation.models.BackendType
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.map

val Context.dataStore: DataStore<Preferences> by preferencesDataStore(name = "app_settings")

class AppPreferences(private val context: Context) {

    companion object {
        private val KEY_THEME = stringPreferencesKey("theme")
        private val KEY_SOURCE_LANGUAGE = stringPreferencesKey("source_language")
        private val KEY_TARGET_LANGUAGE = stringPreferencesKey("target_language")
        private val KEY_BACKEND = stringPreferencesKey("backend")
    }

    val theme: Flow<AppTheme> = context.dataStore.data.map { prefs ->
        AppTheme.valueOf(prefs[KEY_THEME] ?: AppTheme.SYSTEM.name)
    }

    val sourceLanguage: Flow<String> = context.dataStore.data.map { prefs ->
        prefs[KEY_SOURCE_LANGUAGE] ?: "hi"
    }

    val targetLanguage: Flow<String> = context.dataStore.data.map { prefs ->
        prefs[KEY_TARGET_LANGUAGE] ?: "en"
    }

    val backend: Flow<BackendType> = context.dataStore.data.map { prefs ->
        BackendType.valueOf(prefs[KEY_BACKEND] ?: BackendType.CPU.name)
    }

    suspend fun setTheme(theme: AppTheme) {
        context.dataStore.edit { it[KEY_THEME] = theme.name }
    }

    suspend fun setSourceLanguage(code: String) {
        context.dataStore.edit { it[KEY_SOURCE_LANGUAGE] = code }
    }

    suspend fun setTargetLanguage(code: String) {
        context.dataStore.edit { it[KEY_TARGET_LANGUAGE] = code }
    }

    suspend fun setBackend(backend: BackendType) {
        context.dataStore.edit { it[KEY_BACKEND] = backend.name }
    }
}
