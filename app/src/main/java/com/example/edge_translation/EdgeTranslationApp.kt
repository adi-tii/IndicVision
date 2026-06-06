package com.example.edge_translation

import android.app.Application
import com.example.edge_translation.benchmark.CalibrationRunner
import com.example.edge_translation.benchmark.RealBenchmarkRunner
import com.example.edge_translation.data.preferences.AppPreferences
import com.example.edge_translation.data.repository.BenchmarkRepository
import com.example.edge_translation.data.repository.SettingsRepository
import com.example.edge_translation.data.repository.TranslationRepository
import com.example.edge_translation.models.BackendType
import com.example.edge_translation.models.ModelManager
import com.example.edge_translation.ocr.EasyOcrEngine
import com.example.edge_translation.runtime.BackendCapabilityChecker
import com.example.edge_translation.runtime.OrtRuntimeManager
import com.example.edge_translation.runtime.OrtSessionFactory
import com.example.edge_translation.translation.IndicTransEngine
import com.example.edge_translation.validation.ValidationManager
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.launch

class EdgeTranslationApp : Application() {

    // Application-scoped coroutine scope: outlives any Activity/Fragment.
    // SupervisorJob ensures one failing child does not cancel the others.
    private val appScope = CoroutineScope(SupervisorJob() + Dispatchers.Default)

    // ── Runtime layer ──────────────────────────────────────────────────────

    val runtimeManager: OrtRuntimeManager by lazy {
        OrtRuntimeManager(
            sessionFactory = OrtSessionFactory(),
            capabilityChecker = BackendCapabilityChecker(this)
        )
    }

    // ── Model layer ────────────────────────────────────────────────────────

    val modelManager: ModelManager by lazy {
        ModelManager(this, runtimeManager)
    }

    // ── Engine layer ───────────────────────────────────────────────────────

    val ocrEngine: EasyOcrEngine by lazy {
        EasyOcrEngine(this, modelManager)
    }

    val translationEngine: IndicTransEngine by lazy {
        IndicTransEngine(this, modelManager)
    }

    // ── Repository layer ───────────────────────────────────────────────────

    val translationRepository: TranslationRepository by lazy {
        TranslationRepository(ocrEngine, translationEngine)
    }

    val appPreferences: AppPreferences by lazy {
        AppPreferences(this)
    }

    val settingsRepository: SettingsRepository by lazy {
        SettingsRepository(appPreferences)
    }

    val benchmarkRepository: BenchmarkRepository by lazy {
        BenchmarkRepository(RealBenchmarkRunner(this, modelManager, runtimeManager))
    }

    val calibrationRunner: CalibrationRunner by lazy {
        CalibrationRunner(this, modelManager, runtimeManager)
    }

    // ── Validation layer ───────────────────────────────────────────────────

    val validationManager: ValidationManager by lazy {
        ValidationManager(this, runtimeManager)
    }

    // ── Lifecycle ──────────────────────────────────────────────────────────

    override fun onCreate() {
        super.onCreate()
        // Initialize ORT environment and default backend off the main thread.
        // runtimeManager is lazy — this also forces OrtEnvironment creation and
        // BackendCapabilityChecker.generateReport() to run exactly once at startup.
        appScope.launch(Dispatchers.IO) {
            runtimeManager.initialize(BackendType.CPU)
            // Pre-load translation sessions from on-device cache so the first translate()
            // call has zero session-creation overhead (~235ms pure inference vs 4-5s cold).
            // No-ops on first install when model files haven't been copied yet.
            translationEngine.warmUpSessions()
        }
    }
}
