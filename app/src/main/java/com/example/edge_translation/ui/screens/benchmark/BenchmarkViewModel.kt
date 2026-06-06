package com.example.edge_translation.ui.screens.benchmark

import androidx.lifecycle.ViewModel
import androidx.lifecycle.ViewModelProvider
import androidx.lifecycle.viewModelScope
import androidx.lifecycle.viewmodel.initializer
import androidx.lifecycle.viewmodel.viewModelFactory
import com.example.edge_translation.benchmark.CalibrationEntry
import com.example.edge_translation.benchmark.CalibrationMismatch
import com.example.edge_translation.benchmark.CalibrationRunner
import com.example.edge_translation.benchmark.CalibrationSummary
import com.example.edge_translation.data.repository.BenchmarkRepository
import com.example.edge_translation.models.BackendType
import com.example.edge_translation.models.BenchmarkResult
import com.example.edge_translation.utils.CsvExporter
import kotlinx.coroutines.Job
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.launch

// ── Synthetic benchmark state ──────────────────────────────────────────────

data class BenchmarkUiState(
    val isRunning: Boolean = false,
    val selectedBackend: BackendType = BackendType.CPU,
    val results: List<BenchmarkResult> = emptyList(),
    val errorMessage: String? = null
)

// ── Calibration benchmark state ────────────────────────────────────────────

data class CalibrationUiState(
    val isDatasetAvailable: Boolean = false,
    // True while the initial asset-copy is running (first launch after install / clear-data)
    val isPreparingDataset: Boolean = true,
    val isRunning: Boolean = false,
    val completedImages: Int = 0,
    val totalImages: Int = 0,
    val currentLabel: String = "",
    val entries: List<CalibrationEntry> = emptyList(),
    val mismatches: List<CalibrationMismatch> = emptyList(),
    val cpuSummary: CalibrationSummary? = null,
    val nnapiSummary: CalibrationSummary? = null,
    val errorMessage: String? = null
) {
    val progressFraction: Float
        get() = if (totalImages > 0) completedImages.toFloat() / totalImages else 0f
    val hasResults: Boolean get() = entries.isNotEmpty()
    val errorEntries: List<CalibrationEntry> get() = entries.filter { !it.isSuccess }
    val successEntries: List<CalibrationEntry> get() = entries.filter { it.isSuccess }
}

// ── ViewModel ──────────────────────────────────────────────────────────────

class BenchmarkViewModel(
    private val repository: BenchmarkRepository,
    private val calibrationRunner: CalibrationRunner
) : ViewModel() {

    private val _benchState = MutableStateFlow(BenchmarkUiState())
    val benchState: StateFlow<BenchmarkUiState> = _benchState.asStateFlow()

    private val _calState = MutableStateFlow(CalibrationUiState())
    val calState: StateFlow<CalibrationUiState> = _calState.asStateFlow()

    private var calibrationJob: Job? = null

    init {
        prepareDataset()
    }

    /** Copies bundled calibration images from APK assets if not already on device (background). */
    fun prepareDataset() {
        viewModelScope.launch {
            _calState.update { it.copy(isPreparingDataset = true) }
            val ready = calibrationRunner.ensureDatasetAvailable()
            _calState.update { it.copy(isDatasetAvailable = ready, isPreparingDataset = false) }
        }
    }

    @Deprecated("Use prepareDataset()", ReplaceWith("prepareDataset()"))
    fun checkDataset() = prepareDataset()

    // ── Synthetic benchmark ────────────────────────────────────────────────

    fun onBackendSelected(backend: BackendType) {
        _benchState.update { it.copy(selectedBackend = backend) }
    }

    fun onRunBenchmark() {
        val state = _benchState.value
        _benchState.update { it.copy(isRunning = true, errorMessage = null) }
        viewModelScope.launch {
            runCatching {
                val result = repository.runBenchmark(state.selectedBackend)
                _benchState.update { it.copy(isRunning = false, results = it.results + result) }
            }.onFailure { e ->
                _benchState.update {
                    it.copy(isRunning = false, errorMessage = e.message ?: "Benchmark failed")
                }
            }
        }
    }

    fun onClearBenchResults() {
        repository.clearResults()
        _benchState.update { it.copy(results = emptyList()) }
    }

    fun exportCsv(): String  = CsvExporter.exportCsv(_benchState.value.results)
    fun exportJson(): String = CsvExporter.exportJson(_benchState.value.results)

    // ── Calibration benchmark ──────────────────────────────────────────────

    fun onRunCalibration() {
        val total = calibrationRunner.collectTasks().size.let { t ->
            if (t > 0) t * 2 else 75 * 2   // estimate before dataset is copied
        }
        val stats = if (calibrationRunner.isDatasetAvailable) calibrationRunner.datasetStats()
                    else "75 images (bundled)"

        _calState.update {
            it.copy(
                isRunning      = true,
                errorMessage   = null,
                completedImages = 0,
                totalImages    = total,
                currentLabel   = "Starting… ($stats)",
                entries        = emptyList(),
                mismatches     = emptyList(),
                cpuSummary     = null,
                nnapiSummary   = null
            )
        }

        calibrationJob = viewModelScope.launch {
            runCatching {
                val results = calibrationRunner.runCalibration(
                    backends   = listOf(BackendType.CPU, BackendType.NNAPI),
                    onProgress = { done, tot, label ->
                        _calState.update {
                            it.copy(completedImages = done, totalImages = tot, currentLabel = label)
                        }
                    }
                )

                val mismatches = calibrationRunner.compareBackends(
                    results   = results,
                    backendA  = BackendType.CPU.label,
                    backendB  = BackendType.NNAPI.label
                )

                val cpuSummary   = calibrationRunner.summarise(results, BackendType.CPU.label)
                val nnapiSummary = calibrationRunner.summarise(results, BackendType.NNAPI.label)

                _calState.update {
                    it.copy(
                        isRunning        = false,
                        completedImages  = results.size,
                        totalImages      = results.size,
                        currentLabel     = "Done",
                        entries          = results,
                        mismatches       = mismatches,
                        cpuSummary       = cpuSummary,
                        nnapiSummary     = nnapiSummary
                    )
                }
            }.onFailure { e ->
                _calState.update {
                    it.copy(isRunning = false, errorMessage = e.message ?: "Calibration failed")
                }
            }
        }
    }

    fun onCancelCalibration() {
        calibrationJob?.cancel()
        _calState.update { it.copy(isRunning = false, currentLabel = "Cancelled") }
    }

    fun onClearCalibration() {
        calibrationJob?.cancel()
        _calState.update { CalibrationUiState(isDatasetAvailable = calibrationRunner.isDatasetAvailable) }
    }

    fun exportCalibrationCsv(): String = CsvExporter.exportCalibrationCsv(_calState.value.entries)
    fun exportMismatchCsv(): String    = CsvExporter.exportMismatchCsv(_calState.value.mismatches)

    companion object {
        fun factory(
            repository: BenchmarkRepository,
            calibrationRunner: CalibrationRunner
        ): ViewModelProvider.Factory = viewModelFactory {
            initializer { BenchmarkViewModel(repository, calibrationRunner) }
        }
    }
}
