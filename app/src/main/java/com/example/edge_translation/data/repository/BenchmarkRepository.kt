package com.example.edge_translation.data.repository

import com.example.edge_translation.benchmark.BenchmarkRunner
import com.example.edge_translation.models.BackendType
import com.example.edge_translation.models.BenchmarkResult
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.asStateFlow

class BenchmarkRepository(private val runner: BenchmarkRunner) {

    private val _results = MutableStateFlow<List<BenchmarkResult>>(emptyList())
    val results: Flow<List<BenchmarkResult>> = _results.asStateFlow()

    suspend fun runBenchmark(backend: BackendType): BenchmarkResult {
        val result = runner.run(backend)
        _results.value = _results.value + result
        return result
    }

    fun clearResults() {
        _results.value = emptyList()
    }
}
