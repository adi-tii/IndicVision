package com.example.edge_translation.navigation

import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.BugReport
import androidx.compose.material.icons.filled.Settings
import androidx.compose.material.icons.filled.Speed
import androidx.compose.material.icons.filled.Translate
import androidx.compose.ui.graphics.vector.ImageVector

sealed class Screen(
    val route: String,
    val label: String,
    val icon: ImageVector
) {
    data object Translate  : Screen("translate",  "Translate",   Icons.Default.Translate)
    data object Benchmark  : Screen("benchmark",  "Benchmark",   Icons.Default.Speed)
    data object Settings   : Screen("settings",   "Settings",    Icons.Default.Settings)
    /** Startup diagnostics route — not shown in bottom nav. */
    data object Validation : Screen("validation", "Diagnostics", Icons.Default.BugReport)

    companion object {
        val bottomNavItems = listOf(Translate, Benchmark, Settings)
    }
}
