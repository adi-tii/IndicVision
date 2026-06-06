package com.example.edge_translation.navigation

import androidx.compose.runtime.Composable
import androidx.compose.ui.Modifier
import androidx.navigation.NavGraph.Companion.findStartDestination
import androidx.navigation.NavHostController
import androidx.navigation.compose.NavHost
import androidx.navigation.compose.composable
import com.example.edge_translation.ui.screens.benchmark.BenchmarkScreen
import com.example.edge_translation.ui.screens.settings.SettingsScreen
import com.example.edge_translation.ui.screens.translate.TranslateScreen
import com.example.edge_translation.ui.screens.validation.ValidationScreen

@Composable
fun AppNavGraph(
    navController: NavHostController,
    modifier: Modifier = Modifier
) {
    NavHost(
        navController    = navController,
        // Validation is the start destination during development so the developer
        // sees a pre-flight asset check on every launch.  Once all assets are
        // bundled and the pipeline passes end-to-end, change this to
        // Screen.Translate.route.
        startDestination = Screen.Validation.route,
        modifier         = modifier
    ) {
        composable(Screen.Validation.route) {
            ValidationScreen(
                onContinue = {
                    navController.navigate(Screen.Translate.route) {
                        // Remove Validation from the back stack so Back exits the app.
                        popUpTo(Screen.Validation.route) { inclusive = true }
                    }
                }
            )
        }

        composable(Screen.Translate.route)  { TranslateScreen() }
        composable(Screen.Benchmark.route)  { BenchmarkScreen() }
        composable(Screen.Settings.route)   {
            SettingsScreen(
                onNavigateDiagnostics = {
                    navController.navigate(Screen.Validation.route)
                }
            )
        }
    }
}

fun NavHostController.navigateSingleTop(route: String) {
    navigate(route) {
        popUpTo(graph.findStartDestination().id) { saveState = true }
        launchSingleTop = true
        restoreState    = true
    }
}
