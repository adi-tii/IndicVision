plugins {
    alias(libs.plugins.android.application) apply false
    // kotlin.android is NOT declared here — AGP 9.0+ provides built-in Kotlin support.
    alias(libs.plugins.kotlin.compose) apply false
    alias(libs.plugins.kotlin.serialization) apply false
}
