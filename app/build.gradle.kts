plugins {
    alias(libs.plugins.android.application)
    // NOTE: 'kotlin.android' is NOT applied here — AGP 9.0+ has built-in Kotlin support.
    // Applying kotlin.android separately causes "extension already registered" errors.
    // See https://issuetracker.google.com/438678642
    alias(libs.plugins.kotlin.compose)
    alias(libs.plugins.kotlin.serialization)
}

android {
    namespace = "com.example.edge_translation"
    compileSdk = 36

    defaultConfig {
        applicationId = "com.example.edge_translation"
        minSdk = 29
        targetSdk = 36
        versionCode = 1
        versionName = "1.0"
        testInstrumentationRunner = "androidx.test.runner.AndroidJUnitRunner"

        // Strip unused ABIs to keep APK size manageable.
        // ORT AAR ships arm64-v8a, armeabi-v7a, x86, x86_64 (~18MB each).
        ndk {
            abiFilters += listOf("arm64-v8a", "armeabi-v7a")
        }
    }

    buildTypes {
        release {
            isMinifyEnabled = true   // R8 dead-code elimination + bytecode optimization
            proguardFiles(
                getDefaultProguardFile("proguard-android-optimize.txt"),
                "proguard-rules.pro"
            )
        }
    }
    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_11
        targetCompatibility = JavaVersion.VERSION_11
    }
    // kotlinOptions removed in AGP 9.0 — jvmTarget is now set via the top-level kotlin block below.
    buildFeatures {
        compose = true
        buildConfig = true
    }
    // Prevent AAPT from compressing large binary assets.
    // Compressed .onnx files cannot be opened via AssetManager.openFd() (used for size probing),
    // and the compression brings no benefit for already-compressed binary protobuf data.
    androidResources {
        noCompress += listOf("onnx", "SRC", "TGT", "tflite")
    }

    packaging {
        resources {
            excludes += "/META-INF/{AL2.0,LGPL2.1}"
        }
        // ORT native libs must NOT be compressed — Android requires uncompressed .so
        // for direct mmap loading. Set this if you hit "Failed to dlopen" at runtime.
        // jniLibs { useLegacyPackaging = true }
    }
}

// AGP 9.0+ Kotlin JVM target configuration (replaces kotlinOptions block).
kotlin {
    jvmToolchain(11)
}

dependencies {
    implementation(libs.androidx.core.ktx)
    implementation(libs.androidx.lifecycle.runtime.ktx)
    implementation(libs.androidx.lifecycle.viewmodel.compose)
    implementation(libs.androidx.activity.compose)
    implementation(platform(libs.androidx.compose.bom))
    implementation(libs.androidx.compose.ui)
    implementation(libs.androidx.compose.ui.graphics)
    implementation(libs.androidx.compose.ui.tooling.preview)
    implementation(libs.androidx.compose.material3)
    implementation(libs.androidx.compose.material.icons.extended)
    implementation(libs.androidx.navigation.compose)
    implementation(libs.androidx.datastore.preferences)
    implementation(libs.kotlinx.coroutines.android)
    implementation(libs.kotlinx.serialization.json)

    // ONNX Runtime Android — includes CPU, NNAPI, and XNNPACK execution providers.
    // Use 'onnxruntime-android' (full) not 'onnxruntime-mobile' (stripped),
    // as mobile variant may omit NNAPI and XNNPACK EPs.
    implementation(libs.onnxruntime.android)

    testImplementation(libs.junit)
    androidTestImplementation(libs.androidx.junit)
    androidTestImplementation(libs.androidx.espresso.core)
    androidTestImplementation(platform(libs.androidx.compose.bom))
    androidTestImplementation(libs.androidx.compose.ui.test.junit4)
    debugImplementation(libs.androidx.compose.ui.tooling)
    debugImplementation(libs.androidx.compose.ui.test.manifest)
}
