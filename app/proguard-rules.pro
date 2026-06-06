# ── ONNX Runtime ─────────────────────────────────────────────────────────────
# ORT's JNI bridge resolves classes by name at runtime; shrinking removes them
# unless explicitly kept.
-keep class ai.onnxruntime.** { *; }
-dontwarn ai.onnxruntime.**

# ── Kotlinx Serialization ─────────────────────────────────────────────────────
# Required for BenchmarkResult @Serializable and CsvExporter.exportJson().
-keepattributes *Annotation*, InnerClasses
-dontnote kotlinx.serialization.AnnotationsKt
-keepclassmembers class kotlinx.serialization.json.** {
    *** Companion;
}
-keepclasseswithmembers class **$$serializer {
    *;
}
-keep @kotlinx.serialization.Serializable class * { *; }

# ── Edge Translation models ───────────────────────────────────────────────────
# Keep data classes used in serialization and JSON export.
-keep class com.example.edge_translation.models.BenchmarkResult { *; }

# ── Android DataStore ─────────────────────────────────────────────────────────
-keep class androidx.datastore.** { *; }

# ── General Android/Kotlin ────────────────────────────────────────────────────
# Preserve source file and line numbers for readable crash reports.
-keepattributes SourceFile,LineNumberTable
-renamesourcefileattribute SourceFile
