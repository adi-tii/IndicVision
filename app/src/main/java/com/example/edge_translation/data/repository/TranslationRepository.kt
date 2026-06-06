package com.example.edge_translation.data.repository

import android.graphics.Bitmap
import com.example.edge_translation.models.BackendType
import com.example.edge_translation.models.OcrResult
import com.example.edge_translation.models.TranslationResult
import com.example.edge_translation.ocr.OcrEngine
import com.example.edge_translation.translation.TranslationEngine

class TranslationRepository(
    private val ocrEngine: OcrEngine,
    private val translationEngine: TranslationEngine
) {

    suspend fun processImage(
        bitmap: Bitmap,
        sourceLanguage: String,
        targetLanguage: String,
        backend: BackendType
    ): Pair<OcrResult, TranslationResult> {
        val ocrResult = ocrEngine.extractText(bitmap, sourceLanguage)
        val translationResult = translationEngine.translate(
            text = ocrResult.detectedText,
            sourceLanguage = sourceLanguage,
            targetLanguage = targetLanguage
        )
        return Pair(ocrResult, translationResult)
    }

    suspend fun translateText(
        text: String,
        sourceLanguage: String,
        targetLanguage: String
    ): TranslationResult = translationEngine.translate(text, sourceLanguage, targetLanguage)
}
