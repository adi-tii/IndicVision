package com.example.edge_translation.translation

import android.icu.text.Transliterator
import android.util.Log
import java.text.Normalizer

/**
 * Reimplements the mandatory steps from IndicTransToolkit's IndicProcessor for Android.
 *
 * Pipeline (per TRANSLATION_SETUP.md Section 8):
 *   1. Punctuation normalization
 *   2. Numeral normalization (Indic digits → ASCII)
 *   3. Transliteration to Devanagari via Android ICU4J (required for all 5 target languages)
 *   4. Language tag prepending ("{src_flores} {tgt_flores} text")
 *
 * Step 4 is handled in [IndicTransTokenizer.buildTaggedText] rather than here so the
 * preprocessor output stays tag-free for easier inspection.
 *
 * ICU4J [Transliterator] is available on Android API 24+ (minSdk = 29).
 * Validation requirement (TRANSLATION_SETUP.md Section 15): compare ICU4J output against
 * Python IndicProcessor on ≥50 samples per language before production deployment.
 */
internal class IndicPreprocessor {

    private val tag = "IndicPreprocessor"

    // ICU4J transliterators, lazily created to avoid startup cost on first access.
    // Hindi and Marathi are already Devanagari — only NFC normalization is applied.
    private val transliteratorIds = mapOf(
        "bn" to "Bengali-Devanagari",
        "kn" to "Kannada-Devanagari",
        "ta" to "Tamil-Devanagari"
    )

    private val transliterators: MutableMap<String, Transliterator> = mutableMapOf()

    // ── Public API ─────────────────────────────────────────────────────────

    /**
     * Normalizes [text] for the given [isoLangCode] (e.g. "hi", "bn").
     * Returns the preprocessed text ready for SentencePiece encoding.
     * The FLORES tag is NOT added here — call [IndicTransTokenizer.encode] which handles it.
     */
    fun preprocess(text: String, isoLangCode: String): String {
        var s = text
        // NFC normalization first: ensures Devanagari composed forms (e.g. "का" as one code
        // point) match what the SPM model was trained on. OCR engines sometimes output
        // decomposed forms that cause tokenizer misses even for correctly recognized text.
        s = Normalizer.normalize(s, Normalizer.Form.NFC)
        s = normalizePunctuation(s)
        s = normalizeNumerals(s)
        s = transliterate(s, isoLangCode)
        return s.trim()
    }

    // ── Punctuation normalization ──────────────────────────────────────────

    private fun normalizePunctuation(text: String): String {
        var s = text
        s = s.replace('\r', ' ')
        // Curly / fancy quotes → straight
        s = s.replace('‘', '\'').replace('’', '\'')
            .replace('‚', '\'').replace('`', '\'')
        s = s.replace('“', '"').replace('”', '"')
            .replace('„', '"').replace('«', '"').replace('»', '"')
        // Em/en dash → hyphen-minus
        s = s.replace('–', '-').replace('—', '-')
        // Ellipsis
        s = s.replace("…", "...")
        // Non-breaking space → regular space
        s = s.replace(' ', ' ')
        // Collapse runs of spaces
        s = s.replace(Regex("[ \\t]{2,}"), " ")
        return s
    }

    // ── Numeral normalization ──────────────────────────────────────────────

    private val numeralTable: Map<Char, Char> by lazy { buildNumeralTable() }

    private fun normalizeNumerals(text: String): String =
        text.map { ch -> numeralTable[ch] ?: ch }.joinToString("")

    private fun buildNumeralTable(): Map<Char, Char> {
        val table = mutableMapOf<Char, Char>()
        // Each script's zero codepoint; add offsets 0-9
        val zeros = intArrayOf(
            0x09E6, // Bengali
            0x0966, // Devanagari
            0x0AE6, // Gujarati
            0x0CE6, // Kannada
            0x0BE6, // Tamil
            0x0A66, // Gurmukhi
            0x0B66, // Oriya
            0x0C66, // Telugu
            0x0D66, // Malayalam
            0x0660, // Arabic-Indic
            0x06F0, // Extended Arabic-Indic (Urdu)
            0x1C50, // Ol Chiki (Santali)
        )
        zeros.forEach { zero ->
            for (d in 0..9) table[(zero + d).toChar()] = ('0' + d)
        }
        return table
    }

    // ── Transliteration ────────────────────────────────────────────────────

    private fun transliterate(text: String, isoLangCode: String): String {
        val icuId = transliteratorIds[isoLangCode]
            ?: return text  // hi, mr: already Devanagari, no-op

        val t = transliterators.getOrPut(isoLangCode) {
            try {
                Transliterator.getInstance(icuId)
            } catch (e: Exception) {
                Log.e(tag, "ICU4J transliterator '$icuId' unavailable: ${e.message}")
                return text
            }
        }

        return try {
            t.transliterate(text)
        } catch (e: Exception) {
            Log.e(tag, "Transliteration failed for lang=$isoLangCode: ${e.message}")
            text
        }
    }
}
