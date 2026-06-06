package com.example.edge_translation.translation

internal object TextSegmenter {

    // Split at dandas, newlines, and English sentence-ending punctuation followed by whitespace.
    // Negative lookbehind (?<!\d) prevents splitting at decimal points (e.g. "3.14" has no space,
    // but "Rs. 5" would split without it — the lookbehind blocks digit-preceded periods).
    private val SENTENCE_SPLIT = Regex(
        "[।॥]" +
        "|\\r?\\n" +
        "|(?<!\\d)[.!?]\\s+"
    )

    fun split(text: String, isoLangCode: String): List<String> {
        if (text.isBlank()) return listOf(text)

        val pieces = SENTENCE_SPLIT.split(text)
            .map { it.trim() }
            .filter { it.length >= 3 }

        return if (pieces.size <= 1) listOf(text) else pieces
    }
}
