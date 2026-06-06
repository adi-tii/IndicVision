package com.example.edge_translation.benchmark

import android.content.Context
import android.util.Log
import kotlinx.serialization.Serializable
import kotlinx.serialization.json.Json
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.jsonObject
import kotlinx.serialization.json.jsonPrimitive
import kotlin.math.exp
import kotlin.math.ln
import kotlin.math.min

// ─────────────────────────────────────────────────────────────────────────────
// Ground truth data
// ─────────────────────────────────────────────────────────────────────────────

data class GroundTruthEntry(
    val ocrText: String,        // reference source-language text (for CER / WER)
    val translation: String     // reference English translation   (for BLEU / chrF)
)

object GroundTruthLoader {
    private var cache: Map<String, GroundTruthEntry>? = null

    // Key format: "LangFolder/filename"  e.g. "Hindi/hello_hin.png"
    fun load(context: Context): Map<String, GroundTruthEntry> {
        cache?.let { return it }
        return try {
            val raw = context.assets.open("calibration_ground_truth.json")
                .bufferedReader().readText()
            val root = Json.parseToJsonElement(raw).jsonObject
            val map = buildMap<String, GroundTruthEntry> {
                for ((key, value) in root) {
                    val obj = value.jsonObject
                    put(
                        key,
                        GroundTruthEntry(
                            ocrText     = obj["ocrText"]?.jsonPrimitive?.content     ?: "",
                            translation = obj["translation"]?.jsonPrimitive?.content ?: ""
                        )
                    )
                }
            }
            cache = map
            Log.i("GroundTruthLoader", "Loaded ${map.size} ground-truth entries")
            map
        } catch (e: Exception) {
            Log.w("GroundTruthLoader", "Could not load calibration_ground_truth.json: ${e.message}")
            emptyMap()
        }
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// CER  — character error rate
// ─────────────────────────────────────────────────────────────────────────────

fun computeCer(hypothesis: String, reference: String): Double {
    if (reference.isEmpty()) return if (hypothesis.isEmpty()) 0.0 else 1.0
    val h = hypothesis.toList()
    val r = reference.toList()
    return levenshtein(h, r).toDouble() / r.size
}

// ─────────────────────────────────────────────────────────────────────────────
// WER  — word error rate
// ─────────────────────────────────────────────────────────────────────────────

fun computeWer(hypothesis: String, reference: String): Double {
    val h = hypothesis.trim().split("\\s+".toRegex()).filter { it.isNotBlank() }
    val r = reference.trim().split("\\s+".toRegex()).filter { it.isNotBlank() }
    if (r.isEmpty()) return if (h.isEmpty()) 0.0 else 1.0
    return levenshtein(h, r).toDouble() / r.size
}

// ─────────────────────────────────────────────────────────────────────────────
// Sentence BLEU  — 1–4 gram precision with brevity penalty + add-1 smoothing
// ─────────────────────────────────────────────────────────────────────────────

fun computeSentenceBleu(hypothesis: String, reference: String, maxN: Int = 4): Double {
    val hypTokens = hypothesis.trim().lowercase().split("\\s+".toRegex()).filter { it.isNotBlank() }
    val refTokens = reference.trim().lowercase().split("\\s+".toRegex()).filter { it.isNotBlank() }
    if (hypTokens.isEmpty() || refTokens.isEmpty()) return 0.0

    var logSum = 0.0
    for (n in 1..maxN) {
        val hypNgrams = ngrams(hypTokens, n)
        val refNgrams = ngramCounts(refTokens, n)
        if (hypNgrams.isEmpty()) { logSum += ln(1.0 / (n + 1)); continue }

        var matches = 0
        for (gram in hypNgrams) {
            val refCount = refNgrams.getOrDefault(gram, 0)
            if (refCount > 0) matches++
        }
        // add-1 smoothing to avoid log(0)
        val precision = (matches + 1).toDouble() / (hypNgrams.size + 1)
        logSum += ln(precision)
    }

    val bp = if (hypTokens.size >= refTokens.size) 1.0
             else exp(1.0 - refTokens.size.toDouble() / hypTokens.size)
    return bp * exp(logSum / maxN)
}

// ─────────────────────────────────────────────────────────────────────────────
// chrF  — character n-gram F-score  (beta=2 → recall-weighted, standard chrF2)
// ─────────────────────────────────────────────────────────────────────────────

fun computeChrf(hypothesis: String, reference: String, n: Int = 6, beta: Double = 2.0): Double {
    if (hypothesis.isBlank() || reference.isBlank()) return 0.0
    val hyp = hypothesis.lowercase()
    val ref = reference.lowercase()
    var precSum = 0.0
    var recSum  = 0.0
    var validN  = 0

    for (k in 1..n) {
        val hypGrams = ngramCounts(hyp.toList(), k)
        val refGrams = ngramCounts(ref.toList(), k)
        if (hypGrams.isEmpty() || refGrams.isEmpty()) continue

        var matches = 0
        for ((gram, cnt) in hypGrams) {
            matches += min(cnt, refGrams.getOrDefault(gram, 0))
        }
        precSum += matches.toDouble() / hypGrams.values.sum()
        recSum  += matches.toDouble() / refGrams.values.sum()
        validN++
    }
    if (validN == 0) return 0.0

    val prec = precSum / validN
    val rec  = recSum  / validN
    if (prec + rec == 0.0) return 0.0
    val b2 = beta * beta
    return (1 + b2) * prec * rec / (b2 * prec + rec)
}

// ─────────────────────────────────────────────────────────────────────────────
// Internal helpers
// ─────────────────────────────────────────────────────────────────────────────

private fun <T> levenshtein(h: List<T>, r: List<T>): Int {
    val m = h.size; val n = r.size
    val dp = Array(m + 1) { IntArray(n + 1) }
    for (i in 0..m) dp[i][0] = i
    for (j in 0..n) dp[0][j] = j
    for (i in 1..m) for (j in 1..n) {
        dp[i][j] = if (h[i - 1] == r[j - 1]) dp[i - 1][j - 1]
                   else 1 + minOf(dp[i - 1][j], dp[i][j - 1], dp[i - 1][j - 1])
    }
    return dp[m][n]
}

private fun ngrams(tokens: List<String>, n: Int): List<List<String>> =
    (0..tokens.size - n).map { tokens.subList(it, it + n) }

private fun <T> ngramCounts(seq: List<T>, n: Int): Map<List<T>, Int> {
    val counts = mutableMapOf<List<T>, Int>()
    for (i in 0..seq.size - n) {
        val gram = seq.subList(i, i + n)
        counts[gram] = (counts[gram] ?: 0) + 1
    }
    return counts
}
