# Edge Translation — Project Report
**Course:** Embedded Intelligent Systems (EIS)  
**Project Title:** Offline Edge-Based Multilingual Image Translation System for Android  
**Date:** June 2026  
**Status:** Complete — APK built, all models present, pipeline operational

---

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [High-Level Architecture](#2-high-level-architecture)
3. [End-to-End Data Flow](#3-end-to-end-data-flow)
4. [OCR Pipeline — Deep Dive](#4-ocr-pipeline--deep-dive)
   - 4.1 CRAFT Text Detection
   - 4.2 Character Box Merging
   - 4.3 Text Recognition (EasyOCR)
   - 4.4 CTC Decoding
5. [Translation Pipeline — Deep Dive](#5-translation-pipeline--deep-dive)
   - 5.1 Preprocessing
   - 5.2 SentencePiece Tokenisation
   - 5.3 Encoder Inference
   - 5.4 Decoder Inference
   - 5.5 Text Segmentation
6. [Model Inventory & Tensor Specifications](#6-model-inventory--tensor-specifications)
7. [ONNX Runtime & Hardware Acceleration](#7-onnx-runtime--hardware-acceleration)
   - 7.1 Why ONNX
   - 7.2 INT8 Quantisation
   - 7.3 Execution Providers
   - 7.4 NNAPI Analysis
   - 7.5 Model Loading Strategy
8. [Android App Architecture](#8-android-app-architecture)
   - 8.1 MVVM Pattern
   - 8.2 Dependency Injection
   - 8.3 Navigation
   - 8.4 Async Architecture
   - 8.5 All Source Files (50 Kotlin files)
9. [Build Configuration & Dependencies](#9-build-configuration--dependencies)
10. [Asset Structure](#10-asset-structure)
11. [Performance & Optimisations](#11-performance--optimisations)
    - 11.1 Benchmarking Infrastructure
    - 11.2 Bugs Fixed
    - 11.3 Optimisations Applied
    - 11.4 Known Bottlenecks
12. [Deployment & Runtime Workflow](#12-deployment--runtime-workflow)
13. [Startup Validation Screen](#13-startup-validation-screen)
14. [Error Handling & Quality Gates](#14-error-handling--quality-gates)
15. [Limitations & Future Work](#15-limitations--future-work)
16. [EIS Concept Mapping](#16-eis-concept-mapping)
17. [Viva Q&A — Full Preparation](#17-viva-qa--full-preparation)

---

## 1. Project Overview

### What This Project Does

**Edge Translation** is a fully offline Android application that translates text in images from five Indian languages — **Hindi, Marathi, Bengali, Kannada, Tamil** — into **English**. The entire inference pipeline runs on the mobile device with zero cloud dependency or internet connection.

### Core Pipeline (one-line summary)

```
Camera/Gallery Image → CRAFT OCR Detection → EasyOCR Recognition → IndicTrans2 Translation → English Output
```

### Objectives

| Objective | How It Is Met |
|---|---|
| Offline operation | All 8 ONNX models (~640 MB total) bundled in APK; no network calls during inference |
| Multi-language support | 5 Indic languages via language-specific OCR recognisers + shared IndicTrans2 model |
| Edge AI inference | INT8-quantised ONNX models via ONNX Runtime Android 1.20.0 on CPU + NNAPI |
| Real-time benchmarking | Built-in 6-stage latency tracking with CSV/JSON export for academic analysis |
| Embedded systems focus | Demonstrates quantisation, hardware acceleration, memory-mapped loading, thread management |

### Supported Languages

| ISO Code | Language | Script | OCR Model | Charset File | Transliteration |
|---|---|---|---|---|---|
| `hi` | Hindi | Devanagari | `recognizer_hi_int8.onnx` | `charset_devanagari.txt` | None (native) |
| `mr` | Marathi | Devanagari | `recognizer_mr_int8.onnx` | `charset_devanagari.txt` | None (native) |
| `bn` | Bengali | Bengali | `recognizer_bn_int8.onnx` | `charset_bengali.txt` | ICU4J `Bengali-Devanagari` |
| `kn` | Kannada | Kannada | `recognizer_kn_int8.onnx` | `charset_kannada.txt` | ICU4J `Kannada-Devanagari` |
| `ta` | Tamil | Tamil | `recognizer_ta_int8.onnx` | `charset_tamil.txt` | ICU4J `Tamil-Devanagari` |

---

## 2. High-Level Architecture

```
┌────────────────────────────────────────────────────────────────┐
│                      Android Application                       │
│                                                                │
│  ┌────────────────────────────────────────────────────────┐   │
│  │ UI Layer — Jetpack Compose + Material 3                │   │
│  │  TranslateScreen | BenchmarkScreen | SettingsScreen    │   │
│  │  ValidationScreen                                      │   │
│  └───────────────────────┬────────────────────────────────┘   │
│                          │                                     │
│  ┌────────────────────────▼───────────────────────────────┐   │
│  │ ViewModel Layer                                        │   │
│  │  TranslateVM | BenchmarkVM | SettingsVM | ValidationVM │   │
│  └───────────────────────┬────────────────────────────────┘   │
│                          │                                     │
│  ┌────────────────────────▼───────────────────────────────┐   │
│  │ Repository Layer                                       │   │
│  │  TranslationRepository | BenchmarkRepository          │   │
│  │  SettingsRepository | AppPreferences (DataStore)       │   │
│  └───────────────────────┬────────────────────────────────┘   │
│                          │                                     │
│  ┌────────────────────────▼───────────────────────────────┐   │
│  │ Engine Layer                                           │   │
│  │  ┌──────────────────┐   ┌──────────────────────────┐  │   │
│  │  │ EasyOcrEngine    │   │ IndicTransEngine         │  │   │
│  │  │ ├ CraftDetector  │   │ ├ IndicPreprocessor      │  │   │
│  │  │ └ TextRecognizer │   │ ├ SentencePieceProcessor │  │   │
│  │  └──────────────────┘   │ ├ IndicTransTokenizer    │  │   │
│  │                         │ ├ IndicTransEncoder      │  │   │
│  │                         │ ├ IndicTransDecoder      │  │   │
│  │                         │ └ DecoderModelLoader     │  │   │
│  │                         └──────────────────────────┘  │   │
│  └───────────────────────┬────────────────────────────────┘   │
│                          │                                     │
│  ┌────────────────────────▼───────────────────────────────┐   │
│  │ Runtime Layer                                          │   │
│  │  OrtEnvironmentManager → OrtSessionFactory            │   │
│  │  → OrtRuntimeManager → SessionOptionsBuilder          │   │
│  │  BackendCapabilityChecker                              │   │
│  └───────────────────────┬────────────────────────────────┘   │
│                          │                                     │
│  ┌────────────────────────▼───────────────────────────────┐   │
│  │ Model Layer                                            │   │
│  │  ModelRegistry → AssetResolver → ModelManager         │   │
│  └────────────────────────────────────────────────────────┘   │
│                                                                │
│  ┌────────────────────────────────────────────────────────┐   │
│  │  ONNX Runtime Android 1.20.0  (CPU EP + NNAPI EP)     │   │
│  └────────────────────────────────────────────────────────┘   │
└────────────────────────────────────────────────────────────────┘
```

---

## 3. End-to-End Data Flow

```
User captures or selects an image
  │
  ▼
TranslateViewModel.onTranslate()
  │  launches coroutine on Dispatchers.IO
  ▼
TranslationRepository.processImage(bitmap, languageCode, "en", backend)
  │
  ├──► EasyOcrEngine.extractText(bitmap, languageCode)
  │       │
  │       ├─ CraftDetector.detect(bitmap, session)          [Stage: OCR_DETECTOR]
  │       │     Resize ≤1280px → ImageNet normalize → (1,3,H,W) tensor
  │       │     → detector_int8.onnx → heatmap (1, H/2, W/2, 2)
  │       │     → BFS flood-fill → component filtering → NMS
  │       │     → List<DetectedRegion> in original image coordinates
  │       │
  │       ├─ mergeToLines(regions)
  │       │     Group character-level boxes → word-level bounding boxes
  │       │
  │       └─ For each merged region:
  │             TextRecognizer.recognize(crop, session)      [Stage: OCR_RECOGNIZER]
  │               crop → grayscale → contrast adjust
  │               → resize to height=64 → normalize [-1,1]
  │               → (1,1,64,W) tensor → recognizer_XX_int8.onnx
  │               → (T,1,num_classes) CTC logits → greedy decode → (text, confidence)
  │
  │       Return: OcrResult(detectedText, confidence, timeMs, boundingBoxes)
  │
  └──► TranslationEngine.translate(ocrText, languageCode, "en")
          │
          ├─ IndicPreprocessor.preprocess(text, langCode)    [Stage: PREPROCESS]
          │     NFC normalize → punctuation norm → numeral norm → ICU4J transliterate
          │
          ├─ TextSegmenter.split(processedText, langCode)
          │     Split at dandas (।), newlines, sentence punctuation
          │
          ├─ IndicTransTokenizer.encode(segment, flores_src, "eng_Latn")
          │     Viterbi SPM segment over model.SRC → dict.SRC.json ID lookup
          │     Output: [BOS=0, src_lang_id, tgt_lang_id, token_ids…, EOS=2]
          │
          ├─ IndicTransEncoder.encode(session, inputIds, mask) [Stage: ENCODER]
          │     (1,S) int64 → encoder_int8.onnx → (1,S,512) float32
          │
          ├─ IndicTransDecoder.decode(session, encoderOutput…) [Stage: DECODER]
          │     Greedy autoregressive: start [2], argmax, stop at EOS or maxTokens
          │     N-gram repetition guard: stop if period 1-4 repeats > 5 times
          │
          └─ IndicTransTokenizer.decode(outputIds)             [Stage: POSTPROCESS]
                dict.TGT.json inverse lookup → replace ▁ with space → English text
```

---

## 4. OCR Pipeline — Deep Dive

### 4.1 CRAFT Text Detection

**Source model:** EasyOCR's CRAFT (Character Region Awareness for Text Detection)  
**Architecture:** VGG-16 backbone → multi-scale feature fusion → per-pixel text score prediction  
**ONNX file:** `detector_int8.onnx` (~20 MB)  
**Implementation:** `CraftDetector.kt`

#### Preprocessing Steps

| Step | Detail |
|---|---|
| Resize | Scale image so no dimension exceeds 1280px. Pad to multiples of 32 (VGG requirement). |
| Normalise | ImageNet: mean `[0.485, 0.456, 0.406]`, std `[0.229, 0.224, 0.225]`. Formula: `(pixel/255 − mean) / std` |
| Layout | CHW (channel-height-width) format, float32 |

```
Input tensor: (1, 3, H, W) float32   H, W = multiples of 32, max 1280
```

#### Post-Processing Steps

1. **Score map extraction:** Output tensor is `(1, H/2, W/2, 2)` or `(1, 2, H/2, W/2)`. Channel 0 = text score, Channel 1 = link score. Layout (NHWC vs NCHW) is auto-detected at runtime by inspecting tensor shape dimensions.
2. **BFS flood-fill:** Flood-fill at `LOW_TEXT = 0.4` threshold to find connected text regions.
3. **Component filtering:** Reject components where `max_score < TEXT_THRESHOLD = 0.7` or `area < MIN_COMPONENT_AREA = 10`.
4. **Dilation padding:** EasyOCR's `niter` algorithm for padding based on component dimensions.
5. **Greedy NMS:** Sort by detection score (descending), suppress boxes with IoU > 0.5.
6. **Coordinate scaling:** Heatmap coordinates × 2 (heatmap is half resolution) × scale_factor → original image coordinates.

**Bug Fixed (audit):** NMS was sorting by bounding box area instead of CRAFT confidence score. Weak large detections were suppressing strong small ones.

**BFS encoding trick:** Coordinates encoded as `row * heatmapWidth + col` (single integer) for `ArrayDeque`, avoiding object allocation for thousands of pixels.

---

### 4.2 Character Box Merging

**Implementation:** `OcrEngine.kt` — `mergeToLines()`

CRAFT operates at character level and produces many small boxes per word. Without merging, single-character crops (~10-20px wide) are sent to the recogniser model, which expects full words and outputs garbage.

**Algorithm:**
1. Compute average box height; line threshold = `0.6 × avgHeight`.
2. Group boxes by vertical centre proximity (within threshold = same line).
3. Within each line, sort left-to-right; merge consecutive boxes with horizontal gap < `avgHeight`.
4. Return merged boxes in reading order (top-to-bottom, left-to-right).

**Bug Fixed (audit):** Before merging was added, each CRAFT character box was sent as a separate crop, producing garbage recognition output.

---

### 4.3 Text Recognition (EasyOCR)

**Architecture:** ResNet backbone → BiLSTM sequence model → CTC linear head  
**ONNX files:** 5 language-specific recognisers (10–79 MB each, INT8)  
**Implementation:** `TextRecognizer.kt`

#### Preprocessing Steps

| Step | Detail |
|---|---|
| Crop | `safeCrop()` extracts bounding box region with bounds checking |
| Grayscale | BT.601 luma: `Y = 0.299R + 0.587G + 0.114B` (integer: `(r*77 + g*150 + b*29) >> 8`) |
| Contrast | If `(p90−p10) / max(10, p90+p10) < 0.4`, stretch pixel range to [25, 225] |
| Resize | Fixed height = 64px, width scaled proportionally |
| Normalise | `(pixel/255 − 0.5) / 0.5` → range `[−1, 1]`. Right-pad with edge-replicated pixels |

```
Input tensor:  (1, 1, 64, W) float32    grayscale, [-1, 1]
Output tensor: (T, 1, num_classes) float32   CTC logits
```

**Bug Fixed (audit):** Original code called `Bitmap.getPixel(x, y)` per pixel — a JNI round-trip for each call. Fixed: single `getPixels()` bulk read into `IntArray`, then index into it. 10–40× faster.

---

### 4.4 CTC Decoding

**CTC (Connectionist Temporal Classification):** A framework where the model emits a probability distribution over characters + blank at each timestep T. The output sequence is shorter than T due to collapsing.

**Greedy CTC decode:**
1. At each timestep, take `argmax` of the class probabilities.
2. If the result is blank (index 0) → skip.
3. If same as previous non-blank class → skip (deduplication).
4. Otherwise → look up `charset[classIndex − 1]` and append.

```
Model output: [0, 4, 4, 0, 7, 0]
Charset:       [_, a, b, c, n, ...]      (_ = blank at class 0)
Decoding:       blank, c, c(dup→skip), blank, n, blank  →  "cn"
```

**Charset files (format):** UTF-8, one character per line. Line index 0 = class index 1 in model output (class 0 is CTC blank, NOT in file).

| Charset File | Used By | Approx Characters |
|---|---|---|
| `charset_devanagari.txt` | Hindi, Marathi | ~185 |
| `charset_bengali.txt` | Bengali | ~162 |
| `charset_kannada.txt` | Kannada | ~159 |
| `charset_tamil.txt` | Tamil | ~126 |

**Confidence:** Mean max-logit over non-blank timesteps. Crops with confidence < `−6.0` are discarded.

---

## 5. Translation Pipeline — Deep Dive

### 5.1 Preprocessing — `IndicPreprocessor.kt`

| Step | Operation | Detail |
|---|---|---|
| 1 | **NFC Normalisation** | `java.text.Normalizer.normalize(text, NFC)` — ensures composed Devanagari forms match model training data. This runs FIRST. |
| 2 | **Punctuation normalisation** | Curly quotes → straight, em/en dashes → hyphen, ellipsis → `...`, NBSP → space, collapse whitespace runs |
| 3 | **Numeral normalisation** | 12 Indic numeral scripts → ASCII digits (Bengali ০→0, Devanagari ०→0, Kannada ೦→0, Tamil ௦→0, etc.) |
| 4 | **Script transliteration** | Bengali/Kannada/Tamil → Devanagari via Android ICU4J `Transliterator`. Hindi/Marathi are no-ops (already Devanagari). |

**Why transliteration?** IndicTrans2 was trained on Devanagari-normalised input. All non-Devanagari scripts must be converted before tokenisation to match training data distribution.

**ICU4J transliterators (bundled with Android API 24+, no extra dependency):**

| Source | ICU4J ID |
|---|---|
| Bengali | `"Bengali-Devanagari"` |
| Kannada | `"Kannada-Devanagari"` |
| Tamil | `"Tamil-Devanagari"` |

**Bug Fixed (audit):** NFC normalisation was originally placed after punctuation normalisation. Indic Unicode combining characters in NFD form caused regex patterns to miss pre-composed characters. Fixed by making NFC the first step.

---

### 5.2 SentencePiece Tokenisation

Two-stage approach across `SentencePieceProcessor.kt` + `IndicTransTokenizer.kt`.

#### Stage 1: Viterbi Subword Segmentation — `SentencePieceProcessor.kt`

A **pure-Kotlin implementation** of the SentencePiece Unigram Viterbi algorithm. No JNI or external library.

**What it does:**
1. **Parses `model.SRC` binary protobuf** (3.26 MB) manually — reads varint-encoded tags, wire types, and extracts ~122K vocabulary pieces with their log-probability scores.
2. **Runs Viterbi dynamic programming** to find the segmentation maximising `Σ log(score(piece_i))`.

**Protobuf wire types parsed:**
- Type 0 (varint): variable-length integer (7 bits/byte, MSB = continuation flag)
- Type 2 (length-delimited): varint length + bytes (strings, sub-messages)
- Type 5 (32-bit fixed): 4 bytes little-endian (float scores)

**Viterbi DP (O(n × maxPieceLen)):**
```
dp[0] = 0;  dp[1..n] = -INF

for i in 0..n:
    for len in maxPieceLen downTo 1:
        piece = text[i..i+len]
        if piece in vocab and dp[i] + vocab[piece].score > dp[i+len]:
            dp[i+len] = dp[i] + vocab[piece].score
            back[i+len] = piece

Backtrack from dp[n] to recover optimal segments.
```

**Piece types handled:**
- `NORMAL` → added to Viterbi vocabulary
- `UNKNOWN` → records its `unkScore` for UNK fallback in DP
- `CONTROL` → skipped (BOS, EOS, PAD)
- `BYTE` → skipped

**Why not max-munch (greedy longest-match)?** IndicTrans2 uses Unigram SentencePiece, not BPE. Max-munch picks the longest piece greedily; Viterbi finds the globally optimal segmentation. For complex Hindi conjuncts (e.g., "स्त" in "नमस्ते"), they diverge — wrong token IDs → garbage decoder output.

---

#### Stage 2: Fairseq ID Mapping — `IndicTransTokenizer.kt`

SPM piece strings are mapped to fairseq integer IDs via `dict.SRC.json` (~122K entries). SPM internal IDs and fairseq IDs have **different orderings** — both files are required.

**Encoder input sequence format:**
```
[BOS=0, src_lang_id, tgt_lang_id, piece_id_1, piece_id_2, ..., EOS=2]
```

Example — Hindi → English:
```
[0, 15, 4, <hin_Deva token IDs>, 2]
  ↑   ↑   ↑                       ↑
 BOS  hi  en                     EOS
```

**Special tokens:**

| Token | String | ID |
|---|---|---|
| BOS | `<s>` | 0 |
| PAD | `<pad>` | 1 |
| EOS | `</s>` | 2 |
| UNK | `<unk>` | 3 |

**Language token IDs (from `dict.SRC.json` at runtime):**

| Language | FLORES-200 Code | Token ID |
|---|---|---|
| Hindi | `hin_Deva` | 15 |
| Marathi | `mar_Deva` | 29 |
| Bengali | `ben_Beng` | 17 |
| Kannada | `kan_Knda` | 20 |
| Tamil | `tam_Taml` | 27 |
| English (target) | `eng_Latn` | 4 |

**Truncation:** Max 210 tokens (encoder position encoding limit — NOT 256).

**UNK rate monitoring:** After encoding, if UNK rate > 30% → log warning; if > 50% → skip segment entirely (quality gate for garbage OCR).

**Bug Fixed (audit):** `trim()` was missing before SPM space-prepend, causing leading whitespace to produce a double-`▁` prefix (e.g., `▁▁hello`) which resolved to a wrong vocabulary entry.

---

### 5.3 Encoder Inference — `IndicTransEncoder.kt`

**Model:** `encoder_int8.onnx` (~121 MB, 18-layer Transformer encoder)

```
Inputs:
  input_ids      → (1, S) int64    S ≤ 210
  attention_mask → (1, S) int64    1 for real tokens, 0 for padding

Output:
  last_hidden_state → (1, S, 512) float32   contextualised representations
```

**Implementation note:** `IntArray` → `LongArray` conversion required because ONNX Runtime expects `int64`. Encoder output is extracted as a flat `FloatArray` of length `S × 512` and wrapped in `EncoderOutput`.

---

### 5.4 Decoder Inference — `IndicTransDecoder.kt`

**Model:** `decoder_int8.onnx` (~111 MB, 18-layer Transformer decoder)

#### Decoding Loop (No-Cache Path — current)

```
decoder_input_ids = [2]   ← decoder_start_token_id = EOS (Fairseq convention)

for step in 0..maxNewTokens:
    Run decoder_int8.onnx:
      Inputs: decoder_input_ids(1,T), encoder_hidden_states(1,S,512), encoder_mask(1,S)
      Output: logits(1, T, ~32297)

    next_token = argmax(logits[0, T-1, :])   ← greedy: highest probability token

    if next_token == EOS(2):  STOP
    if n-gram repetition detected:  STOP

    decoder_input_ids.append(next_token)
```

**Complexity:** O(n²) — each step re-runs the full 18-layer decoder over the growing sequence.

**Why `decoder_start_token_id = 2` (EOS)?** Fairseq convention inherited by IndicTrans2. The decoder is trained with EOS as the sentinel starting token. Position 0 always sees token ID 2. The leading 2 is excluded from the final decoded output.

#### KV-Cache Path (O(n) — implemented, model pending)

A two-session interface exists in `IndicTransDecoder.kt`:
- `firstStepSession`: processes `decoder_input_ids(1,1)`, outputs logits + `past_key_values`
- `withPastSession`: processes single token + cached KV, outputs updated KV

The app null-checks `withPastSession` and falls back to O(n²) automatically when `decoder_with_past_int8.onnx` is absent.

**Why KV-cache is O(n) vs O(n²):** Self-attention K,V projections for past tokens never change. Caching them means each new step only computes K,V for the **new token** (O(1)) and concatenates with cache. Without cache, full sequence of length T is re-processed at each step → O(1+2+…+n) = O(n²) total.

#### N-gram Repetition Guard

Checks periods 1–4 after every generated token. Stops if any n-gram pattern repeats > 5 times.

- Period 1: `[A, A, A, ...]` — single token repeating
- Period 2: `[A, B, A, B, ...]` — e.g., "Zi Zi Zi"
- Period 3+: similarly

Cost: O(4) per step = O(1) amortised. 

**Bug Fixed (audit):** Three failure images caused infinite decode loops before this guard was added ("Zi-Zi", "I-I", "JAl-JAl" patterns). Root cause: once a repeated 2-gram appears, the attention mechanism attends to it dominantly, and argmax collapses to the same token forever.

**Dynamic max tokens:** `min(210, sourceTokenCount × 3)` — prevents over-generation for short inputs.

---

### 5.5 Text Segmentation — `TextSegmenter.kt`

Splits preprocessed OCR text at sentence boundaries before sending to the translator. Each segment is translated independently with shared sessions. Results are joined.

**Split triggers:**
- Devanagari dandas: `।`, `॥`
- Newlines: `\r?\n`
- English sentence-end: `.!?` followed by whitespace (with negative lookbehind for decimal points)

Fragments < 3 characters are discarded.

---

## 6. Model Inventory & Tensor Specifications

### Complete Model Inventory

| Model | File | INT8 Size | Architecture | Parameters |
|---|---|---|---|---|
| CRAFT Detector | `detector_int8.onnx` | ~20 MB | VGG-16 + multi-scale fusion | ~20M |
| Hindi Recogniser | `recognizer_hi_int8.onnx` | ~79 MB | ResNet + BiLSTM + CTC | ~50M |
| Marathi Recogniser | `recognizer_mr_int8.onnx` | ~79 MB | Same as Hindi (same weights) | ~50M |
| Bengali Recogniser | `recognizer_bn_int8.onnx` | ~79 MB | ResNet + BiLSTM + CTC | ~50M |
| Kannada Recogniser | `recognizer_kn_int8.onnx` | ~10 MB | VGG + BiLSTM + CTC | ~5M |
| Tamil Recogniser | `recognizer_ta_int8.onnx` | ~79 MB | ResNet + BiLSTM + CTC | ~50M |
| IndicTrans2 Encoder | `encoder_int8.onnx` | ~121 MB | 18-layer Transformer encoder | ~100M |
| IndicTrans2 Decoder | `decoder_int8.onnx` | ~111 MB | 18-layer Transformer decoder | ~100M |

**Total on-disk footprint:** ~640 MB (down from ~940 MB FP32 — ~4× reduction)

### Tensor Specifications

#### CRAFT Detector

| Direction | Name | Shape | Dtype | Notes |
|---|---|---|---|---|
| Input | `input` | `(1, 3, H, W)` | float32 | H,W = multiples of 32, ≤1280px, ImageNet-normalised RGB |
| Output | `score_map` | `(1, H/2, W/2, 2)` or `(1, 2, H/2, W/2)` | float32 | Ch0: score_text, Ch1: score_link. Layout auto-detected. |

#### EasyOCR Recogniser (all 5 languages)

| Direction | Name | Shape | Dtype | Notes |
|---|---|---|---|---|
| Input | `input` | `(1, 1, 64, W)` | float32 | Grayscale, normalised `[−1, 1]`. W is dynamic. |
| Output | `output` | `(T, 1, num_classes)` | float32 | CTC logits. blank=class 0; charset[i−1] for class i. |

#### IndicTrans2 Encoder

| Direction | Name | Shape | Dtype | Notes |
|---|---|---|---|---|
| Input | `input_ids` | `(1, S)` | int64 | S ≤ 210. Source token IDs with language prefix. |
| Input | `attention_mask` | `(1, S)` | int64 | 1 for real tokens, 0 for padding. |
| Output | `last_hidden_state` | `(1, S, 512)` | float32 | Contextualised encoder representations. |

#### IndicTrans2 Decoder

| Direction | Name | Shape | Dtype | Notes |
|---|---|---|---|---|
| Input | `decoder_input_ids` | `(1, T)` | int64 | Starts as `[2]`; grows by 1 per step. |
| Input | `encoder_hidden_states` | `(1, S, 512)` | float32 | Fixed across all decoding steps. |
| Input | `encoder_attention_mask` | `(1, S)` | int64 | Fixed across all decoding steps. |
| Output | `logits` | `(1, T, V)` | float32 | V ≈ 32,297. Use `logits[:, −1, :]` for next token. |

### IndicTrans2 Model Architecture

| Property | Value |
|---|---|
| Model type | Custom `IndicTransForConditionalGeneration` (NOT standard BART/mBART) |
| Encoder layers | 18 |
| Decoder layers | 18 |
| Hidden size (`d_model`) | 512 |
| FFN dimension | 2048 |
| Attention heads | 8 |
| Head dimension | 64 (= 512 / 8) |
| Activation function | **ReLU** (not GELU) |
| Max source positions | **210** tokens |
| Max target positions | **210** tokens |
| Encoder vocab size | ~122,707 (from `dict.SRC.json`) |
| Decoder vocab size | ~32,297 (from `dict.TGT.json`) |
| Total parameters | ~211 million |
| Source | `ai4bharat/indictrans2-indic-en-dist-200M` on HuggingFace |

---

## 7. ONNX Runtime & Hardware Acceleration

### 7.1 Why ONNX (not TensorFlow Lite)

| Factor | ONNX Runtime | TFLite |
|---|---|---|
| **PyTorch export** | Direct via `torch.onnx.export()` | PyTorch→ONNX→TF→TFLite (2 extra conversions) |
| **Custom models** | Handles `trust_remote_code` HuggingFace models | Limited custom op support |
| **INT8 quantisation** | Native QInt8 with post-training tools | Requires representative dataset |
| **Dynamic shapes** | Full support for variable-length sequences | Requires shape-inference workarounds |
| **NNAPI integration** | First-class EP with graph partitioning | Also supported but different API |

### 7.2 INT8 Quantisation

All models are **post-training INT8 quantised** (QInt8) using ONNX Runtime's quantisation tools:

```bash
python -m onnxruntime.quantization.quantize \
    --model encoder_fp32.onnx --output encoder_int8.onnx --quant_type QInt8
```

**Size comparison:**

| Model | FP32 Size | INT8 Size | Reduction |
|---|---|---|---|
| Encoder | ~475 MB | ~121 MB | ~4× |
| Decoder | ~465 MB | ~111 MB | ~4× |
| CRAFT Detector | ~83 MB | ~20 MB | ~4× |
| Total pipeline | ~940 MB | ~640 MB | ~1.5× overall |

**Benefits on embedded systems:**
- **Memory:** 4× less RAM for weight storage (8-bit integers vs 32-bit floats)
- **Compute:** INT8 SIMD instructions (ARM NEON) are 2–4× faster than FP32
- **NNAPI:** INT8 QDQ (Quantize-Dequantize) ops are natively supported by mobile GPU/DSP hardware

### 7.3 Execution Providers

**Configuration in `SessionOptionsBuilder.kt`:**

| EP | Status | Configuration | What gets accelerated |
|---|---|---|---|
| **CPU** | Always available | 4 intra-op threads, 1 inter-op thread, `ALL_OPT` graph passes, SEQUENTIAL execution | All operators (full coverage baseline) |
| **NNAPI** | API 29+ | `use_fp16=1`, `use_nchw=1` (no `CPU_DISABLED`) | INT8 QDQ conv2d/matmul on GPU/NPU; transformer attention falls back to CPU |
| **XNNPACK** | Removed | Only accelerates FP32 ops | N/A — every INT8 op falls back, adding overhead |

**Why XNNPACK was removed:** XNNPACK only accelerates float32. When added to an INT8 model, it logs "unsupported data type: QINT8" for every quantised op and falls back to CPU, adding EP-selection overhead without any benefit. Removing it completely is the correct fix.

**Why 4 intra-op / 1 inter-op threads:**  
- Intra-op (4): Parallelism within a single ONNX operator (e.g., splitting a matrix multiplication across 4 threads). 4 matches quad-core ARM big cores on modern phones.  
- Inter-op (1): Parallelism between independent graph nodes. Kept at 1 because most model graphs are sequential (each op depends on the previous), and higher values cause thermal throttling via context switching on thermally limited mobile SoCs.

### 7.4 NNAPI Performance Analysis

**Bug discovered and fixed (audit):** NNAPI was measured **1.77× slower** than CPU before the fix.

**Root causes:**
1. **Missing `use_nchw=1`:** NNAPI defaults to NHWC layout. INT8 models export in NCHW (PyTorch default). Every tensor crossing the NNAPI boundary required an implicit transpose. For the encoder alone, this adds `S×512` element transposes per layer per step.
2. **Missing `use_fp16=1`:** FP32 residuals ran on NNAPI's reference CPU driver instead of the GPU FP16 path.
3. **Transformer attention unsupported:** `scaled_dot_product_attention`, `layer_norm` are absent from NNAPI 1.2's op set. ORT silently falls back to CPU for each, adding copy overhead.

**Combined effect:** Every op paid either NCHW transpose cost (if NNAPI-supported) or copy cost (if fallen back). Total overhead exceeded GPU benefit.

**After fix:** ~1.0–1.1× CPU baseline expected (attention ops remain on CPU, but boundary overhead is eliminated).

### 7.5 Model Loading Strategy

| Model Size | Loading Method | Reason |
|---|---|---|
| < 100 MB (OCR models) | `AssetManager.open()` → byte array → `OrtSession(bytes)` | Fast, fits in JVM heap |
| > 100 MB (encoder, decoder) | Copy assets → `filesDir` → `OrtSession(filePath)` | Memory-mapped loading; OS pages model data on demand, avoiding JVM heap OOM |

**`DecoderModelLoader.kt`** handles the first-launch copy:
- Copies encoder + decoder from APK assets to `context.filesDir` using 8 MB buffer.
- Subsequent launches detect cached copy via `File.exists() && length > 1 MB`.
- One-time cost (~10–60s depending on device); subsequent launches use the cached copy (~1–3s).

---

## 8. Android App Architecture

### 8.1 MVVM Pattern

| Layer | Technology | Role |
|---|---|---|
| **Model** | Kotlin data classes in `AppModels.kt` | `BackendType`, `Language`, `OcrResult`, `TranslationResult`, `BenchmarkResult` |
| **View** | Jetpack Compose + Material 3 | 4 declarative screens with reactive state |
| **ViewModel** | AndroidX `ViewModel` + `StateFlow` | Business logic, `collectAsState()` for reactive UI updates |

### 8.2 Dependency Injection: Manual Constructor Injection

No Hilt, Dagger, or Koin. All dependencies are wired in `EdgeTranslationApp.kt` using **lazy singletons**:

```kotlin
class EdgeTranslationApp : Application() {
    private val appScope = CoroutineScope(SupervisorJob() + Dispatchers.Default)

    val runtimeManager by lazy {
        OrtRuntimeManager(OrtSessionFactory(), BackendCapabilityChecker(this))
    }
    val modelManager   by lazy { ModelManager(this, runtimeManager) }
    val ocrEngine      by lazy { EasyOcrEngine(this, modelManager) }
    val transEngine    by lazy { IndicTransEngine(this, modelManager) }
    val transRepo      by lazy { TranslationRepository(ocrEngine, transEngine) }
    val benchmarkRepo  by lazy { BenchmarkRepository(…) }
    val calibrationRunner by lazy { CalibrationRunner(this, modelManager, runtimeManager) }

    override fun onCreate() {
        super.onCreate()
        appScope.launch(Dispatchers.IO) {
            runtimeManager.initialize(BackendType.CPU)  // ORT init off main thread
        }
    }
}
```

**Key points:**
- `SupervisorJob`: one failing child coroutine doesn't cancel siblings.
- `by lazy` default is `SYNCHRONIZED` mode — thread-safe singleton creation.
- ORT initialisation on `Dispatchers.IO`: ~100ms native library load doesn't block UI.
- ViewModels access the Application via `ViewModelProvider.Factory`.

**Justification for manual DI:** Fixed dependency graph with ~15 singletons; no multi-module complexity; avoids annotation processing overhead; simpler for academic review.

### 8.3 Navigation

**Library:** Jetpack Navigation Compose 2.9.0  
**Structure:** Bottom navigation bar with 3 main tabs + 1 diagnostic screen

| Screen | Route | Bottom Nav | Purpose |
|---|---|---|---|
| Validation | `validation` | No | Startup diagnostics — start destination during development |
| Translate | `translate` | Yes | Image → OCR → Translation pipeline |
| Benchmark | `benchmark` | Yes | Per-stage latency measurement + calibration |
| Settings | `settings` | Yes | Theme, default language, backend selection |

**Note:** Start destination is `Screen.Validation.route`. On app completion/production, change to `Screen.Translate.route` in `NavGraph.kt`.

**`navigateSingleTop()`:** Prevents multiple copies of the same screen on the back stack. Uses `saveState = true` and `restoreState = true` for Bottom Nav tab preservation.

### 8.4 Async Architecture

| Concern | Implementation |
|---|---|
| Model loading | `Dispatchers.IO` — heavy file I/O for model bytes |
| Inference | `Dispatchers.IO` — ORT is CPU-bound; uses its own internal thread pool |
| UI state | `StateFlow` + `collectAsState()` — reactive updates |
| App-level scope | `SupervisorJob() + Dispatchers.Default` in `EdgeTranslationApp` |
| Session thread safety | `Mutex` for session creation; `OrtSession.run()` is thread-safe per ORT docs |

**`OrtSessionFactory` double-checked locking:**
```kotlin
suspend fun getOrCreate(key: SessionKey, loader: () -> ByteArray): OrtSession {
    cache[key]?.let { return it }              // Fast path: no lock needed
    return mutex.withLock {
        cache[key]?.let { return@withLock it } // Re-check inside lock
        createSession(key, loader)             // Create + cache
    }
}
```
Uses `Mutex` (suspending) not `synchronized` (blocking) so coroutines yield the thread during session creation.

### 8.5 All Source Files — 50 Kotlin Files

```
com.example.edge_translation/
│
├── EdgeTranslationApp.kt          Application class + DI wiring (all lazy singletons)
├── MainActivity.kt                ComponentActivity + edge-to-edge + bottom nav
│
├── models/
│   ├── AppModels.kt               BackendType, AppTheme, Language, OcrResult,
│   │                              TextBoundingBox, TranslationResult, BenchmarkResult,
│   │                              PerformanceMetrics, SUPPORTED_LANGUAGES
│   ├── ModelManifest.kt           ModelCategory enum + ModelEntry data class
│   ├── ModelRegistry.kt           Static catalog of 8 ONNX model entries + lookup API
│   ├── AssetResolver.kt           isAvailable(), load(), checkAllAvailable()
│   └── ModelManager.kt            Session accessors; warmUpAvailableModels()
│
├── runtime/
│   ├── OrtEnvironmentManager.kt   Singleton OrtEnvironment; provider audit
│   ├── BackendCapabilityChecker.kt DeviceCapabilityReport; NNAPI hardware probe
│   ├── SessionOptionsBuilder.kt   EP config (CPU 4-thread; NNAPI use_fp16+use_nchw)
│   ├── OrtSessionFactory.kt       Mutex-guarded session cache; byte-array + file paths
│   └── RuntimeManager.kt          Backend switching; session lifecycle
│
├── ocr/
│   ├── CraftDetector.kt           CRAFT inference + BFS + NMS + coordinate scaling
│   ├── TextRecognizer.kt          EasyOCR crop preprocessing + CTC decode
│   └── OcrEngine.kt               Pipeline orchestrator + mergeToLines()
│
├── translation/
│   ├── IndicPreprocessor.kt       NFC + punct/numeral norm + ICU4J transliteration
│   ├── SentencePieceProcessor.kt  Pure-Kotlin binary protobuf parser + Viterbi DP
│   ├── IndicTransTokenizer.kt     Two-stage SPM + fairseq ID mapping; UNK rate gate
│   ├── IndicTransEncoder.kt       Encoder ONNX inference
│   ├── IndicTransDecoder.kt       Greedy decoder; KV-cache interface; n-gram guard
│   ├── DecoderModelLoader.kt      Asset→filesDir copy for large models
│   ├── TextSegmenter.kt           Sentence-boundary splitting
│   └── TranslationEngine.kt       Pipeline orchestrator + quality gates
│
├── benchmark/
│   ├── BenchmarkRunner.kt         RealBenchmarkRunner: 3-pass, warm-up, per-stage timing
│   ├── CalibrationRunner.kt       Extended calibration dataset runs
│   ├── CalibrationEntry.kt        Calibration data model
│   ├── InferenceMetrics.kt        6 InferenceStage enums + metric data classes
│   ├── PerformanceTracker.kt      DefaultPerformanceTracker; NoOpPerformanceTracker
│   └── TextQualityMetrics.kt      Text quality scoring against ground truth
│
├── validation/
│   ├── ValidationManager.kt       Asset checks; session smoke tests; instruction generator
│   └── ValidationReport.kt        Report data types (AssetCheckResult, SessionCheckResult)
│
├── data/
│   ├── preferences/
│   │   └── AppPreferences.kt      DataStore Preferences wrapper
│   └── repository/
│       ├── TranslationRepository.kt  processImage() — OCR + Translation orchestration
│       ├── BenchmarkRepository.kt    Benchmark runner wrapper
│       └── SettingsRepository.kt     Settings read/write
│
├── navigation/
│   ├── Screen.kt                  Sealed class destinations (Translate/Benchmark/Settings/Validation)
│   └── NavGraph.kt                NavHost with Validation start destination; navigateSingleTop()
│
├── utils/
│   ├── Extensions.kt              Uri.toBitmap (ALLOCATOR_SOFTWARE); formatting extensions
│   └── CsvExporter.kt             exportCsv() / exportJson() for BenchmarkResult
│
└── ui/
    ├── theme/
    │   ├── Color.kt               Material 3 indigo colour palette
    │   ├── Theme.kt               AppTheme enum; dynamic colour; status bar
    │   └── Type.kt                Typography scale
    ├── components/
    │   └── CommonComponents.kt    SectionCard, MetricRow, LoadingOverlay, EmptyStateMessage
    └── screens/
        ├── translate/
        │   ├── TranslateScreen.kt    Camera permission launcher; image picker; result display
        │   └── TranslateViewModel.kt onTranslate(); injected TranslationRepository
        ├── benchmark/
        │   ├── BenchmarkScreen.kt    Latency table; run benchmark button
        │   └── BenchmarkViewModel.kt onRunBenchmark(); CalibrationRunner
        ├── settings/
        │   ├── SettingsScreen.kt     Theme/language/backend dropdowns; diagnostics button
        │   └── SettingsViewModel.kt  DataStore hydration on init; switchBackend()
        └── validation/
            ├── ValidationScreen.kt   Asset rows; session rows; fix instructions; Continue button
            └── ValidationViewModel.kt Phase 1 (asset checks) → Phase 2 (session smoke tests)
```

---

## 9. Build Configuration & Dependencies

### Versions

| Item | Value |
|---|---|
| AGP | 9.0.1 |
| Kotlin | 2.2.20 (bundled with Gradle 9.2.1) |
| Gradle | 9.2.1 |
| compileSdk / targetSdk | 36 |
| minSdk | 29 (Android 10) |
| ABI filters | `arm64-v8a`, `armeabi-v7a` |
| Compose BOM | 2025.05.01 |
| ONNX Runtime | 1.20.0 |
| `largeHeap` | `true` (AndroidManifest) |
| `noCompress` | `.onnx`, `.SRC`, `.TGT`, `.tflite` |

**Why `noCompress`?** AAPT compresses assets with DEFLATE by default. ONNX binary files gain only ~5-10% compression at best but then require full decompression into a byte array (doubling memory use). Also, `AssetManager.openFd()` only works on uncompressed entries — this is used by `ValidationManager.sizeOf()` to probe file sizes without loading them.

**Why `largeHeap=true`?** With 5 OCR models (~79 MB each) and 2 translation models (~232 MB combined) potentially active, plus Android runtime overhead, the default 256 MB heap is insufficient. `largeHeap` requests up to 512 MB from the OS.

### Key Dependencies (`gradle/libs.versions.toml`)

| Library | Version | Purpose |
|---|---|---|
| `onnxruntime-android` | 1.20.0 | ONNX inference (CPU + NNAPI) |
| `kotlinx-coroutines-android` | 1.9.0 | Async model loading + inference |
| `kotlinx-serialization-json` | 1.7.3 | JSON parsing (`dict.SRC.json`, config) + CSV export |
| `androidx-datastore-preferences` | 1.1.4 | Settings persistence |
| `androidx-navigation-compose` | 2.9.0 | Navigation + bottom bar |
| `androidx-compose-bom` | 2025.05.01 | Material 3 UI components |
| `androidx-lifecycle-viewmodel` | 2.10.0 | ViewModel + StateFlow |

**No external SentencePiece library** — `SentencePieceProcessor.kt` is pure Kotlin.  
**No Hilt/Dagger/Koin** — manual DI in `EdgeTranslationApp.kt`.  
**ICU4J** — bundled with Android API 24+; no extra dependency.

### Build Steps

```bash
# From project root
./gradlew assembleDebug

# APK output:
app/build/outputs/apk/debug/app-debug.apk
```

### Installation

```bash
adb install -r app/build/outputs/apk/debug/app-debug.apk
adb shell am start -n com.example.edge_translation/.MainActivity

# Monitor key logcat tags:
adb logcat -s OrtEnvironmentManager OrtRuntimeManager EasyOcrEngine IndicTransEngine ValidationManager
```

---

## 10. Asset Structure

```
app/src/main/assets/
├── calibration/                   ← Calibration dataset images (75 images across 5 languages)
│   ├── Bengali/  (15 images)
│   ├── Hindi/    (15 images)
│   ├── Kannada/  (15 images)
│   ├── Marathi/  (15 images)
│   └── Tamil/    (15 images)
├── calibration_ground_truth.json  ← Ground truth text for calibration images
└── models/
    ├── ocr/
    │   ├── detector_int8.onnx                  ~20 MB
    │   ├── recognizer_hi_int8.onnx             ~79 MB
    │   ├── recognizer_mr_int8.onnx             ~79 MB
    │   ├── recognizer_bn_int8.onnx             ~79 MB
    │   ├── recognizer_kn_int8.onnx             ~10 MB
    │   ├── recognizer_ta_int8.onnx             ~79 MB
    │   └── charsets/
    │       ├── charset_devanagari.txt           (hi, mr)
    │       ├── charset_bengali.txt              (bn)
    │       ├── charset_kannada.txt              (kn)
    │       └── charset_tamil.txt               (ta)
    └── translation/
        ├── encoder_int8.onnx                   ~121 MB
        ├── decoder_int8.onnx                   ~111 MB
        └── tokenizer/
            ├── dict.SRC.json                   3.39 MB  (Indic vocab: BPE encoding + lang IDs)
            ├── dict.TGT.json                   644 KB   (English vocab: BPE decoding)
            ├── model.SRC                       3.26 MB  (SentencePiece binary: Viterbi tokeniser)
            ├── model.TGT                       759 KB   (SentencePiece binary: reserved)
            ├── generation_config.json          163 B    (decoder_start_token_id=2, eos=2)
            └── langs.json                      123 B    (ISO → FLORES-200 code mapping)
```

---

## 11. Performance & Optimisations

### 11.1 Benchmarking Infrastructure

**6 inference stages — all timed:**
```
PREPROCESS → OCR_DETECTOR → OCR_RECOGNIZER → TRANSLATION_ENCODER → TRANSLATION_DECODER → POSTPROCESS
```

**`RealBenchmarkRunner`:**
- **Test inputs:** 640×100 white bitmap with a black bar (real CRAFT forward pass); "सुप्रभात" for translation.
- **Warm-up:** 1 complete pipeline run before timing begins (loads sessions, stabilises JIT).
- **Measurement:** 3 timed passes; trim min and max; use middle value (removes GC / thermal outliers).
- **Memory:** JVM heap sampled via `Runtime.getRuntime().totalMemory() − freeMemory()`.
- **Backend restore:** Original backend restored after measurement.

**`CalibrationRunner`:** Runs full OCR + Translation pipeline on all 75 calibration images. Ground truth loaded from `calibration_ground_truth.json`. Results exportable as CSV.

### 11.2 Bugs Fixed During Audit

| Priority | Bug | Root Cause | File | Fix |
|---|---|---|---|---|
| P1 | NMS sorts by box area instead of score | Comparator used `width×height` | `CraftDetector.kt` | Sort by `DetectedRegion.score` |
| P1 | Per-pixel `getPixel()` loop (10–40× slow) | JNI round-trip per pixel | `TextRecognizer.kt` | Single `getPixels()` bulk read |
| P1 | Decoder repetition loops (Zi-Zi, I-I) | No n-gram guard; attention collapse | `IndicTransDecoder.kt` | N-gram guard periods 1–4, maxRepeat=5 |
| P1 | Decoder O(n²) — no KV-cache | Full decoder re-run per token | `IndicTransDecoder.kt` | KV-cache interface added; model pending |
| P2 | No OCR line merging | Each CRAFT char box sent as separate crop | `OcrEngine.kt` | `mergeToLines()` added |
| P2 | NFC not first preprocessing step | Regex patterns missed pre-composed chars | `IndicPreprocessor.kt` | NFC moved to step 1 |
| P2 | NNAPI 1.77× slower than CPU | Missing `use_fp16=1`, `use_nchw=1` | `SessionOptionsBuilder.kt` | Both config entries added |
| P2 | XNNPACK conflicts with INT8 models | XNNPACK only supports FP32 | `SessionOptionsBuilder.kt` | XNNPACK removed entirely |
| P2 | Tokeniser missing `trim()` before SPM | Leading whitespace → double-▁ prefix | `IndicTransTokenizer.kt` | `trim()` added |
| P3 | Fixed `maxNewTokens=210` for all inputs | Short inputs over-budgeted | `TranslationEngine.kt` | `min(210, srcLen×3)` |
| P4 | Max-munch BPE instead of Viterbi Unigram | Wrong tokenisation for conjuncts | `SentencePieceProcessor.kt` | Pure-Kotlin Viterbi DP |
| P4 | No UNK rate logging | High UNK rates silent | `IndicTransTokenizer.kt` | Warn if >30%, skip if >50% |
| P5 | Single-pass benchmark measurement | JVM warmup outliers skew timing | `BenchmarkRunner.kt` | 3-pass; trim min/max |

### 11.3 Optimisations Applied

| Optimisation | File | Impact |
|---|---|---|
| INT8 quantisation (all 8 models) | Export scripts | 4× smaller models; 2–4× faster INT8 SIMD inference |
| Bulk pixel read (`getPixels()`) | `TextRecognizer.kt` | 10–40× faster grayscale conversion |
| Session caching | `OrtSessionFactory.kt` | Sessions created once per (model, backend) pair; O(1) retrieval |
| Memory-mapped file loading | `DecoderModelLoader.kt` | Large models OS-paged; no JVM heap OOM |
| Dynamic max tokens | `TranslationEngine.kt` | `min(210, srcLen×3)` prevents over-generation |
| N-gram repetition guard | `IndicTransDecoder.kt` | Stops infinite loops in O(1) per step |
| Line merging before recognition | `OcrEngine.kt` | Reduces recognition calls from N chars to M words; eliminates garbage output |
| NNAPI config entries | `SessionOptionsBuilder.kt` | Eliminates NCHW transpose + FP32 overhead |
| 3-pass measurement | `BenchmarkRunner.kt` | Trims JVM warmup + GC + thermal outliers |
| XNNPACK removal | `SessionOptionsBuilder.kt` | Removes EP-selection overhead for INT8 models |

### 11.4 Known Bottlenecks

| Bottleneck | Cause | Severity | Status |
|---|---|---|---|
| Decoder O(n²) complexity | No KV-cache; full 18-layer re-run per token | High | Interface ready; model export pending |
| First-launch model copy | ~230 MB encoder + decoder copied assets → filesDir | Medium | One-time; cached thereafter |
| Session creation latency | ORT graph optimisation on first load (~5–10s for encoder) | Medium | Warm-up pass eliminates from benchmarks |
| ICU4J transliteration unvalidated | May diverge from Python IndicNLP for bn/kn/ta | High (quality) | Needs 50+ sample comparison per language |

---

## 12. Deployment & Runtime Workflow

### First Launch Sequence

1. `EdgeTranslationApp.onCreate()` → ORT environment initialised on IO thread
2. **Validation screen** appears (start destination during development)
3. **Phase 1:** Asset checks — 18 file presence checks (ONNX models + tokeniser + charsets)
4. **Phase 2:** Session smoke tests — CRAFT + encoder sessions created (5–10s first time)
5. **Model copy:** Encoder + decoder copied from assets → `filesDir` (~10–60s first launch)
6. User taps "Continue to App" → Translate screen

### Subsequent Launches

- ORT environment: ~100ms (native library in memory)
- Session creation from `filesDir`: ~1–3s
- No model copy (cache hit via `File.exists()` check)

### Backend Switching

User can switch between CPU and NNAPI at runtime via Settings screen:
1. `SettingsViewModel.switchBackend(newBackend)` → `OrtRuntimeManager.switchBackend()`
2. `OrtSessionFactory.closeAll()` evicts all cached sessions
3. New sessions created lazily on next inference call with new EP configuration

---

## 13. Startup Validation Screen

**`ValidationManager.kt`** (292 lines) performs pre-flight checks at startup:

| Check Category | Items | Method |
|---|---|---|
| ONNX Models | 8 model files | `AssetManager.open()` — file existence |
| Tokeniser Files | 6 files (dicts, SPM, config) | `AssetManager.open()` — existence + size probe |
| Charset Files | 4 charset text files | `AssetManager.open()` — existence |
| Session Smoke Tests | CRAFT + Encoder sessions | ORT session creation (done by `ValidationViewModel`) |

**Validation screen UI shows:**
- Green/red rows per asset
- Session creation time per model
- Fix instructions if assets are missing (exact commands)
- "Continue to App" button (enabled only when all assets pass)

**`ValidationViewModel` two-phase flow:**
1. `checkAssets()` → all 18 asset rows
2. On success → `createSmokeSessions()` → CRAFT + encoder session creation test

---

## 14. Error Handling & Quality Gates

### Null-Safe Session Access

Every session accessor in `ModelManager` returns `OrtSession?` (nullable). Missing model → `null` → engine returns empty result. No crashes — UI shows "model not ready" state.

### Quality Gates in Translation

| Gate | Threshold | Action |
|---|---|---|
| Token count | `inputIds.size < 5` | Skip segment (too short for meaningful translation) |
| UNK rate (hard) | `unkRate > 0.5f` (50%) | Skip segment (likely garbage OCR output) |
| UNK rate (soft) | `unkRate > 0.3f` (30%) | Log warning, proceed |
| Repetition guard | Any n-gram period 1–4 seen repeatedly | Stop decoding immediately |
| Recognition confidence | `confidence < −6.0f` | Discard OCR crop (likely image noise) |

### Runtime Error Handling

- **ORT exceptions:** Caught at every inference call; logged; engine returns empty result
- **Bitmap operations:** `safeCrop()` with bounds checking; returns `null` for invalid regions
- **Charset loading:** Try/catch with fallback to empty charset
- **ICU4J transliteration:** Try/catch; returns original text on failure

### `noCompress` + `openFd` for size probing

`ValidationManager.sizeOf()` uses `AssetManager.openFd()` (requires uncompressed assets) to get file sizes without loading the entire model into memory. This is why AAPT is configured with `noCompress` for `.onnx`, `.SRC`, `.TGT`.

---

## 15. Limitations & Future Work

### Current Limitations

| Limitation | Impact | Root Cause |
|---|---|---|
| O(n²) decoder | Slow translation for long text (20-token output ≈ 190 full decoder passes) | KV-cache model export failed (IndicTrans2 custom class doesn't expose `past_key_values`) |
| ICU4J transliteration unvalidated | Potential silent quality degradation for bn/kn/ta | Not compared against Python IndicNLP reference |
| Greedy decoding only | Sub-optimal translation for ambiguous inputs | Beam search adds K× compute; not viable at edge |
| APK size ~640 MB | Exceeds Play Store 150 MB limit | All 8 INT8 models bundled |
| English target only | Cannot translate to other languages | IndicTrans2 is unidirectional (Indic → English) |
| Start destination is Validation | Not production-ready flow | Intentional for development; change to Translate |

### Future Improvements

| Improvement | Benefit | Effort |
|---|---|---|
| KV-cache decoder export | 5–10× faster translation (O(n) vs O(n²)) | Medium — requires custom model fork |
| Dynamic model download | APK < 50 MB; models downloaded on first use | High — download manager + progress UI |
| ICU4J validation | Confirm transliteration quality vs IndicNLP | Low — run 50+ sample comparison |
| Camera viewfinder OCR | Real-time text detection overlay | Medium — CameraX integration |
| Beam search decoding | Better translation quality for ambiguous inputs | Medium — K× memory overhead |
| Additional languages | Telugu, Gujarati, Punjabi | Low — export new recogniser + add to registry |
| Production start destination | Switch NavGraph from Validation to Translate | Trivial |

---

## 16. EIS Concept Mapping

### Edge Computing

| Concept | Implementation |
|---|---|
| Edge inference | All 8 ONNX models run on-device; zero cloud API calls |
| Offline capability | Complete pipeline works in airplane mode |
| Resource constraints | INT8 quantisation for memory; thread pools sized for mobile SoCs |
| Latency target | < 5s total for image → English (on modern ARM64 device) |

### Model Quantisation

| Concept | Implementation |
|---|---|
| Post-training quantisation | FP32 → INT8 via `onnxruntime.quantization.quantize` |
| QInt8 (signed 8-bit) | 8-bit signed integer weights and activations |
| QDQ nodes | Quantize-Dequantize nodes at operator boundaries |
| Size reduction | ~4× compression ratio |
| Accuracy trade-off | Minimal quality loss acceptable for edge deployment |

### Hardware Acceleration

| Concept | Implementation |
|---|---|
| NNAPI | Android hardware abstraction for GPU/NPU/DSP |
| Graph partitioning | ORT splits model: supported ops → NNAPI hardware; unsupported → CPU |
| Execution providers | Configurable CPU/NNAPI with runtime switching |
| Capability probing | `BackendCapabilityChecker` inspects device features + ORT binary |
| Thread management | 4 intra-op (within single op); 1 inter-op (sequential graph) |

### Memory Management

| Concept | Implementation |
|---|---|
| Memory-mapped I/O | Large models loaded via file path; OS pages data on demand |
| Session caching | Models loaded once; cached for all subsequent inference |
| `largeHeap=true` | Android manifest flag for expanded JVM heap |
| Bitmap recycling | Scaled bitmaps recycled after tensor creation |
| `noCompress` | ONNX files stored uncompressed in APK for `openFd()` access |

### Real-Time Systems Concepts

| Concept | Implementation |
|---|---|
| Latency measurement | 6-stage instrumented pipeline with millisecond resolution |
| Warm-up | Discarded first pass eliminates cold-start I/O from measurements |
| Outlier removal | 3-pass benchmark; trim min/max |
| Pipeline architecture | Sequential stages with measured hand-offs |
| Resource monitoring | JVM heap usage sampled per benchmark run |

---

## 17. Viva Q&A — Full Preparation

---

### Basic Questions

**Q: What is the main objective of your project?**

The project implements a fully offline, edge-based multilingual image translation system for Android. It takes an image containing text in any of five Indian languages — Hindi, Marathi, Bengali, Kannada, Tamil — and translates it to English, entirely on the mobile device with zero cloud dependency. The pipeline: text detection using CRAFT, text recognition using EasyOCR, and neural machine translation using IndicTrans2, all running as INT8-quantised ONNX models via ONNX Runtime.

---

**Q: Why is offline/edge processing important for this use case?**

Three reasons: (1) **Privacy** — sensitive document images never leave the device. (2) **Accessibility** — works in areas with poor internet connectivity, common in rural India where these languages are primarily spoken. (3) **Latency** — eliminates network round-trip time; inference runs in under 5 seconds. This directly maps to the EIS focus on deploying AI at the edge under resource constraints.

---

**Q: What languages are supported and why these five?**

Hindi, Marathi, Bengali, Kannada, and Tamil. These cover four different scripts (Devanagari, Bengali, Kannada, Tamil) and over 700 million speakers combined. Hindi and Marathi share the Devanagari script, allowing weight sharing in the recogniser. These five were chosen because (a) EasyOCR has pre-trained recognisers for them, and (b) IndicTrans2 supports them in its Indic→English direction.

---

**Q: What is ONNX and why did you choose it over TFLite?**

ONNX (Open Neural Network Exchange) is an open format for representing ML models. I chose ONNX Runtime because: (1) Direct PyTorch export — our models (EasyOCR, IndicTrans2) are PyTorch-based; `torch.onnx.export()` is a single call. TFLite would need PyTorch→ONNX→TF→TFLite (two extra conversions). (2) Execution providers — CPU, NNAPI, graph optimisation out of the box. (3) Native INT8 QInt8 quantisation tools. (4) Dynamic shapes — essential for variable-length text sequences.

---

**Q: What is INT8 quantisation and why use it?**

INT8 quantisation converts model weights from 32-bit floats (4 bytes) to 8-bit integers (1 byte). Benefits: ~4× model size reduction (our total pipeline: 940 MB → 640 MB), 2–4× faster inference via ARM NEON INT8 SIMD instructions, and native NNAPI INT8 QDQ support for GPU/DSP hardware. Trade-off: small accuracy degradation, acceptable for our translation quality requirements.

---

### Intermediate Questions

**Q: Explain the CRAFT text detection algorithm.**

CRAFT uses a VGG-16 backbone to produce per-pixel text confidence scores at half resolution. My implementation in `CraftDetector.kt`: (1) Resize input to ≤1280px with 32px padding. (2) Normalise with ImageNet statistics. (3) Run inference to get a heatmap. (4) BFS flood-fill at `LOW_TEXT=0.4` to find connected components. (5) Filter: reject if max score < 0.7 or area < 10 pixels. (6) Dilate. (7) NMS sorted by score descending, IoU threshold 0.5. (8) Scale heatmap coordinates back to original image. The heatmap layout (NHWC vs NCHW) is auto-detected from tensor shape.

---

**Q: What is CTC decoding?**

CTC (Connectionist Temporal Classification) allows a model to output variable-length sequences without explicit alignment. The recogniser outputs probabilities over characters + blank at each timestep T.

Greedy decode: at each timestep, take argmax. If blank (0) → skip. If same as previous non-blank → skip (deduplication). Otherwise → look up `charset[classIndex−1]` and append.

Example: outputs `[0, 4, 4, 0, 7, 0]` with charset `[a,b,c,n,...]` → blank, d, d(dup), blank, n, blank → "dn".

---

**Q: Why did you switch from max-munch BPE to Viterbi Unigram tokenisation?**

IndicTrans2 uses SentencePiece Unigram, not BPE. These are fundamentally different: max-munch picks the longest matching piece greedily at each position; Unigram Viterbi finds the globally optimal segmentation maximising `Σ log(score(piece_i))` via dynamic programming.

For complex Hindi conjunct characters like "स्त" in "नमस्ते", max-munch and Viterbi can diverge. The divergence sends wrong token IDs to the encoder, causing the decoder to output garbage or wrong-language text. After switching to Viterbi, translation quality improved significantly. Implementation: `SentencePieceProcessor.kt` — pure Kotlin, parses the binary protobuf `model.SRC` directly, O(n × maxPieceLen) DP.

---

**Q: Explain the encoder-decoder architecture of IndicTrans2.**

IndicTrans2 is a Transformer encoder-decoder with 211 million parameters.

**Encoder (18 layers):** Input: token IDs `[BOS, src_lang, tgt_lang, tokens..., EOS]` (max 210 tokens). Each layer: multi-head self-attention (8 heads, d_model=512) → FFN (d_ff=2048, ReLU) → layer normalisation. Output: contextualised representations `(1, S, 512)`.

**Decoder (18 layers):** Input: previously generated tokens (starts with `[EOS]` = decoder_start_token_id=2). Each layer: masked self-attention → cross-attention (attends to encoder output) → FFN → layer norm. Output: logits `(1, T, ~32K)`.

**Autoregressive generation:** Decoder generates one token per step. Each step uses previously generated tokens as input and attends to the fixed encoder output. Stops at EOS or 210 tokens.

---

**Q: How does NNAPI provide hardware acceleration?**

NNAPI (Neural Networks API) is Android's hardware abstraction layer for ML. When ORT uses the NNAPI execution provider: (1) At session creation, ORT partitions the model graph — each op assigned to NNAPI or CPU. (2) INT8 QDQ conv2d/matmul → routed to GPU/DSP hardware (Qualcomm Adreno, Google Tensor, Hexagon DSP). (3) Unsupported ops (BiLSTM, layer_norm) → silently fall back to CPU.

Configuration: I set `use_fp16=1` (FP32 residuals run in FP16 on GPU) and `use_nchw=1` (avoids NHWC↔NCHW layout transposes at CPU-NNAPI boundaries). Without these, NNAPI was 1.77× **slower** than CPU.

---

**Q: How does session caching work?**

`OrtSessionFactory` uses a `HashMap`-based cache keyed by `SessionKey(modelAssetPath, BackendType)`:
1. **Fast path:** Check cache without lock — O(1) for cache hits (common case).
2. **Slow path:** Acquire Kotlin `Mutex` (suspending, not blocking) → re-check (double-checked locking) → create session if still missing → cache it.
3. **Backend switch:** `closeAll()` evicts all sessions. New sessions created lazily on next inference call.

Uses `Mutex` not `synchronized` because Kotlin coroutines: `synchronized` blocks the thread; `Mutex.withLock` suspends the coroutine, freeing the thread for other coroutines during the long session creation.

---

**Q: How do you handle decoder repetition loops?**

During the audit, three failure images caused the decoder to loop infinitely ("Zi Zi Zi...", "I I I I...", "JAl JAl..."). Root cause: once a repeated 2-gram appears, the attention mechanism attends to it dominantly, and argmax collapses to the same token forever.

Fix — n-gram repetition guard in `IndicTransDecoder.kt`: after every generated token, check periods 1–4. For period p, compare the last p tokens with the p tokens before them. If they match → stop decoding. Cost: O(4) per step = O(1) amortised. Stops all three failure modes without affecting valid translations.

---

### Advanced Questions

**Q: What is the O(n²) complexity and how would KV-cache fix it?**

Without KV-cache, each decoding step feeds the full growing sequence to the decoder:
- Step 0: `[2]` → 1 token × 18 layers
- Step 1: `[2, t₁]` → 2 tokens × 18 layers
- Step k: `[2, t₁, ..., tₖ]` → (k+1) tokens × 18 layers
- Total for n tokens: 1+2+…+n = n(n+1)/2 ≈ O(n²)

**KV-cache:** Self-attention computes Key and Value projections for each token. These never change for past tokens. Cache them → each new step only computes K,V for the new token (O(1)) and concatenates. Total: O(n).

**Current status:** Two-session KV-cache interface implemented (`firstStepSession` + `withPastSession`). Export script ready. But IndicTrans2's custom HuggingFace `forward()` doesn't expose `past_key_values` in its output, so the export fails. App falls back to O(n²) via null check.

---

**Q: Explain the binary protobuf parsing in your SentencePiece implementation.**

`model.SRC` is a Google Protocol Buffer binary. I parse it manually without a protobuf library:

Wire types: Type 0 (varint — variable-length 7-bits/byte), Type 2 (length-delimited — varint length + bytes), Type 5 (32-bit fixed — 4 bytes little-endian for float scores).

Structure:
```
ModelProto { repeated SentencePiece pieces = 1; }
SentencePiece { string piece=1; float score=2; uint32 type=3; }
```

Parsing: Read tag (field_number << 3 | wire_type), dispatch by field+wire type, skip unknowns. Recursively parse SentencePiece sub-messages within field 1 of ModelProto. Piece types: NORMAL (1) → add to vocab; UNKNOWN (2) → record unkScore; CONTROL (3) → skip; BYTE (6) → skip.

---

**Q: How does the BFS flood-fill work and why two thresholds?**

A simple threshold would find pixels above 0.7 but wouldn't group them into connected regions.

BFS flood-fill: (1) Iterate over all heatmap pixels. Skip if visited or score < `LOW_TEXT=0.4`. (2) Start BFS from this seed using `ArrayDeque`. (3) Expand to 4-connected neighbours if they're ≥ 0.4 and unvisited. (4) Track bounding box, area, and max score. (5) After BFS: reject if `max_score < TEXT_THRESHOLD=0.7` or `area < 10`.

**Why two thresholds?** `LOW_TEXT=0.4` discovers the full extent of text regions including low-confidence edges. `TEXT_THRESHOLD=0.7` ensures the component contains at least one high-confidence text pixel. This matches EasyOCR's reference implementation and correctly handles text with varying contrast.

**Encoding trick:** Coordinates as single integers (`r * heatW + c`) for `ArrayDeque`, avoiding object allocation for thousands of pixels.

---

**Q: What is the risk of using ICU4J vs Python IndicNLP for transliteration?**

IndicTrans2 was trained using Python's `IndicNLP` library. Android uses ICU4J `Transliterator` (bundled, no extra dependency). ICU4J and IndicNLP may produce **different** Devanagari outputs for the same Bengali/Kannada/Tamil input due to differences in handling conjunct consonants, nukta-modified characters, and complex syllable sequences.

**Impact:** If transliteration diverges from training data, the tokeniser produces different token IDs → encoder generates different hidden states → decoder produces degraded or wrong translations. This is a **silent** quality degradation — no error is thrown.

**Mitigation (pending):** Compare ICU4J output against IndicNLP for 50+ samples per language, measuring character-level accuracy. If divergence is significant, implement custom transliteration rules.

---

**Q: How does your benchmark eliminate JVM warmup noise?**

Three mechanisms: (1) **Warm-up pass** — one complete pipeline run before timing begins. Loads all ONNX sessions, triggers JIT compilation, populates CPU caches. Timings discarded. (2) **3-pass measurement** — run three timed passes. Trim the minimum and maximum wall-clock times; use the middle value. Removes outliers from GC pauses, OS scheduling jitter, thermal throttling. (3) **Per-stage instrumentation** — `PerformanceTracker` records start/end timestamps for each of the 6 stages independently via `onStageStart()` / `onStageEnd()` hooks.

---

**Q: Why is `decoder_start_token_id = 2` (EOS) — isn't that counterintuitive?**

Yes, but it is a Fairseq convention that IndicTrans2 inherits. In Fairseq encoder-decoder models, the decoder starts from the EOS token used as a sentinel to avoid introducing an additional special token. Position 0 always sees token ID 2 in training. The leading 2 is stripped during decode — `IndicTransTokenizer.decode()` skips BOS, EOS, and PAD tokens. Confirmed in `generation_config.json` (`"decoder_start_token_id": 2`).

---

**Q: Why remove XNNPACK?**

XNNPACK is optimised for **float32** operations on ARM CPUs. Our models are **INT8 quantised**. When XNNPACK encounters an INT8 QDQ convolution (`QuantizeLinear → Conv → DequantizeLinear`), it logs "unsupported data type: QINT8→QUINT8" and falls back to the CPU EP. Zero operations are accelerated. XNNPACK still adds EP-selection overhead for every node (checking if it can handle the op, then rejecting). Removing XNNPACK entirely eliminates this overhead.

---

**Q: How do OCR bounding boxes align after the image is resized for CRAFT?**

CRAFT runs on a resized image (≤1280px), different from the original. I track the resize scale factors:
```kotlin
val scaleX = originalWidth.toFloat() / resizedWidth
val scaleY = originalHeight.toFloat() / resizedHeight
```
The heatmap is at half resolution of the CRAFT input, so coordinate mapping is:
```kotlin
val originalX = heatmapX * 2 * scaleX   // ×2: heatmap→CRAFT input; ×scaleX: input→original
val originalY = heatmapY * 2 * scaleY
```
This mapping is applied in `extractBoxes()` after BFS and NMS, ensuring returned bounding boxes are in original image coordinates for accurate cropping.

---

**Q: What happens if the image has unsupported language text?**

The pipeline attempts to process it with the selected language's recogniser, producing low-confidence or garbage text. Quality gates handle most cases:
1. CTC confidence < −6.0 → crop discarded
2. UNK rate > 50% → segment skipped
3. N-gram repetition guard → stops decode loops from garbage input

The app returns empty or partial translation instead of crashing. Future improvement: automatic language detection before recognition.

---

**Q: Emulator vs real device — what are the differences?**

1. **NNAPI:** Emulators have no GPU/NPU hardware. NNAPI falls back to Android's reference CPU driver — **slower** than ORT's CPU EP. Benchmark would show NNAPI > CPU.
2. **ARM SIMD:** x86 emulators must translate ARM NEON through a translation layer, reducing INT8 gains.
3. **Thermal throttling:** Real devices throttle CPU under sustained load; emulators use desktop CPUs with different thermal profiles.
4. **Memory:** Emulators typically have more RAM; real devices may OOM with 640 MB of models.

For accurate EIS benchmarking, a real ARM64 device is essential.

---

**Q: If you had to reduce APK size to under 100 MB, what would you cut?**

Staged approach:
1. **Move models to CDN (~640 MB → ~10 MB APK):** Download models on first launch. Biggest win. Requires download manager + progress UI.
2. **Fewer languages initially (e.g., Hindi only):** Ship 1 recogniser instead of 5, reducing OCR models from ~330 MB to ~79 MB.
3. **On-device quantisation:** Ship FP16 models and quantise to INT8 on first launch — experimental.
4. **Model distillation:** Smaller IndicTrans2 (e.g., 50M parameters) — requires training infrastructure.
5. **Shared recogniser weights:** Hindi and Marathi already share weights; investigate Bengali/Tamil merging with quality measurement.

---

**Q: What EIS concepts does this project NOT cover?**

Honest gaps: (1) Real-time OS constraints — no hard real-time guarantees; Android is general-purpose. (2) Power consumption profiling — no battery usage measurement. (3) Hardware-software co-design — uses off-the-shelf ONNX Runtime. (4) Over-the-air model updates. (5) Sensor fusion — single modality (camera only). (6) Formal verification for correctness guarantees.

---

**Q: What are intra-op and inter-op threads, and why 4 and 1?**

- **Intra-op threads (4):** Parallelism **within** a single operator. A large matrix multiplication can split across 4 threads. 4 is optimal for quad-core ARM big cores on modern phones.
- **Inter-op threads (1):** Parallelism **between** independent operators in the graph. With inter-op > 1, ORT could execute independent graph branches simultaneously.

**Why 1 inter-op?** Most model graphs are sequential (each op depends on the previous). Multiple thread pools compete for the same thermally-limited cores. Higher counts cause context-switching overhead and thermal throttling. SEQUENTIAL execution mode prevents unnecessary parallelism.

---

**Q: What is cross-attention in the decoder, and why does it exist?**

The IndicTrans2 decoder has two attention types per layer:

1. **Masked self-attention:** Decoder attends to its own previously generated tokens. "Masked" means position i can only attend to positions ≤ i (no seeing the future). Creates left-to-right generation order.

2. **Cross-attention:** Decoder attends to the encoder's output `(1, S, 512)`. Each decoder position can attend to all source positions. This is how the decoder "reads" the source text — cross-attention weights determine which source tokens are most relevant for generating the current target token.

Both use multi-head attention: 8 heads, d_head=64. Formula: `softmax(Q·Kᵀ / √d_head) · V` where Q from decoder, K and V from encoder (cross) or decoder itself (self).

---

**Q: Why greedy decoding and not beam search?**

- **Simplicity:** Single autoregressive loop; no beam management
- **Memory:** No need to track K beam hypotheses (K × sequence length × decoder hidden state)
- **Adequate quality:** For short outputs (5–30 tokens), greedy ≈ beam search quality
- **Edge constraint:** Beam search K=5 would increase decoder compute by 5×

If the first token is wrong, greedy degrades more than beam search. But the n-gram guard catches the worst-case (infinite loops), making greedy acceptable for edge deployment.

---

*Report covers all 50 Kotlin source files, 8 ONNX models, 18 asset files, and complete implementation details of the EIS Edge Translation project.*
