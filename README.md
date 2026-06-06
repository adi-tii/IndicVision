# Edge Translation

An offline Android app that translates text in images from five Indian languages into English — entirely on-device with no internet connection.

**Pipeline:** Camera/Gallery image → CRAFT text detection → EasyOCR recognition → IndicTrans2 translation → English output

---

## Features

- **Fully offline** — all inference runs on the device, zero cloud calls
- **5 Indian languages** — Hindi, Marathi, Bengali, Kannada, Tamil
- **INT8-quantised ONNX models** via ONNX Runtime 1.20.0 (CPU + NNAPI)
- **Benchmarking screen** — per-stage latency across 6 inference stages
- **Calibration runner** — accuracy measurement against ground-truth dataset
- **Startup diagnostics** — validates all model assets before first use

---

## Tech Stack

| Layer | Technology |
|---|---|
| Language | Kotlin |
| UI | Jetpack Compose + Material 3 |
| Inference | ONNX Runtime Android 1.20.0 |
| Navigation | Navigation Compose |
| Async | Kotlin Coroutines |
| Storage | DataStore Preferences |
| Architecture | MVVM + manual dependency injection |

---

## Supported Languages

| Language | Script | ISO Code |
|---|---|---|
| Hindi | Devanagari | `hi` |
| Marathi | Devanagari | `mr` |
| Bengali | Bengali | `bn` |
| Kannada | Kannada | `kn` |
| Tamil | Tamil | `ta` |

---

## Build Requirements

- Android Studio Meerkat or later
- Android SDK 36 (`compileSdk`)
- Android SDK 29+ device or emulator (`minSdk`)
- JDK 11+
- **Model files must be placed manually** before building (see below)

---

## Model Setup

The ONNX model files (~640 MB total) are not included in this repository. You must export or download them and place them in the correct asset directories before building the APK.

### Asset directory structure required

```
app/src/main/assets/
└── models/
    ├── ocr/
    │   ├── detector_int8.onnx
    │   ├── recognizer_hi_int8.onnx
    │   ├── recognizer_mr_int8.onnx
    │   ├── recognizer_bn_int8.onnx
    │   ├── recognizer_kn_int8.onnx
    │   ├── recognizer_ta_int8.onnx
    │   └── charsets/
    │       ├── charset_devanagari.txt
    │       ├── charset_bengali.txt
    │       ├── charset_kannada.txt
    │       └── charset_tamil.txt
    └── translation/
        ├── encoder_int8.onnx
        ├── decoder_int8.onnx
        └── tokenizer/
            ├── dict.SRC.json
            ├── dict.TGT.json
            ├── model.SRC
            ├── model.TGT
            ├── generation_config.json
            └── langs.json
```

---

### OCR Models — EasyOCR

**Source:** [JaidedAI/EasyOCR](https://github.com/JaidedAI/EasyOCR)

Download the PyTorch weights:

| File | URL |
|---|---|
| `craft_mlt_25k.pth` (detector) | EasyOCR releases — `craft_mlt_25k.zip` |
| `devanagari.pth` (Hindi/Marathi) | EasyOCR model zoo |
| `bengali.pth` | EasyOCR model zoo |
| `kannada.pth` | EasyOCR model zoo |
| `tamil.pth` | EasyOCR model zoo |

After downloading, export each model to ONNX and apply INT8 quantisation:

```bash
# Install dependencies
pip install torch onnx onnxruntime easyocr

# Export CRAFT detector
python -c "
import torch, easyocr
from easyocr.craft import CRAFT
model = CRAFT()
model.load_state_dict(torch.load('craft_mlt_25k.pth', map_location='cpu'))
model.eval()
dummy = torch.randn(1, 3, 640, 640)
torch.onnx.export(model, dummy, 'detector_fp32.onnx', opset_version=11,
    input_names=['input'], output_names=['score_map'])
"

# INT8 quantise
python -m onnxruntime.quantization.quantize_static \
    --model detector_fp32.onnx --output detector_int8.onnx --quant_type QInt8
```

Repeat the recogniser export for each language `.pth` file using the EasyOCR recognition model architecture. Place the final `*_int8.onnx` files in `app/src/main/assets/models/ocr/`.

**Charset files** are extracted from the EasyOCR source at `easyocr/character/` for the respective script and placed in `app/src/main/assets/models/ocr/charsets/`.

---

### Translation Models — IndicTrans2

**Source:** [ai4bharat/indictrans2-indic-en-dist-200M](https://huggingface.co/ai4bharat/indictrans2-indic-en-dist-200M) on HuggingFace

Download the model and tokeniser files:

```bash
pip install transformers huggingface_hub

python -c "
from huggingface_hub import snapshot_download
snapshot_download('ai4bharat/indictrans2-indic-en-dist-200M',
                  local_dir='./indictrans2')
"
```

Export the encoder and decoder to ONNX, then INT8 quantise:

```bash
# Export (requires trust_remote_code=True for custom architecture)
python -c "
import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

model = AutoModelForSeq2SeqLM.from_pretrained(
    './indictrans2', trust_remote_code=True).eval()

# Export encoder
dummy_ids  = torch.zeros(1, 10, dtype=torch.long)
dummy_mask = torch.ones(1, 10, dtype=torch.long)
encoder_out = model.model.encoder(dummy_ids, dummy_mask)
torch.onnx.export(model.model.encoder, (dummy_ids, dummy_mask),
    'encoder_fp32.onnx', opset_version=14,
    input_names=['input_ids','attention_mask'],
    output_names=['last_hidden_state'],
    dynamic_axes={'input_ids':{1:'seq'},'attention_mask':{1:'seq'},
                  'last_hidden_state':{1:'seq'}})

# Export decoder (similar approach for decoder_fp32.onnx)
"

# INT8 quantise both
python -m onnxruntime.quantization.quantize_static \
    --model encoder_fp32.onnx --output encoder_int8.onnx --quant_type QInt8

python -m onnxruntime.quantization.quantize_static \
    --model decoder_fp32.onnx --output decoder_int8.onnx --quant_type QInt8
```

Place `encoder_int8.onnx` and `decoder_int8.onnx` in `app/src/main/assets/models/translation/`.

**Tokeniser files** — download directly from the HuggingFace repo and place in `app/src/main/assets/models/translation/tokenizer/`:

| File | Source |
|---|---|
| `dict.SRC.json` | HuggingFace repo |
| `dict.TGT.json` | HuggingFace repo |
| `model.SRC` | HuggingFace repo |
| `model.TGT` | HuggingFace repo |
| `generation_config.json` | HuggingFace repo |
| `langs.json` | Hand-authored — see below |

`langs.json` content (create this file manually):
```json
{
  "hi": "hin_Deva",
  "mr": "mar_Deva",
  "bn": "ben_Beng",
  "kn": "kan_Knda",
  "ta": "tam_Taml",
  "en": "eng_Latn"
}
```

---

## Build

Once all model files are in place:

```bash
./gradlew assembleDebug
```

APK output: `app/build/outputs/apk/debug/app-debug.apk`

```bash
# Install on device
adb install -r app/build/outputs/apk/debug/app-debug.apk
```

The app opens to a **Startup Diagnostics** screen that validates all asset files before allowing you to proceed. All rows must show green before the pipeline is usable.

---

## Architecture

```
UI (Jetpack Compose)
  └── ViewModel (StateFlow)
        └── Repository
              ├── EasyOcrEngine
              │     ├── CraftDetector      → detector_int8.onnx
              │     └── TextRecognizer     → recognizer_{lang}_int8.onnx
              └── IndicTransEngine
                    ├── IndicPreprocessor  (NFC + numeral norm + ICU4J transliteration)
                    ├── SentencePieceProcessor (pure-Kotlin Viterbi tokeniser)
                    ├── IndicTransEncoder  → encoder_int8.onnx
                    └── IndicTransDecoder  → decoder_int8.onnx
```

All inference runs via **ONNX Runtime Android 1.20.0** with CPU and NNAPI execution providers.

---

## Project Structure

```
app/src/main/java/com/example/edge_translation/
├── models/          Data classes + model registry + asset resolver
├── runtime/         ORT environment, session factory, backend switching
├── ocr/             CRAFT detector + EasyOCR recogniser + line merging
├── translation/     Preprocessor, tokeniser, encoder, decoder, segmenter
├── benchmark/       6-stage latency measurement + calibration runner
├── validation/      Startup asset checks + session smoke tests
├── data/            Repository layer + DataStore preferences
├── navigation/      NavGraph + Screen destinations
├── utils/           Extensions + CSV exporter
└── ui/              Compose screens + ViewModels (Translate, Benchmark, Settings, Validation)
```

---

## Known Limitations

- **Decoder O(n²) complexity** — each decoding step re-runs the full 18-layer decoder over the growing sequence. A KV-cache path is implemented in the code but requires a custom model export (the IndicTrans2 architecture does not expose `past_key_values` in its standard `forward()` output).
- **Large APK** — all models total ~640 MB. Not Play Store distributable in current form; dynamic model download would be needed for production.
- **ICU4J transliteration** — Bengali/Kannada/Tamil are transliterated to Devanagari using Android's built-in ICU4J. Fidelity against Python IndicNLP (used during model training) has not been formally validated.
- **English output only** — IndicTrans2 `indic-en` direction only.

---

## License

Source code is available for academic and research use. Model weights are subject to the licences of their respective sources:
- EasyOCR models: [Apache 2.0](https://github.com/JaidedAI/EasyOCR/blob/master/LICENSE)
- IndicTrans2: [MIT](https://huggingface.co/ai4bharat/indictrans2-indic-en-dist-200M)
