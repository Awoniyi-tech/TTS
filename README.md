# ỌRỌ̀ — Yoruba-English Voice Translation Pipeline

> **A modular, production-quality voice translation system optimized for Nigerian marketplace conversations.**

![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115-green.svg)
![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)

---

## 🎯 Problem

Nigerian e-commerce platforms need real-time voice translation between **Yoruba** and **English** for buyers and sellers. Existing solutions fail because:

- **Yoruba is tonal** — tone marks (diacritics) are the acoustic instructions for pronunciation. Generic models strip them.
- **Code-switching is common** — marketplace conversations mix Yoruba, English, and Pidgin freely ("elo ni *rice* congo mefa?").
- **Market slang** — formal translation models can't handle "congo," "derica," "abeg," or Nigerian Pidgin.

## 💡 Solution

ỌRỌ̀ (Yoruba for "speech/voice") is a **modular cascade pipeline** where each component is independently testable, measurable, and swappable:

```
Audio In → ASR → Language Detect → Translation → Diacritic Restore → TTS → Audio Out
```

### Key Innovation: The Diacritic Interceptor

The core insight: **don't force translation models to output perfect Yoruba diacritics.** Instead, insert a dedicated **Automatic Diacritic Restoration (ADR)** model between translation and TTS:

- Without ADR: "elo ni" → robotic, ambiguous TTS output
- With ADR: "ẹlòó ni" → natural, correctly toned speech

---

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                     ỌRỌ̀ Translation Pipeline                   │
│                                                                 │
│  ┌──────────┐  ┌──────────┐  ┌──────────┐  ┌───────────────┐  │
│  │   ASR    │→ │ Language  │→ │ Translate│→ │  Diacritic    │  │
│  │ (Whisper)│  │  Detect   │  │  (LLM)   │  │ Restore (mT5) │  │
│  └──────────┘  └──────────┘  └──────────┘  └──────┬────────┘  │
│       ▲                                           │            │
│       │                                           ▼            │
│  ┌────┴─────┐                              ┌──────────────┐   │
│  │  Audio   │                              │     TTS      │   │
│  │  Input   │                              │  (MMS-TTS)   │   │
│  └──────────┘                              └──────┬───────┘   │
│                                                    │           │
│                                                    ▼           │
│                                             ┌──────────────┐  │
│                                             │ Audio Output │  │
│                                             └──────────────┘  │
└─────────────────────────────────────────────────────────────────┘
```

### Model Stack

| Component | Model | Purpose |
|-----------|-------|---------|
| **ASR** | `openai/whisper-base` | Speech-to-text (upgradeable to `large-v3`) |
| **Language Detection** | `papluca/xlm-roberta-base-language-detection` | Identify source language |
| **Translation** | NLLB-200 (local) or Gemini/OpenAI API | Yoruba ↔ English translation |
| **Diacritic Restoration** | `Davlan/mT5_base_yoruba_adr` | Restore Yoruba tone marks |
| **TTS (Yoruba)** | `facebook/mms-tts-yor` | Yoruba speech synthesis |
| **TTS (English)** | `facebook/mms-tts-eng` | English speech synthesis |

---

## 🚀 Quick Start

### Prerequisites

- **Python 3.10+**
- **FFmpeg** installed and in PATH ([download](https://ffmpeg.org/download.html))
- **~5GB disk** for model downloads (first run only)

### Installation

```bash
# 1. Clone the repository
git clone https://github.com/YOUR_USERNAME/oro-voice-translation.git
cd oro-voice-translation

# 2. Create virtual environment
python -m venv venv
# Windows:
venv\Scripts\activate
# Linux/Mac:
source venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Configure environment
copy .env.example .env
# Edit .env to add API keys (optional — local models work without keys)
```

### Running the App

```bash
# Start the server
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

Visit:
- **Web UI**: [http://localhost:8000](http://localhost:8000)
- **API Docs**: [http://localhost:8000/docs](http://localhost:8000/docs)

### First Use

Models download automatically on first request (~2-5 GB total). Subsequent requests are instant.

---

## 📡 API Reference

### Full Pipeline (Audio → Audio)

```bash
curl -X POST http://localhost:8000/api/translate/audio \
  -F "audio=@recording.wav" \
  -F "source_lang=yo" \
  -F "target_lang=en"
```

### Text Translation

```bash
curl -X POST http://localhost:8000/api/translate/text \
  -H "Content-Type: application/json" \
  -d '{"text": "elo ni rice congo mefa", "source_lang": "yo", "target_lang": "en"}'
```

### Individual Services

```bash
# ASR only
curl -X POST http://localhost:8000/api/translate/asr -F "audio=@recording.wav"

# TTS only
curl -X POST http://localhost:8000/api/translate/tts \
  -H "Content-Type: application/json" \
  -d '{"text": "ẹ kú àárọ̀", "language": "yo"}'

# Diacritic restoration only
curl -X POST http://localhost:8000/api/translate/diacritics \
  -H "Content-Type: application/json" \
  -d '{"text": "elo ni"}'

# Language detection
curl -X POST http://localhost:8000/api/translate/detect-language \
  -H "Content-Type: application/json" \
  -d '{"text": "elo ni rice congo mefa"}'
```

---

## 🧪 Evaluation Framework

The project includes a rigorous evaluation framework measuring each pipeline stage independently:

| Stage | Metric | Target |
|-------|--------|--------|
| ASR | WER, CER | WER < 25% |
| Translation | BLEU, chrF, price preservation | BLEU > 30 |
| Diacritics | Diacritic Error Rate | DER < 5% |
| TTS | Quality Score, silence detection | Score > 0.7 |

### Running Evaluations

```bash
# Full pipeline evaluation
python -m evaluation.eval_pipeline

# Individual evaluations
python -c "from evaluation.eval_asr import evaluate_asr; print(evaluate_asr('evaluation/datasets/sample_eval.json'))"
```

### Evaluation Dataset

The included dataset (`evaluation/datasets/sample_eval.json`) contains 20 marketplace utterances covering:
- Pure Yoruba, pure English
- Yoruba-English code-switching
- Nigerian Pidgin
- Categories: pricing, bargaining, logistics, ordering, greetings

---

## 🧪 Tests

```bash
# Run all tests
python -m pytest tests/ -v

# Run specific test file
python -m pytest tests/test_pipeline.py -v

# With coverage
python -m pytest tests/ -v --cov=app
```

---

## 🔧 Configuration

All settings in `.env` or `config.py`:

| Variable | Default | Description |
|----------|---------|-------------|
| `WHISPER_MODEL_SIZE` | `base` | Whisper model size (`tiny`/`base`/`small`/`medium`/`large-v3`) |
| `TRANSLATION_BACKEND` | `local` | Translation backend (`local`/`gemini`/`openai`) |
| `GEMINI_API_KEY` | — | Optional: Gemini API key for better translation |
| `OPENAI_API_KEY` | — | Optional: OpenAI API key |

### Translation Backend Options

1. **Local (NLLB-200)**: Free, no API key. Good baseline, weaker on slang.
2. **Gemini**: Best for market slang and code-switching. Requires API key.
3. **OpenAI**: Strong alternative. Requires API key.

---

## 📁 Project Structure

```
TTS/
├── app/                        # FastAPI backend
│   ├── main.py                 # Server entry point
│   ├── routers/                # API endpoints
│   │   ├── translate.py        # Translation APIs
│   │   └── evaluate.py         # Evaluation APIs
│   ├── services/               # ML pipeline services
│   │   ├── asr.py              # Whisper ASR
│   │   ├── language_detect.py  # Language detection
│   │   ├── translation.py      # Multi-backend translation
│   │   ├── diacritics.py       # Diacritic Interceptor (key innovation)
│   │   ├── tts.py              # MMS-TTS synthesis
│   │   └── pipeline.py         # End-to-end orchestrator
│   ├── models/
│   │   └── model_manager.py    # Lazy-loading model registry
│   └── utils/
│       ├── audio.py            # Audio processing utilities
│       └── text.py             # Text normalization
├── evaluation/                 # Evaluation framework
│   ├── eval_asr.py             # ASR metrics (WER, CER)
│   ├── eval_translation.py     # Translation metrics (BLEU, chrF)
│   ├── eval_tts.py             # TTS quality scoring
│   ├── eval_pipeline.py        # Full pipeline evaluation
│   └── datasets/
│       └── sample_eval.json    # Marketplace evaluation dataset
├── frontend/                   # Web UI
│   ├── index.html
│   ├── index.css               # Design system
│   └── app.js                  # Frontend logic
├── tests/                      # Unit tests
│   ├── test_asr.py
│   ├── test_diacritics.py
│   ├── test_translation.py
│   └── test_pipeline.py
├── config.py                   # Centralized configuration
├── requirements.txt            # Python dependencies
├── .env.example                # Environment template
└── README.md                   # This file
```

---

## 🎨 Design Decisions

| Decision | Choice | Why |
|----------|--------|-----|
| **Modular pipeline** | ASR → Translate → ADR → TTS | Each stage testable and swappable independently |
| **Diacritic Interceptor** | Separate ADR model | Fixes root cause of bad Yoruba TTS — tone marks are acoustic instructions |
| **Measure-first evaluation** | WER/BLEU/quality per stage | Know *exactly* which stage to improve (don't waste time on TTS if ASR is the bottleneck) |
| **Graceful degradation** | Partial results > total failure | If TTS crashes, user still gets text translation |
| **Local fallback** | NLLB-200 when no API key | Project works without any external dependencies |
| **Lazy model loading** | Load on first use, cache | Don't consume 5GB RAM at startup |
| **Vocabulary biasing** | Market terms in Whisper prompt | Improves recognition of "congo," "derica," "naira" without fine-tuning |

---

## 🔮 Future Improvements

1. **Fine-tune Whisper** on Nigerian marketplace audio data (WAXAL dataset has ~1,250 hours of Yoruba)
2. **Fine-tune TTS** on clean, diacritized Yoruba audio for better tone accuracy
3. **Voice cloning** — make translated voice sound like the original speaker
4. **WebSocket streaming** — real-time translation during live conversations
5. **Speech-to-speech evaluation** — test SeamlessM4T as an alternative to the cascade pipeline
6. **Production feedback loop** — log low-confidence translations, correct weekly, retrain monthly

---

## 🤝 Continuation Guide

If another developer or AI continues this project:

### Current State
- ✅ Full modular pipeline implemented (ASR → Lang Detect → Translation → ADR → TTS)
- ✅ FastAPI backend with REST endpoints
- ✅ Premium web UI with voice recording, text input, file upload
- ✅ Evaluation framework with per-stage metrics
- ✅ Unit tests with mocking
- ✅ Configuration management via .env

### What to Work On Next
1. **Set up the Python environment** — `pip install -r requirements.txt`
2. **Run tests** — `python -m pytest tests/ -v` to verify everything works
3. **Start the server** — `uvicorn app.main:app --reload` and test in browser
4. **Fine-tuning** — If ASR/TTS quality is insufficient, use the evaluation framework to identify the bottleneck, then fine-tune that specific model
5. **Data collection** — Start the production feedback flywheel per the "Future Improvements" section

### Key Files to Understand
- `app/services/pipeline.py` — The main orchestrator
- `app/services/diacritics.py` — The key innovation (Diacritic Interceptor)
- `config.py` — All model names and tunables
- `evaluation/eval_pipeline.py` — Full evaluation suite

---

## 📄 License

MIT License — feel free to use this in your portfolio and projects.

---

*Built as a portfolio project demonstrating ML pipeline engineering, African language NLP, and production-quality system design.*
