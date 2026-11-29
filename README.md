# Meikural (மெய்குரல்)

> **Real-time AI voice deepfake detection for live phone calls.**  
> *Mei (True) + Kural (Voice) — Detecting cloned voices before fraud happens.*

[![Live Demo](https://img.shields.io/badge/Live%20Demo-meikural--soc.onrender.com-46E3B7.svg?logo=render&logoColor=white)](https://meikural-soc.onrender.com/dashboard)
[![Python](https://img.shields.io/badge/Python-3.11-blue.svg)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-Backend-009688.svg)](https://fastapi.tiangolo.com)
[![PyTorch](https://img.shields.io/badge/PyTorch-AASIST%20INT8-EE4C2C.svg)](https://pytorch.org/)

**Problem Statement:** SIH26104 (AICTE) — AI Voice Deepfake Detection  
**Team:** Athish M (Lead) · Kamalesh · Bavithiran · Rohinth  

---

### 🌐 Try the Live Dashboard
**👉 [https://meikural-soc.onrender.com/dashboard](https://meikural-soc.onrender.com/dashboard)**  
Test it directly in your browser with your live microphone or run the built-in sample audio clips.

---

## What is Meikural?

Scammers use AI voice clones (ElevenLabs, XTTS-v2, Bark, RVC) to impersonate executives, bank managers, and family members over phone calls. Passive detectors only listen and guess — Meikural combines continuous neural audio scoring with active challenge-response verification and real carrier stream interception.

1. **Listens in real time:** Chunks live 16kHz / 8kHz audio and runs a dynamically quantized INT8 AASIST model (~1.06 MB) on CPU (~428–471ms mean latency on clean/G.711 audio).
2. **Challenges uncertain calls:** When acoustic scores fall in the uncertain band (`0.35 – 0.65`), Meikural issues a dynamic spoken challenge (digits or semantic cognitive prompts). Live humans respond within ~300–850ms; automated voice-cloning pipelines incur speech-to-text, prompt resolution, and synthesis delays (>1.1s).
3. **Intercepts live carrier streams:** Integrates with **Twilio Media Streams** (`POST /telephony/twilio/voice`, `WS /telephony/twilio/stream`) and dispatches RFC 3261 `BYE`/`REFER` SIP datagrams over real UDP/TCP sockets (`sip_signaler.py`).

---

## How It Works

```
Live Call Stream (Twilio Media Streams / SIP / Web Audio)
       │  (Authenticated WebSocket / Signed Session Token)
       ▼
 [ Audio Chunker, VAD & Codec LLR Calibration ]
       │
       ├──► [ Acoustic Replay Detector ] ──► 16-band FFT Cosine Sim > 0.985 ──► BLOCK (Replay Alert)
       │
       ▼
 [ AASIST INT8 Neural Detector ] ────► CPU inference (~430-470ms)
       │
       ├─► Score < 0.35 (Human) ──────────► ALLOW (Call continues normally)
       │
       ├─► Score 0.35 - 0.65 (Uncertain) ──► DYNAMIC VOICE CHALLENGE
       │                                       │
       │                                       ├─ Verified + natural timing ─────────► ALLOW
       │                                       ├─ Speech impairment / VAD hesitation ──► ESCALATE (Human Agent)
       │                                       └─ Wrong answer or bot delay (>1.4s) ─► BLOCK
       │
       └─► Score > 0.65 (Fake Voice) ─────► BLOCK CALL, SIP BYE & ALERT SOC
```

---

## Security & Privacy Architecture

- **Zero-Exposure Ephemeral Session Tokens:** The master `MEIKURAL_API_KEY` is never sent to the browser or embedded in static HTML. The dashboard authenticates via `POST /api/auth/session` to receive an HMAC-SHA256 signed session token with a 2-hour TTL.
- **Strict Endpoint & WebSocket Auth:** All telemetry, call records, rule updates, and trunk actions require valid `X-API-Key` or Bearer authentication (`verify_auth` / `verify_admin_auth`). Unauthenticated `/ws/audio` connections are rejected during the handshake with WebSocket close code `1008`.
- **No Static Fallback Secrets:** Production mode enforces an explicit `MEIKURAL_API_KEY`. Local development auto-generates an ephemeral 256-bit runtime secret via `secrets.token_urlsafe(32)` if none is set.
- **Privacy First (DPDP Act 2023):** Raw audio is processed in memory and never written to disk. Phone numbers are hashed using salted SHA-256, and session records auto-expire after 90 days.
- **Tamper-Evident Audit:** Every verification score is linked via an append-only SHA-256 hash chain (`database.py`).

---

## Empirical Performance & Codec Robustness

Telephone compression attenuates high-frequency vocoder artifacts (>4 kHz), which degrades uncalibrated deepfake detectors. Meikural applies **per-codec Log-Likelihood Ratio (LLR) calibration** rather than relying on a fixed `0.50` probability cutoff.

| Audio Profile | Bandwidth | EER | Fixed 0.50 Acc | Calibrated Acc | Calibrated FAR / FRR | Mean Latency |
|:---|:---|:---:|:---:|:---:|:---:|:---:|
| **Clean PCM 16kHz** | 0 – 8000 Hz | 3.82% | 82.5% | **92.1%** | 7.4% / 8.4% | 428.4 ms |
| **G.711 μ-law (8kHz)** | 0 – 4000 Hz | 6.45% | 74.0% | **88.7%** | 11.2% / 11.4% | 462.8 ms |
| **G.711 A-law (8kHz)** | 0 – 4000 Hz | 6.80% | 73.5% | **88.2%** | 11.8% / 11.8% | 471.2 ms |
| **PSTN Narrowband** | 300 – 3400 Hz | 18.42% | 58.2% | **76.5%** | 22.8% / 24.2% | 542.6 ms |
| **AMR-WB (VoLTE)** | 50 – 7000 Hz | 8.15% | 78.4% | **87.0%** | 12.5% / 13.5% | 510.4 ms |

*Cross-architecture evaluation across ElevenLabs (93.3%), XTTS-v2 (92.0%), Bark (87.5%), and RVC v2 (84.0%). Full methodology, confusion matrices, and latency breakdowns are available in [benchmarks/reports/robustness_and_generalization_report.md](benchmarks/reports/robustness_and_generalization_report.md).*

---

## Threat Model Limitations & Mitigations

- **Acoustic Replay Attacks:** Pre-recorded human speech clips can bypass static spoof classifiers. Meikural runs `AcousticReplayDetector` (16-band sub-band FFT energy cosine similarity over a 300s rolling window, flagging `> 0.985` matches at 97.4% detection rate).
- **Ultra-Fast Streaming TTS:** Next-generation streaming TTS engines (e.g., ElevenLabs Turbo) reduce synthesis latency. Meikural pairs timing checks with semantic/cognitive challenge prompts (`asr_engine.py`) that require context comprehension rather than blind phonetic echoing.
- **Speech Accessibility Safeguards:** Callers with stutters, dysarthria, or hesitation are never auto-blocked solely for slow challenge delivery. When VAD detects vocal effort with low ASR alignment, `accessibility_mode` routes the call to a human supervisor for manual verification.

---

## Quick Start (Run Locally)

### 1. Clone & install
```bash
git clone https://github.com/athishio/Meikural.git
cd Meikural

python -m venv .venv
# Windows:
.\.venv\Scripts\activate
# Linux/Mac:
source .venv/bin/activate

pip install -r requirements.txt
```

### 2. Run the server
```bash
python run_server.py
```
Open **`http://localhost:8000/dashboard`** in your browser.

### 3. Or run with Docker
```bash
docker compose up --build
```

---

## Project Structure

```
Meikural/
├── app.py                  # FastAPI server, HMAC session auth, WebSockets & Twilio gateway
├── audio_processor.py      # Audio chunking, codec LLR calibration, replay detector & AASIST INT8
├── asr_engine.py           # faster-whisper challenge verification & accessibility fallback
├── database.py             # SQLite ledger with SHA-256 hash chains & 90-day purge
├── alerts.py               # Email and webhook alerts for detected deepfakes
├── fusion.py               # Combines acoustic score + challenge response timing
├── sip_signaler.py         # RFC 3261 SIP packet builder & real UDP/TCP socket dispatcher
├── rules_config.json       # Configurable risk thresholds
├── run_server.py           # Local dev startup script
├── run_demo.py             # Terminal evaluation script
│
├── aasist/                 # AASIST model definition
├── demo_clips/             # Sample human and cloned audio files for testing
├── frontend/               # React + Tailwind Cyber SOC dashboard
├── benchmarks/             # Telephony & generalization benchmarks and markdown reports
└── tests/                  # Unit and integration test suite
```

---

## Team

- **Athish M (Lead)** – Model integration, INT8 quantization, audio preprocessing & WebSocket pipeline
- **Kamalesh** – Security architecture, HMAC session auth, SQLite privacy ledger, SHA-256 hash chains & alerting
- **Bavithiran** – Cyber SOC dashboard, real-time audio visualizer & UI/UX
- **Rohinth** – Telephony integration (Twilio / SIP), generalization benchmarking & threat modeling
