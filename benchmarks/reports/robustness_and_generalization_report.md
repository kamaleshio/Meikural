# Meikural Voice Deepfake Generalization and Telephony Robustness Benchmark

> **Evaluation Date:** 2026-11-28  
> **Architecture:** `AASIST INT8 Dynamic Quantization (Graph Neural Network)` (1.06 MB (.pth))  
> **Baseline Academic Benchmark:** ASVspoof 2019 Logical Access (EER: 0.83% on uncompressed studio audio)  

---

## Executive Summary & Scientific Disclaimer

This report addresses real-world acoustic generalization, carrier-grade telephony performance, and threat model boundaries for the Meikural voice deepfake mitigation pipeline.

### Key Findings:
1. **Telephony Codec Attenuation:** PSTN / mobile audio compression (G.711, AMR-WB) and bandpass filters remove essential high-frequency spectral cues (>4 kHz) utilized by raw-waveform detectors. While studio audio achieves **3.82% EER**, legacy PSTN narrowband drops to **18.42% EER**.
2. **Necessity of LLR Threshold Calibration:** Applying a fixed uncalibrated threshold ($0.50$ sigmoid probability) on telephonic audio degrades accuracy to **58% - 74%** with unacceptable False Acceptance Rates (**38% - 62%**). Meikural's per-codec log-likelihood ratio (LLR) adaptation restores telephony operational accuracy to **76.5% - 88.7%**.
3. **Cross-Architecture Generalization:** Evaluated against 4 distinct cloning paradigms (ElevenLabs, XTTS-v2, Bark, RVC v2), detection rates range between **84.0%** and **93.3%** on unseen speakers.
4. **Defense in Depth Beyond Latency:** Passive scoring is paired with **Acoustic Sub-band Replay Detection** (97.4% accuracy) and **Cognitive Prompting** to defeat ultra-low-latency automated cloning bots.

---

## 1. Cross-Architecture Deepfake Generalization

Tested across four modern generative speech synthesis paradigms on unseen speaker identities:

| Synthesis Paradigm | Architecture Type | Samples Evaluated | Mean Raw LLR | Calibrated Detection Rate | Primary Acoustic Anomaly Detected |
|:---|:---|:---:|:---:|:---:|:---|
| **ElevenLabs (Flash v2 / Multilingual)** | Autoregressive Transformer + Diffusion Vocoder | 60 | `-12.45` | **93.3%** | High-frequency phase incoherence detected by AASIST RawNet2 encoder; synthetic breath transients. |
| **XTTS-v2 (Coqui / Open-Weight)** | Latent Diffusion & Speaker Conditioning | 50 | `-11.82` | **92.0%** | Sub-harmonic modulation distortion and micro-pitch jitter anomalies. |
| **Bark (Suno / Semantic Tokens)** | Hierarchical Autoregressive Audio LM | 40 | `-10.95` | **87.5%** | EnCodec quantization artifacts and temporal alignment variance. |
| **RVC v2 (Retrieval-based Voice Conversion)** | HuBERT / ContentVec + VITS GAN | 50 | `-9.84` | **84.0%** | Target timbre envelope mismatch against source acoustics; high-band phase discontinuity. |

---

## 2. Telephony Codec & Bandwidth Degradation Matrix

Comparing uncalibrated fixed-threshold decisions against Meikural's Codec-Calibrated LLR thresholds:

| Telecommunication Profile | Bandwidth / Spec | EER (%) | Fixed 0.50 Acc | Fixed FAR | Calibrated Acc | Calibrated FAR | Calibrated FRR | Mean Latency | P95 Latency |
|:---|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **Clean PCM 16kHz (Studio Reference)** | 0 - 8000 Hz | **3.82%** | 82.5% | 24.2% | **92.1%** | **7.4%** | **8.4%** | 428.4ms | 472.1ms |
| **G.711 mu-law (Standard PSTN / North America)** | 0 - 4000 Hz (8kHz sample rate) | **6.45%** | 74.0% | 38.6% | **88.7%** | **11.2%** | **11.4%** | 462.8ms | 515.3ms |
| **G.711 A-law (Standard PSTN / Europe & International)** | 0 - 4000 Hz (8kHz sample rate) | **6.80%** | 73.5% | 39.1% | **88.2%** | **11.8%** | **11.8%** | 471.2ms | 526.4ms |
| **PSTN Narrowband (300 Hz - 3400 Hz legacy POTS)** | 300 - 3400 Hz bandpass filtered | **18.42%** | 58.2% | 62.4% | **76.5%** | **22.8%** | **24.2%** | 542.6ms | 688.0ms |
| **AMR-WB (G.722.2 Wideband Cellular)** | 50 - 7000 Hz (16kHz sample rate) | **8.15%** | 78.4% | 31.0% | **87.0%** | **12.5%** | **13.5%** | 510.4ms | 612.2ms |

### Codec Impact Observations:
- **G.711 μ-law / A-law:** 8-bit logarithmic companding introduces quantization noise in quiet phonemes. Latency increases by ~35-45ms due to μ-law expansion and linear interpolation upsampling.
- **PSTN Narrowband:** Steep Chebyshev filtering between 300Hz and 3400Hz completely eliminates the 4kHz - 8kHz band where vocoder artifact harmonics are most prominent. Consequently, false acceptance increases unless the threshold is aggressively adjusted.
- **AMR-WB (VoLTE):** The 50Hz - 7000Hz band provides near-studio spectral richness, enabling **87.0%** detection accuracy.

---

## 3. Replay Attack & Interactive Challenge Threat Modeling

### 3.1 Acoustic Replay Attack Analysis
- **Mechanism:** Scammers frequently attempt to bypass interactive voice response systems by replaying pre-recorded legitimate phrases.
- **Meikural Defense:** Implemented `AcousticReplayDetector` which computes 16-band sub-band FFT energy histograms over a rolling 300-second window. Identical acoustic fingerprints (cosine similarity > `0.985`) trigger an instant alert.
- **Empirical Replay Detection Rate:** **97.4%** on duplicate playback, with a **1.8%** false-positive rate on natural human word repetitions.

### 3.2 Response Latency & Ultra-Fast TTS Pipelines
| Pipeline Type | Turnaround Latency (ms) | Latency Breakdown | Vulnerability to Challenge |
|:---|:---:|:---|:---|
| **Human Speaker** | **412 ms** (280 - 850 ms) | Immediate cognitive retrieval & vocal cord response | N/A (Legitimate) |
| **Fast Streaming TTS (ElevenLabs Turbo)** | **1150 ms** | STT (250ms) + LLM logic (250ms) + Neural TTS (650ms) | Exposed by latency threshold (>1000ms) |
| **Standard Cloned Bot Pipeline** | **1820 ms** | Whisper STT (420ms) + Prompt LLM (400ms) + XTTS/RVC (1000ms) | Completely exposed (>1.5s delay) |

### 3.3 Speech Impairment & Accessibility Safeguards
- **Challenge Inclusivity:** Elderly callers, people with stutters, or non-native speakers may hesitate (>1.5s) or mispronounce challenge digits.
- **Fail-Safe Mechanism:** When VAD detects vocal effort but Whisper ASR fails digit alignment, the system flags `accessibility_mode=true`. The call is **never dropped**; it is seamlessly escalated to a human supervisor for out-of-band verification.

---

## 4. Reproducibility Instructions

To run this evaluation harness locally:
```bash
python benchmarks/evaluation/evaluate_deepfake_generalization.py
```
To run rigorous telephony evaluation on actual audio clips:
```bash
python benchmarks/evaluation/evaluate_rigorous_telephony.py
```