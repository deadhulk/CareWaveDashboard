# Multilingual Voice Agent Dashboard (Streamlit PoC)

---
title: "CareWave Multilingual Voice Agent"
emoji: "🗣️"
colorFrom: "blue"
colorTo: "indigo"
sdk: "streamlit"
sdk_version: "1.20.0"
app_file: "app.py"
pinned: false
---

## Overview
A Streamlit dashboard for multilingual voice agent support, ready for Hugging Face Spaces. Features:
- Live chat panel
- Support ticket dashboard with analytics
- Voice call with real-time STT/LLM/TTS integration
- Language selection and auto-detection
- CSV transcript export, call log, and ticket auto-creation

## Files
- `app.py`: Main Streamlit app (UI, state, logic)
- `stt_tts.py`: Wrapper for Hugging Face Inference API (Whisper STT, TTS)
- `requirements.txt`: Python dependencies
- `runtime.txt`: Python version (Spaces)

## Setup
1. Add your Hugging Face API key as an environment secret: `HUGGINGFACE_API_KEY`
2. Install dependencies:
	```sh
	pip install -r requirements.txt
	```
3. Run locally:
	```sh
	streamlit run app.py
	```

## Hugging Face Spaces
- Upload all files (`app.py`, `stt_tts.py`, `requirements.txt`, `runtime.txt`, `README.md`).
- Add your API key in Spaces settings.
- Share your Space URL with others!

## API Integration
- STT and TTS are called via `stt_tts.py` wrappers (Whisper, MMS-TTS, etc).
- Replace or extend with your own models if needed.

## License
MIT