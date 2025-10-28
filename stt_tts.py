import os
import requests
from typing import Optional, Dict, Any

# Hugging Face Inference API endpoints
HF_WHISPER_MODEL = "openai/whisper-large-v3"  # Change to your preferred model
HF_TTS_MODEL = "facebook/mms-tts-eng"         # Change to your preferred model
HF_API_URL = "https://api-inference.huggingface.co/models/"
HF_API_KEY = os.environ.get("HUGGINGFACE_API_KEY")

HEADERS = {"Authorization": f"Bearer {HF_API_KEY}"} if HF_API_KEY else {}

# Speech-to-Text (STT) using Hugging Face Whisper

def stt(audio_bytes: bytes, language: Optional[str] = None) -> Dict[str, Any]:
    url = HF_API_URL + HF_WHISPER_MODEL
    payload = audio_bytes
    params = {}
    if language:
        params["language"] = language
    try:
        response = requests.post(url, headers=HEADERS, data=payload, params=params)
        response.raise_for_status()
        result = response.json()
        text = result.get("text", "")
        detected_lang = result.get("language", language or "en")
        return {"text": text, "language": detected_lang}
    except Exception as e:
        return {"text": "[STT error]", "language": language or "en", "error": str(e)}

# Text-to-Speech (TTS) using Hugging Face TTS

def tts(text: str, language: Optional[str] = None) -> Optional[bytes]:
    url = HF_API_URL + HF_TTS_MODEL
    payload = {"inputs": text}
    try:
        response = requests.post(url, headers=HEADERS, json=payload)
        response.raise_for_status()
        # HF TTS returns audio as base64 in 'audio' or 'data' field
        result = response.json()
        audio_b64 = result.get("audio") or result.get("data")
        if audio_b64:
            import base64
            return base64.b64decode(audio_b64)
        return None
    except Exception as e:
        return None
