"""
Streamlit Multilingual Voice Agent Dashboard (PoC)
- Left: Live chat panel (scrollable chat bubbles)
- Right: Tickets + analytics cards + tickets table
- Bottom-left: Start Call button, language selector, mic/call UI
- Microphone capture via streamlit-webrtc (if available) or fallback to file uploader
- STT/LLM/TTS integration points are clearly marked for you to implement
- Uses st.session_state for persistent UI state

Notes:
- Provide your API keys via environment variables:
    HUGGINGFACE_API_KEY, GEMINI_API_KEY
- This PoC focuses on UX and wiring. Replace placeholder functions with your real API calls.
"""

import os
import time
import io
import uuid
from typing import List, Dict, Any, Optional
from datetime import datetime
import base64

import streamlit as st
import pandas as pd

# Import real STT/TTS wrappers
from stt_tts import stt as hf_stt, tts as hf_tts

# Try importing streamlit-webrtc, but gracefully degrade to file uploader fallback
try:
    from streamlit_webrtc import webrtc_streamer, WebRtcMode, ClientSettings, AudioProcessorBase
    WEBSOCKET_AVAILABLE = True
except Exception:
    WEBSOCKET_AVAILABLE = False

# -------------------------
# CSS / Visual styling
# -------------------------
def inject_css():
    st.markdown(
        """
        <style>
        /* Soft blue gradient background */
        .app-bg {
            background: linear-gradient(135deg, #f0f7ff 0%, #eaf3ff 100%);
            padding: 18px;
            border-radius: 12px;
        }

        /* Card style */
        .card {
            background: white;
            border-radius: 10px;
            padding: 12px;
            box-shadow: 0 6px 18px rgba(29, 78, 216, 0.06);
        }

        /* Chat bubbles */
        .chat-list {
            max-height: 60vh;
            overflow-y: auto;
            padding: 8px;
        }
        .bubble {
            padding: 10px 14px;
            border-radius: 16px;
            margin-bottom: 8px;
            display: inline-block;
            max-width: 80%;
            word-wrap: break-word;
        }
        .bubble.user {
            background: linear-gradient(90deg,#6ee7b7,#3b82f6);
            color: white;
            float: right;
            border-bottom-right-radius: 6px;
        }
        .bubble.agent {
            background: #f1f5f9;
            color: #0f172a;
            float: left;
            border-bottom-left-radius: 6px;
        }
        .meta {
            font-size: 11px;
            color: #475569;
            margin-top: 4px;
        }
        /* Small badges */
        .badge {
            background: #eef2ff;
            color: #3730a3;
            padding: 4px 8px;
            border-radius: 999px;
            font-size: 12px;
        }

        .footer-controls {
            display: flex;
            gap: 8px;
            align-items: center;
        }
        .start-btn {
            background: #10b981;
            color: white;
            padding: 10px 16px;
            border-radius: 8px;
            border: none;
            font-weight: 600;
        }
        .stop-btn {
            background: #ef4444;
            color: white;
            padding: 8px 12px;
            border-radius: 8px;
            border: none;
            font-weight: 600;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

# -------------------------
# Session state initialization
# -------------------------
def init_state():
    if "messages" not in st.session_state:
        # Each message: {"id", "role": "user"|"agent", "text", "time"}
        st.session_state.messages = [
            {"id": str(uuid.uuid4()), "role": "agent", "text": "Hello — I'm your multilingual voice assistant. Press Start Call to begin or type below.", "time": datetime.utcnow().isoformat()}
        ]
    if "tickets" not in st.session_state:
        # Ticket fields: id, title, created_at, status, assigned_to, priority, notes
        st.session_state.tickets = []
    if "calls" not in st.session_state:
        st.session_state.calls = []  # list of call log dicts
    if "language" not in st.session_state:
        st.session_state.language = "en-IN"
    if "call_active" not in st.session_state:
        st.session_state.call_active = False
    if "call_start_time" not in st.session_state:
        st.session_state.call_start_time = None
    if "analytics" not in st.session_state:
        st.session_state.analytics = {
            "total_tickets": 0,
            "open_tickets": 0,
            "avg_resolution_mins": None,
            "calls_today": 0,
        }
    if "transcripts" not in st.session_state:
        st.session_state.transcripts = []  # list of {"call_id","transcript","time"}
    if "webrtc_buffer" not in st.session_state:
        st.session_state.webrtc_buffer = b""
    if "space_share" not in st.session_state:
        st.session_state.space_share = {"user": "", "repo": ""}

# -------------------------
# Helper placeholders for STT / LLM / TTS
# Replace these functions with actual implementations hooking into your backends/APIs.
# -------------------------
def perform_stt(audio_bytes: bytes, language_hint: Optional[str] = None) -> Dict[str, Any]:
    """
    STT using Hugging Face Inference API (Whisper)
    """
    return hf_stt(audio_bytes, language_hint)

def call_llm(prompt: str, language: str = "en") -> Dict[str, Any]:
    """
    LLM placeholder:
    - Input: transcript or prompt
    - Output: dict with keys: {"reply": "assistant reply text", "metadata": {...}}
    How to plug in:
    - Hugging Face Inference: call the text generation model (or a chat model).
    - Google Gemini: call your backend with GEMINI_API_KEY.
    """
    # TODO: Replace with real LLM call.
    reply_text = f"[Simulated Agent Reply in {language}] I heard: \"{prompt[:120]}\". If you'd like this routed, say 'assign' or 'escalate'."
    return {"reply": reply_text, "metadata": {"model": "simulated-llm"}}

def synthesize_tts(text: str, language: str = "en") -> Optional[bytes]:
    """
    TTS using Hugging Face Inference API (MMS-TTS)
    """
    return hf_tts(text, language)

# -------------------------
# Ticket creation helper
# -------------------------
def create_ticket_from_text(text: str) -> Dict[str, Any]:
    ticket_id = len(st.session_state.tickets) + 1
    title = text[:80] + ("..." if len(text) > 80 else "")
    t = {"id": ticket_id, "title": title, "created_at": datetime.utcnow().isoformat(), "status": "open", "assigned_to": None, "priority": "medium", "notes": text}
    st.session_state.tickets.append(t)
    st.session_state.analytics["total_tickets"] = len(st.session_state.tickets)
    st.session_state.analytics["open_tickets"] = sum(1 for tk in st.session_state.tickets if tk["status"] == "open")
    return t

# Check for auto-ticket keywords
AUTO_TICKET_KEYWORDS = ["assign", "escalate", "transfer", "unable"]

def check_and_create_ticket(agent_reply_text: str):
    lower = agent_reply_text.lower()
    if any(kw in lower for kw in AUTO_TICKET_KEYWORDS):
        ticket = create_ticket_from_text(agent_reply_text)
        return ticket
    return None

# -------------------------
# UI Components
# -------------------------
def render_chat_panel():
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.markdown("<h3>Live Agent</h3>", unsafe_allow_html=True)
    chat_container = st.container()
    with chat_container:
        st.markdown('<div class="chat-list">', unsafe_allow_html=True)
        for msg in st.session_state.messages:
            role_class = "user" if msg["role"] == "user" else "agent"
            timestamp = msg.get("time", "")
            bubble_html = f'''
            <div style="clear:both"></div>
            <div class="bubble {role_class}">
                {st.session_state.get("language","en-IN")} — {msg["text"]}
                <div class="meta">{msg["role"].upper()} • {timestamp}</div>
            </div>
            '''
            st.markdown(bubble_html, unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)
    # Simple text input to send a message manually
    with st.form("send_message_form", clear_on_submit=True):
        col1, col2 = st.columns([8,1])
        with col1:
            user_text = st.text_input("Type a message (or speak with Start Call)", key="text_input")
        with col2:
            submit = st.form_submit_button("Send")
        if submit and user_text:
            msg = {"id": str(uuid.uuid4()), "role": "user", "text": user_text, "time": datetime.utcnow().isoformat()}
            st.session_state.messages.append(msg)
            # Immediately call LLM for a quick typed reply (simulate)
            resp = call_llm(user_text, language=st.session_state.language)
            agent_msg = {"id": str(uuid.uuid4()), "role": "agent", "text": resp["reply"], "time": datetime.utcnow().isoformat()}
            st.session_state.messages.append(agent_msg)
            # check for ticket triggers
            ticket = check_and_create_ticket(resp["reply"])
            if ticket:
                st.success(f"Ticket #{ticket['id']} auto-created from agent reply.")
            st.experimental_rerun()

    st.markdown("</div>", unsafe_allow_html=True)

def render_metrics_cards():
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.markdown("<h4>Support Dashboard</h4>", unsafe_allow_html=True)
    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown(f'<div class="badge">Total Tickets</div>', unsafe_allow_html=True)
        st.metric("Total", st.session_state.analytics.get("total_tickets", 0))
    with col2:
        st.markdown(f'<div class="badge">Open</div>', unsafe_allow_html=True)
        st.metric("Open", st.session_state.analytics.get("open_tickets", 0))
    with col3:
        st.markdown(f'<div class="badge">Calls Today</div>', unsafe_allow_html=True)
        st.metric("Calls", st.session_state.analytics.get("calls_today", 0))
    st.markdown("</div>", unsafe_allow_html=True)

def render_tickets_table():
    st.markdown('<div class="card" style="margin-top:12px">', unsafe_allow_html=True)
    st.markdown("<h4>Live Tickets</h4>", unsafe_allow_html=True)
    if st.session_state.tickets:
        df = pd.DataFrame(st.session_state.tickets)
        st.dataframe(df)
    else:
        st.info("No live tickets yet. Tickets created by agent keywords will appear here.")
    st.markdown("</div>", unsafe_allow_html=True)

def render_call_log():
    st.markdown('<div class="card" style="margin-top:12px">', unsafe_allow_html=True)
    st.markdown("<h4>Call Log</h4>", unsafe_allow_html=True)
    if st.session_state.calls:
        df = pd.DataFrame(st.session_state.calls)
        st.dataframe(df)
    else:
        st.info("No call history yet.")
    st.markdown("</div>", unsafe_allow_html=True)

# -------------------------
# Audio capture flow
# -------------------------
# If streamlit-webrtc is available, define an audio processor to capture audio frames
if WEBSOCKET_AVAILABLE:
    class AudioRecorder(AudioProcessorBase):
        """
        Simple recorder that appends raw audio to st.session_state.webrtc_buffer.
        You may need to adapt this to your webrtc version; it's a PoC.
        """
        def __init__(self):
            self.buffer = b""

        def recv(self, frame):
            # frame is av.AudioFrame; convert to bytes
            try:
                arr = frame.to_ndarray()
                # convert numpy array to bytes (int16 little endian) - PoC
                self.buffer += arr.tobytes()
                st.session_state.webrtc_buffer = self.buffer
            except Exception:
                pass
            return frame

# Start call / stop call handlers
def start_call(use_mic: bool):
    st.session_state.call_active = True
    st.session_state.call_start_time = time.time()
    st.session_state.webrtc_buffer = b""
    st.session_state.analytics["calls_today"] = st.session_state.analytics.get("calls_today", 0) + 1

def stop_call(save_transcript: bool = True):
    st.session_state.call_active = False
    start = st.session_state.call_start_time
    duration = None
    if start:
        duration = time.time() - start
    call_id = str(uuid.uuid4())
    call_entry = {
        "call_id": call_id,
        "started_at": datetime.utcfromtimestamp(start).isoformat() if start else None,
        "duration_secs": duration,
        "language": st.session_state.language,
    }
    st.session_state.calls.append(call_entry)
    st.session_state.call_start_time = None

    # If we have an audio buffer, send it through STT -> LLM -> TTS pipeline
    audio_bytes = st.session_state.webrtc_buffer or b""
    # If using file uploader fallback, the audio_bytes will come from the uploader path (handled elsewhere)
    if audio_bytes:
        st.info("Processing captured audio (STT -> LLM -> TTS)...")
        st.session_state.status = "processing"
        # Perform STT
        stt_result = perform_stt(audio_bytes, language_hint=st.session_state.language)
        transcript = stt_result.get("text", "")
        detected_lang = stt_result.get("language", st.session_state.language)
        # Update language if detection differs
        if detected_lang and detected_lang != st.session_state.language:
            st.session_state.language = detected_lang
            st.info(f"Auto-detected language changed to {detected_lang}")

        # Save transcript into session
        st.session_state.transcripts.append({"call_id": call_id, "transcript": transcript, "time": datetime.utcnow().isoformat()})
        # Call LLM
        llm_resp = call_llm(transcript, language=detected_lang)
        agent_text = llm_resp.get("reply", "")
        # Add messages to chat
        st.session_state.messages.append({"id": str(uuid.uuid4()), "role": "user", "text": transcript, "time": datetime.utcnow().isoformat()})
        st.session_state.messages.append({"id": str(uuid.uuid4()), "role": "agent", "text": agent_text, "time": datetime.utcnow().isoformat()})
        # Ticket auto-creation
        ticket = check_and_create_ticket(agent_text)
        if ticket:
            st.success(f"Ticket #{ticket['id']} auto-created from agent reply.")

        # TTS
        tts_audio = synthesize_tts(agent_text, language=detected_lang)
        if tts_audio:
            try:
                st.audio(tts_audio)
            except Exception:
                st.warning("TTS audio returned but failed to play in browser. Save bytes and test locally.")
    else:
        st.warning("No audio data captured during call.")

# -------------------------
# UI Layout
# -------------------------
def main():
    st.set_page_config(page_title="Multilingual Voice Agent Dashboard (PoC)", layout="wide")
    inject_css()
    init_state()

    st.markdown('<div class="app-bg">', unsafe_allow_html=True)
    # Top row: Title + Share button
    header_col1, header_col2 = st.columns([8,2])
    with header_col1:
        st.title("Multilingual Voice Agent Dashboard — PoC")
        st.markdown("A Streamlit demo showing live voice -> STT -> LLM -> TTS workflow, tickets and analytics.")
    with header_col2:
        st.markdown("### Share")
        with st.form("share_form", clear_on_submit=False):
            usr = st.text_input("HF user/org", value=st.session_state.space_share.get("user",""), placeholder="huggingface-username")
            repo = st.text_input("Space repo name", value=st.session_state.space_share.get("repo",""), placeholder="voice-agent-space")
            share_submit = st.form_submit_button("Show Space URL")
            if share_submit:
                st.session_state.space_share["user"] = usr
                st.session_state.space_share["repo"] = repo
                if usr and repo:
                    url = f"https://huggingface.co/spaces/{usr}/{repo}"
                    st.success("Space URL:")
                    st.write(url)
                else:
                    st.info("Enter both user and repo to show the URL.")

    left_col, right_col = st.columns([2,1])

    # Left: Chat panel
    with left_col:
        render_chat_panel()
        # Bottom-left controls: Start Call, language selector, mic indicator, timer, Save transcript
        st.markdown('<div class="card" style="margin-top:12px">', unsafe_allow_html=True)
        st.markdown("<h4>Call Controls</h4>", unsafe_allow_html=True)
        # Language selector
        lang = st.selectbox("Language", options=["en-IN", "hi-IN", "te-IN"], index=["en-IN","hi-IN","te-IN"].index(st.session_state.language) if st.session_state.language in ["en-IN","hi-IN","te-IN"] else 0)
        st.session_state.language = lang

        # Use mic toggle
        use_mic = st.checkbox("Use Microphone (streamlit-webrtc)", value=WEBSOCKET_AVAILABLE)
        # Start / Stop buttons
        if not st.session_state.call_active:
            if st.button("Start Call", key="start_call", help="Start capturing audio from mic or upload file"):
                start_call(use_mic=use_mic)
                st.experimental_rerun()
        else:
            # Show call timer and Stop button
            elapsed = int(time.time() - st.session_state.call_start_time) if st.session_state.call_start_time else 0
            minutes, seconds = divmod(elapsed, 60)
            st.markdown(f"**Call active** • ⏱️ {minutes:02d}:{seconds:02d}")
            if st.button("Stop Call", key="stop_call", help="Stop call and process audio"):
                stop_call(save_transcript=True)
                st.experimental_rerun()

        # If call_active and using webrtc, show webrtc streamer
        if st.session_state.call_active and use_mic:
            if WEBSOCKET_AVAILABLE:
                st.markdown("Microphone active. Speak now...")
                # Note: ClientSettings may require STT to be served over HTTPS for browsers; the example is PoC
                webrtc_ctx = webrtc_streamer(
                    key="webrtc",
                    mode=WebRtcMode.SENDONLY,
                    audio_processor_factory=AudioRecorder,
                    client_settings=ClientSettings(
                        media_stream_constraints={"audio": True, "video": False}
                    ),
                    async_processing=True,
                )
                st.caption("If your browser prompts for mic access, allow it.")
            else:
                st.warning("streamlit-webrtc not available in this environment. Toggle 'Use Microphone' off to upload audio file instead.")
        # If not using mic or in fallback, allow file upload while call is active or when not
        uploaded = st.file_uploader("Upload audio (WAV/MP3) as fallback", type=["wav","mp3","m4a","ogg"])
        if uploaded and st.button("Process uploaded audio"):
            # Read bytes and run pipeline immediately
            audio_bytes = uploaded.read()
            # Save to webrtc buffer to reuse pipeline
            st.session_state.webrtc_buffer = audio_bytes
            # Simulate a call record
            st.session_state.call_start_time = time.time()
            stop_call(save_transcript=True)
            st.success("Uploaded audio processed.")
            st.experimental_rerun()

        # Save transcripts as CSV
        if st.session_state.transcripts:
            df_trans = pd.DataFrame(st.session_state.transcripts)
            csv = df_trans.to_csv(index=False).encode("utf-8")
            st.download_button("Save transcripts (CSV)", data=csv, file_name="transcripts.csv", mime="text/csv")
        else:
            st.info("No transcripts to export yet.")
        st.markdown("</div>", unsafe_allow_html=True)

    # Right: Dashboard
    with right_col:
        render_metrics_cards()
        render_tickets_table()
        render_call_log()

    st.markdown("</div>", unsafe_allow_html=True)

    # Helpful hints and secret keys usage
    st.markdown("---")
    st.markdown("Developer notes:")
    st.markdown(
        """
        - Replace perform_stt(), call_llm(), synthesize_tts() with real API calls.
        - Use environment variables: HUGGINGFACE_API_KEY, GEMINI_API_KEY
          e.g. os.environ.get("HUGGINGFACE_API_KEY")
        - For CI/Spaces: add secrets via the Spaces settings (or use a small backend to avoid exposing keys).
        - streamlit-webrtc requires proper client settings and sometimes configuration for secure contexts.
        """
    )

if __name__ == "__main__":
    main()