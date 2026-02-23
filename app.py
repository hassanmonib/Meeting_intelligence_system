"""
Meeting Intelligence System — Streamlit frontend.

Workflow: Upload audio → Transcribe → Extract → Generate email → Evaluate (if reference provided).
"""

import json
import logging
import sys
from pathlib import Path

import streamlit as st

# Project root on path
ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

try:
    import deepgram  # noqa: F401
except ModuleNotFoundError:
    print(
        "Missing dependency: deepgram. Install with:\n"
        "  pip install deepgram-sdk\n"
        "Or: pip install -r requirements.txt\n"
        "Use the same Python environment for pip and for 'streamlit run app.py'.",
        file=sys.stderr,
    )
    sys.exit(1)

from config import DEEPGRAM_API_KEY, OPENAI_API_KEY
from services import (
    DeepgramService,
    EmailService,
    ExtractionService,
    LLMService,
    compute_wer,
    evaluate_action_items,
)
from utils.file_utils import get_audio_suffix, save_upload_to_temp
from utils.json_utils import parse_json_safe

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    stream=sys.stderr,
)
logger = logging.getLogger(__name__)

# Page config
st.set_page_config(
    page_title="Meeting Intelligence System",
    page_icon="🎙️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Session state keys
KEY_TRANSCRIPT = "transcript"
KEY_EXTRACTION = "extraction"
KEY_EMAIL = "email"
KEY_REFERENCE_TRANSCRIPT = "reference_transcript"
KEY_REFERENCE_EXTRACTION = "reference_extraction"
KEY_AUDIO_PATH = "audio_path"


def ensure_services():
    """Lazy-init services and cache in session state."""
    if "deepgram" not in st.session_state:
        st.session_state.deepgram = DeepgramService()
    if "llm" not in st.session_state:
        st.session_state.llm = LLMService()
    if "extraction" not in st.session_state:
        st.session_state.extraction_svc = ExtractionService(llm_service=st.session_state.llm)
    if "email" not in st.session_state:
        st.session_state.email_svc = EmailService(llm_service=st.session_state.llm)
    return (
        st.session_state.deepgram,
        st.session_state.extraction_svc,
        st.session_state.email_svc,
    )


def run_transcribe(audio_path: str) -> list[dict]:
    """Run Deepgram transcription; return transcript segments."""
    deepgram, _, _ = ensure_services()
    return deepgram.transcribe(audio_path)


def run_extract(transcript: list[dict]) -> dict:
    """Run extraction; return structured dict."""
    _, extraction_svc, _ = ensure_services()
    return extraction_svc.extract(transcript)


def run_email(structured_data: dict, tone: str) -> str:
    """Generate follow-up email."""
    _, _, email_svc = ensure_services()
    return email_svc.generate_email(structured_data, tone=tone)


def main():
    st.title("🎙️ Meeting Intelligence System")
    st.markdown("Upload meeting audio to transcribe, extract insights, and generate follow-up emails.")

    if not DEEPGRAM_API_KEY or not OPENAI_API_KEY:
        st.error("Configure `DEEPGRAM_API_KEY` and `OPENAI_API_KEY` in `.env` to use this app.")
        st.stop()

    # Sidebar: optional reference for evaluation
    with st.sidebar:
        st.header("Evaluation (optional)")
        st.caption("Provide reference transcript and/or extraction JSON to compute WER and F1.")
        ref_transcript = st.text_area(
            "Reference transcript (for WER)",
            height=120,
            key="ref_transcript",
            placeholder="Paste ground truth transcript text...",
        )
        ref_extraction_str = st.text_area(
            "Reference extraction JSON (for action-item F1)",
            height=120,
            key="ref_extraction",
            placeholder='{"action_items": [{"task": "...", "assigned_to": "...", "deadline": "..."}]}',
        )
        if ref_transcript:
            st.session_state[KEY_REFERENCE_TRANSCRIPT] = ref_transcript.strip()
        else:
            st.session_state[KEY_REFERENCE_TRANSCRIPT] = None
        ref_extraction = parse_json_safe(ref_extraction_str) if ref_extraction_str else None
        st.session_state[KEY_REFERENCE_EXTRACTION] = ref_extraction

    # Section 1: Upload
    st.header("1️⃣ Upload audio")
    uploaded = st.file_uploader(
        "Choose an audio file",
        type=["wav", "mp3", "m4a", "ogg", "webm", "flac", "mp4"],
        key="audio_upload",
    )

    audio_path = None
    if uploaded:
        suffix = get_audio_suffix(uploaded.name)
        audio_path = save_upload_to_temp(uploaded, suffix=suffix)
        st.session_state[KEY_AUDIO_PATH] = str(audio_path)
        st.success(f"Uploaded: {uploaded.name}")

    # Section 2: Transcribe
    st.header("2️⃣ Transcript (speaker-tagged)")
    if audio_path and st.button("Transcribe", key="btn_transcribe"):
        with st.spinner("Transcribing with Deepgram (diarization enabled)…"):
            try:
                transcript = run_transcribe(audio_path)
                st.session_state[KEY_TRANSCRIPT] = transcript
            except Exception as e:
                logger.exception("Transcription failed")
                st.error(f"Transcription failed: {e}")
                transcript = None
        if transcript:
            st.session_state[KEY_TRANSCRIPT] = transcript

    transcript = st.session_state.get(KEY_TRANSCRIPT)
    if transcript:
        for seg in transcript:
            st.markdown(f"**{seg.get('speaker', 'Unknown')}:** {seg.get('text', '')}")
        full_text = " ".join(s.get("text", "") for s in transcript)
        st.download_button(
            "Download transcript (plain text)",
            data=full_text,
            file_name="transcript.txt",
            mime="text/plain",
            key="dl_transcript",
        )

    # Section 3: Extract
    st.header("3️⃣ Structured extraction")
    if transcript and st.button("Extract insights", key="btn_extract"):
        with st.spinner("Extracting with LLM…"):
            try:
                extraction = run_extract(transcript)
                st.session_state[KEY_EXTRACTION] = extraction
            except Exception as e:
                logger.exception("Extraction failed")
                st.error(f"Extraction failed: {e}")
                extraction = None
        if extraction:
            st.session_state[KEY_EXTRACTION] = extraction

    extraction = st.session_state.get(KEY_EXTRACTION)
    if extraction:
        st.json(extraction)
        st.download_button(
            "Download extraction (JSON)",
            data=json.dumps(extraction, indent=2),
            file_name="extraction.json",
            mime="application/json",
            key="dl_extraction",
        )

    # Section 4: Email
    st.header("4️⃣ Follow-up email")
    tone = st.selectbox(
        "Tone",
        options=["formal", "casual", "executive summary"],
        index=0,
        key="email_tone",
    )
    if extraction and st.button("Generate email", key="btn_email"):
        with st.spinner("Generating email…"):
            try:
                email_body = run_email(extraction, tone)
                st.session_state[KEY_EMAIL] = email_body
            except Exception as e:
                logger.exception("Email generation failed")
                st.error(f"Email generation failed: {e}")
                email_body = None
        if email_body:
            st.session_state[KEY_EMAIL] = email_body

    email_body = st.session_state.get(KEY_EMAIL)
    if email_body:
        st.text_area("Email body", value=email_body, height=280, disabled=True, key="email_display")
        st.download_button(
            "Download email",
            data=email_body,
            file_name="follow_up_email.txt",
            mime="text/plain",
            key="dl_email",
        )

    # Section 5: Evaluation
    st.header("5️⃣ Evaluation metrics")
    ref_transcript = st.session_state.get(KEY_REFERENCE_TRANSCRIPT)
    ref_extraction = st.session_state.get(KEY_REFERENCE_EXTRACTION)

    if transcript and ref_transcript:
        full_text = " ".join(s.get("text", "") for s in transcript)
        wer = compute_wer(ref_transcript, full_text)
        st.metric("Word Error Rate (WER)", f"{wer:.4f}")
        st.caption("Lower is better; 0 = perfect match to reference.")

    if extraction and ref_extraction:
        metrics = evaluate_action_items(extraction, ref_extraction)
        col1, col2, col3 = st.columns(3)
        col1.metric("Precision", f"{metrics['precision']:.4f}")
        col2.metric("Recall", f"{metrics['recall']:.4f}")
        col3.metric("F1 Score", f"{metrics['f1_score']:.4f}")
        st.caption("Action item extraction vs. reference JSON.")

    if not ref_transcript and not ref_extraction:
        st.info("Add reference transcript and/or extraction JSON in the sidebar to see WER and F1 metrics.")


if __name__ == "__main__":
    main()
