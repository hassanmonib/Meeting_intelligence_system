# Meeting Intelligence System

Production-ready pipeline: **Audio → Deepgram (STT + diarization) → Structured transcript → LLM extraction → Email generation → Evaluation**.

## Setup

1. **Clone / open the project** and create a virtual environment (recommended):

   ```bash
   python -m venv .venv
   .venv\Scripts\activate   # Windows
   # source .venv/bin/activate  # macOS/Linux
   ```

2. **Install dependencies:**

   ```bash
   pip install -r requirements.txt
   ```

3. **Configure environment:** Copy `.env.example` to `.env` and set your API keys:

   - `DEEPGRAM_API_KEY` — [Deepgram](https://deepgram.com/) for transcription + diarization
   - `OPENAI_API_KEY` — [OpenAI](https://platform.openai.com/) for extraction and email generation

## Run

```bash
streamlit run app.py
```

Then: upload audio → **Transcribe** → **Extract insights** → **Generate email**. Optionally add reference transcript and/or reference extraction JSON in the sidebar to compute **WER** and **action-item F1**.

## Project structure

- `app.py` — Streamlit UI (upload, transcript, extraction, email, evaluation, download buttons)
- `config/settings.py` — Env loading (`python-dotenv`), no hardcoded secrets
- `services/` — Deepgram, LLM, extraction, email, evaluation (modular, reusable)
- `models/schemas.py` — Pydantic validation for structured extraction
- `utils/` — File and JSON helpers
- `data/sample_audio/` — Place sample audio files here if needed

## Features

- **Transcription:** Deepgram with speaker diarization; output `[{"speaker": "Speaker 1", "text": "..."}, ...]`
- **Extraction:** Deterministic JSON (summary, decisions, action items, risks, follow-up questions) with schema validation and retry
- **Email:** Formal, casual, or executive-summary tone
- **Evaluation:** WER (jiwer) and action-item precision/recall/F1 when reference is provided

## Pushing to GitHub

From the project folder, run (replace `YOUR_USERNAME/YOUR_REPO` with your repo URL):

```bash
git init
git add .
git commit -m "Initial commit: Meeting Intelligence System"
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/YOUR_REPO.git
git push -u origin main
```

`.env` is in `.gitignore` and will not be uploaded; use `.env.example` as a template for others.
