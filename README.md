# CrisisSense: AI Emergency Triage Command Center

> This is a decision-support prototype, not a real emergency service.

**Live demo:** https://crisissense-gea3.onrender.com
(Free hosting: the first load may take about 50 seconds.)

## Problem
During floods and cyclones, control rooms receive raw citizen messages in Hindi,
romanized Bengali and English, often mixed, with typos, emoji, missing locations,
duplicates and pranks. CrisisSense turns them into a ranked, explainable,
human-verifiable action queue.

## Features
- Gemini extracts structured data: language, location (null if absent), people,
  injuries, resources needed, urgency, confidence, reason.
- Priority queue: Critical / High / Medium / Low, with a reason on every card.
- "Needs human verification" flag for unclear, suspicious or low-confidence reports,
  with working Confirm / Edit / Reject actions.
- Bulk input: up to 15 messages at once (one per line).
- Duplicate merge: reports merge only when both have the same known location.
  Reports without a location are never merged.
- Graceful fallback: retries the AI up to 3 times, then a rule-based classifier
  keeps the app working.

## Architecture
Browser (index.html) -> Flask (app.py, /analyze) -> extractor.py -> Gemini API

1. `app.py`: HTTP layer, input limits, security headers.
2. `extractor.py`: PII masking, injection detection, Gemini call with retry,
   output validation, fallback.
3. `templates/index.html`: queue UI, duplicate merge, human verification actions.

## Prompt structure
- System instruction: role, rules ("never invent facts", "unknown stays unknown"),
  and a fixed JSON schema.
- User content: the citizen message wrapped in `<message>` tags and declared as
  untrusted data. Instructions inside it are never followed.
- Temperature 0, JSON-only response mode.

## Safety and security
- Zero hallucination: missing location/people stay null / "unknown";
  every AI output is validated and normalised in code (`validate()`).
- No API keys in repo or client code: the key is read from an environment
  variable on the server. `.env` is git-ignored.
- Prompt injection: messages are treated as data, a pattern check flags
  suspicious text, and flagged reports require human verification.
- XSS: the UI renders all text with `textContent`.
- PII masking: phone numbers, emails and Aadhaar-like numbers are masked
  before being sent to the AI and before being displayed.
- Input length limits and a bulk cap of 15 messages.

## Tools used
Python, Flask, Gunicorn, Google Gemini API (google-genai), python-dotenv,
pytest, HTML/CSS/JavaScript, GitHub, Render.

## Run locally
    pip install -r requirements.txt
    # create a .env file containing: GEMINI_API_KEY=your_key
    python app.py

## Tests
    python -m pytest -q