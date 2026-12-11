# CrisisSense: AI Emergency Triage Command Center

> This is a decision-support prototype, not a real emergency service.

**Live demo:** https://onrender.com  
*(Free hosting: the first load may take about 50 seconds.)*

## Problem
During floods and cyclones, control rooms receive raw citizen messages in Hindi, romanized Bengali, and English—often mixed, with typos, emoji, missing locations, duplicates, and pranks. CrisisSense turns them into a ranked, explainable, human-verifiable action queue.

## Features
- **Multilingual UI & AI Extraction:** Supports English, বাংলা (Bengali), and हिन्दी (Hindi), plus **Voice SOS** speech-to-text input. Gemini extracts structured intelligence: `language`, `location` (`null` if absent), `people_count`, `injuries`, `resources_needed`, `urgency`, `confidence`, and `reason`.
- **Single-Call Batch Processing:** Processes up to 15 messages in a single Gemini API call backed by a thread-safe `OrderedDict` LRU cache for ultra-low latency.
- **Live Rescue Metrics & Filtering:** Tracks real-time severity counts, **People Trapped** totals, one-click priority filtering with a **Back to All Reports** control, **Quick SOS Sample Inserts**, and **CSV Report Export**.
- **Human-in-the-Loop Verification:** Flags unclear, location-missing, suspicious, or low-confidence (`< 0.6`) reports with `"Needs human verification"` and working **Confirm / Edit / Reject** actions.
- **Smart Duplicate Merge:** Reports merge only when both share the same known location; reports without a location are never merged.
- **Graceful Fallback:** Retries the Gemini API with exponential backoff, then seamlessly switches to a deterministic rule-based classifier so the control room never goes offline.

## Architecture
`Browser (index.html)` -> `Flask (app.py, /analyze)` -> `extractor.py` -> `Gemini API`

1. **`app.py`**: HTTP layer, per-IP sliding-window rate limiting, `16KB` payload caps, input sanitization, and strict HTTP security headers.
2. **`extractor.py`**: PII masking, prompt injection detection, thread-safe `OrderedDict` LRU caching, single-call batch Gemini extraction, schema validation, and rule-based fallback.
3. **`templates/index.html`**: Accessible multilingual queue UI, Voice SOS, duplicate merge engine, CSV export, and human verification workflow.

## Safety and Security
- **Zero Hallucination:** Missing locations and casualty counts remain `null` / `"unknown"`; every LLM output is strictly validated and normalized in code (`validate()`).
- **Secrets Management:** No API keys exist in the repository or client code; keys are loaded via server environment variables and `.env` is git-ignored.
- **Prompt Injection Defense:** Messages are isolated inside `<message>` tags as untrusted data, regex heuristics flag adversarial commands, and flagged reports automatically require human verification.
- **XSS & Header Protection:** The UI renders all user text safely via `textContent`, backed by `Content-Security-Policy`, `X-Frame-Options: DENY`, and `X-Content-Type-Options: nosniff`.
- **PII Masking:** Indian phone numbers, email addresses, and Aadhaar-like IDs are redacted before external API calls and UI display.

## Tools Used
Python 3, Flask, Gunicorn (`gthread`), Google Gemini API (`google-genai`), `python-dotenv`, `pytest`, HTML5/CSS3/JavaScript (Web Speech API), GitHub, Render.

## Run Locally
```bash
pip install -r requirements.txt
# Create a .env file containing: GEMINI_API_KEY=your_key
python app.py
```

## Tests
```bash
python -m pytest -q
```
