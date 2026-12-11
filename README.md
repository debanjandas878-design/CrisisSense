# CrisisSense: AI Emergency Triage Command Center

> This is a decision-support prototype, not a real emergency service.

**Live demo:** https://crisissense-gea3.onrender.com  
*(Free hosting: the first load may take about 50 seconds.)*

## Problem
During floods and cyclones, control rooms receive raw citizen messages in Hindi, romanized Bengali, and English—often mixed, with typos, emoji, missing locations, duplicates, and pranks. CrisisSense turns them into a ranked, explainable, human-verifiable action queue.

## Features
- **Multilingual UI & AI Extraction:** Supports English, বাংলা (Bengali), and हिन्दी (Hindi). Gemini extracts structured intelligence: `language`, `location` (`null` if absent), `people_count`, `injuries`, `resources_needed`, `urgency`, `confidence`, and `reason`.
- **Priority Queue:** Automatically ranks reports into `Critical`, `High`, `Medium`, and `Low` with a clear explanation on every card.
- **Human-in-the-Loop Verification:** Flags unclear, location-missing, suspicious, or low-confidence (`< 0.6`) reports with `"Needs human verification"` and working **Confirm / Edit / Reject** actions.
- **High-Throughput Bulk Input:** Processes up to 15 messages at once concurrently using `ThreadPoolExecutor` and thread-safe LRU caching.
- **Smart Duplicate Merge:** Reports merge only when both share the same known location; reports without a location are never merged.
- **Graceful Fallback:** Retries the Gemini API with exponential backoff, then seamlessly switches to a deterministic rule-based classifier so the control room never goes offline.

## Architecture
`Browser (index.html)` -> `Flask (app.py, /analyze)` -> `extractor.py` -> `Gemini API`

1. **`app.py`**: HTTP layer, per-IP sliding-window rate limiting, payload size caps (`16KB`), input limits, and strict HTTP security headers.
2. **`extractor.py`**: PII masking, prompt injection detection, thread-safe `OrderedDict` LRU caching, parallel Gemini execution (`ThreadPoolExecutor`), schema validation, and rule-based fallback.
3. **`templates/index.html`**: Accessible multilingual queue UI, duplicate merge engine, and human verification workflow.

## Prompt Structure
- **System Instruction:** Defines control-room role, strict anti-hallucination rules (*"never invent facts"*, *"unknown stays unknown"*), and a fixed JSON schema.
- **User Content Sandboxing:** Citizen messages are wrapped in `<message>` tags and explicitly declared as untrusted public data so embedded instructions are never executed.
- **Deterministic Config:** Runs at `temperature=0` with `application/json` response mode enforced.

## Safety and Security
- **Zero Hallucination:** Missing locations and casualty counts remain `null` / `"unknown"`; every LLM output is strictly validated and normalized in code (`validate()`).
- **Secrets Management:** No API keys exist in the repository or client code; keys are loaded via server environment variables and `.env` is git-ignored.
- **Prompt Injection Defense:** Messages are isolated as untrusted data, regex heuristics flag adversarial commands, and flagged reports automatically require human verification.
- **XSS & Header Protection:** The UI renders all user text safely via `textContent`, backed by `Content-Security-Policy`, `X-Frame-Options: DENY`, and `X-Content-Type-Options: nosniff`.
- **PII Masking:** Indian phone numbers, email addresses, and Aadhaar-like IDs are redacted before external API calls and UI display.
- **Abuse & DoS Prevention:** Enforces per-IP rate limiting, `16KB` request size limits, per-line character caps, and a bulk cap of 15 messages.

## Tools Used
Python 3, Flask, Gunicorn (`gthread`), Google Gemini API (`google-genai`), `python-dotenv`, `pytest`, HTML5/CSS3/JavaScript, GitHub, Render.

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
