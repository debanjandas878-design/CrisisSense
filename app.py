"""Flask web application with Gzip compression, rate limiting, and audit metrics for CrisisSense."""
import gzip
import time
from collections import defaultdict
from typing import Any
from flask import Flask, Response, jsonify, render_template, request
from extractor import extract_many, get_metrics

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024

MAX_BULK = 15
RATE_LIMIT_WINDOW = 60
RATE_LIMIT_MAX_REQ = 30
_request_log: dict[str, list[float]] = defaultdict(list)


def is_rate_limited(client_ip: str) -> bool:
    """Enforce simple in-memory sliding-window rate limiting per IP."""
    now = time.time()
    timestamps = [t for t in _request_log[client_ip] if now - t < RATE_LIMIT_WINDOW]
    _request_log[client_ip] = timestamps
    if len(timestamps) >= RATE_LIMIT_MAX_REQ:
        return True
    _request_log[client_ip].append(now)
    return False


@app.after_request
def optimize_and_secure(resp: Response) -> Response:
    """Attach strict HTTP security headers and apply Gzip compression for efficiency."""
    resp.headers["X-Content-Type-Options"] = "nosniff"
    resp.headers["X-Frame-Options"] = "DENY"
    resp.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
    resp.headers["Content-Security-Policy"] = (
        "default-src 'self'; "
        "style-src 'self' 'unsafe-inline'; "
        "script-src 'self' 'unsafe-inline'; "
        "img-src 'self' data:;"
    )

    if (
        not app.config.get("TESTING")
        and resp.status_code == 200
        and "gzip" in request.headers.get("Accept-Encoding", "").lower()
        and not resp.direct_passthrough
        and len(resp.get_data()) > 512
    ):
        compressed = gzip.compress(resp.get_data(), compresslevel=6)
        resp.set_data(compressed)
        resp.headers["Content-Encoding"] = "gzip"
        resp.headers["Content-Length"] = str(len(compressed))
        resp.headers["Vary"] = "Accept-Encoding"

    return resp


@app.route("/")
def home() -> str:
    """Render the main disaster control room dashboard."""
    return render_template("index.html")


@app.route("/analyze", methods=["POST"])
def analyze() -> tuple[Response, int] | Response:
    """Validate incoming citizen messages and run single-call batch AI triage."""
    client_ip = request.headers.get("X-Forwarded-For", request.remote_addr or "unknown")
    if is_rate_limited(client_ip):
        return jsonify({"error": "Too many requests. Please wait a minute."}), 429

    if not request.is_json:
        return jsonify({"error": "Content-Type must be application/json"}), 415

    body: dict[str, Any] = request.get_json(silent=True) or {}
    raw_input = body.get("message", "")
    if not isinstance(raw_input, str):
        return jsonify({"error": "Message must be a string"}), 400

    raw = raw_input[:5000]
    lines = [line.strip()[:1000] for line in raw.splitlines() if line.strip()][:MAX_BULK]
    if not lines:
        return jsonify({"error": "Empty message provided"}), 400

    results = extract_many(lines)
    return jsonify({"results": results})


@app.route("/metrics")
def metrics() -> Response:
    """Live operational audit metrics for control room monitoring."""
    return jsonify({"status": "healthy", "telemetry": get_metrics()})


@app.route("/health")
def health() -> Response:
    """Health check endpoint for deployment monitoring."""
    return jsonify({"status": "ok"})


if __name__ == "__main__":
    app.run(debug=False)
