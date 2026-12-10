from flask import Flask, request, jsonify, render_template
from extractor import extract

app = Flask(__name__)
MAX_BULK = 15


@app.after_request
def security_headers(resp):
    resp.headers["X-Content-Type-Options"] = "nosniff"
    resp.headers["X-Frame-Options"] = "DENY"
    return resp


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/analyze", methods=["POST"])
def analyze():
    body = request.get_json(silent=True) or {}
    raw = str(body.get("message", ""))[:3000]
    # Bulk: one message per line (up to 15)
    lines = [l.strip()[:1000] for l in raw.splitlines() if l.strip()][:MAX_BULK]
    if not lines:
        return jsonify({"error": "empty message"}), 400
    return jsonify({"results": [extract(l) for l in lines]})


@app.route("/health")
def health():
    return jsonify({"status": "ok"})


if __name__ == "__main__":
    app.run(debug=False)