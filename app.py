import re
from flask import Flask, request, jsonify, render_template
from extractor import extract

app = Flask(__name__)
MAX_BULK = 15

PRIORITY_RANK = {"Critical": 4, "High": 3, "Medium": 2, "Low": 1}


def normalize_location(loc):
    if not loc or str(loc).strip().lower() in ["unknown", "none", ""]:
        return ""
    text = str(loc).lower().strip()
    noise_words = [
        "er kache", "er pashe", "er samne", "near", "beside",
        "in front of", "at", "in", "area", "side", "station"
    ]
    for word in noise_words:
        text = re.sub(r'\b' + re.escape(word) + r'\b', '', text)
    return re.sub(r'\s+', ' ', text).strip()


def merge_results(results):
    merged = []
    for item in results:
        norm_loc = normalize_location(item.get("location"))
        matched = None

        # Only attempt to merge if location is known and not empty
        if norm_loc:
            for existing in merged:
                existing_loc = normalize_location(existing.get("location"))
                if existing_loc and (norm_loc in existing_loc or existing_loc in norm_loc):
                    matched = existing
                    break

        if matched:
            matched["duplicates"] = matched.get("duplicates", 0) + 1
            # Keep the highest priority level
            cur_rank = PRIORITY_RANK.get(matched.get("priority"), 1)
            new_rank = PRIORITY_RANK.get(item.get("priority"), 1)
            if new_rank > cur_rank:
                matched["priority"] = item.get("priority")

            # Add people counts together if numeric
            try:
                p1 = int(str(matched.get("people", 0)))
                p2 = int(str(item.get("people", 0)))
                matched["people"] = p1 + p2
            except ValueError:
                pass

            # Update reason text with duplicate merge count
            base_reason = matched.get("reason", "")
            base_reason = re.sub(r'\s*\(Merged \d+ duplicate report[s]?\)$', '', base_reason)
            count = matched["duplicates"]
            matched["reason"] = f"{base_reason} (Merged {count} duplicate report{'s' if count > 1 else ''})"
        else:
            item["duplicates"] = 0
            merged.append(item)

    # Sort cards from Critical to Low priority
    merged.sort(key=lambda x: PRIORITY_RANK.get(x.get("priority"), 1), reverse=True)
    return merged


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
    lines = [l.strip()[:1000] for l in raw.splitlines() if l.strip()][:MAX_BULK]
    if not lines:
        return jsonify({"error": "empty message"}), 400
    raw_results = [extract(l) for l in lines]
    final_results = merge_results(raw_results)
    return jsonify({"results": final_results})


@app.route("/health")
def health():
    return jsonify({"status": "ok"})


if __name__ == "__main__":
    app.run(debug=False)