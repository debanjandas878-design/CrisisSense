from flask import Flask, request, jsonify, render_template
from extractor import extract

app = Flask(__name__)

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/analyze", methods=["POST"])
def analyze():
    body = request.get_json(silent=True) or {}
    message = str(body.get("message", ""))[:1000].strip()
    if not message:
        return jsonify({"error": "empty message"}), 400
    result = extract(message)
    result["original"] = message
    return jsonify(result)

if __name__ == "__main__":
    app.run(debug=False)