import os
import io
import json
import numpy as np
from PIL import Image
from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
import tensorflow as tf

# ---- Paths ----
ROOT = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(ROOT, "model", "model.tflite")
LABELS_PATH = os.path.join(ROOT, "labels.json")
DATA_PATH = os.path.join(ROOT, "data.json")

# ---- Flask Setup ----
app = Flask(__name__, static_folder="static", template_folder="templates")
app.config["MAX_CONTENT_LENGTH"] = 6 * 1024 * 1024
CORS(app)

# ---- Load Labels & Solutions ----
LABELS = json.load(open(LABELS_PATH, "r", encoding="utf-8")) if os.path.exists(LABELS_PATH) else {}
DATA = json.load(open(DATA_PATH, "r", encoding="utf-8")) if os.path.exists(DATA_PATH) else {}

# ---- Load TFLite Model ----
interpreter = None
input_shape = (224, 224)

if os.path.exists(MODEL_PATH):
    interpreter = tf.lite.Interpreter(model_path=MODEL_PATH)
    interpreter.allocate_tensors()
    d = interpreter.get_input_details()[0]['shape']
    input_shape = (int(d[1]), int(d[2]))

# ---- Preprocess Image ----
def preprocess(img_bytes):
    img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
    img = img.resize(input_shape)
    arr = np.array(img).astype("float32") / 255.0
    return np.expand_dims(arr, 0)

# ---- Predict ----
def run_model(x):
    inp = interpreter.get_input_details()[0]
    out = interpreter.get_output_details()[0]
    arr = x.astype(inp["dtype"])
    if np.issubdtype(inp["dtype"], np.integer):
        arr = (x * 255).astype(inp["dtype"])

    interpreter.set_tensor(inp["index"], arr)
    interpreter.invoke()
    return interpreter.get_tensor(out["index"]).reshape(-1)

# ---- Format Output ----
def format_topk(preds, k=3):
    idxs = preds.argsort()[::-1][:k]
    result = []
    for i in idxs:
        label = LABELS.get(str(i), f"Class {i}")
        result.append({
            "label": label,
            "probability": float(preds[i]),
            "solution": DATA.get(label, "No solution available")
        })
    return result

# ---- Routes ----
@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    if interpreter is None:
        return jsonify({"error": "Model not loaded"}), 500

    file = request.files.get("image") or request.files.get("file")
    if not file:
        return jsonify({"error": "No file uploaded"}), 400

    try:
        img = preprocess(file.read())
        preds = run_model(img)
        return jsonify({
            "predictions": format_topk(preds),
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500

# ---- Run ----
if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
