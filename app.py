"""
Flower & Garbage Classifier Web App
=====================================
A Flask web application that uses a fine-tuned ResNet50 model
to classify uploaded images as 'rose', 'sunflower', or 'garbage'.
"""

import os
import uuid
import numpy as np
from flask import Flask, render_template, request, redirect, url_for, flash
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import load_img, img_to_array

# ---------------------------------------------------------------------------
# App Configuration
# ---------------------------------------------------------------------------
app = Flask(__name__)
app.secret_key = "flower-classifier-secret-key"

# Folder to store uploaded images so they can be displayed on the result page
UPLOAD_FOLDER = os.path.join("static", "uploads")
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

# Allowed image extensions
ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "webp", "bmp"}

# ---------------------------------------------------------------------------
# Load Model Once at Startup
# ---------------------------------------------------------------------------
MODEL_PATH = os.path.join(os.path.dirname(__file__), "model_clean.keras")
print(f"Loading model from: {MODEL_PATH} ...")
model = load_model(MODEL_PATH)
print("Model loaded successfully!")

import json
class_indices_path = os.path.join(os.path.dirname(__file__), "class_indices.json")
if not os.path.exists(class_indices_path):
    raise FileNotFoundError("class_indices.json not found! Please train the model first.")

with open(class_indices_path, "r") as f:
    class_indices = json.load(f)
print(f"Loaded class_indices: {class_indices}")
# Map index to class name dynamically
index_to_class = {v: k for k, v in class_indices.items()}
# Ensure CLASS_LABELS is correctly ordered by index
CLASS_LABELS = [index_to_class[i] for i in range(len(index_to_class))]

# Emoji mapping for the UI
CLASS_EMOJI = {
    "rose":      "🌹",
    "sunflower": "🌻",
    "garbage":   "🗑️",
}

# ---------------------------------------------------------------------------
# Helper Functions
# ---------------------------------------------------------------------------

def allowed_file(filename: str) -> bool:
    """Check if the uploaded file has an allowed image extension."""
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def predict_image(image_path: str) -> dict:
    """
    Preprocess an image and run it through the model.

    Returns a dict with:
        label        – predicted class name (highest probability)
        confidence   – max probability as a percentage (0-100)
        probabilities – dict of {class_name: probability%} for every class
    """
    # Load and resize to the same dimensions used during training
    img = load_img(image_path, target_size=(224, 224))

    # Convert to numpy array and apply the same preprocessing as training
    img_array = img_to_array(img)                 # shape: (224, 224, 3)
    img_array = np.expand_dims(img_array, axis=0) # shape: (1, 224, 224, 3)
    img_array = img_array / 255.0                 # Standard rescaling to match training

    # Predict (softmax output probabilities)
    predictions = model.predict(img_array, verbose=0)
    probs = predictions[0]  # array of probabilities for each class

    # Guard: if model output size doesn't match CLASS_LABELS, fall back gracefully
    num_outputs = len(probs)
    labels = CLASS_LABELS[:num_outputs] if num_outputs <= len(CLASS_LABELS) else CLASS_LABELS

    # Build per-class probability map
    prob_map = {labels[i]: round(float(probs[i]) * 100, 2) for i in range(num_outputs)}

    # Log all probabilities for debugging
    print(f"\n[DEBUG] Raw softmax output : {probs}")
    print(f"[DEBUG] Per-class probs    : {prob_map}")

    predicted_index = int(np.argmax(probs))
    max_confidence  = float(probs[predicted_index])
    label           = labels[predicted_index]
    confidence_pct  = round(max_confidence * 100, 2)

    print(f"[DEBUG] Prediction: {label} ({confidence_pct}%)")

    return {
        "label":         label,
        "confidence":    confidence_pct,
        "probabilities": prob_map,
        "emoji":         CLASS_EMOJI.get(label, "🔍"),
    }


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.route("/", methods=["GET"])
def index():
    """Render the home / upload page."""
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    """Handle form submission, run prediction, render result page."""

    # --- Validation -----------------------------------------------------------
    if "image" not in request.files:
        flash("No file part in the request. Please upload an image.", "error")
        return redirect(url_for("index"))

    file = request.files["image"]

    if file.filename == "":
        flash("No image selected. Please choose a file first.", "error")
        return redirect(url_for("index"))

    if not allowed_file(file.filename):
        flash(
            f"Invalid file type. Allowed types: {', '.join(ALLOWED_EXTENSIONS)}",
            "error",
        )
        return redirect(url_for("index"))

    # --- Save the uploaded file -----------------------------------------------
    ext         = file.filename.rsplit(".", 1)[1].lower()
    unique_name = f"{uuid.uuid4().hex}.{ext}"
    save_path   = os.path.join(app.config["UPLOAD_FOLDER"], unique_name)
    file.save(save_path)

    # --- Prediction -----------------------------------------------------------
    try:
        result = predict_image(save_path)
    except Exception as e:
        flash(f"Prediction failed: {str(e)}", "error")
        return redirect(url_for("index"))

    # Build the relative path so the template can display the image
    image_url = url_for("static", filename=f"uploads/{unique_name}")

    return render_template(
        "result.html",
        label=result["label"],
        confidence=result["confidence"],
        probabilities=result["probabilities"],
        emoji=result["emoji"],
        image_url=image_url,
        class_emoji=CLASS_EMOJI,
    )


# ---------------------------------------------------------------------------
# Entry Point
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    print("\n  Flower & Garbage Classifier is running!")
    print("  Open http://127.0.0.1:5000 in your browser.\n")
    app.run(debug=True, host="127.0.0.1", port=5000)
