"""
Iris Recognition – Flask Web Application
Project 2, Biometria
"""

import io
import base64
import traceback

import numpy as np
import cv2
from flask import Flask, request, jsonify, render_template
from PIL import Image

from iris_processor import IrisProcessor

# ─────────────────────────────────────────────────────────────────────────────
app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 32 * 1024 * 1024   # 32 MB limit

processor = IrisProcessor()   # shared, parameters updated per request

# ── helpers ──────────────────────────────────────────────────────────────────

def _decode_uploaded_image(file_storage) -> np.ndarray:
    """Read a Flask FileStorage → RGB numpy array."""
    raw  = np.frombuffer(file_storage.read(), dtype=np.uint8)
    bgr  = cv2.imdecode(raw, cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError("Could not decode the uploaded image.")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def _ndarray_to_b64(arr: np.ndarray, is_float: bool = False) -> str:
    """Convert a numpy image array to a base-64 PNG string."""
    if is_float:
        lo, hi = arr.min(), arr.max()
        arr = ((arr - lo) / (hi - lo + 1e-8) * 255).astype(np.uint8)
    else:
        arr = arr.astype(np.uint8)

    if arr.ndim == 2:
        pil = Image.fromarray(arr, mode="L")
    else:
        pil = Image.fromarray(arr, mode="RGB")

    buf = io.BytesIO()
    pil.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


def _iris_code_to_b64(code: np.ndarray, height: int = 24) -> str:
    """Render the 2048-bit iris code as a thin black/white bar image."""
    row   = (code * 255).astype(np.uint8)
    image = np.repeat(row[np.newaxis, :], height, axis=0)
    return _ndarray_to_b64(image)


def _parse_params(form):
    """Extract and clamp processing parameters from a form dict."""
    xi         = float(form.get("xi",         1.5))
    xp         = float(form.get("xp",         2.5))
    gabor_freq = float(form.get("gabor_freq", 0.1))
    # basic sanity clamps
    xi         = max(1.01, min(xi,         5.0))
    xp         = max(1.01, min(xp,         8.0))
    gabor_freq = max(1e-4, min(gabor_freq, 10.0))
    return xi, xp, gabor_freq


# ── routes ────────────────────────────────────────────────────────────────────

@app.route("/")
def index():
    return render_template("index.html")


@app.route("/process", methods=["POST"])
def process_image():
    """
    POST fields:
        image      – image file
        xi         – iris  threshold divisor
        xp         – pupil threshold divisor
        gabor_freq – Gabor wavelet frequency f
    Returns JSON with base-64 images + statistics.
    """
    if "image" not in request.files:
        return jsonify({"error": "No image file provided."}), 400

    xi, xp, gabor_freq = _parse_params(request.form)

    try:
        img_rgb = _decode_uploaded_image(request.files["image"])
    except ValueError as e:
        return jsonify({"error": str(e)}), 400

    try:
        proc = IrisProcessor(xi=xi, xp=xp, gabor_freq=gabor_freq)
        res  = proc.process(img_rgb)
        ann  = proc.annotate(img_rgb, res["pupil"], res["iris"])

        # Build iris-code visualisation (2048 × 24 px bar)
        code_b64 = _iris_code_to_b64(res["iris_code"], height=24)

        return jsonify({
            "success":      True,
            "original":     _ndarray_to_b64(img_rgb),
            "annotated":    _ndarray_to_b64(ann),
            "pupil_binary": _ndarray_to_b64(res["pupil"]["binary"]),
            "iris_binary":  _ndarray_to_b64(res["iris"]["binary"]),
            "unwrapped":    _ndarray_to_b64(res["unwrapped"], is_float=True),
            "iris_code_img": code_b64,
            "iris_code":    res["iris_code"].tolist(),
            "stats": {
                "P":            round(res["P"],  2),
                "PP":           round(res["PP"], 2),
                "PI":           round(res["PI"], 2),
                "pupil_center": [res["pupil"]["cx"], res["pupil"]["cy"]],
                "pupil_radius": res["pupil"]["radius"],
                "iris_radius":  res["iris"]["radius"],
                "code_bits":    len(res["iris_code"]),
            },
        })

    except Exception:
        return jsonify({"error": traceback.format_exc()}), 500


@app.route("/compare", methods=["POST"])
def compare_images():
    """
    POST fields:
        image1, image2 – two eye images
        xi, xp, gabor_freq, threshold – processing parameters
    Returns Hamming distance + match decision.
    """
    missing = [k for k in ("image1", "image2") if k not in request.files]
    if missing:
        return jsonify({"error": f"Missing files: {', '.join(missing)}"}), 400

    xi, xp, gabor_freq = _parse_params(request.form)
    threshold = float(request.form.get("threshold", 0.30))

    try:
        img1 = _decode_uploaded_image(request.files["image1"])
        img2 = _decode_uploaded_image(request.files["image2"])
    except ValueError as e:
        return jsonify({"error": str(e)}), 400

    try:
        proc  = IrisProcessor(xi=xi, xp=xp, gabor_freq=gabor_freq)
        res1  = proc.process(img1)
        res2  = proc.process(img2)

        dist  = IrisProcessor.hamming_distance(res1["iris_code"],
                                               res2["iris_code"])
        match = bool(dist < threshold)

        # Annotated thumbnails
        ann1 = proc.annotate(img1, res1["pupil"], res1["iris"])
        ann2 = proc.annotate(img2, res2["pupil"], res2["iris"])

        return jsonify({
            "success":          True,
            "hamming_distance": round(dist, 6),
            "match":            match,
            "threshold":        threshold,
            "annotated1":       _ndarray_to_b64(ann1),
            "annotated2":       _ndarray_to_b64(ann2),
            "unwrapped1":       _ndarray_to_b64(res1["unwrapped"], is_float=True),
            "unwrapped2":       _ndarray_to_b64(res2["unwrapped"], is_float=True),
            "iris_code1_img":   _iris_code_to_b64(res1["iris_code"]),
            "iris_code2_img":   _iris_code_to_b64(res2["iris_code"]),
            "stats1": {
                "pupil_center": [res1["pupil"]["cx"], res1["pupil"]["cy"]],
                "pupil_radius": res1["pupil"]["radius"],
                "iris_radius":  res1["iris"]["radius"],
            },
            "stats2": {
                "pupil_center": [res2["pupil"]["cx"], res2["pupil"]["cy"]],
                "pupil_radius": res2["pupil"]["radius"],
                "iris_radius":  res2["iris"]["radius"],
            },
        })

    except Exception:
        return jsonify({"error": traceback.format_exc()}), 500


# ── main ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    app.run(debug=True, port=5050)
