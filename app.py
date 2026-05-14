"""
SecureSeal Flask Application
Document Watermarking + Steganography + Encryption Verification System
"""

import os
import io
import datetime
import traceback
import json
import base64

from flask import Flask, render_template, request, jsonify, send_from_directory
from PIL import Image

from modules.watermark import embed_watermark, pil_to_cv2, cv2_to_pil, extract_watermark
from modules.crypto import encrypt_data
from modules.stego import encode as stego_encode
from modules.ocr import compute_doc_hash
from modules.verify import verify_document, compare_watermarks, extract_hidden_message


# ======================
# Flask App Setup
# ======================

app = Flask(__name__, template_folder="templates", static_folder="static")

app.config["MAX_CONTENT_LENGTH"] = 32 * 1024 * 1024  # 32MB uploads
app.config["UPLOAD_FOLDER"] = os.path.join(
    os.path.dirname(__file__), "static", "uploads"
)

os.makedirs(app.config["UPLOAD_FOLDER"], exist_ok=True)


# ======================
# Helper
# ======================

def allowed_file(filename):
    return (
        "." in filename and
        filename.rsplit(".", 1)[1].lower() in {"png", "jpg", "jpeg", "gif"}
    )


# ======================
# Routes
# ======================

@app.route("/")
def index():
    return render_template("index.html")


# ----------------------
# SEAL DOCUMENT
# ----------------------

@app.route("/seal", methods=["GET", "POST"])
def seal():

    if request.method == "GET":
        return render_template("seal.html")

    try:
        if "document" not in request.files or "logo" not in request.files:
            return jsonify({
                "success": False,
                "error": "Document and logo required"
            }), 400

        doc_file = request.files["document"]
        logo_file = request.files["logo"]

        owner = request.form.get("owner", "").strip()
        doc_id = request.form.get("doc_id", "").strip()
        university = request.form.get("university", "").strip()

        if not all([owner, doc_id, university]):
            return jsonify({
                "success": False,
                "error": "Missing metadata fields"
            }), 400

        # Load images
        doc_img = Image.open(io.BytesIO(doc_file.read())).convert("RGBA")
        logo_img = Image.open(io.BytesIO(logo_file.read())).convert("RGBA")

        # Hash original document
        doc_hash = compute_doc_hash(doc_img.convert("RGB"))

        # Metadata
        timestamp = datetime.datetime.utcnow().isoformat() + "Z"

        metadata = {
            "owner": owner,
            "doc_id": doc_id,
            "university": university,
            "timestamp": timestamp,
            "doc_hash": doc_hash
        }

        encrypted_data = encrypt_data(json.dumps(metadata))

        # Convert to OpenCV format
        doc_cv = pil_to_cv2(doc_img)
        logo_cv = pil_to_cv2(logo_img)

        # Embed watermark
        watermarked = embed_watermark(doc_cv, logo_cv, alpha=0.05)
        watermarked_pil = cv2_to_pil(watermarked).convert("RGB")

        # Embed steganography
        sealed = stego_encode(watermarked_pil, encrypted_data)

        # Save file
        filename = f"sealed_{doc_id}_{int(datetime.datetime.utcnow().timestamp())}.png"
        path = os.path.join(app.config["UPLOAD_FOLDER"], filename)
        sealed.save(path, format="PNG")

        return jsonify({
            "success": True,
            "file": filename,
            "metadata": metadata,
            "message": "Document sealed successfully"
        })

    except Exception as e:
        traceback.print_exc()
        return jsonify({"success": False, "error": str(e)}), 500


# ----------------------
# VERIFY DOCUMENT
# ----------------------

@app.route("/verify", methods=["GET", "POST"])
def verify():

    if request.method == "GET":
        return render_template("verify.html")

    try:
        if "document" not in request.files:
            return jsonify({
                "error": "Document required"
            }), 400

        doc_file = request.files["document"]

        if not allowed_file(doc_file.filename):
            return jsonify({
                "error": "Invalid file type. Only PNG, JPG, JPEG, GIF allowed."
            }), 400

        # Save file
        doc_filename = f"verify_doc_{int(datetime.datetime.utcnow().timestamp())}.png"
        doc_path = os.path.join(app.config["UPLOAD_FOLDER"], doc_filename)
        doc_file.save(doc_path)

        # Load image
        doc_img = Image.open(doc_path).convert("RGB")

        # Extract watermark
        doc_cv = pil_to_cv2(doc_img)
        extracted_watermark = extract_watermark(doc_cv)
        
        # Convert to base64
        buffer = io.BytesIO()
        extracted_watermark.save(buffer, format="PNG")
        watermark_base64 = base64.b64encode(buffer.getvalue()).decode('utf-8')

        # Extract hidden message
        extracted_message = extract_hidden_message(doc_img)

        return jsonify({
            "extracted_watermark": f"data:image/png;base64,{watermark_base64}",
            "extracted_message": extracted_message
        })

    except Exception as e:
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500


# ----------------------
# SERVE FILES
# ----------------------

@app.route("/uploads/<filename>")
def uploaded_file(filename):
    return send_from_directory(app.config["UPLOAD_FOLDER"], filename)


# ----------------------
# STATUS CHECK
# ----------------------

@app.route("/api/status")
def status():
    return jsonify({
        "app": "SecureSeal",
        "status": "running",
        "version": "1.0.0"
    })


# ======================
# MAIN ENTRY
# ======================

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 7860))
    print(f"🔐 SecureSeal running on port {port}")
    app.run(host="0.0.0.0", port=port, debug=True)