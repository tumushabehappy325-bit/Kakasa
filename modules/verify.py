"""
verify.py - SecureSeal verification pipeline (clean version)
"""

import json
import numpy as np
import cv2
from PIL import Image
from cryptography.fernet import InvalidToken

from modules.watermark import detect_watermark, pil_to_cv2
from modules.stego import decode as stego_decode
from modules.crypto import decrypt
from modules.ocr import validate_ocr


# ======================
# Result constants
# ======================

RESULT_VALID = "VALID"
RESULT_INVALID = "INVALID"
RESULT_TAMPERED = "TAMPERED"
RESULT_COUNTERFEIT = "COUNTERFEIT"
RESULT_SUSPICIOUS = "SUSPICIOUS"


RESULT_COLORS = {
    RESULT_VALID: "#00c896",
    RESULT_INVALID: "#ff4757",
    RESULT_TAMPERED: "#ff6b35",
    RESULT_COUNTERFEIT: "#c0392b",
    RESULT_SUSPICIOUS: "#f39c12",
}

RESULT_ICONS = {
    RESULT_VALID: "✓",
    RESULT_INVALID: "✗",
    RESULT_TAMPERED: "⚠",
    RESULT_COUNTERFEIT: "✗",
    RESULT_SUSPICIOUS: "?",
}


# ======================
# Main verification
# ======================

def compare_watermarks(doc_image: Image.Image, reference_logo: Image.Image) -> bool:
    """
    Compare watermark in document with reference logo.
    Returns True if watermark matches (detected), False otherwise.
    """
    try:
        doc_cv2 = pil_to_cv2(doc_image)
        logo_cv2 = pil_to_cv2(reference_logo)

        doc_bgr = cv2.cvtColor(doc_cv2, cv2.COLOR_BGRA2BGR) if doc_cv2.shape[2] == 4 else doc_cv2
        logo_bgr = cv2.cvtColor(logo_cv2, cv2.COLOR_BGRA2BGR) if logo_cv2.shape[2] == 4 else logo_cv2

        wm_result = detect_watermark(doc_bgr, logo_bgr)
        return wm_result["found"]
    except Exception:
        return False


def extract_hidden_message(doc_image: Image.Image) -> str:
    """
    Extract hidden message from document image.
    Returns the decrypted metadata as string, or None if failed.
    """
    try:
        secret = stego_decode(doc_image)
        metadata = decrypt(secret)
        return json.dumps(metadata)
    except Exception:
        return None


def verify_document(doc_image: Image.Image, logo_image: Image.Image) -> dict:
    steps = []
    metadata = None
    ocr_info = None

    # =========================================================
    # STEP 1: Watermark detection
    # =========================================================
    try:
        doc_cv2 = pil_to_cv2(doc_image)
        logo_cv2 = pil_to_cv2(logo_image)

        doc_bgr = cv2.cvtColor(doc_cv2, cv2.COLOR_BGRA2BGR) if doc_cv2.shape[2] == 4 else doc_cv2
        logo_bgr = cv2.cvtColor(logo_cv2, cv2.COLOR_BGRA2BGR) if logo_cv2.shape[2] == 4 else logo_cv2

        wm_result = detect_watermark(doc_bgr, logo_bgr)

        wm_found = wm_result["found"]
        wm_conf = wm_result["confidence"]

        steps.append({
            "name": "Watermark Detection",
            "status": "PASS" if wm_found else "FAIL",
            "detail": f"Confidence: {wm_conf:.2%}",
            "icon": "🔍"
        })

        if not wm_found:
            return _build_result(
                RESULT_INVALID, steps, metadata, ocr_info,
                "No watermark detected. Document is invalid or not sealed."
            )

    except Exception as e:
        return _build_result(
            RESULT_INVALID, steps, metadata, ocr_info,
            f"Watermark detection failed: {str(e)}"
        )

    # =========================================================
    # STEP 2: Steganography extraction
    # =========================================================
    try:
        secret = stego_decode(doc_image)

        steps.append({
            "name": "Steganography Extraction",
            "status": "PASS",
            "detail": f"Hidden payload extracted ({len(secret)} chars)",
            "icon": "🔐"
        })

    except Exception as e:
        return _build_result(
            RESULT_TAMPERED, steps, metadata, ocr_info,
            f"Hidden data missing or corrupted: {str(e)}"
        )

    # =========================================================
    # STEP 3: Decryption
    # =========================================================
    try:
        metadata = decrypt(secret)

        steps.append({
            "name": "Decryption",
            "status": "PASS",
            "detail": f"Metadata fields: {len(metadata)}",
            "icon": "🗝️"
        })

    except InvalidToken:
        return _build_result(
            RESULT_COUNTERFEIT, steps, metadata, ocr_info,
            "Invalid encryption key or tampered payload (COUNTERFEIT)."
        )

    except Exception as e:
        return _build_result(
            RESULT_COUNTERFEIT, steps, metadata, ocr_info,
            f"Decryption error: {str(e)}"
        )

    # =========================================================
    # STEP 4: Metadata validation
    # =========================================================
    required_fields = ["university", "doc_id", "owner", "timestamp", "doc_hash"]
    missing = [f for f in required_fields if f not in metadata]

    if missing:
        steps.append({
            "name": "Metadata Validation",
            "status": "FAIL",
            "detail": f"Missing: {', '.join(missing)}",
            "icon": "📋"
        })

        return _build_result(
            RESULT_COUNTERFEIT, steps, metadata, ocr_info,
            f"Missing metadata fields: {', '.join(missing)}"
        )

    steps.append({
        "name": "Metadata Validation",
        "status": "PASS",
        "detail": "All required fields present",
        "icon": "📋"
    })

    # =========================================================
    # STEP 5: OCR validation
    # =========================================================
    try:
        ocr_info = validate_ocr(doc_image, metadata.get("doc_hash", ""))
        ocr_match = ocr_info.get("match", False)
        char_count = ocr_info.get("char_count", 0)

        if char_count == 0:
            steps.append({
                "name": "OCR Validation",
                "status": "WARN",
                "detail": "No text detected (image-based document)",
                "icon": "📝"
            })

            return _build_result(
                RESULT_VALID, steps, metadata, ocr_info,
                "Cryptographic checks passed. OCR inconclusive. Document is valid."
            )

        if ocr_match:
            steps.append({
                "name": "OCR Validation",
                "status": "PASS",
                "detail": f"Text hash matches ({char_count} chars)",
                "icon": "📝"
            })
        else:
            steps.append({
                "name": "OCR Validation",
                "status": "FAIL",
                "detail": f"Hash mismatch ({char_count} chars)",
                "icon": "📝"
            })

            return _build_result(
                RESULT_SUSPICIOUS, steps, metadata, ocr_info,
                "Content mismatch detected. Document may be altered."
            )

    except Exception as e:
        ocr_info = {"error": str(e)}

        steps.append({
            "name": "OCR Validation",
            "status": "ERROR",
            "detail": str(e),
            "icon": "📝"
        })

        return _build_result(
            RESULT_VALID, steps, metadata, ocr_info,
            "OCR failed but cryptographic checks passed. Document considered valid."
        )

    # =========================================================
    # FINAL RESULT
    # =========================================================
    return _build_result(
        RESULT_VALID, steps, metadata, ocr_info,
        "All verification steps passed. Document is authentic."
    )


# ======================
# Result builder
# ======================

def _build_result(result, steps, metadata, ocr_info, explanation):
    return {
        "result": result,
        "color": RESULT_COLORS.get(result, "#888"),
        "icon": RESULT_ICONS.get(result, "?"),
        "steps": steps,
        "metadata": metadata,
        "ocr_info": ocr_info,
        "explanation": explanation,
        "steps_passed": sum(1 for s in steps if s["status"] == "PASS"),
        "steps_total": len(steps),
    }
    def validate_expected(metadata, expected_doc_id=None, expected_owner=None):
         if expected_doc_id and metadata["doc_id"] != expected_doc_id:
            return False
   
    if expected_owner and metadata["owner"] != expected_owner:
        return False
    return True
    