"""
watermark.py - Watermark embedding and detection using OpenCV
"""
import cv2
import numpy as np
from PIL import Image
import io


def embed_watermark(doc_image: np.ndarray, logo_image: np.ndarray, alpha: float = 0.05) -> np.ndarray:
    """
    Blend a logo/watermark subtly into the document image at bottom-right corner with very low opacity.
    Returns the watermarked image as numpy array.
    """
    doc = doc_image.copy()
    doc_h, doc_w = doc.shape[:2]

    # Resize logo to square ~20% of doc width
    logo_w_target = max(80, int(doc_w * 0.20))
    logo_resized = cv2.resize(logo_image, (logo_w_target, logo_w_target), interpolation=cv2.INTER_AREA)

    # Position: bottom-right with 10px padding
    pad = 10
    x1 = doc_w - logo_w_target - pad
    y1 = doc_h - logo_w_target - pad
    x2 = x1 + logo_w_target
    y2 = y1 + logo_w_target

    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(doc_w, x2), min(doc_h, y2)

    roi = doc[y1:y2, x1:x2]
    logo_crop = logo_resized[:y2 - y1, :x2 - x1]

    # Convert both to BGRA if needed
    if roi.shape[2] == 3:
        roi_bgra = cv2.cvtColor(roi, cv2.COLOR_BGR2BGRA)
    else:
        roi_bgra = roi.copy()

    if logo_crop.shape[2] == 4:
        logo_bgra = logo_crop
    else:
        logo_bgra = cv2.cvtColor(logo_crop, cv2.COLOR_BGR2BGRA)

    # Alpha blend with very low opacity
    logo_alpha = logo_bgra[:, :, 3:4].astype(float) / 255.0 * alpha
    blended = (roi_bgra[:, :, :3].astype(float) * (1 - logo_alpha) +
               logo_bgra[:, :, :3].astype(float) * logo_alpha).astype(np.uint8)

    if doc.shape[2] == 3:
        doc[y1:y2, x1:x2] = blended
    else:
        doc[y1:y2, x1:x2, :3] = blended

    return doc


def detect_watermark(doc_image: np.ndarray, logo_image: np.ndarray, threshold: float = 0.28) -> dict:
    """
    Detect watermark presence using template matching.
    Returns dict with 'found' bool and 'confidence' float.
    """
    doc_gray = cv2.cvtColor(doc_image, cv2.COLOR_BGR2GRAY) if len(doc_image.shape) == 3 else doc_image.copy()
    
    if len(logo_image.shape) == 3:
        logo_gray = cv2.cvtColor(logo_image, cv2.COLOR_BGR2GRAY)
    else:
        logo_gray = logo_image.copy()

    doc_h, doc_w = doc_gray.shape[:2]

    # Try multiple scales
    best_score = 0.0
    best_loc = None

    for scale in [0.10, 0.15, 0.20, 0.25, 0.30]:
        lw = max(10, int(doc_w * scale))
        lh, logo_w_orig = logo_gray.shape[:2]
        logo_aspect = logo_w_orig / lh if lh > 0 else 1.0
        lh_scaled = max(10, int(lw / logo_aspect))

        if lw > doc_w or lh_scaled > doc_h:
            continue

        template = cv2.resize(logo_gray, (lw, lh_scaled))

        try:
            result = cv2.matchTemplate(doc_gray, template, cv2.TM_CCOEFF_NORMED)
            _, max_val, _, max_loc = cv2.minMaxLoc(result)
            if max_val > best_score:
                best_score = max_val
                best_loc = max_loc
        except Exception:
            continue

    # Also try structural similarity on bottom-right ROI
    try:
        roi_h = int(doc_h * 0.30)
        roi_w = int(doc_w * 0.30)
        roi = doc_gray[doc_h - roi_h:, doc_w - roi_w:]
        lw = min(roi_w - 2, int(doc_w * 0.20))
        lh_s = max(10, int(lw / (logo_gray.shape[1] / max(1, logo_gray.shape[0]))))
        if lw > 0 and lh_s > 0 and lw <= roi.shape[1] and lh_s <= roi.shape[0]:
            tmpl = cv2.resize(logo_gray, (lw, lh_s))
            r = cv2.matchTemplate(roi, tmpl, cv2.TM_CCOEFF_NORMED)
            _, mv, _, _ = cv2.minMaxLoc(r)
            if mv > best_score:
                best_score = mv
    except Exception:
        pass

    return {
        "found": best_score >= threshold,
        "confidence": round(float(best_score), 4),
        "threshold": threshold,
        "location": best_loc
    }


def pil_to_cv2(pil_img):
    """Convert PIL Image to OpenCV numpy array (BGR)."""
    img = pil_img.convert("RGBA")
    arr = np.array(img)
    return cv2.cvtColor(arr, cv2.COLOR_RGBA2BGRA)


def cv2_to_pil(cv2_img):
    """Convert OpenCV BGR/BGRA image to PIL Image."""
    if cv2_img.shape[2] == 4:
        return Image.fromarray(cv2.cvtColor(cv2_img, cv2.COLOR_BGRA2RGBA))
    return Image.fromarray(cv2.cvtColor(cv2_img, cv2.COLOR_BGR2RGB))


def extract_watermark(doc_image: np.ndarray, logo_size_ratio: float = 0.20) -> Image.Image:
    """
    Extract the watermark region from the bottom-right corner of the document.
    Enhances the watermark visibility for better quality.
    Returns PIL Image of the extracted region.
    """
    doc_h, doc_w = doc_image.shape[:2]

    # Calculate the expected logo size (square)
    logo_w_target = max(80, int(doc_w * logo_size_ratio))

    # Position: bottom-right with 10px padding
    pad = 10
    x1 = doc_w - logo_w_target - pad
    y1 = doc_h - logo_w_target - pad
    x2 = x1 + logo_w_target
    y2 = y1 + logo_w_target

    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(doc_w, x2), min(doc_h, y2)

    cropped = doc_image[y1:y2, x1:x2]

    # Enhance watermark visibility
    if len(cropped.shape) == 3:
        # Convert to grayscale for enhancement
        gray = cv2.cvtColor(cropped, cv2.COLOR_BGR2GRAY)
        
        # Normalize to stretch contrast
        normalized = cv2.normalize(gray, None, 0, 255, cv2.NORM_MINMAX)
        
        # Apply CLAHE
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8,8))
        enhanced = clahe.apply(normalized)
        
        # Apply gamma correction to brighten
        gamma = 0.5  # <1 makes brighter
        enhanced = np.power(enhanced / 255.0, gamma) * 255.0
        enhanced = enhanced.astype(np.uint8)
        
        # Sharpen
        kernel = np.array([[-1,-1,-1], [-1,9,-1], [-1,-1,-1]])
        enhanced = cv2.filter2D(enhanced, -1, kernel)
        
        # Convert back to BGR
        enhanced_bgr = cv2.cvtColor(enhanced, cv2.COLOR_GRAY2BGR)
        cropped = enhanced_bgr

    return cv2_to_pil(cropped)
