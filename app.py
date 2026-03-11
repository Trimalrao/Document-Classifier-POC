"""
app.py
------
Flask web server for the Document Classifier POC.

Routes:
  GET  /           → Serve the upload page
  POST /classify   → Accept file, run classifier, return JSON result

Supports PDF and image files (JPG, PNG, WEBP, BMP, TIFF).
Images are processed through an enhanced OCR pipeline before classification.
"""

import os
import json
import shutil
import tempfile
from flask import Flask, request, jsonify, render_template
from werkzeug.utils import secure_filename

from extractor import extract_text_from_pdf
from preprocess import clean_text
from classifier import classify_document

# ── Tesseract path — set explicitly so Flask finds it regardless of PATH ──────
try:
    import pytesseract
    _tess = (
        shutil.which("tesseract")
        or "/usr/bin/tesseract"
        or "/usr/local/bin/tesseract"
    )
    if _tess and os.path.isfile(_tess):
        pytesseract.pytesseract.tesseract_cmd = _tess
        print(f"  [INFO] Tesseract found at: {_tess}")
    else:
        print("  [WARNING] Tesseract binary not found.")
    TESSERACT_AVAILABLE = True
except ImportError:
    TESSERACT_AVAILABLE = False
    print("  [WARNING] pytesseract not installed.")

app = Flask(__name__)

ALLOWED_EXTENSIONS    = {'pdf', 'jpg', 'jpeg', 'png', 'webp', 'bmp', 'tiff'}
IMAGE_EXTENSIONS      = {'jpg', 'jpeg', 'png', 'webp', 'bmp', 'tiff'}
app.config['MAX_CONTENT_LENGTH'] = 20 * 1024 * 1024   # 20 MB

UPLOAD_FOLDER = os.path.join(os.path.dirname(__file__), 'uploads_temp')
os.makedirs(UPLOAD_FOLDER, exist_ok=True)


def allowed_file(filename: str) -> bool:
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def is_image(filename: str) -> bool:
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in IMAGE_EXTENSIONS


# ── Enhanced OCR pipeline ─────────────────────────────────────────────────────

def preprocess_for_ocr(img):
    """
    Apply a multi-step image enhancement pipeline to maximise OCR accuracy.

    Steps:
      1. Upscale to minimum 1800px wide (Tesseract works best at 300+ DPI)
      2. Convert to grayscale
      3. Boost contrast with CLAHE-style histogram approach
      4. Sharpen edges
      5. Slight denoise via median filter
    """
    from PIL import Image, ImageEnhance, ImageFilter, ImageOps
    import numpy as np

    # Upscale small images — Tesseract accuracy drops below ~150 DPI
    w, h = img.size
    if w < 1800:
        scale = 1800 / w
        img = img.resize((int(w * scale), int(h * scale)), Image.LANCZOS)

    # Grayscale
    img = img.convert('L')

    # Auto-level (stretch histogram to full range)
    img = ImageOps.autocontrast(img, cutoff=2)

    # Boost contrast
    img = ImageEnhance.Contrast(img).enhance(2.0)

    # Sharpen
    img = img.filter(ImageFilter.SHARPEN)
    img = img.filter(ImageFilter.SHARPEN)

    # Convert back to RGB for Tesseract
    img = img.convert('RGB')
    return img


def ocr_image(image_path: str) -> str:
    """
    Extract text from an image using Tesseract OCR with preprocessing.
    Tesseract path is set explicitly at startup to avoid PATH issues in Flask.

    Args:
        image_path (str): Path to the image file.

    Returns:
        str: Extracted text, or empty string on failure.
    """
    if not TESSERACT_AVAILABLE:
        print("  [WARNING] pytesseract not available — trying image→PDF fallback.")
        return _image_to_pdf_fallback(image_path)

    try:
        import pytesseract
        from PIL import Image

        img = Image.open(image_path).convert('RGB')

        # Strategy: try multiple PSM modes + preprocessing combos,
        # then pick the result with the highest classifier score (not just most text).
        # PSM 6 = uniform text block (clean scans), PSM 3 = auto (noisy/old docs)
        import sys
        sys.path.insert(0, os.path.dirname(__file__))
        from preprocess import clean_text as _clean
        from classifier import _score_text

        candidates = []
        for use_enhanced, psm in [(False, 3), (False, 6), (True, 6), (False, 4)]:
            try:
                src = preprocess_for_ocr(img) if use_enhanced else img
                text = pytesseract.image_to_string(src, config=f"--psm {psm} --oem 3")
                if text.strip():
                    scores = _score_text(_clean(text))
                    top_score = max(scores.values())
                    candidates.append((top_score, len(text.strip()), text))
            except Exception as e:
                print(f"  [WARNING] OCR PSM={psm} enhanced={use_enhanced} failed: {e}")

        if not candidates:
            return ""

        # Sort: highest keyword score first, then longest text as tiebreaker
        candidates.sort(key=lambda x: (x[0], x[1]), reverse=True)
        return candidates[0][2]

    except Exception as e:
        err = str(e)
        print(f"  [ERROR] OCR failed: {err}")
        # If tesseract binary issue, try image→PDF as last resort
        if "tesseract" in err.lower() or "not installed" in err.lower():
            return _image_to_pdf_fallback(image_path)
        return ""


def _image_to_pdf_fallback(image_path: str) -> str:
    """Convert image to PDF and extract text via pdfplumber (no OCR needed for digital docs)."""
    try:
        from PIL import Image
        img = Image.open(image_path).convert('RGB')
        tmp_pdf = image_path + '_converted.pdf'
        img.save(tmp_pdf, 'PDF', resolution=200)
        text = extract_text_from_pdf(tmp_pdf)
        try:
            os.remove(tmp_pdf)
        except Exception:
            pass
        return text
    except Exception as e:
        print(f"  [ERROR] Image text extraction failed: {e}")
        return ""


# ── Routes ────────────────────────────────────────────────────────────────────

@app.route('/')
def index():
    return render_template('index.html')


@app.route('/classify', methods=['POST'])
def classify():
    """
    Accept a file upload (PDF or image), classify it, return JSON.

    Request : multipart/form-data, field name = 'file'
    Response: { category, confidence, reason, filename }
    """
    if 'file' not in request.files:
        return jsonify({'error': 'No file uploaded.'}), 400

    file = request.files['file']
    if not file or file.filename == '':
        return jsonify({'error': 'No file selected.'}), 400

    if not allowed_file(file.filename):
        return jsonify({'error': 'Unsupported file type. Upload a PDF or image (JPG/PNG/WEBP).'}), 400

    filename = secure_filename(file.filename)
    filepath = os.path.join(UPLOAD_FOLDER, filename)

    try:
        file.save(filepath)

        # ── Extract text ──────────────────────────────────────────────────
        if is_image(filename):
            print(f"  [INFO] Running OCR on image: {filename}")
            raw_text = ocr_image(filepath)
        else:
            print(f"  [INFO] Extracting text from PDF: {filename}")
            raw_text = extract_text_from_pdf(filepath)

        if not raw_text or not raw_text.strip():
            return jsonify({
                'category'  : 'Others',
                'confidence': 0.0,
                'reason'    : 'No readable text found. The image may be too blurry or low resolution.',
                'filename'  : file.filename,
            })

        # ── Clean + classify ──────────────────────────────────────────────
        cleaned = clean_text(raw_text)
        result  = classify_document(cleaned)

        return jsonify({
            'category'  : result.get('category',   'Others'),
            'confidence': result.get('confidence', 0.0),
            'reason'    : result.get('reason',     ''),
            'filename'  : file.filename,
        })

    except Exception as e:
        print(f"  [ERROR] {e}")
        return jsonify({'error': f'Classification failed: {str(e)}'}), 500

    finally:
        try:
            if os.path.exists(filepath):
                os.remove(filepath)
        except Exception:
            pass


if __name__ == '__main__':
    print("\n" + "=" * 55)
    print("  DocSense — Document Classifier Web App")
    print("  Open http://127.0.0.1:5000 in your browser")
    print("=" * 55 + "\n")
    app.run(debug=True, port=5000)