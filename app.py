"""
Flask API wrapper for the OMR reader.
Exposes one endpoint: POST /read-omr  (multipart/form-data, field name "image")
Accepts JPG/PNG/etc images OR PDF files (single or multi-page).

Response shape (always the same, regardless of file type):
  {
    "answers": [ {"q":1,"answer":"B"}, ... ],      // page 1's answers, for convenience
    "pages": [ {"page":1, "answers":[...]}, ... ],  // every page, e.g. one per student
    "page_count": 1
  }

Run locally:
    pip install -r requirements.txt
    python3 app.py
    -> serves on http://localhost:8080
"""

from flask import Flask, request, jsonify
from flask_cors import CORS
import cv2
import numpy as np
import fitz  # PyMuPDF, for reading PDF files
import io

app = Flask(__name__)
CORS(app)  # allow requests from your AI Studio app's frontend domain


# ---- OMR logic (same as omr_reader_v2.py) ----

def find_header_bar_bottom(gray):
    h, w = gray.shape
    dark_ratio = (gray < 100).sum(axis=1) / w
    bar_rows = [y for y in range(h) if dark_ratio[y] > 0.6]
    if not bar_rows:
        return 0
    bands = []
    band = [bar_rows[0]]
    for y in bar_rows[1:]:
        if y - band[-1] <= 5:
            band.append(y)
        else:
            bands.append(band)
            band = [y]
    bands.append(band)
    return bands[-1][-1] + 5


def cluster_1d(values, gap_threshold):
    order = sorted(range(len(values)), key=lambda i: values[i])
    clusters = []
    current = [order[0]]
    for idx in order[1:]:
        if values[idx] - values[current[-1]] > gap_threshold:
            clusters.append(current)
            current = [idx]
        else:
            current.append(idx)
    clusters.append(current)
    return clusters


def detect_bubbles(gray_grid):
    thresh = cv2.threshold(gray_grid, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)[1]
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    bubbles = []
    for c in contours:
        x, y, w, h = cv2.boundingRect(c)
        if w == 0 or h == 0:
            continue
        area = cv2.contourArea(c)
        circularity = area / (w * h)
        ar = w / float(h)
        if 18 <= w <= 34 and 18 <= h <= 34 and 0.8 <= ar <= 1.2 and circularity > 0.55:
            bubbles.append({"cx": x + w / 2, "cy": y + h / 2, "contour": c, "bbox": (x, y, w, h)})
    return bubbles, thresh


def build_grid(bubbles, num_blocks=4, questions_per_block=25, options_per_q=4,
               col_gap=30, row_gap=15):
    xs = [b["cx"] for b in bubbles]
    ys = [b["cy"] for b in bubbles]

    col_clusters = cluster_1d(xs, col_gap)
    row_clusters = cluster_1d(ys, row_gap)

    col_centers = sorted(
        [(sum(xs[i] for i in cl) / len(cl), cl) for cl in col_clusters],
        key=lambda t: t[0])
    row_centers = sorted(
        [(sum(ys[i] for i in cl) / len(cl), cl) for cl in row_clusters],
        key=lambda t: t[0])

    col_x = [c[0] for c in col_centers]
    row_y = [r[0] for r in row_centers]

    grid = {}
    for b in bubbles:
        col_idx = min(range(len(col_x)), key=lambda i: abs(col_x[i] - b["cx"]))
        row_idx = min(range(len(row_y)), key=lambda i: abs(row_y[i] - b["cy"]))
        grid[(row_idx, col_idx)] = b

    return grid, len(col_x), len(row_y)


def read_answers(thresh_img, grid, num_cols, num_rows, num_blocks, options_per_q,
                  min_fill_ratio=0.6, ambiguity_gap=0.25):
    option_labels = [chr(ord('A') + i) for i in range(options_per_q)]
    results = []

    for row_idx in range(num_rows):
        for block in range(num_blocks):
            q_num = block * num_rows + row_idx + 1
            fill_ratios = []
            for opt in range(options_per_q):
                col_idx = block * options_per_q + opt
                b = grid.get((row_idx, col_idx))
                if b is None:
                    fill_ratios.append(0.0)
                    continue
                mask = np.zeros(thresh_img.shape, dtype="uint8")
                cv2.drawContours(mask, [b["contour"]], -1, 255, -1)
                masked = cv2.bitwise_and(thresh_img, thresh_img, mask=mask)
                filled_px = cv2.countNonZero(masked)
                contour_area = cv2.contourArea(b["contour"]) or 1
                fill_ratios.append(filled_px / contour_area)

            max_ratio = max(fill_ratios)
            sorted_ratios = sorted(fill_ratios, reverse=True)

            if max_ratio < min_fill_ratio:
                results.append({"q": q_num, "answer": None, "note": "blank"})
            elif len(sorted_ratios) > 1 and (sorted_ratios[0] - sorted_ratios[1]) < ambiguity_gap:
                results.append({"q": q_num, "answer": None, "note": "multiple/ambiguous marks"})
            else:
                idx = fill_ratios.index(max_ratio)
                results.append({"q": q_num, "answer": option_labels[idx]})

    results.sort(key=lambda r: r["q"])
    return results


def is_pdf(file_bytes):
    return file_bytes[:5] == b"%PDF-"


def pdf_to_page_images(pdf_bytes, dpi=200):
    """Render every page of a PDF to a BGR numpy image (OpenCV format)."""
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    zoom = dpi / 72  # PDF points are 72 per inch
    matrix = fitz.Matrix(zoom, zoom)
    images = []
    for page in doc:
        pix = page.get_pixmap(matrix=matrix, colorspace=fitz.csRGB)
        img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
        img_bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        images.append(img_bgr)
    doc.close()
    return images


def normalize_width(image, target_width=1236):
    """Resize any input image to a consistent width so bubble-size filters
    work regardless of source resolution (phone photo, scanner DPI, or a
    PDF rendered at any DPI)."""
    h, w = image.shape[:2]
    if w == target_width:
        return image
    scale = target_width / w
    new_size = (target_width, int(round(h * scale)))
    interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC
    return cv2.resize(image, new_size, interpolation=interp)


def process_omr_image(image, blocks=4, rows_per_block=25, options=4):
    """Run the OMR pipeline on an already-decoded BGR image (numpy array)."""
    image = normalize_width(image)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    grid_top = find_header_bar_bottom(gray)
    grid_bottom = min(gray.shape[0], grid_top + 1010)
    gray_grid = gray[grid_top:grid_bottom, :]

    bubbles, thresh = detect_bubbles(gray_grid)
    grid, num_cols, num_rows = build_grid(
        bubbles, num_blocks=blocks, questions_per_block=rows_per_block, options_per_q=options)

    return read_answers(thresh, grid, num_cols, num_rows, blocks, options)


def process_omr(file_bytes, blocks=4, rows_per_block=25, options=4):
    """Accepts raw bytes of either an image (jpg/png/etc) or a PDF.
    Returns a list of {"page": N, "answers": [...]}, one entry per page
    (a plain image is treated as a single page)."""
    if is_pdf(file_bytes):
        page_images = pdf_to_page_images(file_bytes)
        if not page_images:
            raise ValueError("PDF has no pages or could not be read")
    else:
        arr = np.frombuffer(file_bytes, dtype=np.uint8)
        image = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError("Could not decode file as an image or PDF")
        page_images = [image]

    pages = []
    for i, img in enumerate(page_images, start=1):
        answers = process_omr_image(img, blocks, rows_per_block, options)
        pages.append({"page": i, "answers": answers})
    return pages


# ---- API endpoint ----

@app.route("/read-omr", methods=["POST"])
def read_omr():
    import base64

    image_bytes = None
    blocks, rows_per_block, options = 4, 25, 4

    # Case 1: multipart/form-data file upload (field name "image")
    if "image" in request.files:
        image_bytes = request.files["image"].read()
        blocks = int(request.form.get("blocks", 4))
        rows_per_block = int(request.form.get("rows_per_block", 25))
        options = int(request.form.get("options", 4))

    # Case 2: JSON body with a base64 string, e.g. {"image": "data:image/jpeg;base64,...."}
    elif request.is_json:
        data = request.get_json(silent=True) or {}
        img_field = data.get("image") or data.get("image_base64") or data.get("file") or data.get("pdf")
        if img_field:
            # strip data URL prefix if present, e.g. "data:image/jpeg;base64,"
            if "," in img_field and img_field.strip().startswith("data:"):
                img_field = img_field.split(",", 1)[1]
            try:
                image_bytes = base64.b64decode(img_field)
            except Exception:
                image_bytes = None
        blocks = int(data.get("blocks", 4))
        rows_per_block = int(data.get("rows_per_block", 25))
        options = int(data.get("options", 4))

    if not image_bytes:
        return jsonify({
            "error": "No image found. Send multipart/form-data with field 'image', "
                     "or JSON with a base64 'image' field."
        }), 400

    try:
        pages = process_omr(image_bytes, blocks, rows_per_block, options)
    except Exception as e:
        return jsonify({"error": str(e)}), 500

    if len(pages) == 1:
        # Single image or single-page PDF: include both shapes so any
        # frontend code works -- "answers" directly, and "pages" too.
        return jsonify({"answers": pages[0]["answers"], "pages": pages, "page_count": 1})
    else:
        # Multi-page PDF (e.g. one page per student): "answers" mirrors
        # page 1 for convenience; "pages" has the full per-student breakdown.
        return jsonify({"answers": pages[0]["answers"], "pages": pages, "page_count": len(pages)})


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok"})


if __name__ == "__main__":
    import os
    port = int(os.environ.get("PORT", 8080))
    app.run(host="0.0.0.0", port=port)
