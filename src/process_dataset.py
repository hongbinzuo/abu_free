import json

import cv2
import faiss
import numpy as np
from PIL import Image
from rapidocr_onnxruntime import RapidOCR
from sentence_transformers import SentenceTransformer
from tqdm import tqdm

from config import (
    CHARTS_DIR,
    DB_CLEAN_DIR,
    IMAGE_DIR,
    NOTES_DIR,
    OCR_CONFIDENCE_THRESHOLD,
    VISUAL_MODEL_NAME,
)

# Configuration
INDEX_PATH = DB_CLEAN_DIR / "index.faiss"
META_PATH = DB_CLEAN_DIR / "index_meta.json"

# OCR engine (lazy-initialized, reused across all pages)
_ocr_engine = None


def get_ocr_engine():
    global _ocr_engine
    if _ocr_engine is None:
        _ocr_engine = RapidOCR()
    return _ocr_engine


def setup_dirs():
    CHARTS_DIR.mkdir(parents=True, exist_ok=True)
    NOTES_DIR.mkdir(parents=True, exist_ok=True)
    DB_CLEAN_DIR.mkdir(parents=True, exist_ok=True)


def process_image(img_path):
    """
    Separates Chart and Text from a single image.
    Returns: (chart_path, extracted_text)
    """
    filename = img_path.name
    chart_output_path = CHARTS_DIR / filename
    text_output_path = NOTES_DIR / f"{img_path.stem}.txt"

    # Skip if already processed (optional, but good for resuming)
    if chart_output_path.exists() and text_output_path.exists():
        return chart_output_path, text_output_path.read_text(encoding="utf-8")

    img = cv2.imread(str(img_path))
    if img is None:
        return None, None

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # Layout Analysis
    _, thresh = cv2.threshold(gray, 240, 255, cv2.THRESH_BINARY_INV)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 5))
    dilated = cv2.dilate(thresh, kernel, iterations=2)
    contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    img_area = img.shape[0] * img.shape[1]

    chart_rect = None
    max_area = 0

    # 1. Identify Chart Region (largest contour)
    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        area = w * h

        if area < 500:
            continue  # Noise

        if area > max_area and area > img_area * 0.15:
            max_area = area
            chart_rect = (x, y, w, h)

    # 2. Save Chart
    if chart_rect:
        x, y, w, h = chart_rect
        # Add a small padding
        pad = 10
        x = max(0, x - pad)
        y = max(0, y - pad)
        w = min(img.shape[1] - x, w + 2 * pad)
        h = min(img.shape[0] - y, h + 2 * pad)

        chart_img = img[y : y + h, x : x + w]
        cv2.imwrite(str(chart_output_path), chart_img)
    else:
        # Fallback: Use original image if no clear chart found
        cv2.imwrite(str(chart_output_path), img)

    # 3. Extract Text (OCR) -- RapidOCR handles text detection internally
    full_text = []
    try:
        ocr_img = img.copy()
        if chart_rect:
            cx, cy, cw, ch = chart_rect
            ocr_img[cy : cy + ch, cx : cx + cw] = 255  # White-out chart area

        ocr = get_ocr_engine()
        result, _ = ocr(ocr_img)

        if result:
            lines = sorted(result, key=lambda r: (r[0][0][1], r[0][0][0]))
            for line in lines:
                text = line[1]
                confidence = float(line[2])
                if confidence >= OCR_CONFIDENCE_THRESHOLD and len(text.strip()) > 1:
                    full_text.append(text.strip())
    except Exception:
        pass  # Graceful degradation: no text for this page

    final_text = "\n".join(full_text)
    with open(text_output_path, "w", encoding="utf-8") as f:
        f.write(final_text)

    return chart_output_path, final_text


def build_index():
    setup_dirs()

    # 1. Load Model
    print(f"Loading Model ({VISUAL_MODEL_NAME})...")
    model = SentenceTransformer(VISUAL_MODEL_NAME)

    # 2. Process Images
    image_files = sorted(list(IMAGE_DIR.glob("*.png")))
    print(f"Found {len(image_files)} images to process.")

    embeddings = []
    metadata = {}
    embed_idx = 0  # Separate counter for successful embeddings

    print("Processing images (Crop + OCR + Embed)...")
    for img_path in tqdm(image_files):
        try:
            # A. Extract Chart & Text
            chart_path, text_content = process_image(img_path)

            if not chart_path:
                continue

            # B. Generate Embedding for the CHART only
            pil_img = Image.open(chart_path)
            emb = model.encode(pil_img)

            embeddings.append(emb)

            # C. Save Metadata keyed by embed_idx to stay in sync with FAISS
            metadata[embed_idx] = {
                "original_path": str(img_path),
                "chart_path": str(chart_path),
                "notes_path": str(NOTES_DIR / f"{img_path.stem}.txt"),
                "preview_text": text_content[:100].replace("\n", " ")
                if text_content
                else "",
            }
            embed_idx += 1

        except Exception as e:
            print(f"Error on {img_path}: {e}")
            continue

    # 3. Build FAISS Index
    if not embeddings:
        print("No embeddings generated.")
        return

    embeddings_np = np.array(embeddings).astype("float32")
    faiss.normalize_L2(embeddings_np)

    print(f"Building Index with {len(embeddings_np)} vectors...")
    index = faiss.IndexFlatIP(embeddings_np.shape[1])
    index.add(embeddings_np)

    # 4. Save
    faiss.write_index(index, str(INDEX_PATH))
    with open(META_PATH, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    print(f"Done! Clean index saved to {DB_CLEAN_DIR}")


if __name__ == "__main__":
    build_index()
