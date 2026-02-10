from pathlib import Path

import cv2
from rapidocr_onnxruntime import RapidOCR

# Configuration
IMAGE_PATH = "data/images/page_00088.png"


def test_ocr(image_path):
    img = cv2.imread(image_path)
    if img is None:
        print("Error: Could not read image.")
        return

    print(f"--- Extracting Text from {image_path} ---")
    ocr = RapidOCR()
    result, elapse = ocr(img)

    if not result:
        print("\nNo text detected.")
        return

    lines = sorted(result, key=lambda r: (r[0][0][1], r[0][0][0]))
    for i, line in enumerate(lines):
        text = line[1]
        confidence = float(line[2])
        if confidence >= 0.5:
            print(f"[{i}] (conf={confidence:.2f}) {text}")

    print(f"\nDetected {len(lines)} text regions. Time: {elapse}")


if __name__ == "__main__":
    test_ocr(IMAGE_PATH)
