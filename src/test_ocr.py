import cv2
import pytesseract
import numpy as np
from pathlib import Path

# Configuration
IMAGE_PATH = "data/images/page_00088.png"
# Standard install path for the winget package we just used
TESSERACT_CMD = "C:\\Program Files\\Tesseract-OCR\\tesseract.exe"

def test_ocr(image_path):
    # 1. Setup Tesseract
    if not Path(TESSERACT_CMD).exists():
        print(f"Error: Tesseract not found at {TESSERACT_CMD}")
        return
    
    pytesseract.pytesseract.tesseract_cmd = TESSERACT_CMD

    # 2. Load Image
    img = cv2.imread(image_path)
    if img is None:
        print("Error: Could not read image.")
        return

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    # 3. Layout Analysis (Simplified from before)
    # Invert to find dark content
    _, thresh = cv2.threshold(gray, 240, 255, cv2.THRESH_BINARY_INV)
    
    # Dilate to merge text characters into blocks
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 5)) # Wide kernel for text lines
    dilated = cv2.dilate(thresh, kernel, iterations=2)
    
    contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    img_area = img.shape[0] * img.shape[1]
    
    print(f"--- Extracting Text from {image_path} ---")
    
    extracted_texts = []

    for i, cnt in enumerate(contours):
        x, y, w, h = cv2.boundingRect(cnt)
        area = w * h
        
        # Filter: Ignore small noise and the main chart (too big)
        if area < 500: continue
        if area > img_area * 0.3: 
            print(f"Skipping large block (likely chart): {w}x{h}")
            continue

        # Crop the text block
        roi = gray[y:y+h, x:x+w]
        
        # Run OCR
        # lang='chi_sim+eng' would be ideal if installed, defaulting to eng for now
        # psm 6 = Assume a single uniform block of text
        text = pytesseract.image_to_string(roi, lang='eng', config='--psm 6')
        
        clean_text = text.strip()
        if len(clean_text) > 5:
            extracted_texts.append(clean_text)
            print(f"\n[Block {i}] Text:\n{clean_text}")

    if not extracted_texts:
        print("\nNo text extracted. (Check if language data is installed or image quality)")
    else:
        print(f"\nSuccessfully extracted {len(extracted_texts)} text blocks.")

if __name__ == "__main__":
    test_ocr(IMAGE_PATH)
