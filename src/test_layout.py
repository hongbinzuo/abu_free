import cv2
import numpy as np
from pathlib import Path

IMAGE_PATH = "data/images/page_00088.png"
OUTPUT_PATH = "layout_debug_00088.png"

def analyze_layout(image_path, output_path):
    # 1. Read Image
    img = cv2.imread(image_path)
    if img is None:
        print("Error: Could not read image.")
        return

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    # 2. Edge Detection / Thresholding
    # Invert because charts usually have white background
    # We want to find dark content (axes, candles, text)
    _, thresh = cv2.threshold(gray, 240, 255, cv2.THRESH_BINARY_INV)

    # 3. Dilate to connect text characters into blocks, but keep chart distinct
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (10, 10))
    dilated = cv2.dilate(thresh, kernel, iterations=2)

    # 4. Find Contours
    contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    # 5. Filter and Draw
    chart_candidates = []
    text_candidates = []

    img_area = img.shape[0] * img.shape[1]
    
    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        area = w * h
        
        # Filter noise
        if area < 1000: 
            continue

        # Heuristic: Charts are usually large and boxy
        # Text blocks are usually wide but shorter, or smaller
        if area > img_area * 0.2:  # > 20% of page is likely the chart
            chart_candidates.append((x, y, w, h))
            color = (0, 255, 0) # Green for Chart
            label = "Chart"
        else:
            text_candidates.append((x, y, w, h))
            color = (0, 0, 255) # Red for Text
            label = "Text"

        cv2.rectangle(img, (x, y), (x+w, y+h), color, 3)
        cv2.putText(img, label, (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)

    cv2.imwrite(output_path, img)
    print(f"Saved debug layout to {output_path}")
    print(f"Found {len(chart_candidates)} chart candidates and {len(text_candidates)} text candidates.")

if __name__ == "__main__":
    analyze_layout(IMAGE_PATH, OUTPUT_PATH)
