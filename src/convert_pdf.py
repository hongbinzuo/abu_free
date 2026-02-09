import os
import time

import fitz  # PyMuPDF
from tqdm import tqdm

from config import IMAGE_DIR, PDF_PAGE_LIMIT, PDF_PATH, ZOOM_X, ZOOM_Y


def convert_pdf_to_images(pdf_path, output_dir):
    """
    Converts a PDF to images, saving them to the output directory.
    Handles large files by processing one page at a time.
    """
    if not os.path.exists(pdf_path):
        print(f"Error: PDF not found at {pdf_path}")
        return

    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Opening PDF: {pdf_path}")
    try:
        doc = fitz.open(pdf_path)
    except Exception as e:
        print(f"Failed to open PDF: {e}")
        return

    total_pages = len(doc)
    print(f"Total pages: {total_pages}")

    if PDF_PAGE_LIMIT:
        print(f"Test Mode: Processing only first {PDF_PAGE_LIMIT} pages.")
        pages_to_process = min(total_pages, PDF_PAGE_LIMIT)
    else:
        pages_to_process = total_pages

    # Matrix for zooming (higher quality)
    mat = fitz.Matrix(ZOOM_X, ZOOM_Y)

    print("Starting conversion...")
    start_time = time.time()

    # Iterate through pages
    for i in tqdm(range(pages_to_process), desc="Converting Pages"):
        try:
            page = doc.load_page(i)  # number of page

            # Convert to pixmap (image)
            pix = page.get_pixmap(matrix=mat)

            # Save path: data/images/page_0001.png
            output_filename = output_dir / f"page_{i + 1:05d}.png"

            # Save
            pix.save(str(output_filename))

            # Optional: Clear memory explicitly if needed (PyMuPDF handles this well usually)
            del pix
            del page

        except Exception as e:
            print(f"Error processing page {i + 1}: {e}")
            continue

    end_time = time.time()
    duration = end_time - start_time
    print(f"\nConversion complete!")
    print(f"Time taken: {duration:.2f} seconds")
    print(f"Average time per page: {duration / pages_to_process:.4f} seconds")
    doc.close()


if __name__ == "__main__":
    convert_pdf_to_images(PDF_PATH, IMAGE_DIR)
