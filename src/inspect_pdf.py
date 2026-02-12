import fitz  # PyMuPDF

PDF_PATH = r"C:\baidunetdiskdownload\阿布图表百科全书8800合并版-原版.pdf"

def inspect_pdf(pdf_path, page_num=50):
    doc = fitz.open(pdf_path)
    page = doc.load_page(page_num)
    
    print(f"--- Inspection of Page {page_num} ---")
    
    # 1. Check for Text
    text = page.get_text()
    if text.strip():
        print(f"[Text Detected]: Yes ({len(text)} chars)")
        sample = text[:100].replace("\n", " ")
        print(f"Sample: {sample}...")
    else:
        print("[Text Detected]: No (Likely a scanned image)")

    # 2. Check for Embedded Images
    image_list = page.get_images(full=True)
    if image_list:
        print(f"[Images Detected]: {len(image_list)} embedded images found.")
        for img_index, img in enumerate(image_list):
            xref = img[0]
            base_image = doc.extract_image(xref)
            print(f"  - Image {img_index+1}: {base_image['width']}x{base_image['height']} ({base_image['ext']})")
    else:
        print("[Images Detected]: None (Page might be drawn with vector paths or is a single flat scan)")

    doc.close()

if __name__ == "__main__":
    inspect_pdf(PDF_PATH, page_num=50)
