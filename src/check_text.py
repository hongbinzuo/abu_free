import fitz

PDF_PATH = r"C:\baidunetdiskdownload\阿布图表百科全书8800合并版-原版.pdf"

def check_text_content(pdf_path, pages):
    doc = fitz.open(pdf_path)
    
    for p in pages:
        text = doc.load_page(p).get_text()
        print(f"\n--- Page {p} Text Content ---")
        if len(text.strip()) > 0:
            print(text[:500])  # Print first 500 chars
        else:
            print("[No text layer detected]")
            
    doc.close()

if __name__ == "__main__":
    check_text_content(PDF_PATH, [88, 100])
