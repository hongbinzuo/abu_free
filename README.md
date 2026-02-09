# Abu Chart Pattern Scanner

A local AI system to ingest 9,000+ pages of trading charts, index them using Computer Vision (CLIP), and allow for "Fractal Search" (finding similar historical patterns).

## Setup

1.  **Activate Environment:**
    ```powershell
    .venv\Scripts\activate
    ```

2.  **Convert PDF to Images:**
    *   Edit `src/convert_pdf.py` to set `LIMIT = None` for full processing.
    *   Run:
        ```powershell
        python src/convert_pdf.py
        ```

3.  **Build Vector Index (The "Brain"):**
    *   This downloads the AI model (first time only) and indexes all images.
    *   Run:
        ```powershell
        python src/build_index.py
        ```

## Directory Structure
*   `data/images`: Raw PNGs extracted from the PDF.
*   `data/db`: The FAISS vector index and metadata.
*   `src/`: Python source scripts.
