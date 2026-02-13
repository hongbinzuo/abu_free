import json

import faiss
import fitz  # PyMuPDF
import numpy as np
from config import KNOWLEDGE_DB_DIR, KNOWLEDGE_SOURCE_DIR, TEXT_MODEL_NAME
from sentence_transformers import SentenceTransformer
from tqdm import tqdm

INDEX_PATH = KNOWLEDGE_DB_DIR / "knowledge.faiss"
META_PATH = KNOWLEDGE_DB_DIR / "knowledge_meta.json"


def get_pdf_files():
    """Finds the specific Al Brooks and Fang Fang Tu PDFs."""
    files = []

    # 1. Al Brooks & Axia
    axia = (
        KNOWLEDGE_SOURCE_DIR
        / "Al Brooks & Axia Integrated Market Behavior Analysis and Intraday Trading.pdf"
    )
    if axia.exists():
        files.append(axia)

    # 2. Fang Fang Tu Series
    # Note: The filenames might have encoding issues in the shell,
    # so we glob for the pattern "方方土*" or similar if possible,
    # or just all PDFs and filter by name.
    for f in KNOWLEDGE_SOURCE_DIR.glob("*.pdf"):
        if (
            "方方土" in f.name
            or "Al Brooks" in f.name
            or "Trading Price Action" in f.name
        ):
            if f not in files:
                files.append(f)

    return files


def extract_text_chunks(pdf_path, chunk_size=500, overlap=50):
    """
    Reads a PDF and splits it into overlapping text chunks.
    Returns: List of {"text": str, "source": str, "page": int}
    """
    doc = fitz.open(pdf_path)
    chunks = []

    print(f"Reading {pdf_path.name}...")

    for page_num, page in enumerate(doc):
        text = page.get_text()

        # Simple sliding window chunking
        # (In a production system, we'd split by paragraph)
        start = 0
        while start < len(text):
            end = start + chunk_size
            chunk_text = text[start:end].strip()

            if len(chunk_text) > 50:  # Ignore tiny chunks
                chunks.append(
                    {"text": chunk_text, "source": pdf_path.name, "page": page_num + 1}
                )

            start += chunk_size - overlap

    return chunks


def build_knowledge_base():
    KNOWLEDGE_DB_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Find Files
    pdf_files = get_pdf_files()
    if not pdf_files:
        print(f"No matching PDF files found in {KNOWLEDGE_SOURCE_DIR}")
        return

    print(f"Found {len(pdf_files)} knowledge sources.")

    # 2. Extract Text
    all_chunks = []
    for pdf in pdf_files:
        try:
            chunks = extract_text_chunks(pdf)
            all_chunks.extend(chunks)
        except Exception as e:
            print(f"Error reading {pdf}: {e}")

    print(f"Total extracted chunks: {len(all_chunks)}")

    # 3. Load Model
    print(f"Loading Text Model ({TEXT_MODEL_NAME})...")
    model = SentenceTransformer(TEXT_MODEL_NAME)

    # 4. Generate Embeddings
    print("Generating embeddings (this may take a moment)...")
    texts = [c["text"] for c in all_chunks]
    embeddings = model.encode(texts, show_progress_bar=True)

    # 5. Build Index
    embeddings_np = np.array(embeddings).astype("float32")
    faiss.normalize_L2(embeddings_np)

    index = faiss.IndexFlatIP(embeddings_np.shape[1])
    index.add(embeddings_np)

    # 6. Save
    print(f"Saving index to {INDEX_PATH}...")
    faiss.write_index(index, str(INDEX_PATH))

    print("Saving metadata...")
    # We save the text content directly in metadata for retrieval
    metadata = {}
    for i, chunk in enumerate(all_chunks):
        metadata[str(i)] = chunk

    with open(META_PATH, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)

    print("Knowledge Ingestion Complete!")


if __name__ == "__main__":
    build_knowledge_base()
