import json
import time

import faiss
import numpy as np
from PIL import Image
from sentence_transformers import SentenceTransformer
from tqdm import tqdm

from config import DB_DIR, IMAGE_DIR, VISUAL_MODEL_NAME

# Derived paths
INDEX_PATH = DB_DIR / "index.faiss"
META_PATH = DB_DIR / "index_meta.json"


def build_vector_index():
    """
    Reads images, generates embeddings using CLIP, and builds a FAISS index.
    """
    if not IMAGE_DIR.exists():
        print(f"Error: Image directory {IMAGE_DIR} not found.")
        return

    DB_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Load Model
    print(f"Loading Vision Model ({VISUAL_MODEL_NAME})...")
    try:
        model = SentenceTransformer(VISUAL_MODEL_NAME)
    except Exception as e:
        print(f"Failed to load model: {e}")
        return

    # 2. Find Images
    image_files = sorted(list(IMAGE_DIR.glob("*.png")))
    if not image_files:
        print("No images found to index.")
        return

    print(f"Found {len(image_files)} images to index.")

    # 3. Generate Embeddings
    embeddings = []
    metadata = {}
    embed_idx = 0  # Separate counter to stay in sync with FAISS index

    print("Generating embeddings...")
    start_time = time.time()

    for img_path in tqdm(image_files, desc="Indexing"):
        try:
            img = Image.open(img_path)
            emb = model.encode(img)

            embeddings.append(emb)
            metadata[embed_idx] = str(img_path)
            embed_idx += 1

        except Exception as e:
            print(f"Error processing {img_path}: {e}")
            continue

    if not embeddings:
        print("No embeddings generated.")
        return

    # Convert to numpy array for FAISS
    embeddings_np = np.array(embeddings).astype("float32")

    # Normalize vectors (important for Cosine Similarity / Inner Product)
    faiss.normalize_L2(embeddings_np)

    # 4. Build FAISS Index
    print(f"\nBuilding FAISS index with dimension {embeddings_np.shape[1]}...")
    # IndexFlatIP = Inner Product (which is Cosine Similarity on normalized vectors)
    index = faiss.IndexFlatIP(embeddings_np.shape[1])
    index.add(embeddings_np)

    # 5. Save Index and Metadata
    print(f"Saving index to {INDEX_PATH}...")
    faiss.write_index(index, str(INDEX_PATH))

    print(f"Saving metadata to {META_PATH}...")
    with open(META_PATH, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    end_time = time.time()
    print(f"\nIndexing complete!")
    print(f"Time taken: {end_time - start_time:.2f} seconds")
    print(f"Total vectors: {index.ntotal}")


if __name__ == "__main__":
    build_vector_index()
