import os
import json
import time
import numpy as np
import faiss
from pathlib import Path
from tqdm import tqdm
from sentence_transformers import SentenceTransformer
from PIL import Image

# Configuration
IMAGE_DIR = Path("data/images")
DB_DIR = Path("data/db")
INDEX_PATH = DB_DIR / "index.faiss"
META_PATH = DB_DIR / "index_meta.json"
MODEL_NAME = "clip-ViT-B-32"  # Fast and accurate for visual patterns

def build_vector_index():
    """
    Reads images, generates embeddings using CLIP, and builds a FAISS index.
    """
    if not IMAGE_DIR.exists():
        print(f"Error: Image directory {IMAGE_DIR} not found.")
        return

    DB_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Load Model
    print(f"Loading Vision Model ({MODEL_NAME})...")
    try:
        model = SentenceTransformer(MODEL_NAME)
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
    metadata = {}  # Map ID -> Filename

    print("Generating embeddings...")
    start_time = time.time()

    # Process in batches to manage memory if we had thousands, 
    # but for simplicity we'll do one by one or small batches here.
    # SentenceTransformers handles batching internally if we pass a list, 
    # but for progress tracking with images, loop is often clearer.
    
    for idx, img_path in enumerate(tqdm(image_files, desc="Indexing")):
        try:
            # Load image
            img = Image.open(img_path)
            
            # Generate embedding (model.encode handles image preprocessing)
            emb = model.encode(img)
            
            embeddings.append(emb)
            metadata[idx] = str(img_path)
            
        except Exception as e:
            print(f"Error processing {img_path}: {e}")
            continue

    if not embeddings:
        print("No embeddings generated.")
        return

    # Convert to numpy array for FAISS
    embeddings_np = np.array(embeddings).astype('float32')
    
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
    with open(META_PATH, 'w', encoding='utf-8') as f:
        json.dump(metadata, f, indent=2)

    end_time = time.time()
    print(f"\nIndexing complete!")
    print(f"Time taken: {end_time - start_time:.2f} seconds")
    print(f"Total vectors: {index.ntotal}")

if __name__ == "__main__":
    build_vector_index()
