import argparse
import json

import faiss
import numpy as np
from PIL import Image
from sentence_transformers import SentenceTransformer

from config import DB_CLEAN_DIR, VISUAL_MODEL_NAME

INDEX_PATH = DB_CLEAN_DIR / "index.faiss"


def search_similar_charts(query_image_path, top_k=5, show_vector=False):
    """
    Finds the top_k most similar charts to the query image.
    """
    if not INDEX_PATH.exists() or not META_PATH.exists():
        print("Error: Index not found. Run build_index.py first.")
        return

    # 1. Load Resources
    print(f"Loading model ({VISUAL_MODEL_NAME})...")
    model = SentenceTransformer(VISUAL_MODEL_NAME)

    print("Loading index...")
    index = faiss.read_index(str(INDEX_PATH))

    with open(META_PATH, "r", encoding="utf-8") as f:
        metadata = json.load(f)

    # 2. Process Query Image
    print(f"Processing query: {query_image_path}")
    try:
        img = Image.open(query_image_path)
        query_vector = model.encode(img)

        # Normalize for Cosine Similarity
        query_vector = np.array([query_vector]).astype("float32")
        faiss.normalize_L2(query_vector)

        if show_vector:
            print(f"\n--- Vector Data (Dimension: {query_vector.shape[1]}) ---")
            print(f"First 50 values:\n{query_vector[0][:50]}")
            print("...")

    except Exception as e:
        print(f"Error reading image: {e}")
        return

    # 3. Search
    print(f"Searching for top {top_k} matches...")
    distances, indices = index.search(query_vector, top_k)

    # 4. Display Results
    print("\n--- Results ---")
    for i in range(top_k):
        idx = str(indices[0][i])
        score = distances[0][i]

        if idx in metadata:
            match_path = metadata[idx]
            print(f"Rank {i + 1}: Score {score:.4f} - {match_path}")
        else:
            print(f"Rank {i + 1}: Score {score:.4f} - [Unknown ID: {idx}]")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Search for similar chart patterns.")
    parser.add_argument(
        "image_path",
        type=str,
        help="Path to the query image (e.g., current_market.png)",
    )
    parser.add_argument(
        "--top_k", type=int, default=5, help="Number of results to return"
    )
    parser.add_argument(
        "--show_vector", action="store_true", help="Display the vector embedding"
    )
    parser.add_argument(
        "--top_k", type=int, default=5, help="Number of results to return"
    )
    parser.add_argument(
        "--show_vector", action="store_true", help="Display the vector embedding"
    )

    args = parser.parse_args()
    search_similar_charts(args.image_path, args.top_k, args.show_vector)
