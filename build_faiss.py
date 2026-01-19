# build_faiss.py

import faiss
import numpy as np
from pathlib import Path
from sentence_transformers import SentenceTransformer

CHUNKS_PATH = Path("data/processed/chunks.txt")
FAISS_INDEX_PATH = Path("data/processed/faiss_index.bin")
EMBEDDINGS_NPY_PATH = Path("data/processed/embeddings.npy")

# Use a light embedding model (fast + great for RAG)
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


def load_chunks():
    print("[+] Loading chunks...")
    texts = CHUNKS_PATH.read_text(encoding="utf-8").splitlines()
    print(f"[✓] Loaded {len(texts)} chunks.")
    return texts


def embed_chunks(texts):
    print(f"[+] Loading embedding model: {MODEL_NAME}")
    model = SentenceTransformer(MODEL_NAME)

    print("[+] Embedding chunks... (this may take 10–20 seconds)")
    embeddings = model.encode(texts, show_progress_bar=True, convert_to_numpy=True)
    
    print(f"[✓] Created embeddings: {embeddings.shape}")
    return embeddings


def build_faiss_index(embeddings):
    dim = embeddings.shape[1]
    print(f"[+] Building FAISS index with dimension = {dim}")

    index = faiss.IndexFlatL2(dim)  # simple & effective
    index.add(embeddings)

    print(f"[✓] Added {index.ntotal} vectors to FAISS.")
    return index


def save_outputs(index, embeddings):
    print("[+] Saving FAISS index + embeddings to disk...")

    faiss.write_index(index, str(FAISS_INDEX_PATH))
    np.save(EMBEDDINGS_NPY_PATH, embeddings)

    print(f"[✓] Saved FAISS → {FAISS_INDEX_PATH}")
    print(f"[✓] Saved embeddings → {EMBEDDINGS_NPY_PATH}")


def main():
    texts = load_chunks()
    embeddings = embed_chunks(texts)
    index = build_faiss_index(embeddings)
    save_outputs(index, embeddings)


if __name__ == "__main__":
    main()
