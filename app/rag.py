# app/rag.py

import faiss
import numpy as np
from pathlib import Path

from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline

# ---------------- CONFIG ----------------
FAISS_INDEX_PATH = Path("data/processed/faiss_index.bin")
CHUNKS_PATH = Path("data/processed/chunks.txt")

LLM_NAME = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
TOP_K = 3
# ----------------------------------------

# -------- GLOBAL CACHED OBJECTS --------
faiss_index = None
chunks = None
embed_model = None
llm = None
# --------------------------------------


def initialize_models():
    """
    Load all heavy models ONCE and cache them globally.
    This is called at FastAPI startup.
    """
    global faiss_index, chunks, embed_model, llm

    if faiss_index is not None:
        return  # already initialized

    print("[INIT] Loading chunks...")
    chunks = CHUNKS_PATH.read_text(encoding="utf-8").splitlines()

    print("[INIT] Loading FAISS index...")
    faiss_index = faiss.read_index(str(FAISS_INDEX_PATH))

    print("[INIT] Loading embedding model...")
    embed_model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

    print("[INIT] Loading TinyLlama (CPU, this may take time)...")
    tokenizer = AutoTokenizer.from_pretrained(LLM_NAME)
    model = AutoModelForCausalLM.from_pretrained(
        LLM_NAME,
        device_map="cpu",
        torch_dtype="float32"
    )

    llm = pipeline(
        "text-generation",
        model=model,
        tokenizer=tokenizer,
        max_new_tokens=80,     # keep low for speed
        temperature=0.2,
        do_sample=True,
    )

    print("[INIT] All models loaded successfully!")


def retrieve_chunks(query_embedding):
    distances, indices = faiss_index.search(
        np.array([query_embedding]), TOP_K
    )
    return [chunks[i] for i in indices[0]]


def build_prompt(query, context_chunks):
    context = "\n\n".join(context_chunks)
    return f"""
You are a helpful assistant.

Answer the question using ONLY the context below.
Do NOT repeat the context or the question.
Return ONLY the final answer.

Context:
{context}

Question:
{query}

Answer:
"""


def generate_answer(query: str):
    """
    Generate answer for a query using cached models.
    """
    if faiss_index is None:
        initialize_models()

    # Embed query
    query_emb = embed_model.encode([query], convert_to_numpy=True)[0]

    # Retrieve context
    context = retrieve_chunks(query_emb)

    # Build prompt
    prompt = build_prompt(query, context)

    # Run LLM
    output = llm(prompt)[0]["generated_text"]

    # Extract answer only
    if "Answer:" in output:
        answer = output.split("Answer:")[-1].strip()
    else:
        answer = output.strip()

    return answer, context
