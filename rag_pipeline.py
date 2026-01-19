# rag_pipeline.py

import faiss
import numpy as np
from pathlib import Path

from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline

# ---------------- CONFIG ----------------
FAISS_INDEX_PATH = Path("data/processed/faiss_index.bin")
EMBEDDINGS_NPY_PATH = Path("data/processed/embeddings.npy")
CHUNKS_PATH = Path("data/processed/chunks.txt")

# Tiny model that runs on CPU
LLM_NAME = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"

TOP_K = 3
# ----------------------------------------


# Load chunks
def load_chunks():
    return CHUNKS_PATH.read_text(encoding="utf-8").splitlines()


# Load FAISS index + embeddings
def load_vector_store():
    index = faiss.read_index(str(FAISS_INDEX_PATH))
    embeddings = np.load(EMBEDDINGS_NPY_PATH)
    return index, embeddings


# Embed user query
def get_query_embedding(model, query):
    return model.encode([query], convert_to_numpy=True)[0]


# Retrieve similar chunks
def retrieve_chunks(query_embedding, index, chunks):
    distances, indices = index.search(np.array([query_embedding]), TOP_K)

    results = []
    for i in indices[0]:
        results.append(chunks[i])
    return results


# Load TinyLlama LLM
def load_llm():
    print("[+] Loading TinyLlama (1.1B Chat)...")

    tokenizer = AutoTokenizer.from_pretrained(LLM_NAME)
    model = AutoModelForCausalLM.from_pretrained(
        LLM_NAME,
        device_map="cpu",
        torch_dtype="float32"
    )

    pipe = pipeline(
        "text-generation",
        model=model,
        tokenizer=tokenizer,
        max_new_tokens=256,
        temperature=0.3,
        do_sample=True,
    )
    return pipe


# Build prompt for RAG
def build_prompt(query, context_chunks):
    context = "\n\n".join(context_chunks)
    return f"""
You are a helpful assistant. Use ONLY the context below to answer.

--- CONTEXT ---
{context}

--- QUESTION ---
{query}

If the answer is not in the context, respond with:
"I don't know based on the provided documents."

--- ANSWER ---
"""


# RAG main pipeline
def answer_question(query):
    chunks = load_chunks()
    index, embeddings = load_vector_store()

    # Load embedding model
    embed_model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

    # Embed query
    query_emb = get_query_embedding(embed_model, query)

    # Retrieve context
    context = retrieve_chunks(query_emb, index, chunks)

    # Load LLM
    llm = load_llm()

    # Build prompt
    prompt = build_prompt(query, context)

    # Run generation
    output = llm(prompt)[0]["generated_text"]
    return output


# For testing manually
if __name__ == "__main__":
    print("Ask something from your PDF:")
    q = input(">>> ")

    ans = answer_question(q)
    print("\n----------------------------------------")
    print(ans)
