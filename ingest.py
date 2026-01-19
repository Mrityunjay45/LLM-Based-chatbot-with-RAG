# ingest.py
"""
Step 1 of RAG pipeline:
- Load documents from data/raw
- Convert to text
- Split into chunks
- Save chunks to data/processed/chunks.txt (one chunk per line)
"""

import os
from pathlib import Path

# PDF + text loaders
# PDF loaders
from langchain_community.document_loaders import PyPDFLoader, TextLoader

# Text splitter (working version)
from langchain_text_splitters import RecursiveCharacterTextSplitter





# ---------- CONFIG ----------
RAW_DATA_DIR = Path("data/raw")
PROCESSED_DIR = Path("data/processed")
CHUNK_SIZE = 800          # characters per chunk
CHUNK_OVERLAP = 200       # overlap between chunks (to preserve context)
OUTPUT_FILE = PROCESSED_DIR / "chunks.txt"
# ----------------------------


def load_documents():
    """Load all PDFs and .txt files from RAW_DATA_DIR into a list of LangChain Documents."""
    docs = []

    for file in RAW_DATA_DIR.iterdir():
        if file.suffix.lower() == ".pdf":
            print(f"[+] Loading PDF: {file.name}")
            loader = PyPDFLoader(str(file))
            docs.extend(loader.load())
        elif file.suffix.lower() in [".txt", ".md"]:
            print(f"[+] Loading text: {file.name}")
            loader = TextLoader(str(file), encoding="utf-8")
            docs.extend(loader.load())
        else:
            print(f"[!] Skipping unsupported file: {file.name}")

    print(f"[✓] Loaded {len(docs)} documents.")
    return docs


def split_into_chunks(docs):
    """Split documents into smaller overlapping text chunks."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        length_function=len,
    )
    chunks = splitter.split_documents(docs)
    print(f"[✓] Split into {len(chunks)} chunks.")
    return chunks


def save_chunks(chunks):
    """Save chunks to a simple text file, one chunk per line."""
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    with OUTPUT_FILE.open("w", encoding="utf-8") as f:
        for i, chunk in enumerate(chunks):
            text = chunk.page_content.replace("\n", " ").strip()
            if not text:
                continue
            f.write(text + "\n")
    print(f"[✓] Saved chunks to {OUTPUT_FILE.absolute()}")


def main():
    if not RAW_DATA_DIR.exists():
        raise FileNotFoundError(f"{RAW_DATA_DIR} does not exist. Create it and add PDFs/txt.")

    docs = load_documents()
    if not docs:
        print("[!] No documents found in data/raw. Add some PDFs or .txt files and rerun.")
        return

    chunks = split_into_chunks(docs)
    save_chunks(chunks)


if __name__ == "__main__":
    main()
