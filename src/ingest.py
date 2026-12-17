import hashlib
from pathlib import Path

import chromadb
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

# Configuration
PROJECT_DIR = Path(__file__).resolve().parent.parent
DOCUMENT_DIR = PROJECT_DIR / "data" / "documents"
CHROMA_DIR = PROJECT_DIR / "data" / "chroma"

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
COLLECTION_NAME = "adaptive_rag"

CHUNK_SIZE = 100
CHUNK_OVERLAP = 20


def load_model():
    print("Loading embedding model...")
    return SentenceTransformer(MODEL_NAME)


def extract_text(file_path):
    if file_path.suffix.lower() == ".txt":
        return file_path.read_text(encoding="utf-8")

    if file_path.suffix.lower() == ".pdf":
        reader = PdfReader(str(file_path))
        return "\n".join(
            page.extract_text() or "" for page in reader.pages
        )

    return ""


def split_into_chunks(text):
    words = text.split()
    chunks = []

    start = 0
    while start < len(words):
        end = start + CHUNK_SIZE
        chunk = " ".join(words[start:end])

        if chunk.strip():
            chunks.append(chunk)

        if end >= len(words):
            break

        start = end - CHUNK_OVERLAP

    return chunks


def ingest_documents():
    DOCUMENT_DIR.mkdir(parents=True, exist_ok=True)
    CHROMA_DIR.mkdir(parents=True, exist_ok=True)

    model = load_model()

    client = chromadb.PersistentClient(path=str(CHROMA_DIR))

    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"}
    )

    total_chunks = 0

    files = [
        path for path in DOCUMENT_DIR.rglob("*")
        if path.is_file() and path.suffix.lower() in {".txt", ".pdf"}
    ]

    if not files:
        print("No PDF or TXT documents found!")
        return

    for file_path in files:
        print(f"\nProcessing: {file_path.name}")

        text = extract_text(file_path)

        if not text.strip():
            print("No extractable text. Skipping.")
            continue

        chunks = split_into_chunks(text)

        if not chunks:
            continue

        embeddings = model.encode(
            chunks,
            normalize_embeddings=True,
            show_progress_bar=True
        )

        ids = []
        metadatas = []

        for index, chunk in enumerate(chunks):
            unique_string = (
                f"{file_path.resolve()}:{index}:{chunk}"
            )
            chunk_id = hashlib.sha256(
                unique_string.encode()
            ).hexdigest()

            ids.append(chunk_id)

            metadatas.append({
                "source": file_path.name,
                "chunk_index": index
            })
        # Remove previous chunks from this source before re-ingestion
        collection.delete(
            where={"source": file_path.name}
        )
        collection.upsert(
            ids=ids,
            documents=chunks,
            embeddings=embeddings.tolist(),
            metadatas=metadatas
        )

        total_chunks += len(chunks)

        print(f"Stored {len(chunks)} chunks.")

    print("\nIngestion completed!")
    print(f"Total chunks processed: {total_chunks}")
    print(f"Total chunks in database: {collection.count()}")


if __name__ == "__main__":
    ingest_documents()
