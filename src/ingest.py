
import hashlib
import re
from pathlib import Path

import chromadb
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parent.parent
DOCUMENT_DIR = PROJECT_DIR / "data" / "documents"
CHROMA_DIR = PROJECT_DIR / "data" / "chroma"

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
COLLECTION_NAME = "adaptive_rag"

MAX_CHUNK_WORDS = 120
CHUNK_OVERLAP_SENTENCES = 1


# ============================================================
# MODEL
# ============================================================

def load_model():
    print("Loading embedding model...")
    return SentenceTransformer(MODEL_NAME)


# ============================================================
# DOCUMENT EXTRACTION
# ============================================================

def extract_text(file_path):
    if file_path.suffix.lower() == ".txt":
        return file_path.read_text(encoding="utf-8")

    if file_path.suffix.lower() == ".pdf":
        reader = PdfReader(str(file_path))
        return "\n".join(
            page.extract_text() or ""
            for page in reader.pages
        )

    return ""


# ============================================================
# TEXT PROCESSING
# ============================================================

def normalize_text(text):
    text = text.replace("\r\n", "\n")
    text = text.replace("\r", "\n")

    lines = [
        re.sub(r"[ \t]+", " ", line).strip()
        for line in text.split("\n")
    ]

    return "\n".join(lines)


def is_heading(line):
    words = line.split()

    return (
        bool(words)
        and len(words) <= 12
        and line.isupper()
        and any(char.isalpha() for char in line)
    )


def split_into_sentences(text):
    protected = re.sub(
        r"\b(e\.g|i\.e|Mr|Mrs|Dr|Prof)\.",
        lambda match: match.group(0).replace(".", "<DOT>"),
        text
    )

    protected = re.sub(
        r"(?<=\d)\.(?=\d)",
        "<DOT>",
        protected
    )

    sentences = re.split(
        r"(?<=[.!?])\s+",
        protected
    )

    return [
        sentence.replace("<DOT>", ".").strip()
        for sentence in sentences
        if sentence.strip()
    ]


# ============================================================
# SECTION EXTRACTION
# ============================================================

def split_into_sections(text):
    """
    Blank lines separate paragraphs, NOT sections.

    Only recognized standalone headings start a new section.
    All paragraphs are preserved.
    """

    text = normalize_text(text)

    sections = []

    current_heading = ""
    current_paragraphs = []
    current_paragraph = []

    def flush_paragraph():
        nonlocal current_paragraph

        if current_paragraph:
            paragraph = " ".join(current_paragraph).strip()

            if paragraph:
                current_paragraphs.append(paragraph)

        current_paragraph = []

    def flush_section():
        nonlocal current_heading, current_paragraphs

        flush_paragraph()

        if current_paragraphs:
            sections.append({
                "heading": current_heading,
                "paragraphs": list(current_paragraphs)
            })

        current_paragraphs = []

    for line in text.split("\n"):

        if not line:
            flush_paragraph()
            continue

        if is_heading(line):
            flush_section()
            current_heading = line
            continue

        current_paragraph.append(line)

    flush_section()

    return sections


# ============================================================
# CHUNK GENERATION
# ============================================================

def split_into_chunks(text):
    """
    Heading-aware, paragraph-preserving chunking.

    - Groups paragraphs under their section heading.
    - Never intentionally discards short paragraphs.
    - Splits oversized paragraphs at sentence boundaries.
    - Uses limited sentence overlap.
    """

    sections = split_into_sections(text)

    chunks = []

    for section in sections:

        heading = section["heading"]
        paragraphs = section["paragraphs"]

        # Combine the section paragraphs before chunking.
        sentences = []

        for paragraph in paragraphs:
            sentences.extend(
                split_into_sentences(paragraph)
            )

        if not sentences:
            continue

        current_sentences = []
        current_word_count = 0

        def save_chunk(items):
            if not items:
                return

            body = " ".join(items)

            if heading:
                body = f"{heading}\n{body}"

            chunks.append(body.strip())

        for sentence in sentences:

            sentence_word_count = len(sentence.split())

            # If one sentence itself is unusually long,
            # preserve it rather than dropping its content.
            if (
                current_sentences
                and current_word_count + sentence_word_count
                > MAX_CHUNK_WORDS
            ):

                save_chunk(current_sentences)

                overlap = current_sentences[
                    -CHUNK_OVERLAP_SENTENCES:
                ]

                current_sentences = list(overlap)

                current_word_count = sum(
                    len(item.split())
                    for item in current_sentences
                )

            current_sentences.append(sentence)
            current_word_count += sentence_word_count

        save_chunk(current_sentences)

    return chunks


# ============================================================
# DATABASE INGESTION
# ============================================================

def ingest_documents():

    DOCUMENT_DIR.mkdir(parents=True, exist_ok=True)
    CHROMA_DIR.mkdir(parents=True, exist_ok=True)

    model = load_model()

    client = chromadb.PersistentClient(
        path=str(CHROMA_DIR)
    )

    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"}
    )

    files = [
        path
        for path in DOCUMENT_DIR.rglob("*")
        if path.is_file()
        and path.suffix.lower() in {".txt", ".pdf"}
    ]

    if not files:
        print("No PDF or TXT documents found!")
        return

    total_chunks = 0

    for file_path in files:

        print(f"\nProcessing: {file_path.name}")

        text = extract_text(file_path)

        if not text.strip():
            print("No extractable text. Skipping.")
            continue

        chunks = split_into_chunks(text)

        if not chunks:
            print("No chunks generated. Skipping.")
            continue

        print(f"Generated {len(chunks)} chunks.")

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
                unique_string.encode("utf-8")
            ).hexdigest()

            ids.append(chunk_id)

            metadatas.append({
                "source": file_path.name,
                "chunk_index": index
            })

        # Replace previous chunks from this source.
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
