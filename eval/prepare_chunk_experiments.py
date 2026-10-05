import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from Chunking.chunking import load_html_documents, document_full_text, chunk_fixed_size
from Embedding.embed_store import embed_and_store

CHUNK_SIZES = [250, 500, 750]


def build_chunks_for_size(size: int) -> list[dict]:
    docs = load_html_documents()
    chunks = []
    for (lang, source_file), sections in docs.items():
        full_text = document_full_text(sections)
        pieces = chunk_fixed_size(full_text, size=size, overlap=50)
        for i, text in enumerate(pieces):
            chunks.append({
                "id": f"{lang}:{source_file}:fixed{size}:{i:03d}",
                "text": text,
                "metadata": {"language": lang, "source_file": source_file},
            })
    return chunks


if __name__ == "__main__":
    for size in CHUNK_SIZES:
        model_key = f"e1_fixed_{size}"
        chunks = build_chunks_for_size(size)
        print(f"\n=== {model_key}: {len(chunks)} chunks ===", file=sys.stderr)
        stats = embed_and_store(model_key, chunks)
        print(stats, file=sys.stderr)