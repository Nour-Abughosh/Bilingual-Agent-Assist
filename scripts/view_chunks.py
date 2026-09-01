"""
Dump chunks from all 3 strategies to readable .txt files so you can
actually open and browse them - run from the project root:

    .venv\\Scripts\\python.exe scripts\\view_chunks.py

Writes to scratch_chunks/<strategy>_<lang>.txt, one chunk per block,
separated by a line of dashes with its index and length. Open the files in
VS Code (not the terminal - Arabic renders correctly there, the console
mangles it).
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from Chunking.chunking import STRATEGIES, chunk_document, document_full_text, load_html_documents  # noqa: E402

OUT_DIR = ROOT / "scratch_chunks"


def main() -> None:
    OUT_DIR.mkdir(exist_ok=True)
    docs = load_html_documents()

    for lang in ("en", "ar"):
        lang_docs = {k: v for k, v in docs.items() if k[0] == lang}

        for strategy in STRATEGIES:
            all_chunks = []
            for (_, source_file), sections in lang_docs.items():
                full_text = document_full_text(sections)
                params = (
                    {"size": 500, "overlap": 50}
                    if strategy == "fixed_size"
                    else ({"size_limit": 500} if strategy == "sentence_based" else {})
                )
                chunks = chunk_document(strategy, full_text, sections, **params)
                all_chunks.extend((source_file, c) for c in chunks)

            out_path = OUT_DIR / f"{strategy}_{lang}.txt"
            with open(out_path, "w", encoding="utf-8") as f:
                for i, (source_file, chunk) in enumerate(all_chunks):
                    f.write(f"----- chunk {i} | {source_file} | {len(chunk)} chars -----\n")
                    f.write(chunk)
                    f.write("\n\n")
            print(f"{strategy:16s} {lang}  {len(all_chunks):4d} chunks -> {out_path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
