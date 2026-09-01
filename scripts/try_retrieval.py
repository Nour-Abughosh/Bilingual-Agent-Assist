"""
Manually try out the 3 retrieval modes from the project root:

    .venv\\Scripts\\python.exe scripts\\try_retrieval.py

Edit QUERY / LANG / MODE below and re-run, or pass them as arguments:

    .venv\\Scripts\\python.exe scripts\\try_retrieval.py "*949#" en hybrid
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from Retrieval.retrieval import retrieve  

QUERY = "كيف اتحقق من رصيدي؟"
LANG = "ar"
MODE = "hybrid"  # "vector", "keyword", or "hybrid"

if __name__ == "__main__":
    if len(sys.argv) >= 4:
        QUERY, LANG, MODE = sys.argv[1], sys.argv[2], sys.argv[3]

    print(f"mode={MODE}  lang={LANG}  query={QUERY!r}\n")
    results = retrieve(MODE, QUERY, LANG, top_k=5)
    for i, r in enumerate(results, 1):
        # Whichever of these actually determined this result's position:
        # hybrid mode (no reranker, either language - see hybrid-results.md)
        # -> fusion_score; single-mode (vector/keyword alone) -> just score.
        display_score = r.get("fusion_score", r["score"])
        section = r["metadata"].get("section")
        print(f"{i}. score={round(display_score, 4)}  {r['id']}  |  {section}")
