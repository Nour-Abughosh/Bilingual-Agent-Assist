FROM python:3.12-slim

WORKDIR /app

# Install deps first so this layer is cached across code-only changes.
# --index-url points pip at the CPU-only torch wheels as the primary index,
# with --extra-index-url falling back to PyPI for everything else, all
# resolved in one pass. A separate "pip install torch" step first does NOT
# work here - sentence-transformers' own dependency resolution in a later
# step re-pulls torch from the default (GPU) index and silently overwrites
# it, dragging in the full NVIDIA CUDA toolkit (~2GB+) even though this
# project only ever runs inference on CPU (see hybrid-results.md reranker
# latency notes).
COPY requirements.txt .
RUN pip install --no-cache-dir \
    --index-url https://download.pytorch.org/whl/cpu \
    --extra-index-url https://pypi.org/simple \
    -r requirements.txt

# Application code and the one runtime data file the API actually needs
# (ingested_records.json - not the raw corpus/, which only Task 1's
# offline ingest.py pipeline touches)
COPY api/ api/
COPY Ingestion/ Ingestion/
COPY Chunking/ Chunking/
COPY Embedding/ Embedding/
COPY Retrieval/ Retrieval/
COPY prompts/ prompts/
COPY ingested_records.json .

EXPOSE 8000

# 0.0.0.0, not 127.0.0.1 - binding to localhost inside the container would
# make it unreachable from outside, even with the port mapping in place.
CMD ["uvicorn", "api.app:app", "--host", "0.0.0.0", "--port", "8000"]

COPY config.py .
