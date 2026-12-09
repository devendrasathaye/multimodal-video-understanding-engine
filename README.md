# Multimodal Intelligence & Video Understanding Engine

A modular Python & FastAPI engine for **temporal video understanding** across visual, audio, and language signals. It ingests videos, extracts and aligns speech transcripts, visual scenes, and sharp keyframes onto a single canonical timeline, indexes multimodal segments, and answers natural-language questions with **exact timestamp citations**—or explicitly reports *"insufficient evidence"* when the video does not support an answer.

---

## Why This Project?

Naive video summarizers treat a video as either a single image or an unaligned wall of transcript text, losing temporal order, speaker transitions, and visual context. This engine solves that by combining:

- **Deterministic media processing** (`FFmpeg` / `ffprobe`) for reproducible stream inspection and normalized audio.
- **Parallel modality extraction** (`faster-whisper` ASR + sentence-boundary regrouping + VAD + optional anonymous diarization running concurrently with `PySceneDetect` + single-pass `OpenCV` keyframe extraction).
- **Canonical timeline alignment** that merges rapid visual cuts (`min_aligned_segment_seconds`), maps each speech utterance uniquely without duplication, and optionally captions preview keyframes (`BLIP` / `HF` / `Ollama`).
- **Hybrid retrieval & grounded QA** (Dense `SentenceTransformers` + Okapi `BM25` + optional `CLIP` fused with RRF and `CrossEncoder` reranking, plus pluggable `Extractive`, `Ollama`, `HuggingFace`, or `OpenAI-compatible` VLMs).
- **Resumable stage execution** via atomic `manifest.json` checkpoints, warm-cached `Celery` + `Redis` workers, and non-blocking `202` async dispatch.
- **Video AI Studio UI** (`GET /`) in a clean light-theme workspace with drag-and-drop upload, live 1s stage polling, playback-synced timeline highlighting, and clickable timestamp citations.

---

## Architecture

```mermaid
flowchart LR
    UI["Video AI Studio UI (GET /) & OpenAPI (/docs)"] --> API["FastAPI App (src/video_ai/api/)"]

    API -->|"POST /videos"| Ingest["Ingestion & ManifestStore (manifest.json)"]
    Ingest --> Media["MediaPreprocessor (FFmpeg / ffprobe)"]
    Media -->|"audio.wav & metadata"| Ingest

    API -->|"POST /process"| Dispatch["Sync or Async Dispatch (?async_mode=true)"]
    Dispatch --> Worker["Celery Worker + Redis"]
    Dispatch --> Runner["ExtractionRunner (src/video_ai/pipeline.py)"]
    Worker --> Runner
    Ingest <-->|"stage state & cache"| Runner

    Runner --> Audio["AudioPipeline (faster-whisper + Sentence Regrouping)"]
    Runner --> Vision["VisionPipeline (PySceneDetect + Single-Pass OpenCV)"]
    Audio --> Align["AlignmentPipeline (Canonical Clock + Coalescing + BLIP Captions)"]
    Vision --> Align
    Align --> Index["IndexingPipeline (Dense + BM25 + CLIP + CrossEncoder Reranker)"]

    API -->|"POST /ask"| QA["GroundedQAService (Bounded Context + Citations)"]
    Index --> QA
    Align --> QA
```

See [docs/architecture.md](docs/architecture.md) for the full sequence diagram, artefact layout, and milestone breakdown.

---

## Repository Structure

```text
.
├── .github/workflows/ci.yml    # Lint, format, pytest, eval smoke, pip-audit, Docker build
├── configs/pipeline.yaml       # Reference pipeline defaults
├── docs/                       # Architecture, API reference, benchmarks, privacy & ADR
├── evals/                      # Labelled sample annotations and QA evaluation pairs
├── scripts/                    # Sample video generator & reproducible eval CLI
├── src/video_ai/
│   ├── ingestion/              # Upload validation, atomic manifest store, retention cleanup
│   ├── media/                  # FFmpeg / ffprobe wrapper
│   ├── audio/                  # faster-whisper ASR, VAD, optional anonymous diarization
│   ├── vision/                 # PySceneDetect, single-pass OpenCV keyframes, VLM clients
│   ├── alignment/              # Canonical clock, scene coalescing, cached BLIP captions
│   ├── indexing/               # Dense + Okapi BM25 + CLIP, RRF, CrossEncoder reranker, stores
│   ├── reasoning/              # Bounded context assembly & evidence-grounded QA
│   ├── evals/                  # WER/CER, Scene P/R/F1, Recall@K/MRR/nDCG, Grounding, System metrics
│   └── api/                    # FastAPI app, REST endpoints, media/frame serving, Studio UI
├── tests/                      # Unit, API contract, concurrency, eval & UI tests
├── workers/                    # Celery app & warm-cached resumable worker tasks
├── Dockerfile                  # Non-root Python 3.11 image with FFmpeg & ML extras
├── compose.yaml                # api, worker, redis (V1)
└── pyproject.toml              # Pinned dependencies, optional extras, Ruff & pytest config
```

---

## Quickstart

### Option A — Docker Compose (Recommended)

Includes `ffmpeg`, `faster-whisper`, `PySceneDetect`, `OpenCV`, `SentenceTransformers`, `FAISS`, `Celery` worker, and `Redis 7`:

```bash
cp .env.example .env
docker compose up --build
```

Open:
- **Video AI Studio UI:** `http://127.0.0.1:8000/`
- **Interactive OpenAPI Docs:** `http://127.0.0.1:8000/docs`
- **Health Check:** `http://127.0.0.1:8000/health`

Downloaded Hugging Face models are persisted under `./data/.cache/huggingface` across container restarts. *(Note: V1 uses filesystem manifest/artefact persistence with cross-process file locking; PostgreSQL via `.[db]` is reserved for future multi-node metadata storage and is not started in `compose.yaml`.)*

### Option B — Local Python Setup (Python 3.11+)

> Local runs that inspect/process real videos require `ffmpeg` and `ffprobe` on your `PATH`.

```bash
git clone <your-repo-url>
cd multimodel-video-understanding-engine

python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate

pip install -e ".[dev]"
cp .env.example .env
uvicorn video_ai.api.app:app --reload
```

Optional extras in [pyproject.toml](pyproject.toml):
- `.[media]` — `scenedetect`, `opencv-python-headless`
- `.[audio]` — `faster-whisper`
- `.[indexing]` — `sentence-transformers`, `faiss-cpu`
- `.[worker]` — `celery`, `redis`
- `.[db]` — `sqlalchemy`, `psycopg[binary]`, `alembic`

---

## Configuration (`.env`)

By default, QA runs in zero-cost `extractive` mode (`VIDEO_AI_VLM_BACKEND=extractive`). You can enable free local open-weights visual understanding, keyframe captioning, cross-encoder reranking, or a free local **Ollama** VLM with zero paid API keys:

```env
# Free local generative VLM via Ollama (https://ollama.com)
VIDEO_AI_VLM_BACKEND=ollama
VIDEO_AI_VLM_MODEL_NAME=qwen2.5vl:3b

# Free local open-weights keyframe captioning (BLIP) & visual search (CLIP)
VIDEO_AI_ENABLE_KEYFRAME_CAPTIONING=true
VIDEO_AI_CAPTION_BACKEND=blip
VIDEO_AI_ENABLE_VISUAL_INDEXING=true

# Free local cross-encoder reranker (enabled by default in compose.yaml)
VIDEO_AI_ENABLE_RERANKER=true
```

See [.env.example](.env.example) for all supported `VIDEO_AI_*` settings.

---

## API Workflow Example

```bash
# 1. Upload an authorized video (authorization is explicitly opt-in)
curl -X POST http://127.0.0.1:8000/videos \
  -F "file=@sample.mp4" \
  -F "authorized=true"

# 2. Queue asynchronous extraction, alignment & indexing (returns 202 Accepted)
curl -X POST "http://127.0.0.1:8000/videos/<media_job_id>/process?async_mode=true"

# 3. Poll stage progress & errors
curl http://127.0.0.1:8000/videos/<media_job_id>/status

# 4. Inspect unified timeline or search segments
curl http://127.0.0.1:8000/videos/<media_job_id>/timeline
curl "http://127.0.0.1:8000/videos/<media_job_id>/segments?q=deployment&top_k=5"

# 5. Ask a timestamp-grounded question
curl -X POST http://127.0.0.1:8000/videos/<media_job_id>/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "What happens in the second scene?"}'

# 6. Delete video & all derived artefacts
curl -X DELETE http://127.0.0.1:8000/videos/<media_job_id>
```

Full endpoint contracts are documented in [docs/api.md](docs/api.md).

---

## Testing & Evaluation

### Automated Tests & Linting

```bash
ruff check .
ruff format --check .
pytest -v
```

Latest verified test run: **49 passed, 1 skipped** (`test_ffmpeg_end_to_end_integration` is skipped when `ffmpeg`/`ffprobe` are not installed on the local host `PATH`, and executes in CI / Docker where `ffmpeg` is installed).

### Reproducible Evaluation Harness

Run per-modality and end-to-end metrics against [evals/annotations/sample_01.json](evals/annotations/sample_01.json) and [evals/questions/sample_01.json](evals/questions/sample_01.json):

```bash
python scripts/run_eval.py
```

Measured baseline on `sample_01` (Windows 11, Python 3.13.17, `hashing:256` + Okapi BM25 hybrid retrieval, `extractive:grounded` QA backend, reference annotations):
- **Retrieval (`query_count=4`):** `Recall@1 = 0.75`, `Recall@3 = 0.75`, `Recall@5 = 0.75`, `MRR = 0.75`, `nDCG@5 = 0.75`
- **Answer Grounding (`case_count=5`):** `claim_support_rate = 1.00`, `insufficient_evidence_accuracy = 1.00`, `timestamp_tolerance_accuracy = 0.75`, `event_order_accuracy = 1.00`
- **System:** `0.0453s` total (`0.2265s` / video min), `0.0869 MB` peak traced memory, `12,457 bytes` storage, `0.0` failure rate

Full methodology and caveats are documented in [docs/benchmarks.md](docs/benchmarks.md).

---

## Scope Boundaries & Known Limitations

- **Explicit Exclusions:** Real-time multi-camera/RTSP surveillance, face or real-world speaker identity recognition (diarization emits anonymous `SPEAKER_00` labels only), emotion/sensitive-trait inference, and training foundation models from scratch.
- **Default QA Mode:** Out of the box without a local/remote VLM configured, QA uses `ExtractiveEvidenceBackend`; configure `ollama`, `hf`, or `openai_compatible` in `.env` for generative multimodal reasoning over keyframes + transcripts.
- **Storage:** Per-job artefacts (`data/jobs/<id>/`) are stored on local or mounted Docker volume storage (synchronized with cross-process OS file locks) rather than a database or cloud object storage (S3/GCS); PostgreSQL (`.[db]`) is reserved for future V2 scaling.

---

## Documentation

- [Implementation Summary (Phase 0 to Current State)](docs/implementation_summary.md)
- [Architecture & Sequence Diagrams](docs/architecture.md)
- [API Reference](docs/api.md)
- [Benchmarks & Evaluation](docs/benchmarks.md)
- [Privacy, Rights & Licensing](docs/privacy_and_rights.md)
- [ADR 0001: Modular Monolith & Resumable Stages](docs/adr/0001-modular-monolith-and-resumable-stages.md)
