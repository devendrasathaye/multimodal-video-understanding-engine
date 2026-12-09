# Multimodal Intelligence & Video Understanding Engine

A modular Python/FastAPI engine for **temporal video understanding** across visual, audio, and language signals. It ingests user-authorized videos, extracts and aligns speech transcripts, scenes, and keyframes onto one canonical timeline, indexes multimodal segments, and answers natural-language questions with **timestamped evidence** (or explicitly reports *"insufficient evidence"* when unsupported).

---

## Architecture Overview

```mermaid
flowchart LR
    U["Authorized Video Upload<br/>(POST /videos)"] --> I["Ingestion & Validation<br/>manifest.json"]
    I --> M["FFmpeg Preprocessing<br/>16kHz WAV + Frames + Thumb"]
    M --> A["Audio Pipeline<br/>faster-whisper + VAD + Anon Diarization"]
    M --> V["Vision Pipeline<br/>PySceneDetect + OpenCV Keyframes + VLM"]
    A --> T["Temporal Alignment<br/>Canonical Clock -> timeline.json"]
    V --> T
    T --> X["Multimodal Indexing<br/>SentenceTransformers / CLIP + FAISS / Qdrant / Local"]
    X --> Q["Grounded QA<br/>POST /videos/{id}/ask"]
    T --> UI["Timeline & QA Demo UI<br/>GET /"]
```

---

## Quickstart

### 1. Local Setup (Python 3.11+)

```bash
git clone <repo-url>
cd multimodel-video-understanding-engine

python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate

pip install -e ".[dev]"
cp .env.example .env
```

> **Note:** Real media probing/extraction requires `ffmpeg` and `ffprobe` on your `PATH`. Optional ML backends are grouped as extras in [pyproject.toml](pyproject.toml):
> - `pip install -e ".[media]"` — `scenedetect[opencv]`, `opencv-python-headless`
> - `pip install -e ".[audio]"` — `faster-whisper`
> - `pip install -e ".[indexing]"` — `sentence-transformers`, `faiss-cpu`
> - `pip install -e ".[worker]"` — `celery`, `redis`
> - `pip install -e ".[db]"` — `sqlalchemy`, `psycopg[binary]`, `alembic`

### 2. Run the API & Timeline UI

```bash
uvicorn video_ai.api.app:app --reload
```

- Timeline & QA Demo UI: `http://127.0.0.1:8000/`
- Interactive OpenAPI Docs: `http://127.0.0.1:8000/docs`
- Health Check: `http://127.0.0.1:8000/health`

### 3. Run via Docker Compose

```bash
docker compose up --build
```

Starts `api` (with `ffmpeg` preinstalled), `worker` (Celery), `postgres` (PostgreSQL 16), and `redis` (Redis 7).

---

## Example API Workflow

1. **Upload an authorized video:**
   ```bash
   curl -X POST http://127.0.0.1:8000/videos \
     -F "file=@sample.mp4" \
     -F "authorized=true" \
     -F "rights_holder=user-owned"
   ```
2. **Run extraction, alignment, and indexing:**
   ```bash
   curl -X POST http://127.0.0.1:8000/videos/<media_job_id>/process
   ```
3. **Inspect job status & unified timeline:**
   ```bash
   curl http://127.0.0.1:8000/videos/<media_job_id>/status
   curl http://127.0.0.1:8000/videos/<media_job_id>/timeline
   ```
4. **Ask a timestamp-grounded question:**
   ```bash
   curl -X POST http://127.0.0.1:8000/videos/<media_job_id>/ask \
     -H "Content-Type: application/json" \
     -d '{"question": "What happens in the second scene?"}'
   ```
5. **Delete video and all derived artefacts (retention cleanup):**
   ```bash
   curl -X DELETE http://127.0.0.1:8000/videos/<media_job_id>
   ```

---

## Testing & Evaluation

Run linting, formatting, and the test suite:

```bash
ruff check .
ruff format --check .
pytest -v
```

Run the reproducible evaluation harness on the labelled sample dataset ([evals/annotations/sample_01.json](evals/annotations/sample_01.json) & [evals/questions/sample_01.json](evals/questions/sample_01.json)):

```bash
python scripts/run_eval.py
```

Measured baseline on `sample_01` (Windows 11, Python 3.13.17, `hashing:256` text embedder, `extractive:grounded` QA backend, reference annotations):
- **Retrieval (`query_count=4`):** `Recall@1 = 0.50`, `Recall@3 = 1.00`, `Recall@5 = 1.00`, `MRR = 0.7083`, `nDCG@5 = 0.7827`
- **Grounding (`case_count=5`):** `claim_support_rate = 1.00`, `insufficient_evidence_accuracy = 1.00`, `timestamp_tolerance_accuracy = 1.00`, `event_order_accuracy = 1.00`
- **System:** `0.0427s` total (`0.2137s` / video min), `0.0993 MB` peak traced memory, `13,514 bytes` storage, `0.0` failure rate

Full details and methodology are in [docs/benchmarks.md](docs/benchmarks.md).

---

## Known Limitations

- **Default offline embedder & QA backend:** By default, `VIDEO_AI_VECTOR_BACKEND=local` and `VIDEO_AI_VLM_BACKEND=extractive` run without heavy model weights; install `.[audio,media,indexing]` and configure `VIDEO_AI_VLM_BACKEND=hf` or `openai_compatible` for neural ASR/CLIP/VLM inference.
- **Host FFmpeg dependency:** Local non-Docker runs require `ffmpeg` and `ffprobe` installed on the host `PATH`.
- **Single-node local file store:** Intermediate artefacts (`data/jobs/<id>/`) currently live on local/mounted volume storage rather than S3/object storage.

---

## Documentation

- [Architecture](docs/architecture.md)
- [API Reference](docs/api.md)
- [Benchmarks & Evaluation](docs/benchmarks.md)
- [Privacy, Rights & Licensing](docs/privacy_and_rights.md)
- [ADR 0001: Modular Monolith & Resumable Stages](docs/adr/0001-modular-monolith-and-resumable-stages.md)
