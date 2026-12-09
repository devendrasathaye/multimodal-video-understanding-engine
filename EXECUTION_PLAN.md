# Execution Plan: Multimodal Intelligence & Video Understanding Engine

Based on `04_multimodal_intelligence_video_understanding_engine.pdf`, this plan outlines how to build the **Multimodal Intelligence & Video Understanding Engine** as a modular monolith that can later scale into independent services.

---

## 1. Core Strategy & Guardrails

- **Build a Thin Vertical Slice First (Section 17):** Before adding advanced features, complete one end-to-end path: *1 sample video -> FFmpeg extraction -> ASR + scene/keyframe extraction -> canonical timeline -> vector index -> timestamp-grounded QA API -> runnable Docker Compose*.
- **Modularity & Resumability:** Persist intermediate artefacts per stage so failed or interrupted jobs resume without reprocessing the entire video.
- **Explicit Scope Boundaries (Section 4):**
  - **In scope:** User-authorized uploaded videos, scene/keyframe/audio/ASR extraction, optional non-identifying speaker diarization, visual captioning/VQA, temporal alignment, segment search, evidence-grounded QA, batch/async processing, and per-modality + end-to-end evaluation.
  - **Out of scope:** Real-time multi-camera surveillance, identity recognition, emotion/intent/sensitive-trait inference, processing unauthorized media, or training foundation models from scratch.

---

## 2. Target Repository Structure (Section 12)

```text
MM_Video_engine/
├── .github/workflows/          # CI: lint, pytest, security scan, Docker build
├── configs/                    # Pipeline, model, and retention configs
├── deployment/                 # Compose overrides, env templates, healthchecks
├── docs/                       # Architecture diagram, ADRs, API & privacy/rights docs
├── evals/
│   ├── annotations/            # Ground-truth transcripts, scene/event boundaries
│   └── questions/              # QA pairs with expected evidence timestamps
├── scripts/                    # Benchmark, eval, and seed scripts
├── src/video_ai/
│   ├── ingestion/              # Upload validation, authorization check, job manifest
│   ├── media/                  # FFmpeg audio/frame/thumbnail extraction & metadata
│   ├── audio/                  # VAD, Whisper/faster-whisper ASR, optional diarization
│   ├── vision/                 # PySceneDetect, keyframe selection, CLIP, VLM caption/VQA
│   ├── alignment/              # Canonical media clock & unified timeline builder
│   ├── indexing/               # Sentence Transformers/CLIP embeddings + FAISS/Qdrant
│   ├── reasoning/              # Retrieval, bounded multimodal context, grounded QA
│   └── api/                    # FastAPI app, Pydantic schemas, routes
├── tests/                      # Unit, integration, API contract, and e2e smoke tests
├── workers/                    # Celery / async worker entrypoints
├── Dockerfile                  # Non-root runtime with health check
├── compose.yaml                # App, worker, PostgreSQL, Redis, Qdrant (if used)
├── pyproject.toml              # Pinned deps, Ruff, pytest config
└── README.md
```

---

## 3. Phased Execution Plan (Milestones M1–M6)

### Phase 0 — Repository & Engineering Bootstrap
**Goal:** Establish a clean, reproducible developer and CI foundation.
1. Initialize Git repository, `.gitignore`, conventional commits setup, and `pyproject.toml` with pinned dependencies, **Ruff** (lint/format), and **pytest**.
2. Scaffold the `src/video_ai/` package structure, `configs/`, `tests/`, `docs/`, and `workers/`.
3. Add structured logging (request/job IDs) and Pydantic settings management (`.env.example`, no hardcoded secrets).
4. Create initial `Dockerfile` (non-root user), `.dockerignore`, `compose.yaml` (PostgreSQL + Redis), and `.github/workflows/ci.yml` (Ruff + pytest).

### Phase 1 (M1) — Media Foundation & Ingestion
**Goal:** Validate authorized media, persist a processing manifest, and extract raw streams deterministically.
1. **Ingestion (`src/video_ai/ingestion/`):**
   - Implement `POST /videos` to accept/register permitted video files.
   - Validate media type, codec, duration, file size, and user authorization metadata; generate a unique `media_job_id` and initial processing manifest.
2. **Media Preprocessing (`src/video_ai/media/`):**
   - Wrap **FFmpeg / ffprobe** to extract canonical stream metadata (FPS, duration, audio sample rate, codec), normalized audio (WAV 16kHz mono), sampled frames at configurable rates, and thumbnails.
3. **Dataset & Tests:**
   - Add a small, licensed/public-domain sample video (e.g., 30–60s clip with clear speech and scene cuts) and unit/integration tests for ingestion validation and FFmpeg extraction.
- **Exit Criteria:** `POST /videos` creates a job manifest and extracts audio + frames reproducibly.

### Phase 2 (M2) — Audio & Visual Extraction
**Goal:** Extract timestamped speech, scene boundaries, and keyframes with cached intermediate artefacts.
1. **Audio Pipeline (`src/video_ai/audio/`):**
   - Integrate **faster-whisper** (or Whisper) with segment/word-level timestamps and optional VAD.
   - Add optional **pyannote.audio** speaker diarization behind a config flag (anonymous speaker labels like `SPEAKER_00` only; verify model licence before enabling).
   - Persist transcript JSON artefact.
2. **Visual Pipeline (`src/video_ai/vision/`):**
   - Integrate **PySceneDetect** + **OpenCV** for scene boundary detection and representative keyframe selection.
   - Persist scene boundary and keyframe manifest artefacts.
3. **Tests:** Verify deterministic artefact caching (re-running a stage reuses cached outputs unless invalidated).
- **Exit Criteria:** Audio transcripts with timestamps and visual scenes/keyframes are extracted and persisted as resumable artefacts.

### Phase 3 (M3) — Temporal Alignment & Multimodal Indexing
**Goal:** Merge modalities onto one canonical timeline and enable timestamp-aware segment retrieval.
1. **Temporal Alignment (`src/video_ai/alignment/`):**
   - Normalize all timestamps (scenes, keyframes, audio/transcript segments) onto a single canonical media clock (milliseconds / float seconds from media start).
   - Build the unified timeline schema and event candidates linking overlapping visual scenes and transcript windows.
2. **Indexing (`src/video_ai/indexing/`):**
   - Generate visual embeddings (**CLIP**) for keyframes and text embeddings (**Sentence Transformers**) for transcript/caption windows.
   - Store metadata in PostgreSQL and vectors in **FAISS** (local/embedded) or **Qdrant** (service), preserving exact source `video_id`, `segment_id`, and `[start_ts, end_ts]`.
3. **API Endpoints:**
   - Implement `GET /videos/{id}/timeline` and `GET /videos/{id}/segments/{segment_id}`.
- **Exit Criteria:** Unified timeline is queryable via API, and semantic + temporal retrieval returns relevant timestamped segments.

### Phase 4 (M4) — Question Answering & Evidence Grounding
**Goal:** Answer natural-language questions using retrieved multimodal evidence with explicit timestamp citations.
1. **Vision-Language Captioning / VQA (`src/video_ai/vision/`):**
   - Integrate a compatible VLM (local Hugging Face VLM or configurable remote VLM) to caption keyframes and inspect retrieved frames during QA.
2. **Reasoning Layer (`src/video_ai/reasoning/`):**
   - Retrieve top-K multimodal segments, construct a bounded context window (keyframes + aligned transcript snippets + scene metadata), and prompt the LLM/VLM to answer strictly from evidence.
   - Enforce structured response schema (Pydantic): answer text, cited timestamps, frame references, transcript snippets, and an explicit *"insufficient evidence"* state when support is lacking.
3. **API Endpoint:**
   - Implement `POST /videos/{id}/ask`.
- **Exit Criteria:** End-to-end thin vertical slice works: upload video -> process -> ask question -> receive timestamp-grounded answer.

### Phase 5 (M5) — Evaluation Suite & Job Resilience
**Goal:** Measure each modality independently and end-to-end; harden async execution for long videos.
1. **Async Workers & Resilience (`workers/`):**
   - Wire **Celery** (or async worker process) with Redis/PostgreSQL for stage-by-stage execution, retries with backoff, and idempotent stage resumption.
   - Implement `GET /videos/{id}/status` (stage progress + errors) and `DELETE /videos/{id}` (retention/cleanup).
2. **Evaluation Harness (`evals/`, `scripts/`):**
   - Create a labelled evaluation subset (`evals/annotations/`, `evals/questions/`).
   - Implement reproducible evaluation scripts for:
     - **ASR:** WER / CER.
     - **Scene/Event Detection:** Precision, Recall, F1.
     - **Retrieval:** Recall@K, MRR, nDCG.
     - **Answer Grounding & Temporal Reasoning:** Claim-support %, event order accuracy, timestamp tolerance.
     - **System Metrics:** Processing time per video minute, peak RAM/VRAM, storage per media hour, failure rate.
- **Exit Criteria:** Resumable worker pipeline handles stage failures cleanly; evaluation scripts output reproducible, unfabricated metrics.

### Phase 6 (M6) — Product Packaging & Portfolio Deliverables
**Goal:** Make the system turnkey to run, inspect, and evaluate.
1. **Serving / UI:** Build a lightweight timeline viewer & QA demo UI (showing video/clip preview, synchronized scenes/transcripts, and clickable timestamp citations).
2. **Containerization & CI:** Verify full `docker compose up` with passing health checks, non-root containers, and green GitHub Actions (lint, tests, security scan, Docker build).
3. **Documentation (`docs/`, `README.md`):**
   - Architecture diagram, setup & `.env` reference, example API requests, measured benchmark report (hardware + model versions + configs), ADRs, known limitations, and privacy/rights/licensing notes.
4. **Release:** Tag an initial release (e.g., `v0.1.0`).
- **Exit Criteria:** All Definition of Done items (Section 16) verified on a fresh clone.
