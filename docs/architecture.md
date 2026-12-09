# System Architecture & Implementation Summary

The **Multimodal Intelligence & Video Understanding Engine** is built as a **modular monolith** under `src/video_ai/` with stage-level artefact persistence and resumable orchestration, designed so individual stages can later scale into independent services without rewriting core interfaces.

---

## 1. High-Level Architecture

```mermaid
flowchart TB
    subgraph Client["Client & Presentation"]
        UI["Video AI Studio UI (GET /)"]
        API_Client["REST / OpenAPI Clients (/docs)"]
    end

    subgraph Serving["FastAPI Serving Layer (src/video_ai/api/)"]
        App["FastAPI App + Request-ID Middleware"]
        Routes["/videos, /process, /status, /timeline, /segments, /ask, /media, /frames"]
    end

    subgraph Orchestration["Orchestration & Async Execution"]
        Runner["ExtractionRunner (src/video_ai/pipeline.py)"]
        Celery["Celery Worker (workers/tasks.py)"]
    end

    subgraph Pipelines["Core Domain Modules (src/video_ai/)"]
        Ingest["Ingestion & ManifestStore"]
        Media["MediaPreprocessor (FFmpeg / ffprobe)"]
        Audio["AudioPipeline (faster-whisper + VAD + Anon Diarization)"]
        Vision["VisionPipeline (PySceneDetect + OpenCV + VLM)"]
        Align["AlignmentPipeline (Canonical Clock + Scene Coalescing)"]
        Index["IndexingPipeline (SentenceTransformers / CLIP + VectorStore)"]
        Reason["GroundedQAService (Bounded Context + Citations)"]
        Eval["Evaluation Harness (WER/CER, P/R/F1, Recall@K/MRR/nDCG, Grounding)"]
    end

    subgraph Storage["Persistence & Backing Services"]
        FS["Job Artefact Store (data/jobs/<media_job_id>/)"]
        Redis["Redis (Broker & Results)"]
        PG["PostgreSQL"]
    end

    UI --> App
    API_Client --> App
    App --> Routes
    Routes --> Ingest
    Routes --> Runner
    Routes --> Reason
    Celery --> Redis
    Celery --> Runner
    Runner --> Media
    Runner --> Audio
    Runner --> Vision
    Runner --> Align
    Runner --> Index
    Ingest --> FS
    Media --> FS
    Audio --> FS
    Vision --> FS
    Align --> FS
    Index --> FS
    Reason --> Index
    Reason --> Vision
    App -.-> PG
```

---

## 2. End-to-End Processing & QA Flow

```mermaid
sequenceDiagram
    participant U as User / UI
    participant API as FastAPI API
    participant P as Media / Audio / Vision
    participant A as Alignment & Indexing
    participant QA as GroundedQAService

    U->>API: POST /videos (video file)
    API->>P: ffprobe + FFmpeg (16kHz WAV, frames, thumbnail)
    API-->>U: 201 Created (media_job_id, manifest.json)

    U->>API: POST /videos/{id}/process
    API->>P: faster-whisper ASR + PySceneDetect + OpenCV keyframes
    P->>A: Canonical clock normalization + scene coalescing + unique speech mapping
    A->>A: Text/CLIP embeddings -> VectorStore (Local / FAISS / Qdrant)
    API-->>U: 200 OK (segment_count, chunk_count)

    U->>API: POST /videos/{id}/ask (question, optional [start_ts, end_ts])
    API->>QA: Search index -> Bounded multimodal context -> VLM / Extractive answer
    QA-->>U: Answer + citations + frame_references + transcript_snippets (or insufficient_evidence)
```

---

## 3. Module Responsibilities

| Module | Responsibility | Key Files |
| :--- | :--- | :--- |
| **Ingestion** | Validates format/size/codec/duration, computes SHA-256, manages atomic `manifest.json` and retention deletion. | [models.py](file:///c:/Users/dev3n/PycharmProjects/multimodel-video-understanding-engine/src/video_ai/ingestion/models.py), [manifest.py](file:///c:/Users/dev3n/PycharmProjects/multimodel-video-understanding-engine/src/video_ai/ingestion/manifest.py), [service.py](file:///c:/Users/dev3n/PycharmProjects/multimodel-video-understanding-engine/src/video_ai/ingestion/service.py) |
| **Media** | Deterministic `ffprobe` inspection and `ffmpeg` audio (16kHz mono WAV), frame, and thumbnail extraction. | [processor.py](file:///c:/Users/dev3n/PycharmProjects/multimodel-video-understanding-engine/src/video_ai/media/processor.py) |
| **Audio** | `faster-whisper` ASR with word timestamps + VAD; optional anonymous `pyannote.audio` speaker diarization (`SPEAKER_XX`). | [audio/pipeline.py](file:///c:/Users/dev3n/PycharmProjects/multimodel-video-understanding-engine/src/video_ai/audio/pipeline.py) |
| **Vision** | `PySceneDetect` cut detection, OpenCV Laplacian-sharpness keyframe extraction, and pluggable VLM captioning/VQA. | [vision/pipeline.py](file:///c:/Users/dev3n/PycharmProjects/multimodel-video-understanding-engine/src/video_ai/vision/pipeline.py), [vlm.py](file:///c:/Users/dev3n/PycharmProjects/multimodel-video-understanding-engine/src/video_ai/vision/vlm.py) |
| **Alignment** | Normalizes timestamps onto one canonical clock, coalesces rapid short cuts (`min_aligned_segment_seconds`), and uniquely assigns each ASR segment to its best-overlapping segment (preventing duplicates). | [builder.py](file:///c:/Users/dev3n/PycharmProjects/multimodel-video-understanding-engine/src/video_ai/alignment/builder.py) |
| **Indexing** | Text (`SentenceTransformer` / `HashingTextEmbedder`) and optional `CLIP` embeddings stored in `LocalVectorStore`, `FAISS`, or `Qdrant` with temporal filtering. | [indexing/pipeline.py](file:///c:/Users/dev3n/PycharmProjects/multimodel-video-understanding-engine/src/video_ai/indexing/pipeline.py), [store.py](file:///c:/Users/dev3n/PycharmProjects/multimodel-video-understanding-engine/src/video_ai/indexing/store.py) |
| **Reasoning** | Retrieves top-K segments, builds bounded character/frame context, enforces `insufficient_evidence` when unsupported, and returns timestamp citations. | [qa.py](file:///c:/Users/dev3n/PycharmProjects/multimodel-video-understanding-engine/src/video_ai/reasoning/qa.py) |
| **Serving & UI** | FastAPI REST surface, path-confined media/frame streaming, structured logging (`X-Request-ID`), and light-mode Video AI Studio UI (`GET /`). | [app.py](file:///c:/Users/dev3n/PycharmProjects/multimodel-video-understanding-engine/src/video_ai/api/app.py), [videos.py](file:///c:/Users/dev3n/PycharmProjects/multimodel-video-understanding-engine/src/video_ai/api/routes/videos.py), [ui.py](file:///c:/Users/dev3n/PycharmProjects/multimodel-video-understanding-engine/src/video_ai/api/ui.py) |
| **Workers & Evals** | Idempotent Celery/Redis task execution with backoff retries and per-modality + end-to-end metrics harness. | [tasks.py](file:///c:/Users/dev3n/PycharmProjects/multimodel-video-understanding-engine/workers/tasks.py), [metrics.py](file:///c:/Users/dev3n/PycharmProjects/multimodel-video-understanding-engine/src/video_ai/evals/metrics.py) |

---

## 4. Per-Job Artefact Layout

```text
data/jobs/<media_job_id>/
├── manifest.json            # Atomic job state, metadata, per-stage statuses & errors
├── raw/<filename>           # Validated source video
├── media/                   # audio.wav, thumbnail.jpg, frames/frame_*.jpg
├── audio/transcript.json    # Timestamped ASR segments + anonymous speaker turns
├── vision/                  # scenes.json + keyframes/*.jpg
├── alignment/timeline.json  # Canonical UnifiedTimeline + coalesced AlignedSegments
└── indexing/                # index.json + per-modality vector store files
```

Because every stage writes atomically (`*.tmp` + `os.replace`) and records completion in `manifest.json`, failed or interrupted jobs resume cleanly from the failed stage without recomputing earlier stages.

---

## 5. Summary of What Was Implemented

1. **Phase 0 — Engineering Foundation:** `pyproject.toml` with pinned dependencies & extras, Ruff lint/format, pytest, Pydantic `Settings`, `structlog` with request/job IDs, non-root `Dockerfile`, `compose.yaml`, and GitHub Actions CI (lint, test, `pip-audit`, Docker build).
2. **Phase 1 (M1) — Ingestion & FFmpeg Preprocessing:** `POST /videos`, media validation, atomic `ManifestStore`, and deterministic `ffprobe`/`ffmpeg` extraction.
3. **Phase 2 (M2) — Audio & Visual Extraction:** `faster-whisper` ASR with VAD & word timestamps, optional anonymous `pyannote.audio` diarization, `PySceneDetect` + OpenCV sharpness-scored keyframe extraction, and cached stage resumption.
4. **Phase 3 (M3) — Temporal Alignment & Indexing:** Canonical media clock alignment, rapid-cut scene coalescing with unique speech-to-segment assignment, `SentenceTransformers`/`CLIP` + `Local`/`FAISS`/`Qdrant` vector stores, and `GET /videos/{id}/timeline` + `/segments` endpoints.
5. **Phase 4 (M4) — Grounded QA & VLM Layer:** `ExtractiveEvidenceBackend`, `HuggingFaceVLMBackend`, `OpenAICompatibleVLMBackend`, bounded context assembly, `insufficient_evidence` guardrails, and `POST /videos/{id}/ask` + `/process`.
6. **Phase 5 (M5) — Resilience & Evaluation:** Celery/Redis worker tasks with retries, `GET /videos/{id}/status`, `DELETE /videos/{id}`, age-based retention cleanup, and `scripts/run_eval.py` (WER/CER, Scene P/R/F1, Retrieval Recall@K/MRR/nDCG, Grounding, and System metrics).
7. **Phase 6 (M6) — Studio UI & Documentation:** Light-theme Video AI Studio UI (`GET /`) with drag-and-drop upload, synced playback highlighting, clickable timestamp citations, path-confined video/frame preview endpoints, and complete docs/ADRs.
