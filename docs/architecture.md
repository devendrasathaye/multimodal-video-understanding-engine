# System Architecture & Implementation Summary

The **Multimodal Intelligence & Video Understanding Engine** is built as a **modular monolith** under `src/video_ai/` with stage-level artefact persistence, cross-process file locking, and resumable orchestration, designed so individual stages can later scale into independent services without rewriting core interfaces.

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
        Ingest["Ingestion & ManifestStore (Chunked Stream + Cross-Process Lock)"]
        Media["MediaPreprocessor (FFmpeg / ffprobe + Timeouts)"]
        Audio["AudioPipeline (faster-whisper + Sentence Regrouping + VAD + Diarization)"]
        Vision["VisionPipeline (PySceneDetect + Single-Pass OpenCV + VLM)"]
        Align["AlignmentPipeline (Canonical Clock + Scene Coalescing + BLIP Captions)"]
        Index["IndexingPipeline (Dense + Okapi BM25 + CLIP + RRF + CrossEncoder)"]
        Reason["GroundedQAService (Bounded Context + Neighbor Window + Citations)"]
        Eval["Evaluation Harness (WER/CER, P/R/F1, Recall@K/MRR/nDCG, Grounding)"]
    end

    subgraph Storage["V1 Persistence & Backing Services"]
        FS["Job Artefact Store (data/jobs/<media_job_id>/ & .locks/)"]
        Redis["Redis (Celery Broker & Results)"]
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
```

> **Note on Persistence (V1):** V1 stores job manifests, raw media, intermediate artefacts, and local vector indexes on the shared filesystem (`VIDEO_AI_DATA_DIR`, synchronized across processes via OS file locks in `.locks/`). PostgreSQL/SQLAlchemy (`pyproject.toml` `.[db]` extra) is reserved for future multi-node metadata persistence and is intentionally omitted from `compose.yaml` in V1.

---

## 2. End-to-End Processing & QA Flow

```mermaid
sequenceDiagram
    participant U as User / UI
    participant API as FastAPI API
    participant P as Media / Audio / Vision
    participant A as Alignment & Indexing
    participant QA as GroundedQAService

    U->>API: POST /videos (authorized=true, chunked upload)
    API->>P: ffprobe + FFmpeg (16kHz WAV, thumbnail, timeouts)
    API-->>U: 201 Created (media_job_id, manifest.json)

    U->>API: POST /videos/{id}/process?async_mode=true
    API->>P: Parallel faster-whisper ASR + PySceneDetect / single-pass OpenCV
    P->>A: Canonical clock + scene coalescing + unique speech mapping + captions
    A->>A: Dense + BM25 + CLIP indexing
    API-->>U: 202 Accepted (poll GET /videos/{id}/status)

    U->>API: POST /videos/{id}/ask (question, optional [start_ts, end_ts])
    API->>QA: Hybrid RRF + Reranker -> Bounded multimodal context -> VLM / Extractive
    QA-->>U: Answer + citations + frame_references + transcript_snippets (or insufficient_evidence)
```

---

## 3. Module Responsibilities

| Module | Responsibility | Key Files |
| :--- | :--- | :--- |
| **Ingestion** | Validates opt-in authorization, format/size/codec/duration, streams bounded 1 MiB chunks, enforces UUID + store path confinement, and coordinates cross-process `manifest.json` locks. | [models.py](../src/video_ai/ingestion/models.py), [manifest.py](../src/video_ai/ingestion/manifest.py), [service.py](../src/video_ai/ingestion/service.py) |
| **Media** | Deterministic `ffprobe` inspection and `ffmpeg` extraction with configurable subprocess timeouts and atomic/clean temporary output handling. | [processor.py](../src/video_ai/media/processor.py) |
| **Audio** | `faster-whisper` ASR with word timestamps + VAD, sentence-boundary regrouping, and optional anonymous `pyannote.audio` diarization (`SPEAKER_XX`). | [audio/pipeline.py](../src/video_ai/audio/pipeline.py) |
| **Vision** | `PySceneDetect` cut detection, single-pass `OpenCV` sharpness-scored keyframe extraction, and pluggable `BLIP`/`HF`/`Ollama`/`OpenAI-compatible` VLM backends. | [vision/pipeline.py](../src/video_ai/vision/pipeline.py), [vlm.py](../src/video_ai/vision/vlm.py) |
| **Alignment** | Normalizes timestamps onto one canonical clock, coalesces rapid cuts (`min_aligned_segment_seconds`), uniquely assigns speech, and caches segment preview captions. | [builder.py](../src/video_ai/alignment/builder.py) |
| **Indexing** | Dense (`SentenceTransformer`/`Hashing`), Okapi `BM25`, and optional `CLIP` embeddings fused with RRF + `CrossEncoder` reranking over `LocalVectorStore`, `FAISS`, or `Qdrant`. | [indexing/pipeline.py](../src/video_ai/indexing/pipeline.py), [bm25.py](../src/video_ai/indexing/bm25.py), [reranker.py](../src/video_ai/indexing/reranker.py), [store.py](../src/video_ai/indexing/store.py) |
| **Reasoning** | Retrieves top-K segments, builds bounded character/frame context with `±1` neighbor expansion, enforces `insufficient_evidence`, and returns timestamp citations. | [qa.py](../src/video_ai/reasoning/qa.py) |
| **Serving & UI** | FastAPI REST surface with `UUID` path validation, path-confined media/frame streaming, structured logs (`X-Request-ID`), and light-mode Studio UI (`GET /`). | [app.py](../src/video_ai/api/app.py), [videos.py](../src/video_ai/api/routes/videos.py), [ui.py](../src/video_ai/api/ui.py) |
| **Workers & Evals** | Idempotent Celery/Redis task execution with warm model caching and per-modality + end-to-end metrics harness. | [tasks.py](../workers/tasks.py), [metrics.py](../src/video_ai/evals/metrics.py) |

---

## 4. Per-Job Artefact Layout

```text
data/
├── .locks/<media_job_id>.lock   # Cross-process advisory lock coordinating API & worker
└── jobs/<media_job_id>/
    ├── manifest.json            # Atomic job state, metadata, per-stage statuses & errors
    ├── raw/<filename>           # Streamed source video
    ├── media/                   # audio.wav, thumbnail.jpg, optional frames/frame_*.jpg
    ├── audio/transcript.json    # Timestamped ASR segments + anonymous speaker turns
    ├── vision/                  # scenes.json, captions.json, keyframes/*.jpg
    ├── alignment/timeline.json  # Canonical UnifiedTimeline + coalesced AlignedSegments
    └── indexing/                # index.json + per-modality vector store files
```
