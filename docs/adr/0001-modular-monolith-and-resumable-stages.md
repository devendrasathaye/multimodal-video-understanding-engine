# ADR 0001: Modular Monolith with Stage-Level Manifest Caching

- **Status:** Accepted
- **Date:** 2026-12-09

## Context

Video understanding combines fast metadata validation, CPU/GPU-heavy media extraction (FFmpeg, ASR, scene detection, embeddings), and multimodal LLM/VLM reasoning. Splitting every stage into separate microservices upfront adds network, serialization, and deployment overhead before the core pipeline is validated, while running everything as one uncached script causes long videos to lose all progress on a single stage failure.

## Decision

1. Implement all domain stages (`ingestion`, `media`, `audio`, `vision`, `alignment`, `indexing`, `reasoning`, `api`) as decoupled Python modules inside one repository (`src/video_ai/`), communicating via explicit Pydantic schemas.
2. Persist deterministic intermediate artefacts per job (`data/jobs/<media_job_id>/`) with an atomic `manifest.json` tracking per-stage status (`pending`, `running`, `completed`, `failed`, `skipped`).
3. Wrap stage execution behind `ExtractionRunner` and a Celery worker (`workers/tasks.py`) so interrupted jobs resume from the failed stage without recomputing completed stages.

## Consequences

- **Positive:** Single-command local development and CI; zero cross-service RPC boilerplate; deterministic resumability for long media files; any stage can later be extracted into an independent worker queue or service using the existing stage contracts.
- **Negative:** Heavy ML extras (`faster-whisper`, `scenedetect`, `sentence-transformers`, `faiss-cpu`) share a Python environment unless split into dedicated worker containers via `PIP_EXTRAS` build args.
