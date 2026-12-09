# API Reference

All endpoints are served by FastAPI (`video_ai.api.app:app`). Interactive OpenAPI docs are available at `/docs`.

## System & UI

- `GET /` — Lightweight timeline viewer & grounded QA demo UI (`text/html`).
- `GET /health` — Service health, package version, and active environment (`200 OK`).

## Videos & Jobs

| Method | Path | Purpose | Status Codes |
| :--- | :--- | :--- | :--- |
| `GET` | `/videos` | List registered video jobs (newest first). | `200` |
| `POST` | `/videos` | Upload an authorized video (`multipart/form-data`: `file`, `authorized`, optional `rights_holder`, `license_type`, `consent_note`, `preprocess`). | `201`, `400`, `403`, `413`, `415`, `422` |
| `POST` | `/videos/{id}/process` | Run M2–M3 extraction, alignment, and indexing (`?force=false`). | `200`, `404` |
| `GET` | `/videos/{id}/status` | Stage-by-stage status, timestamps, and per-stage error messages. | `200`, `404` |
| `DELETE` | `/videos/{id}` | Delete raw video and all derived artefacts per retention policy. | `200`, `404` |

## Timeline, Segments & Media

| Method | Path | Purpose | Status Codes |
| :--- | :--- | :--- | :--- |
| `GET` | `/videos/{id}/timeline` | Return canonical `UnifiedTimeline` (scenes, transcripts, keyframes, aligned segments). | `200`, `404` |
| `GET` | `/videos/{id}/segments` | Semantic search (`?q=...&top_k=5`) or temporal window filter (`?start_ts=0&end_ts=10`). | `200`, `404` |
| `GET` | `/videos/{id}/segments/{segment_id}` | Metadata, timestamps, transcript, speakers, and preview frame for one segment. | `200`, `404` |
| `GET` | `/videos/{id}/media/video` | Stream the job's registered source video file (path-confined to job dir). | `200`, `404` |
| `GET` | `/videos/{id}/frames/{frame_id}` | Serve an extracted JPEG keyframe belonging to the job. | `200`, `404` |

## Grounded Question Answering

- `POST /videos/{id}/ask`
  - **Request body:** `{"question": "...", "top_k": 4, "start_ts": null, "end_ts": null}`
  - **Response (`200 OK`):**
    - `answer`: Evidence-grounded answer text (or explicit insufficient-evidence message).
    - `insufficient_evidence`: `bool` (`true` when retrieval or VLM support is lacking).
    - `citations`: List of `TimestampCitation` (`segment_id`, `start_seconds`, `end_seconds`, `start_ms`, `end_ms`, `score`).
    - `frame_references`: List of `FrameReference` inspected during QA.
    - `transcript_snippets`: List of `TranscriptSnippet` supporting the answer.
  - **Errors:** `404` (job/timeline missing), `409` (not indexed yet), `422` (invalid window `start_ts > end_ts`), `502` (VLM backend failure).
