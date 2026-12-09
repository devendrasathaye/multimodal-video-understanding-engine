# Benchmarks & Reproducible Evaluation

## Reproducing the Evaluation Suite

Run the evaluation harness against the labelled sample dataset ([evals/annotations/sample_01.json](file:///c:/Users/dev3n/PycharmProjects/multimodel-video-understanding-engine/evals/annotations/sample_01.json) and [evals/questions/sample_01.json](file:///c:/Users/dev3n/PycharmProjects/multimodel-video-understanding-engine/evals/questions/sample_01.json)):

```bash
python scripts/run_eval.py --output data/eval_report.json
```

## Measured Baseline (`sample_01`)

Measured directly from `python scripts/run_eval.py`:

- **Environment:** Windows 11 (`Windows-11-10.0.26300-SP0`), Python `3.13.17`
- **Configuration:** `text_model = hashing:256`, `vector_backend = local`, `vlm_model = extractive:grounded`, reference annotations (`12.0s` synthetic clip, 3 scenes, 3 transcript segments, 5 QA cases)

| Metric Group | Measured Result |
| :--- | :--- |
| **ASR** | `WER = 0.0`, `CER = 0.0` *(evaluated against reference transcript in `sample_01`)* |
| **Scene Detection** | `Precision = 1.0`, `Recall = 1.0`, `F1 = 1.0` *(3/3 scenes)* |
| **Retrieval (`n=4`)** | `Recall@1 = 0.50`, `Recall@3 = 1.00`, `Recall@5 = 1.00`, `MRR = 0.7083`, `nDCG@5 = 0.7827` |
| **Answer Grounding (`n=5`)** | `claim_support_rate = 1.00`, `insufficient_evidence_accuracy = 1.00`, `timestamp_tolerance_accuracy = 1.00`, `event_order_accuracy = 1.00` |
| **System** | `processing_seconds = 0.0427s`, `seconds_per_video_minute = 0.2137s`, `peak_traced_memory_mb = 0.0993 MB`, `storage_bytes = 13514`, `failure_rate = 0.0` |

> **Honesty Note:** These baseline figures measure the deterministic alignment, indexing, retrieval, grounding, and evaluation pipeline on the synthetic `sample_01` dataset using `hashing:256` and `extractive:grounded`. Neural model accuracy (`faster-whisper`, `CLIP`, `SentenceTransformers`, and remote/local VLMs) should be measured separately when running with real video/audio inputs and `.[audio,media,indexing]` installed.
