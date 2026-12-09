# Privacy, Rights & Licensing

## Scope Boundaries & Ethical Guardrails

1. **Explicit Authorization Gate:** `POST /videos` rejects uploads unless `authorized=true` is explicitly provided (`403 Forbidden`), recording `rights_holder`, `license_type`, and `consent_note` in the job manifest.
2. **No Identity Recognition:** Speaker diarization (when enabled via `VIDEO_AI_ENABLE_DIARIZATION=true`) normalizes all labels strictly to anonymous identifiers (`SPEAKER_00`, `SPEAKER_01`, ...). Real-world speaker/face identification is explicitly excluded.
3. **No Emotion, Intent, or Sensitive-Trait Inference:** Prompts and schemas restrict visual/audio analysis to observable events, speech transcripts, and timestamped evidence.
4. **Retention & Deletion Controls:**
   - Callers can delete all raw media and derived artefacts at any time via `DELETE /videos/{id}`.
   - `ManifestStore.cleanup_expired(max_age_hours)` removes stale jobs exceeding `VIDEO_AI_JOB_RETENTION_HOURS` (default `168` hours / 7 days).
5. **Secrets Management:** API keys (`VIDEO_AI_VLM_API_KEY`, `VIDEO_AI_DIARIZATION_AUTH_TOKEN`) and database credentials are supplied strictly via environment variables or secret managers, never committed to source control.

## Third-Party Model & Dependency Licences

Before enabling optional ML extras in production, verify each model's licence and redistribution terms:

- **FFmpeg:** LGPL/GPL depending on build configuration (invoked as external CLI subprocess).
- **faster-whisper / Whisper:** MIT licence (weights vary by Hugging Face / OpenAI release).
- **pyannote.audio (`pyannote/speaker-diarization-3.1`):** MIT library; gated Hugging Face model weights require explicit user acceptance of model terms and `VIDEO_AI_DIARIZATION_AUTH_TOKEN`.
- **Sentence Transformers (`all-MiniLM-L6-v2`) & CLIP (`clip-vit-base-patch32`):** Apache-2.0 / MIT.
- **Vision-Language Models (e.g., `Qwen/Qwen2-VL-2B-Instruct`):** Verify model-specific Apache-2.0 / research licence terms before bundling or serving.
