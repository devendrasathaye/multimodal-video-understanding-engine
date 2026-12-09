"""Atomic filesystem persistence for job manifests."""

import os
from datetime import UTC, datetime
from pathlib import Path

from video_ai.ingestion.models import JobManifest, PipelineStage, StageRecord, StageStatus


class ManifestNotFoundError(FileNotFoundError):
    """Raised when a job manifest does not exist."""


class ManifestStore:
    """Manages reading and atomically writing per-job manifest.json files."""

    def __init__(self, data_dir: Path) -> None:
        self.jobs_dir = data_dir / "jobs"

    def job_dir(self, media_job_id: str) -> Path:
        """Return the root directory for a given media job."""
        return self.jobs_dir / media_job_id

    def manifest_path(self, media_job_id: str) -> Path:
        """Return the manifest.json path for a given media job."""
        return self.job_dir(media_job_id) / "manifest.json"

    def exists(self, media_job_id: str) -> bool:
        """Check whether a manifest exists for the given job ID."""
        return self.manifest_path(media_job_id).is_file()

    def save(self, manifest: JobManifest) -> Path:
        """Atomically persist a job manifest to disk."""
        manifest.updated_at = datetime.now(UTC)
        path = self.manifest_path(manifest.media_job_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = path.with_suffix(".json.tmp")
        tmp_path.write_text(manifest.model_dump_json(indent=2), encoding="utf-8")
        os.replace(tmp_path, path)
        return path

    def load(self, media_job_id: str) -> JobManifest:
        """Load a job manifest from disk."""
        path = self.manifest_path(media_job_id)
        if not path.is_file():
            raise ManifestNotFoundError(f"Manifest not found for job '{media_job_id}'")
        return JobManifest.model_validate_json(path.read_text(encoding="utf-8"))

    def update_stage(
        self,
        media_job_id: str,
        stage: PipelineStage,
        status: StageStatus,
        *,
        artefacts: dict[str, str] | None = None,
        error: str | None = None,
    ) -> JobManifest:
        """Update a single stage's status, timestamps, artefacts, or error."""
        manifest = self.load(media_job_id)
        now = datetime.now(UTC)
        record = manifest.stages.get(stage, StageRecord())
        record.status = status
        if status == StageStatus.RUNNING and record.started_at is None:
            record.started_at = now
        if status in (StageStatus.COMPLETED, StageStatus.FAILED, StageStatus.SKIPPED):
            if record.started_at is None:
                record.started_at = now
            record.completed_at = now
        if artefacts:
            record.artefacts.update(artefacts)
        record.error = error
        manifest.stages[stage] = record
        self.save(manifest)
        return manifest
