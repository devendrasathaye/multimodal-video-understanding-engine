"""Atomic filesystem persistence and retention cleanup for job manifests."""

import os
import shutil
import threading
from datetime import UTC, datetime, timedelta
from pathlib import Path

from video_ai.ingestion.models import JobManifest, PipelineStage, StageRecord, StageStatus


class ManifestNotFoundError(FileNotFoundError):
    """Raised when a job manifest does not exist."""


def compute_overall_status(stages: dict[PipelineStage, StageRecord]) -> str:
    """Compute an overall job status string from per-stage records."""
    statuses = [rec.status for rec in stages.values()]
    if any(s == StageStatus.FAILED for s in statuses):
        return "failed"
    if any(s == StageStatus.RUNNING for s in statuses):
        return "running"
    if statuses and all(s in (StageStatus.COMPLETED, StageStatus.SKIPPED) for s in statuses):
        return "completed"
    if any(s == StageStatus.COMPLETED for s in statuses):
        return "in_progress"
    return "pending"


class ManifestStore:
    """Manages reading, atomically writing, and deleting per-job manifest directories."""

    def __init__(self, data_dir: Path) -> None:
        self.jobs_dir = data_dir / "jobs"
        self._lock = threading.RLock()

    def job_dir(self, media_job_id: str) -> Path:
        """Return the root directory for a given media job."""
        return self.jobs_dir / media_job_id

    def manifest_path(self, media_job_id: str) -> Path:
        """Return the manifest.json path for a given media job."""
        return self.job_dir(media_job_id) / "manifest.json"

    def exists(self, media_job_id: str) -> bool:
        """Check whether a manifest exists for the given job ID."""
        return self.manifest_path(media_job_id).is_file()

    def list_jobs(self) -> list[str]:
        """Return all job IDs currently stored under jobs_dir."""
        if not self.jobs_dir.is_dir():
            return []
        return sorted(
            p.name
            for p in self.jobs_dir.iterdir()
            if p.is_dir() and (p / "manifest.json").is_file()
        )

    def save(self, manifest: JobManifest) -> Path:
        """Atomically persist a job manifest to disk."""
        with self._lock:
            manifest.updated_at = datetime.now(UTC)
            path = self.manifest_path(manifest.media_job_id)
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp_path = path.with_suffix(".json.tmp")
            tmp_path.write_text(manifest.model_dump_json(indent=2), encoding="utf-8")
            os.replace(tmp_path, path)
            return path

    def load(self, media_job_id: str) -> JobManifest:
        """Load a job manifest from disk."""
        with self._lock:
            path = self.manifest_path(media_job_id)
            if not path.is_file():
                raise ManifestNotFoundError(f"Manifest not found for job '{media_job_id}'")
            return JobManifest.model_validate_json(path.read_text(encoding="utf-8"))

    def delete(self, media_job_id: str) -> None:
        """Delete a job's raw media, derived artefacts, and manifest directory."""
        with self._lock:
            if not self.exists(media_job_id):
                raise ManifestNotFoundError(f"Manifest not found for job '{media_job_id}'")
            shutil.rmtree(self.job_dir(media_job_id))

    def cleanup_expired(self, max_age_hours: float, *, now: datetime | None = None) -> list[str]:
        """Delete jobs older than max_age_hours according to retention policy."""
        cutoff = (now or datetime.now(UTC)) - timedelta(hours=max_age_hours)
        deleted: list[str] = []
        for job_id in self.list_jobs():
            manifest = self.load(job_id)
            if manifest.updated_at <= cutoff:
                self.delete(job_id)
                deleted.append(job_id)
        return deleted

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
        with self._lock:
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
