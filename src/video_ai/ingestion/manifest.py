"""Atomic filesystem persistence, cross-process locking, path confinement, and retention."""

import os
import re
import shutil
import threading
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path
from uuid import UUID

from video_ai.ingestion.models import JobManifest, PipelineStage, StageRecord, StageStatus

_SAFE_JOB_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")


class ManifestNotFoundError(FileNotFoundError):
    """Raised when a job manifest does not exist."""


class InvalidJobIdError(ValueError):
    """Raised when a job ID fails format validation or path confinement."""


def validate_job_id(media_job_id: str, *, require_uuid: bool = False) -> str:
    """Validate a job identifier against traversal and optional UUID syntax."""
    if not media_job_id or ".." in media_job_id or not _SAFE_JOB_ID_RE.match(media_job_id):
        raise InvalidJobIdError(f"Invalid media_job_id: '{media_job_id}'")
    if require_uuid:
        try:
            parsed = UUID(media_job_id)
        except ValueError as exc:
            raise InvalidJobIdError(f"media_job_id must be a valid UUID: '{media_job_id}'") from exc
        return str(parsed)
    return media_job_id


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
    """Manages reading, cross-process locked writing, and deleting per-job directories."""

    def __init__(self, data_dir: Path, *, require_uuid: bool = False) -> None:
        self.data_dir = data_dir
        self.jobs_dir = data_dir / "jobs"
        self.locks_dir = data_dir / ".locks"
        self.require_uuid = require_uuid
        self._lock = threading.RLock()

    def job_dir(self, media_job_id: str) -> Path:
        """Return the confined root directory for a validated media job ID."""
        safe_id = validate_job_id(media_job_id, require_uuid=self.require_uuid)
        base = self.jobs_dir.resolve()
        candidate = (self.jobs_dir / safe_id).resolve()
        if not candidate.is_relative_to(base) or candidate == base:
            raise InvalidJobIdError(f"Job directory escapes store root: '{media_job_id}'")
        return self.jobs_dir / safe_id

    def manifest_path(self, media_job_id: str) -> Path:
        """Return the manifest.json path for a given media job."""
        return self.job_dir(media_job_id) / "manifest.json"

    @contextmanager
    def _cross_process_lock(self, media_job_id: str):
        safe_id = validate_job_id(media_job_id, require_uuid=self.require_uuid)
        with self._lock:
            self.locks_dir.mkdir(parents=True, exist_ok=True)
            lock_path = self.locks_dir / f"{safe_id}.lock"
            with lock_path.open("a+b") as lock_file:
                lock_file.seek(0, os.SEEK_END)
                if lock_file.tell() == 0:
                    lock_file.write(b"\0")
                    lock_file.flush()
                if os.name == "nt":
                    import msvcrt

                    lock_file.seek(0)
                    msvcrt.locking(lock_file.fileno(), msvcrt.LK_LOCK, 1)
                    try:
                        yield
                    finally:
                        lock_file.seek(0)
                        msvcrt.locking(lock_file.fileno(), msvcrt.LK_UNLCK, 1)
                else:
                    import fcntl

                    fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
                    try:
                        yield
                    finally:
                        fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)

    def exists(self, media_job_id: str) -> bool:
        """Check whether a manifest exists for the given job ID."""
        return self.manifest_path(media_job_id).is_file()

    def list_jobs(self) -> list[str]:
        """Return all valid job IDs currently stored under jobs_dir."""
        if not self.jobs_dir.is_dir():
            return []
        ids: list[str] = []
        for entry in self.jobs_dir.iterdir():
            if not entry.is_dir() or not (entry / "manifest.json").is_file():
                continue
            try:
                validate_job_id(entry.name, require_uuid=self.require_uuid)
            except InvalidJobIdError:
                continue
            ids.append(entry.name)
        return sorted(ids)

    def _save_unlocked(self, manifest: JobManifest) -> Path:
        manifest.updated_at = datetime.now(UTC)
        path = self.manifest_path(manifest.media_job_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = path.with_suffix(".json.tmp")
        tmp_path.write_text(manifest.model_dump_json(indent=2), encoding="utf-8")
        os.replace(tmp_path, path)
        return path

    def _load_unlocked(self, media_job_id: str) -> JobManifest:
        path = self.manifest_path(media_job_id)
        if not path.is_file():
            raise ManifestNotFoundError(f"Manifest not found for job '{media_job_id}'")
        return JobManifest.model_validate_json(path.read_text(encoding="utf-8"))

    def save(self, manifest: JobManifest) -> Path:
        """Atomically persist a job manifest under a cross-process lock."""
        with self._cross_process_lock(manifest.media_job_id):
            return self._save_unlocked(manifest)

    def load(self, media_job_id: str) -> JobManifest:
        """Load a job manifest from disk under a cross-process lock."""
        with self._cross_process_lock(media_job_id):
            return self._load_unlocked(media_job_id)

    def delete(self, media_job_id: str) -> None:
        """Delete a job's raw media, derived artefacts, and manifest directory."""
        with self._cross_process_lock(media_job_id):
            target = self.job_dir(media_job_id)
            if not (target / "manifest.json").is_file():
                raise ManifestNotFoundError(f"Manifest not found for job '{media_job_id}'")
            shutil.rmtree(target)

    def cleanup_expired(self, max_age_hours: float, *, now: datetime | None = None) -> list[str]:
        """Delete jobs older than max_age_hours according to retention policy."""
        cutoff = (now or datetime.now(UTC)) - timedelta(hours=max_age_hours)
        deleted: list[str] = []
        for job_id in self.list_jobs():
            try:
                manifest = self.load(job_id)
            except ManifestNotFoundError:
                continue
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
        """Atomically update a single stage's status, timestamps, artefacts, or error."""
        with self._cross_process_lock(media_job_id):
            manifest = self._load_unlocked(media_job_id)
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
            self._save_unlocked(manifest)
            return manifest
