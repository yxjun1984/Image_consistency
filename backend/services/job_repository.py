"""Job repository boundary.

The current implementation is intentionally in-memory, but callers depend on
this small repository interface instead of reaching into a dict. That keeps the
orchestration flow ready for a durable store without changing API handlers.
"""

from __future__ import annotations

from backend.models.job import Job


class InMemoryJobRepository:
    """Store jobs for the current process."""

    def __init__(self) -> None:
        self._jobs: dict[str, Job] = {}

    def add(self, job: Job) -> None:
        self._jobs[job.job_id] = job

    def get(self, job_id: str) -> Job | None:
        return self._jobs.get(job_id)

    def clear(self) -> None:
        self._jobs.clear()
