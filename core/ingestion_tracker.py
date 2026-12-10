import threading
from typing import Optional


class IngestionTracker:
    """Counts ingestion jobs that are queued or running, so readers can wait for them.

    The API marks a job pending before it schedules the background task, so a
    query that arrives before the task has even started still waits for it.
    """

    def __init__(self):
        self._pending = 0
        self._condition = threading.Condition()

    @property
    def pending(self) -> int:
        with self._condition:
            return self._pending

    def start(self) -> None:
        with self._condition:
            self._pending += 1

    def finish(self) -> None:
        with self._condition:
            self._pending = max(0, self._pending - 1)
            if self._pending == 0:
                self._condition.notify_all()

    def wait_until_idle(self, timeout: Optional[float] = None) -> bool:
        """Block until no ingestion is pending. Returns False if the timeout expired."""
        with self._condition:
            return self._condition.wait_for(lambda: self._pending == 0, timeout=timeout)
