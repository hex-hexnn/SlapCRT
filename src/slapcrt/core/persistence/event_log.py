"""
Module `slapcrt.core.persistence.event_log` — append-only JSONL event log (`EventLog`).

Pattern borrowed from OpenHands:
- Each line of the `.jsonl` file is one immutable event with a timestamp `t`.
- If the application is killed or restarted, `replay(session_id)` rebuilds the entire history.
- When `base_dir=None`, the log works purely in RAM (ideal for fast unit tests).
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from pathlib import Path

from ..events import SessionEvent

EventSubscriber = Callable[[SessionEvent], None]
SAFE_ID_RE = re.compile(r"[^a-zA-Z0-9_-]")


class EventLog:
    """JSONL event log with live subscriber support (Pub/Sub for the TUI)."""

    def __init__(self, base_dir: str | Path | None = None) -> None:
        self._base_dir = Path(base_dir) if base_dir is not None else None
        if self._base_dir is not None:
            self._base_dir.mkdir(parents=True, exist_ok=True)
        self._in_memory: dict[str, list[SessionEvent]] = {}
        self._subscribers: list[EventSubscriber] = []

    def subscribe(self, listener: EventSubscriber) -> Callable[[], None]:
        """Registers a listener function and returns an `unsubscribe()` function."""
        self._subscribers.append(listener)

        def _unsubscribe() -> None:
            if listener in self._subscribers:
                self._subscribers.remove(listener)

        return _unsubscribe

    def append(self, event: SessionEvent) -> None:
        """Appends an event to the end of the JSONL file (or in-RAM list) and notifies subscribers."""
        session_id = str(event["session"])
        if self._base_dir is not None:
            file_path = self.get_file_path(session_id)
            with file_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(event, ensure_ascii=False) + "\n")
        else:
            self._in_memory.setdefault(session_id, []).append(dict(event))

        for listener in list(self._subscribers):
            listener(event)

    def replay(self, session_id: str) -> list[SessionEvent]:
        """Replays the full sequence of events for the given session."""
        if self._base_dir is not None:
            file_path = self.get_file_path(session_id)
            if not file_path.exists():
                return []
            events: list[SessionEvent] = []
            for line in file_path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    events.append(json.loads(line))
            return events
        return [dict(e) for e in self._in_memory.get(session_id, [])]

    def get_file_path(self, session_id: str) -> Path:
        if self._base_dir is None:
            raise RuntimeError("EventLog is running in in-memory mode (no base_dir)")
        safe_id = SAFE_ID_RE.sub("_", session_id)
        return self._base_dir / f"{safe_id}.jsonl"
