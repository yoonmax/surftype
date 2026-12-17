"""Tiny thread-safe publish/subscribe bus.

Topics (payload type):
  frame            Frame                       (latest frame, for previews)
  hands            HandFrame
  tap              TapEvent
  keys             KeyCandidates
  control          ControlEvent
  text             TextState
  question         dict  {'question', 'raw', 'corrected', 'repaired'}  (submitted)
  answer.chunk     str
  answer.done      str                         (full answer)
  speech           dict  {'state': 'start'|'end'|'stopped', 'text': str}
  calibration      CalibrationState
  stats            dict                        (pipeline telemetry, ~2 Hz)
  log              dict  {'level': str, 'msg': str}

Subscribers run on the publisher's thread and must return quickly; hand off
heavy work to their own thread/queue.
"""

from __future__ import annotations

import logging
import threading
from collections import defaultdict
from collections.abc import Callable
from typing import Any

log = logging.getLogger(__name__)

Handler = Callable[[str, Any], None]


class EventBus:
    def __init__(self) -> None:
        self._subs: dict[str, list[Handler]] = defaultdict(list)
        self._lock = threading.Lock()

    def subscribe(self, topic: str, handler: Handler) -> Callable[[], None]:
        """Subscribe to a topic, or ``"*"`` for all. Returns an unsubscribe fn."""
        with self._lock:
            self._subs[topic].append(handler)

        def _unsub() -> None:
            with self._lock:
                if handler in self._subs[topic]:
                    self._subs[topic].remove(handler)

        return _unsub

    def publish(self, topic: str, payload: Any = None) -> None:
        with self._lock:
            handlers = list(self._subs.get(topic, ())) + list(self._subs.get("*", ()))
        for h in handlers:
            try:
                h(topic, payload)
            except Exception:  # a broken subscriber must not break the pipeline
                log.exception("event handler failed for topic %s", topic)
