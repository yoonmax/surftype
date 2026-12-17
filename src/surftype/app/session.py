"""Composition session: key candidates -> text, submit -> LLM -> speech.

Partial text is never sent to the LLM: a question is only formed by SUBMIT after
``decoder.finalize()``. One question is in flight at a time.
"""

from __future__ import annotations

import json
import logging
import threading
import time
from collections.abc import Callable
from typing import Any

from ..assistant.text import SentenceSplitter, speakable, strip_think
from ..audio.earcons import Earcons, make_earcons
from ..core.config import SurfTypeConfig
from ..core.events import EventBus
from ..core.interfaces import LLMClient, Speaker, TextDecoder
from ..core.types import ControlAction, ControlEvent, KeyCandidates, TextState

log = logging.getLogger(__name__)

ERROR_SPOKEN = "Sorry, the assistant is not available right now."


class SurfSession:
    def __init__(
        self,
        cfg: SurfTypeConfig,
        bus: EventBus,
        decoder: TextDecoder,
        llm: LLMClient,
        speaker: Speaker,
        *,
        earcons: Earcons | None = None,
        repairer: Any | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.cfg = cfg
        self.bus = bus
        self.decoder = decoder
        self.llm = llm
        self.speaker = speaker
        self.earcons = earcons if earcons is not None else make_earcons(cfg)
        if repairer is None and cfg.assistant.correct_question_with_llm:
            from ..assistant.repair import make_repairer

            repairer = make_repairer(cfg)
        self.repairer = repairer
        self._clock = clock
        self._lock = threading.RLock()
        self._history: list[dict] = []
        self._busy = False
        self._muted = False  # STOP_SPEECH during an answer silences the rest of it
        self._closed = False
        self._worker: threading.Thread | None = None
        self._current: dict | None = None  # history entry being filled in
        if hasattr(speaker, "on_event"):
            speaker.on_event = self._on_speech  # type: ignore[attr-defined]

    # ------------------------------------------------------------------ input
    def handle_keys(self, kc: KeyCandidates) -> None:
        with self._lock:
            state = self.decoder.push(kc)
        self.earcons.play("tap")
        self.bus.publish("text", state)

    def handle_control(self, ev: ControlEvent) -> None:
        a = ev.action
        if a is ControlAction.SUBMIT:
            self._submit()
        elif a in (ControlAction.BACKSPACE, ControlAction.DELETE_WORD, ControlAction.CLEAR):
            with self._lock:
                if a is ControlAction.BACKSPACE:
                    state = self.decoder.backspace()
                elif a is ControlAction.DELETE_WORD:
                    state = self.decoder.delete_word()
                else:
                    state = self.decoder.clear()
            self.bus.publish("text", state)
        elif a is ControlAction.CONFIRM:
            with self._lock:
                st = self.decoder.state()
                state = self.decoder.accept_alternative(0) if (st.alternatives or st.ambiguous) else st
            self.bus.publish("text", state)
        elif a is ControlAction.REJECT:
            with self._lock:
                st = self.decoder.state()
                state = self.decoder.accept_alternative(1) if len(st.alternatives) > 1 else st
            self.bus.publish("text", state)
        elif a is ControlAction.REPEAT_RESPONSE:
            self._repeat()
        elif a is ControlAction.STOP_SPEECH:
            self._muted = True
            self.speaker.stop()
        # START/STOP_RECOGNITION and CALIBRATE belong to the runtime.

    # ------------------------------------------------------------------ views
    def text_state(self) -> TextState:
        with self._lock:
            return self.decoder.state()

    def history(self) -> list[dict]:
        with self._lock:
            return [dict(h, latency=dict(h.get("latency", {}))) for h in self._history]

    def close(self) -> None:
        self._closed = True
        cancel = getattr(self.llm, "cancel", None)
        if callable(cancel):
            cancel()
        w = self._worker
        if w is not None and w.is_alive() and w is not threading.current_thread():
            w.join(timeout=3)
        self.speaker.stop()
        close = getattr(self.speaker, "close", None)
        if callable(close):
            close()

    # ----------------------------------------------------------------- submit
    def _submit(self) -> None:
        with self._lock:
            if self._busy:
                self.earcons.play("ignored")
                self.bus.publish("log", {"level": "info", "msg": "submit ignored: an answer is in progress"})
                return
            state = self.decoder.finalize()
            if state.ambiguous:
                self.earcons.play("ignored")
                self.bus.publish("text", state)
                self.bus.publish("log", {"level": "warning", "msg": "Review the uncertain word, then submit again."})
                return
            raw = state.raw.strip()
            corrected = state.corrected.strip()
            question = corrected or raw
            if not question:
                self.earcons.play("ignored")
                return
            self._busy = True
            self._muted = False
            t_submit = self._clock()
            cleared = self.decoder.clear()
            entry = {
                "question": question,
                "raw": raw,
                "corrected": corrected,
                "repaired": None,
                "answer": "",
                "t": t_submit,
                "latency": {},
                "error": None,
            }
            self._current = entry
        self.earcons.play("submit")
        self.bus.publish("text", cleared)
        self._worker = threading.Thread(
            target=self._answer, args=(entry, t_submit), name="assistant-worker", daemon=True
        )
        self._worker.start()

    def _answer(self, entry: dict, t_submit: float) -> None:
        lat = entry["latency"]
        try:
            question = entry["question"]
            if self.repairer is not None:
                try:
                    repaired = self.repairer.repair(entry["corrected"] or entry["raw"])
                except Exception:
                    log.exception("question repair failed")
                    repaired = None
                if repaired:
                    entry["repaired"] = repaired
                    question = repaired
                    entry["question"] = question
            self.bus.publish(
                "question",
                {
                    "question": question,
                    "raw": entry["raw"],
                    "corrected": entry["corrected"],
                    "repaired": entry["repaired"],
                },
            )
            splitter = SentenceSplitter()
            parts: list[str] = []
            first_sentence = True

            def speak(sentence: str) -> None:
                nonlocal first_sentence
                if self._muted or not speakable(sentence):
                    return
                self.speaker.say(sentence, interrupt=first_sentence)
                first_sentence = False

            for chunk in self.llm.ask(question):
                if self._closed:
                    break
                if not chunk:
                    continue
                if "first_chunk_s" not in lat:
                    lat["first_chunk_s"] = self._clock() - t_submit
                    self.earcons.play("ready")
                parts.append(chunk)
                self.bus.publish("answer.chunk", chunk)
                for s in splitter.feed(chunk):
                    speak(s)
            tail = splitter.flush()
            if tail:
                speak(tail)
            answer = strip_think("".join(parts))
            lat["done_s"] = self._clock() - t_submit
            err = getattr(self.llm, "last_error", None)
            if err and not answer:
                entry["error"] = err
                self.bus.publish("log", {"level": "error", "msg": f"assistant: {err}"})
                self.earcons.play("error")
                answer = f"[assistant unavailable] {err}"
                if not self._muted:
                    self.speaker.say(ERROR_SPOKEN, interrupt=True)
            entry["answer"] = answer
            with self._lock:
                self._history.append(entry)
            self._persist(entry)
            self.bus.publish("answer.done", answer)
        except Exception as e:  # never let the worker take the pipeline down
            log.exception("answer worker failed")
            entry["error"] = str(e)
            entry["answer"] = entry["answer"] or f"[error] {e}"
            with self._lock:
                self._history.append(entry)
            self.bus.publish("log", {"level": "error", "msg": f"assistant worker failed: {e}"})
            self.bus.publish("answer.done", entry["answer"])
        finally:
            with self._lock:
                self._busy = False
                self._current = None

    # ----------------------------------------------------------------- speech
    def _on_speech(self, ev: dict) -> None:
        cur = self._current
        if ev.get("state") == "start" and cur is not None and "speech_start_s" not in cur["latency"]:
            cur["latency"]["speech_start_s"] = self._clock() - cur["t"]
        self.bus.publish("speech", ev)

    def _repeat(self) -> None:
        self._muted = False
        with self._lock:
            answers = [h["answer"] for h in self._history if h.get("answer") and not h.get("error")]
        if answers:
            self.speaker.say(answers[-1], interrupt=True)
        else:
            self.speaker.repeat_last()

    def _persist(self, entry: dict) -> None:
        if not self.cfg.assistant.persist_history:
            return
        try:
            p = self.cfg.path("history", "conversations.jsonl")
            with p.open("a") as fh:
                fh.write(json.dumps(entry) + "\n")
        except OSError:
            log.exception("could not persist history")
