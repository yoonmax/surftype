from __future__ import annotations

import threading
import time

from surftype.app.session import SurfSession
from surftype.core.config import SurfTypeConfig
from surftype.core.events import EventBus
from surftype.core.types import (
    ControlAction,
    ControlEvent,
    Finger,
    Handedness,
    KeyCandidates,
    TapEvent,
    TextState,
    WordHypothesis,
)


def kc(key: str) -> KeyCandidates:
    tap = TapEvent(t=0.0, t_detected=0.0, hand=Handedness.RIGHT, finger=Finger.INDEX, offset=(0, 0), confidence=1)
    return KeyCandidates(tap=tap, candidates=[(key, 0.0)])


class FakeDecoder:
    """Raw = typed letters. Corrected fixes 'teh' -> 'the'. The in-progress word is only committed by finalize()."""

    def __init__(self):
        self.raw = ""
        self.alts: list[WordHypothesis] = []
        self.ambiguous = False
        self.accepted: list[int] = []

    def _corr(self, committed_only=False):
        words = self.raw.split(" ")
        if committed_only and not self.raw.endswith(" "):
            words = words[:-1]
        return " ".join("the" if w == "teh" else w for w in words).strip()

    def state(self):
        return TextState(
            raw=self.raw,
            corrected=self._corr(),
            pending_word_taps=0,
            alternatives=list(self.alts),
            ambiguous=self.ambiguous,
        )

    def push(self, k):
        self.raw += " " if k.best == "space" else k.best
        return self.state()

    def backspace(self):
        self.raw = self.raw[:-1]
        return self.state()

    def delete_word(self):
        self.raw = self.raw.rstrip().rsplit(" ", 1)[0] + " " if " " in self.raw.rstrip() else ""
        return self.state()

    def clear(self):
        self.raw = ""
        self.alts, self.ambiguous = [], False
        return self.state()

    def accept_alternative(self, i):
        self.accepted.append(i)
        self.ambiguous = False
        return self.state()

    def finalize(self):
        return self.state()


class FakeLLM:
    def __init__(self, chunks=("It is ", "blue. ", "Really."), gate=None):
        self.chunks = list(chunks)
        self.asked: list[str] = []
        self.gate = gate
        self.last_error = None

    def available(self):
        return True, "ok"

    def reset_conversation(self):
        pass

    def ask(self, q):
        self.asked.append(q)
        for i, c in enumerate(self.chunks):
            if self.gate and i == 1:
                self.gate.wait(5)
            yield c


class FakeSpeaker:
    def __init__(self):
        self.said: list[tuple[str, bool]] = []
        self.stopped = 0
        self.repeated = 0
        self.on_event = None

    def say(self, text, *, interrupt=False):
        self.said.append((text, interrupt))
        if self.on_event:
            self.on_event({"state": "start", "text": text})

    def stop(self):
        self.stopped += 1

    def is_speaking(self):
        return False

    def repeat_last(self):
        self.repeated += 1

    def status(self):
        return {}


class Earc:
    def __init__(self):
        self.cues: list[str] = []

    def play(self, cue):
        self.cues.append(cue)


def build(llm=None, decoder=None):
    bus = EventBus()
    events: list[tuple[str, object]] = []
    bus.subscribe("*", lambda t, p: events.append((t, p)))
    dec, llm, sp, ea = decoder or FakeDecoder(), llm or FakeLLM(), FakeSpeaker(), Earc()
    s = SurfSession(SurfTypeConfig(), bus, dec, llm, sp, earcons=ea)
    return s, dec, llm, sp, ea, events


def type_text(s, text):
    for ch in text:
        s.handle_keys(kc("space" if ch == " " else ch))


def ctl(s, a):
    s.handle_control(ControlEvent(a, 0.0, "test"))


def wait_done(events, n=1, timeout=3):
    end = time.time() + timeout
    while time.time() < end:
        if sum(1 for t, _ in events if t == "answer.done") >= n:
            return
        time.sleep(0.01)
    raise AssertionError("answer.done not published")


def topics(events):
    return [t for t, _ in events]


def test_keys_publish_text_and_backspace_clear():
    s, dec, *_, events = build()
    type_text(s, "hix")
    assert [p.raw for t, p in events if t == "text"] == ["h", "hi", "hix"]
    ctl(s, ControlAction.BACKSPACE)
    assert s.text_state().raw == "hi"
    ctl(s, ControlAction.CLEAR)
    assert s.text_state().raw == ""
    type_text(s, "ab cd")
    ctl(s, ControlAction.DELETE_WORD)
    assert s.text_state().raw == "ab "


def test_submit_sends_corrected_final_text_once_and_speaks_by_sentence():
    s, dec, llm, sp, ea, events = build()
    type_text(s, "teh sky")  # 'sky' is still an in-progress word
    ctl(s, ControlAction.SUBMIT)
    wait_done(events)
    assert llm.asked == ["the sky"]  # finalized and corrected, never a partial like 't' or 'teh'
    q = next(p for t, p in events if t == "question")
    assert q["raw"] == "teh sky" and q["corrected"] == "the sky" and q["repaired"] is None
    assert [p for t, p in events if t == "answer.chunk"] == ["It is ", "blue. ", "Really."]
    assert [p for t, p in events if t == "answer.done"] == ["It is blue. Really."]
    assert sp.said == [("It is blue.", True), ("Really.", False)]
    assert s.text_state().raw == ""  # buffer cleared for the next question
    h = s.history()[0]
    assert h["question"] == "the sky" and h["raw"] == "teh sky" and h["answer"] == "It is blue. Really."
    assert {"first_chunk_s", "done_s", "speech_start_s"} <= set(h["latency"])
    assert "submit" in ea.cues and "ready" in ea.cues
    assert topics(events).index("question") < topics(events).index("answer.chunk") < topics(events).index("answer.done")
    assert any(t == "speech" for t in topics(events))


def test_empty_submit_ignored_with_earcon():
    s, dec, llm, sp, ea, events = build()
    ctl(s, ControlAction.SUBMIT)
    time.sleep(0.05)
    assert llm.asked == [] and "ignored" in ea.cues and "question" not in topics(events)


def test_second_submit_while_busy_ignored():
    gate = threading.Event()
    s, dec, llm, sp, ea, events = build(llm=FakeLLM(gate=gate))
    type_text(s, "one")
    ctl(s, ControlAction.SUBMIT)
    type_text(s, "two")
    ctl(s, ControlAction.SUBMIT)  # busy: ignored, text kept
    assert "ignored" in ea.cues
    assert s.text_state().raw == "two"
    gate.set()
    wait_done(events)
    assert llm.asked == ["one"]
    ctl(s, ControlAction.SUBMIT)  # free again
    wait_done(events, 2)
    assert llm.asked == ["one", "two"]


def test_confirm_and_reject():
    s, dec, *_ = build()
    dec.alts = [WordHypothesis("form", -1.0), WordHypothesis("from", -1.2)]
    dec.ambiguous = True
    ctl(s, ControlAction.REJECT)
    ctl(s, ControlAction.CONFIRM)
    assert dec.accepted == [1, 0]
    dec.alts = [WordHypothesis("only", 0.0)]
    dec.ambiguous = False
    ctl(s, ControlAction.REJECT)  # nothing to reject to
    ctl(s, ControlAction.CONFIRM)  # not ambiguous: no-op
    assert dec.accepted == [1, 0, 0]


def test_stop_speech_silences_rest_and_repeat_replays_answer():
    gate = threading.Event()
    s, dec, llm, sp, ea, events = build(llm=FakeLLM(gate=gate))
    type_text(s, "q")
    ctl(s, ControlAction.SUBMIT)
    time.sleep(0.1)
    ctl(s, ControlAction.STOP_SPEECH)
    assert sp.stopped == 1
    gate.set()
    wait_done(events)
    assert sp.said == []  # first sentence completed after stop, so muted; nothing spoken
    ctl(s, ControlAction.REPEAT_RESPONSE)
    assert sp.said == [("It is blue. Really.", True)]


def test_repeat_without_history_uses_speaker_repeat():
    s, _, _, sp, *_ = build()
    ctl(s, ControlAction.REPEAT_RESPONSE)
    assert sp.repeated == 1


def test_llm_error_is_surfaced_not_raised():
    class Down(FakeLLM):
        def ask(self, q):
            self.last_error = "ollama not reachable"
            return iter(())

    s, dec, llm, sp, ea, events = build(llm=Down())
    type_text(s, "hi")
    ctl(s, ControlAction.SUBMIT)
    wait_done(events)
    logs = [p for t, p in events if t == "log"]
    assert any(p["level"] == "error" and "not reachable" in p["msg"] for p in logs)
    assert "error" in ea.cues
    assert s.history()[0]["error"] == "ollama not reachable"
    assert sp.said and "not available" in sp.said[0][0]
    # repeat does not replay an error
    ctl(s, ControlAction.REPEAT_RESPONSE)
    assert sp.repeated == 1


def test_repair_used_when_enabled_and_preserves_raw():
    class Rep:
        def repair(self, t):
            return "The sky?"

    bus = EventBus()
    events = []
    bus.subscribe("*", lambda t, p: events.append((t, p)))
    llm = FakeLLM()
    s = SurfSession(SurfTypeConfig(), bus, FakeDecoder(), llm, FakeSpeaker(), earcons=Earc(), repairer=Rep())
    type_text(s, "teh sky")
    ctl(s, ControlAction.SUBMIT)
    wait_done(events)
    q = next(p for t, p in events if t == "question")
    assert q["repaired"] == "The sky?" and q["corrected"] == "the sky" and q["raw"] == "teh sky"
    assert llm.asked == ["The sky?"]


def test_history_not_persisted_by_default(tmp_path):
    cfg = SurfTypeConfig()
    cfg.data_dir = str(tmp_path)
    bus = EventBus()
    events = []
    bus.subscribe("*", lambda t, p: events.append((t, p)))
    s = SurfSession(cfg, bus, FakeDecoder(), FakeLLM(), FakeSpeaker(), earcons=Earc())
    type_text(s, "a")
    ctl(s, ControlAction.SUBMIT)
    wait_done(events)
    time.sleep(0.05)
    assert not (tmp_path / "history").exists()
def test_unresolved_word_survives_more_typing_and_blocks_submit():
    from surftype.decoding import Lexicon, make_decoder

    cfg = SurfTypeConfig()
    cfg.decoder.literal_bonus = 0
    decoder = make_decoder(cfg, Lexicon.from_words(["cat", "bat", "dog"]))
    session, _, llm, _, _, events = build(decoder=decoder)
    first = kc("c")
    first.candidates = [("c", -.69), ("b", -.7)]
    session.handle_keys(first)
    type_text(session, "at dog")
    ctl(session, ControlAction.SUBMIT)
    state = session.text_state()
    assert state.ambiguous and state.raw == "cat dog"
    assert [h.text for h in state.alternatives[:2]] == ["cat", "bat"]
    assert not llm.asked and "question" not in topics(events)
    ctl(session, ControlAction.REJECT)
    assert session.text_state().corrected == "bat dog" and not llm.asked
    ctl(session, ControlAction.SUBMIT)
    wait_done(events)
    assert llm.asked == ["bat dog"] and session.history()[0]["raw"] == "cat dog"
    session.close()
