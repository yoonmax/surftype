"use strict";
(() => {
  const $ = (id) => document.getElementById(id);
  const TIPS = [4, 8, 12, 16, 20];
  const BONES = [[0,1],[1,2],[2,3],[3,4],[0,5],[5,6],[6,7],[7,8],[5,9],[9,10],[10,11],[11,12],
                 [9,13],[13,14],[14,15],[15,16],[13,17],[17,18],[18,19],[19,20],[0,17]];
  const HAND_COLOR = { left: "#2fc4b2", right: "#cfd4da" };
  const PROMPTS = [
    "the quick brown fox jumps over the lazy dog",
    "what is the weather like today",
    "how far away is the moon",
    "remind me to call my sister tonight",
    "pack my box with five dozen liquor jugs",
    "tell me a short fact about octopuses",
  ];

  const S = {
    ws: null, connected: false, retry: 0,
    hands: null, taps: [], stats: {}, text: null,
    previewFps: 15, previewBusy: false, previewUrl: null, previewSize: null,
    answers: [], cur: null, recording: false, labels: 0, offsetMs: null,
    pings: [], promptIdx: 0, drawQueued: false, tab: "compose",
  };

  // ---------------------------------------------------------------- helpers
  const dig = (o, path) => path.split(".").reduce((a, k) => (a == null ? undefined : a[k]), o);
  const pick = (o, paths) => { for (const p of paths) { const v = dig(o, p); if (v !== undefined && v !== null) return v; } };
  const fmt = (v, d = 1) => (typeof v === "number" && isFinite(v) ? v.toFixed(d) : "-");
  const setV = (id, text, cls) => { const e = $(id); e.textContent = text; e.className = "v" + (e.classList.contains("num") ? " num" : "") + (cls ? " " + cls : ""); e.title = text; };
  const send = (obj) => { if (S.ws && S.ws.readyState === 1) S.ws.send(JSON.stringify(obj)); };
  const act = (a) => send({ cmd: "action", action: a });
  function logLine(level, msg) {
    const el = $("log"); const d = document.createElement("div");
    if (level === "error") d.className = "err"; else if (level === "warning" || level === "warn") d.className = "warn";
    d.textContent = new Date().toLocaleTimeString() + "  " + msg;
    el.replaceChildren(d);
  }

  // ---------------------------------------------------------------- websocket
  function connect() {
    const ws = new WebSocket((location.protocol === "https:" ? "wss://" : "ws://") + location.host + "/ws");
    S.ws = ws;
    ws.onopen = () => { S.connected = true; S.retry = 0; setConn(true); S.pings = []; sendPing(); };
    ws.onclose = () => { S.connected = false; setConn(false); setTimeout(connect, Math.min(5000, 500 * 2 ** S.retry++)); };
    ws.onerror = () => {};
    ws.onmessage = (ev) => {
      let m; try { m = JSON.parse(ev.data); } catch { return; }
      onMessage(m.topic, m.data);
    };
  }
  function setConn(on) {
    $("conn-dot").className = "dot" + (on ? " on" : "");
    $("conn-text").textContent = on ? "connected" : "reconnecting";
  }
  function sendPing() { send({ cmd: "ping", t_client_ms: performance.now() }); }

  function onMessage(topic, d) {
    switch (topic) {
      case "snapshot": applySnapshot(d); break;
      case "config": if (d.preview_fps) S.previewFps = d.preview_fps; restartPreview(); break;
      case "pong": {
        S.pings.push({ c0: d.t_client_ms, c1: performance.now(), server_s: d.t_server_s });
        if (S.pings.length < 6) sendPing();
        else send({ cmd: "clock_sync", samples: S.pings });
        break;
      }
      case "clock": S.offsetMs = d.offset_ms; updateTrainMeta(); break;
      case "hands": S.hands = d; queueDraw(); break;
      case "tap": onTap(d); break;
      case "text": onText(d); break;
      case "question": onQuestion(d); break;
      case "answer.chunk": onChunk(d); break;
      case "answer.done": onDone(d); break;
      case "stats": S.stats = d || {}; renderStats(); break;
      case "calibration": S.stats = Object.assign({}, S.stats, { calibration_state: d }); renderStats(); break;
      case "recording": S.recording = d.state === "started"; renderRecording(d); break;
      case "log": logLine(d.level, d.msg); break;
      case "speech": $("ans-state").textContent = d.state === "start" ? "speaking" : (S.cur ? "answering" : "idle"); break;
      default: break;
    }
  }

  function applySnapshot(s) {
    if (!s || typeof s !== "object") return;
    if (s.stats) S.stats = s.stats; else S.stats = s;
    if (s.text) onText(s.text);
    if (Array.isArray(s.history)) {
      S.answers = s.history.map((h) => ({ question: h.question, raw: h.raw, corrected: h.corrected, answer: h.answer || "", latency: h.latency || {}, error: h.error, done: true }));
      renderAnswers();
    }
    if (s.recording) { S.recording = !!s.recording.active; renderRecording(s.recording); }
    renderStats();
  }

  // ---------------------------------------------------------------- status strip
  function renderStats() {
    const st = S.stats || {};
    running = !!st.recognition_active;
    $("b-start").disabled = running;
    $("b-stop").disabled = !running;
    if (st.recording && !!st.recording.active !== S.recording) {
      S.recording = !!st.recording.active;
      renderRecording(st.recording);
    }
    $("tr-start").disabled = !running || S.recording;
    if (!running) {
      S.hands = S.previewSize = null;
      S.taps = [];
      if (S.previewUrl) URL.revokeObjectURL(S.previewUrl);
      S.previewUrl = null;
      for (const s of stages) { s.img.hidden = true; s.img.removeAttribute("src"); }
    }
    const src = pick(st, ["source", "camera"]) || {};
    const srcName = typeof src === "string" ? src : (src.source_id || pick(st, ["source_id"]) || "-");
    const connected = typeof src === "object" ? src.connected : undefined;
    setV("st-source", srcName + (connected === false ? " (disconnected)" : ""), connected === false ? "bad" : "");
    setV("st-ufps", fmt(pick(st, ["source.unique_fps", "unique_fps", "fps.unique"])));
    setV("st-pfps", fmt(pick(st, ["processing_fps", "process_fps", "fps.processing"])));
    const lat = pick(st, ["latency_ms.capture_to_landmarks", "latency.capture_to_landmarks", "latency_ms", "latency"]);
    const p50 = lat && typeof lat === "object" ? pick(lat, ["p50", "median"]) : undefined;
    const p95 = lat && typeof lat === "object" ? lat.p95 : undefined;
    setV("st-lat", p50 === undefined ? "-" : `${fmt(p50, 0)} / ${fmt(p95, 0)} ms`);
    const tr = pick(st, ["tracking_state", "tracking"]);
    setV("st-track", tr ? String(tr).replace("_", " ") : "-", tr === "tracking" ? "ok" : tr === "degraded" ? "warn" : tr === "no_hands" ? "bad" : "");
    const cal = pick(st, ["calibration_state", "calibration"]);
    setV("st-cal", cal ? String(cal) : "-", cal === "calibrated" ? "ok" : cal === "collecting" ? "warn" : cal ? "bad" : "");
    const au = pick(st, ["audio"]);
    if (au && typeof au === "object") setV("st-audio", `${au.device || "default"}${au.ok === false ? ": " + (au.detail || "problem") : ""}`, au.ok === false ? "bad" : "ok");
    else setV("st-audio", "-");
    const llm = pick(st, ["llm", "assistant"]);
    if (llm && typeof llm === "object") setV("st-llm", `${llm.model || ""} ${llm.ok === false ? llm.detail || "unavailable" : "ready"}`.trim(), llm.ok === false ? "bad" : "ok");
    else setV("st-llm", "-");
    const dbg = pick(st, ["engine_debug", "debug_state", "debug"]);
    S.debug = dbg && typeof dbg === "object" ? dbg : null;
    if (running && Object.values(S.debug?.hands || {}).some(h => h.unreliable)) {
      setV("st-track", "unstable depth", "warn");
    }
    const hasPreview = running && pick(st, ["source.connected"]) !== false;
    $("stage-empty").textContent = running ? (src.error || "Waiting for video…") : "Capture off. Press Start.";
    $("stage-empty").hidden = !!S.previewSize && hasPreview;
    queueDraw();
  }

  // ---------------------------------------------------------------- text panels
  function onText(t) {
    S.text = t;
    const raw = $("txt-raw"), cor = $("txt-cor");
    raw.replaceChildren(t.raw ? document.createTextNode(t.raw) : ph("nothing typed"));
    cor.replaceChildren();
    if (t.corrected) cor.appendChild(document.createTextNode(t.corrected)); else cor.appendChild(ph("nothing typed"));
    if (t.pending_word_taps > 0) { const c = document.createElement("span"); c.className = "cursor"; cor.appendChild(c); }
    const alts = $("alts"); const list = $("alts-list"); list.replaceChildren();
    const has = Array.isArray(t.alternatives) && t.alternatives.length > 1 && t.ambiguous;
    alts.hidden = !has;
    if (has) {
      t.alternatives.slice(0, 5).forEach((a) => {
        const li = document.createElement("li"); li.textContent = a.text;
        const s = document.createElement("span"); s.className = "s num"; s.textContent = fmt(a.log_score, 2); li.appendChild(s);
        list.appendChild(li);
      });
    }
  }
  function ph(txt) { const s = document.createElement("span"); s.className = "placeholder"; s.textContent = txt; return s; }

  // ---------------------------------------------------------------- assistant
  function onQuestion(q) {
    const d = typeof q === "string" ? { question: q } : q;
    S.cur = { question: d.question || d.corrected || "", raw: d.raw, corrected: d.corrected, repaired: d.repaired, answer: "", done: false, latency: {}, t0: performance.now() };
    S.answers.push(S.cur); $("ans-state").textContent = "answering"; renderAnswers();
  }
  function onChunk(c) {
    if (!S.cur) onQuestion({ question: "(question)" });
    if (S.cur.first === undefined) { S.cur.first = performance.now() - S.cur.t0; S.cur.latency.first_chunk_s = S.cur.first / 1000; }
    S.cur.answer += c; renderAnswers();
  }
  function onDone(full) {
    if (!S.cur) onQuestion({ question: "(question)" });
    S.cur.answer = full; S.cur.done = true; S.cur.latency.done_s = (performance.now() - S.cur.t0) / 1000;
    if (String(full).startsWith("[assistant unavailable]")) S.cur.error = full;
    S.cur = null; $("ans-state").textContent = "idle"; renderAnswers();
  }
  function renderAnswers() {
    const box = $("answers"); box.replaceChildren();
    if (!S.answers.length) { const p = document.createElement("div"); p.className = "placeholder"; p.textContent = "No questions yet."; box.appendChild(p); return; }
    for (const a of S.answers.slice().reverse()) {
      const w = document.createElement("div"); w.className = "qa" + (a.error ? " err" : "");
      const q = document.createElement("div"); q.className = "q";
      const b = document.createElement("b"); b.textContent = a.question; q.appendChild(b); w.appendChild(q);
      if (a.raw && a.raw !== a.question) { const r = document.createElement("div"); r.className = "raw"; r.textContent = "raw: " + a.raw; w.appendChild(r); }
      const an = document.createElement("div"); an.className = "a" + (a.done ? "" : " stream"); an.textContent = a.answer; w.appendChild(an);
      const l = a.latency || {};
      if (l.first_chunk_s !== undefined || l.done_s !== undefined) {
        const m = document.createElement("div"); m.className = "m num";
        const parts = [];
        if (l.first_chunk_s !== undefined) parts.push(`first chunk ${fmt(l.first_chunk_s, 2)} s`);
        if (l.done_s !== undefined) parts.push(`done ${fmt(l.done_s, 2)} s`);
        if (l.speech_start_s !== undefined) parts.push(`speech ${fmt(l.speech_start_s, 2)} s`);
        m.textContent = parts.join("  ·  "); w.appendChild(m);
      }
      box.appendChild(w);
    }
  }

  // ---------------------------------------------------------------- preview + overlay
  const stages = [
    { img: $("preview"), canvas: $("overlay"), box: $("stage") },
    { img: $("preview2"), canvas: $("overlay2"), box: $("stage2") },
  ];
  let previewTimer = null;
  function restartPreview() { clearInterval(previewTimer); previewTimer = setInterval(pollPreview, 1000 / Math.max(1, S.previewFps)); }
  async function pollPreview() {
    if (!running || S.previewBusy || document.hidden) return;
    S.previewBusy = true;
    try {
      const r = await fetch("/preview.jpg", { cache: "no-store" });
      if (running && r.status === 200) {
        const url = URL.createObjectURL(await r.blob());
        const old = S.previewUrl; S.previewUrl = url;
        for (const s of stages) { s.img.src = url; s.img.hidden = false; }
        stages[0].img.onload = () => { S.previewSize = [stages[0].img.naturalWidth, stages[0].img.naturalHeight]; $("stage-empty").hidden = true; };
        if (old) setTimeout(() => URL.revokeObjectURL(old), 500);
      }
    } catch { /* server gone; ws handles status */ }
    S.previewBusy = false;
  }

  function queueDraw() { if (!S.drawQueued) { S.drawQueued = true; requestAnimationFrame(draw); } }
  function onTap(t) {
    const hand = typeof t.hand === "string" ? t.hand : "";
    S.taps.push({ hand, finger: t.finger, t0: performance.now(), conf: t.confidence });
    queueDraw();
  }

  function draw() {
    S.drawQueued = false;
    const now = performance.now();
    S.taps = S.taps.filter((p) => now - p.t0 < 450);
    for (const s of stages) {
      if (s.box.offsetParent === null) continue;
      const cv = s.canvas, dpr = window.devicePixelRatio || 1;
      const w = Math.round(cv.clientWidth * dpr), h = Math.round(cv.clientHeight * dpr);
      if (cv.width !== w || cv.height !== h) { cv.width = w; cv.height = h; }
      const g = cv.getContext("2d"); g.clearRect(0, 0, w, h);
      const showHands = $("t-hands").checked;
      if (S.hands && showHands) {
        for (const [side, hand] of Object.entries(S.hands.hands || {})) {
          const pts = hand.image.map((p) => [p[0] * w, p[1] * h]);
          g.strokeStyle = HAND_COLOR[side] || "#fff"; g.globalAlpha = hand.tracked ? 0.95 : 0.4; g.lineWidth = 2 * dpr;
          g.beginPath(); for (const [a, b] of BONES) { g.moveTo(...pts[a]); g.lineTo(...pts[b]); } g.stroke();
          g.fillStyle = g.strokeStyle;
          pts.forEach((p, i) => { g.beginPath(); g.arc(p[0], p[1], (TIPS.includes(i) ? 3.5 : 2.2) * dpr, 0, 6.2832); g.fill(); });
          g.globalAlpha = 1;
        }
        for (const p of S.taps) {
          const hd = S.hands.hands[p.hand]; if (!hd) continue;
          const tip = hd.image[TIPS[p.finger]]; if (!tip) continue;
          const k = (now - p.t0) / 450;
          g.strokeStyle = `rgba(47,196,178,${1 - k})`; g.lineWidth = 2 * dpr;
          g.beginPath(); g.arc(tip[0] * w, tip[1] * h, (8 + 26 * k) * dpr, 0, 6.2832); g.stroke();
        }
      }
      if ($("t-kb").checked) drawKeyboard(g, w, h, dpr);
    }
    if (S.taps.length) queueDraw();
  }

  // Keyboard overlay from engine debug_state. Tolerant: draws any list of
  // {key|label, x, y} with normalized (0..1) coordinates found under the debug object.
  function drawKeyboard(g, w, h, dpr) {
    const found = [];
    const walk = (o, depth) => {
      if (!o || depth > 4) return;
      if (Array.isArray(o)) {
        if (o.length && o.every((k) => k && typeof k === "object" && (k.key || k.label) && typeof k.x === "number" && typeof k.y === "number")) found.push(o);
        else o.forEach((v) => walk(v, depth + 1));
      } else if (typeof o === "object") Object.values(o).forEach((v) => walk(v, depth + 1));
    };
    walk(S.debug, 0);
    g.font = `${11 * dpr}px ${getComputedStyle(document.body).fontFamily}`; g.textAlign = "center"; g.textBaseline = "middle";
    if (!found.length) {
      g.fillStyle = "rgba(125,132,142,.9)"; g.textAlign = "left";
      g.fillText("keyboard overlay: waiting for engine debug state", 10 * dpr, 16 * dpr); return;
    }
    for (const keys of found) for (const k of keys) {
      if (k.x < 0 || k.x > 1 || k.y < 0 || k.y > 1) continue;
      const x = k.x * w, y = k.y * h;
      g.strokeStyle = "rgba(47,196,178,.35)"; g.lineWidth = dpr; g.strokeRect(x - 9 * dpr, y - 9 * dpr, 18 * dpr, 18 * dpr);
      g.fillStyle = "rgba(217,220,225,.8)"; g.fillText(String(k.key || k.label), x, y);
    }
  }
  window.addEventListener("resize", queueDraw);

  // ---------------------------------------------------------------- controls
  $("b-start").onclick = () => send({ cmd: "start" });
  $("b-stop").onclick = () => send({ cmd: "stop" });
  $("b-cal").onclick = () => send({ cmd: "calibrate" });
  $("b-submit").onclick = () => act("submit");
  $("b-back").onclick = () => act("backspace");
  $("b-delword").onclick = () => act("delete_word");
  $("b-clear").onclick = () => act("clear");
  $("b-repeat").onclick = () => act("repeat_response");
  $("b-stopsp").onclick = () => act("stop_speech");
  $("b-confirm").onclick = () => act("confirm");
  $("b-reject").onclick = () => act("reject");
  $("t-kb").onchange = queueDraw; $("t-hands").onchange = queueDraw;

  // After a mouse click, release focus so global hotkeys (Enter, Space) are not swallowed by the button.
  document.addEventListener("click", (e) => { const b = e.target.closest && e.target.closest("button"); if (b && e.detail > 0) b.blur(); });

  let running = false;
  document.addEventListener("keydown", (e) => {
    const t = e.target;
    if (t && (t.tagName === "INPUT" || t.tagName === "TEXTAREA" || t.tagName === "SELECT" || t.isContentEditable)) return;
    if (e.metaKey || e.altKey || S.tab === "training") return;
    if (t && t.tagName === "BUTTON" && (e.key === "Enter" || e.key === " ")) return; // keep native button activation
    let handled = true;
    switch (e.key) {
      case "Enter": act("submit"); break;
      case "Escape": act("stop_speech"); break;
      case "Backspace": act(e.ctrlKey ? "delete_word" : e.shiftKey ? "clear" : "backspace"); break;
      case "c": case "C": send({ cmd: "calibrate" }); break;
      case "r": case "R": act("repeat_response"); break;
      case "y": case "Y": act("confirm"); break;
      case "n": case "N": act("reject"); break;
      case " ": send({ cmd: running ? "stop" : "start" }); break;
      default: handled = false;
    }
    if (handled) e.preventDefault();
  });

  // ---------------------------------------------------------------- tabs + training
  document.querySelectorAll(".tab").forEach((b) => b.addEventListener("click", () => {
    S.tab = b.dataset.tab;
    document.querySelectorAll(".tab").forEach((x) => { const on = x === b; x.classList.toggle("active", on); x.setAttribute("aria-selected", on); });
    $("view-compose").classList.toggle("hidden", S.tab !== "compose");
    $("view-training").classList.toggle("hidden", S.tab !== "training");
    queueDraw();
  }));
  function showPrompt() { $("tr-prompt").textContent = PROMPTS[S.promptIdx % PROMPTS.length]; }
  $("tr-next").onclick = () => { S.promptIdx++; showPrompt(); };
  $("tr-start").onclick = () => send({ cmd: "record_start", prompt: PROMPTS[S.promptIdx % PROMPTS.length], save_video: $("tr-video").checked });
  $("tr-stop").onclick = () => send({ cmd: "record_stop" });
  function renderRecording(d) {
    $("tr-status").textContent = S.recording ? `Recording to ${d.path || "(unknown path)"}` : `Stopped${d.path ? ": " + d.path : ""}.`;
    $("tr-start").disabled = S.recording; $("tr-stop").disabled = !S.recording;
    $("tr-next").disabled = S.recording;
    if (S.recording) { S.labels = 0; $("tr-input").value = ""; }
    updateTrainMeta();
  }
  function updateTrainMeta() {
    $("tr-meta").textContent = `${S.labels} keys labelled. Clock offset: ${S.offsetMs === null ? "unsynced" : fmt(S.offsetMs, 1) + " ms"}.`;
  }
  const KEYNAMES = { " ": "space", Enter: "enter", Backspace: "backspace", Tab: "tab" };
  $("tr-input").addEventListener("keydown", (e) => {
    if (e.repeat || e.metaKey || e.ctrlKey || ["Shift", "Control", "Alt", "Meta", "CapsLock"].includes(e.key)) return;
    if (!S.recording) { $("tr-status").textContent = "Press Start recording first; keys are only labelled while recording."; return; }
    const key = KEYNAMES[e.key] || e.key.toLowerCase();
    if (key.length !== 1 && key !== "space" && key !== "backspace") return;
    send({ cmd: "label", label: { type: "key", key, t_client_ms: e.timeStamp } });
    S.labels++; updateTrainMeta();
  });

  // ---------------------------------------------------------------- boot
  showPrompt(); $("tr-stop").disabled = true; renderStats(); renderAnswers();
  restartPreview(); connect();
})();
