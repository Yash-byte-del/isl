"""Core of the voice app (used by app_server.py): the glove thread, the two models side by side, the arbiter that
decides between them, the spelling logic and the sentence builder. No web code in here.

    gloves -> [A-Z model] \
                            > arbiter -> typed text (letters + word signs) -> sentence (LLM) -> web page speaks it
    gloves -> [word model] /
"""

import queue
import threading
import time

import seq_common as S
from glove_common import Hands
from text_layer import TextLayer, segments

NO_SIGN = (S.REST, S.NONE)


def load_optional(path):
    try:
        return S.load_bundle(f"{path}/seq_model.pt")
    except FileNotFoundError:
        return None


def best(info):
    """(label, probability) of the most likely real sign in an engine's top guesses."""
    for lab, p in info.get("top3", []):
        if lab not in NO_SIGN:
            return lab, p
    return None, 0.0


# ------------------------------------------------------------------------------------ arbiter
class DualEngine:
    """The A-Z model and the word model look at the same glove stream. Rules:
      * a word sign wins: while the word model sees a word (or has just reported one) letters are silent, and a
        H/J/Y from the letter model is dropped if a word was reported within 1.2 s of it
      * a held letter needs the word model to be quiet
      * H/J/Y are held back 0.9 s to see whether a word follows
    Either model may be missing: the other one then works alone."""

    HOLD_BACK = 0.9
    WORD_WINDOW = 1.2

    def __init__(self, letters, words, conf=0.75, word_conf=0.8, hop=2):
        self.L = S.SeqEngine(letters, conf=conf, dyn_conf=0.8, hop=hop) if letters else None
        self.W = S.SeqEngine(words, conf=conf, dyn_conf=word_conf, hop=hop, max_burst_s=1.5) if words else None
        self.pending, self.word_seen = [], -1e9
        self.idle = {"route": "static", "top3": []}

    def clear(self):
        for e in (self.L, self.W):
            if e:
                e.clear()
        self.pending = []

    def set_conf(self, letter=None, word=None):
        if letter is not None and self.L:
            self.L.conf = letter
        if word is not None and self.W:
            self.W.dyn_conf = word

    def tick(self, vals, now):
        ls, li, ld = self.L.tick(vals) if self.L else (None, self.idle, None)
        ws, wi, wd = self.W.tick(vals) if self.W else (None, self.idle, None)
        word_busy = wi["route"] in ("dynamic", "settling")
        letter_busy = li["route"] in ("dynamic", "settling")
        events = []
        if wd and wd[0]:
            events.append((wd[0], wd[1], "word"))
            self.word_seen = now
            self.pending = []
        if ld and ld[0] and not word_busy and now - self.word_seen > self.WORD_WINDOW:
            self.pending.append((now + self.HOLD_BACK, ld[0], ld[1]))
        keep = []
        for due, tok, conf in self.pending:
            if word_busy or now - self.word_seen < self.WORD_WINDOW:
                continue                                  # a word sign took this movement: drop the letter
            if now >= due:
                events.append((tok, conf, "letter"))
            else:
                keep.append((due, tok, conf))
        self.pending = keep
        quiet = not word_busy and now - self.word_seen > 1.0
        stable = ls if (quiet and ls) else None
        lb, wb = best(li), best(wi)
        lead = None
        if max(lb[1], wb[1]) >= 0.3:
            lead = "words" if wb[1] > lb[1] else "letters"
        return {"stable": stable, "busy": word_busy or letter_busy or bool(self.pending), "events": events,
                "letters": li.get("top3", []), "words": wi.get("top3", []), "lead": lead}


# ------------------------------------------------------------------------------------ spelling
class Speller:
    """Typed text from the arbiter: a held letter is typed after `hold` s; a word sign is typed as [WORD];
    a pause adds a space; a longer pause ends the phrase (on_phrase gets the raw text)."""

    def __init__(self, on_phrase, hold=0.4, release=0.3, word_pause=2.0, phrase_pause=3.0):
        self.on_phrase, self.hold, self.release = on_phrase, hold, release
        self.word_pause, self.phrase_pause = word_pause, phrase_pause
        self.reset()

    def reset(self):
        self.text = ""
        self.committed = self.diff_since = self.hold_label = self.none_since = None
        self.hold_start = 0.0
        self.spaced = True

    def backspace(self):
        t = self.text.rstrip()
        if t.endswith("]"):
            t = t[:t.rfind("[")].rstrip()
            self.text = t + (" " if t else "")
        else:
            self.text = self.text[:-1]

    def finish(self):
        raw = self.text.strip()
        self.reset()
        if raw:
            self.on_phrase(raw)

    def push(self, now, stable, busy, events):
        for tok, _conf, _kind in events:
            if len(tok) > 1:                                 # a whole word sign
                self.text = (self.text.rstrip() + " " if self.text.strip() else "") + "[" + tok.replace("_", " ") + "] "
                self.spaced = True
            else:                                            # H / J / Y
                self.text += tok
                self.spaced = False
            self.committed = self.diff_since = self.hold_label = self.none_since = None
        if busy:                                             # a movement is happening: that is not a pause
            stable, self.none_since = None, None
        elif stable is None:
            self.none_since = self.none_since if self.none_since is not None else now
        else:
            self.none_since = None
        if stable is not None and stable == self.committed:
            self.diff_since = None
        elif self.committed is not None:
            if self.diff_since is None:
                self.diff_since = now
            elif now - self.diff_since >= self.release:
                self.committed = self.diff_since = None
        if stable is None:
            self.hold_label = None
        elif stable != self.hold_label:
            self.hold_label, self.hold_start = stable, now
        if self.hold_label is not None and self.hold_label != self.committed and now - self.hold_start >= self.hold:
            self.text += self.hold_label
            self.committed, self.diff_since, self.spaced = self.hold_label, None, False
        if not self.spaced and self.text and self.none_since is not None and now - self.none_since >= self.word_pause:
            self.text += " "
            self.spaced = True
        if self.text.strip() and self.none_since is not None and now - self.none_since >= self.phrase_pause:
            self.finish()

    def parts(self):
        """For the page: [{'kind': 'sign'|'letters', 'text': ...}]"""
        return [{"kind": k, "text": t} for k, t in segments(self.text)]


# ------------------------------------------------------------------------------------ session
class Session:
    """Owns the gloves. connect()/disconnect() are safe to call from the web server's thread."""

    def __init__(self, args, letters, words, layer):
        self.args, self.lb, self.wb, self.layer = args, letters, words, layer
        self.events = queue.Queue()
        self.lock = threading.Lock()
        self.stop = threading.Event()
        self.thread = None
        self.status, self.message = "idle", "Not connected"
        self.engine = None
        self.speller = None
        self.history = []
        self.last_event = ("", 0.0, "")
        self.data_ok, self.rate_hz = False, 0.0
        self.snap = {}
        self.cfg = {"conf": args.conf, "word_conf": args.word_conf, "phrase_pause": args.phrase_pause}

    # ---- control
    def connect(self, right, left):
        with self.lock:
            if self.thread and self.thread.is_alive():
                return
            self.stop.clear()
            self.status, self.message = "connecting", "Connecting to the gloves (a Bluetooth port can take 10-20 s)..."
            self.thread = threading.Thread(target=self._run, args=(right or None, left or None), daemon=True)
            self.thread.start()

    def disconnect(self):
        self.stop.set()

    def apply_settings(self, d):
        for k in ("conf", "word_conf", "phrase_pause"):
            if k in d:
                try:
                    self.cfg[k] = float(d[k])
                except (TypeError, ValueError):
                    pass
        if self.engine:
            self.engine.set_conf(self.cfg["conf"], self.cfg["word_conf"])
        if self.speller:
            self.speller.phrase_pause = max(self.speller.word_pause + 0.5, self.cfg["phrase_pause"])

    def command(self, name):
        sp = self.speller
        if not sp:
            return
        if name == "clear":
            sp.reset()
        elif name == "backspace":
            sp.backspace()
        elif name == "finish":
            sp.finish()

    # ---- phrase -> sentence (off the glove thread: the LLM call takes a second)
    def _on_phrase(self, raw):
        self.events.put({"type": "thinking", "raw": raw})

        def work():
            r = self.layer.process(raw)
            item = {"raw": r["raw"], "words": r["words"], "sentence": r["sentence"], "source": r["source"],
                    "at": time.strftime("%H:%M:%S")}
            self.history = (self.history + [item])[-20:]
            self.events.put({"type": "sentence", **item})
        threading.Thread(target=work, daemon=True).start()

    # ---- glove thread
    def _run(self, right, left):
        a, hands = self.args, None
        try:
            try:
                hands = Hands(right, left, a.baud, "RL", wifi=a.wifi, udp_port=a.udp_port, mqtt_host=a.mqtt,
                              mqtt_port=a.mqtt_port, mqtt_topic=a.mqtt_topic)
            except SystemExit as e:
                self._fail(str(e) or "Could not open the gloves.")
                return
            except Exception as e:  # noqa: BLE001
                self._fail(f"{type(e).__name__}: {e}")
                return
            if "".join(hands.hands) != "RL":
                self._fail("Both gloves must be sending (right and left).")
                return
            for name, b in (("A-Z", self.lb), ("word", self.wb)):
                if b and list(hands.columns) != list(b["columns"]):
                    self._fail(f"The {name} model was trained on different glove columns than these gloves give.")
                    return
            self.engine = DualEngine(self.lb, self.wb, self.cfg["conf"], self.cfg["word_conf"], hop=a.hop)
            self.speller = Speller(self._on_phrase, hold=a.hold, word_pause=a.word_pause,
                                   phrase_pause=max(a.word_pause + 0.5, self.cfg["phrase_pause"]))
            with self.lock:
                self.status, self.message = "live", "Live. Make a sign."
            rate = a.rate
            tick, nxt, missing, n, t0 = 1.0 / rate, time.perf_counter(), 0, 0, time.time()
            while not self.stop.is_set():
                now = time.time()
                vals = hands.get()
                if vals is None:
                    missing += 1
                    if missing > rate / 2:
                        self.data_ok = False
                        self.engine.clear()
                else:
                    missing, self.data_ok = 0, True
                    out = self.engine.tick(vals, now)
                    for tok, conf, kind in out["events"]:
                        self.last_event = (tok, now, kind)
                        self.events.put({"type": "sign", "token": tok.replace("_", " "), "conf": round(conf, 2),
                                         "kind": kind})
                    self.speller.push(now, out["stable"], out["busy"], out["events"])
                    n += 1
                    if n % 3 == 0:
                        self._snapshot(out, now, n / max(now - t0, 1e-6))
                nxt += tick
                time.sleep(max(0.0, nxt - time.perf_counter()))
        finally:
            if hands is not None:
                try:
                    hands.close()
                except Exception:  # noqa: BLE001
                    pass
            with self.lock:
                if self.status != "error":
                    self.status, self.message = "idle", "Disconnected."
            self.engine = None

    def _fail(self, msg):
        with self.lock:
            self.status, self.message = "error", msg

    def _snapshot(self, out, now, hz):
        tok, t, kind = self.last_event
        if tok and now - t < 2.5:
            now_label, now_kind = tok.replace("_", " "), "word" if len(tok) > 1 else "letter"
        elif out["stable"]:
            now_label, now_kind = out["stable"], "letter"
        else:
            now_label, now_kind = ("…" if out["busy"] else "—"), "none"

        def clean(lst):
            return [{"label": ("no sign" if l in NO_SIGN else l.replace("_", " ")), "p": round(p, 3)}
                    for l, p in lst if p >= 0.03]
        self.snap = {"now": now_label, "now_kind": now_kind, "letters": clean(out["letters"]),
                     "words": clean(out["words"]), "lead": out["lead"], "parts": self.speller.parts(),
                     "hz": round(hz, 1)}

    def snapshot(self):
        with self.lock:
            st, msg = self.status, self.message
        d = {"status": st, "message": msg, "data_ok": self.data_ok, "history": self.history,
             "models": {"letters": bool(self.lb), "words": bool(self.wb)}, "cfg": self.cfg}
        if st == "live":
            d.update(self.snap)
        else:
            d.update({"now": "—", "now_kind": "none", "letters": [], "words": [], "lead": None,
                      "parts": self.speller.parts() if self.speller else [], "hz": 0})
        return d
