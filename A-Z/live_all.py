#!/usr/bin/env python3
"""
Combined live recognition: single-hand letters (C I L O U V), two-hand static letters,
and dynamic letters (H J Y), all from the two gloves at once.

Uses the three models you already trained (no retraining, no recollecting):
    --single   single-hand model  (right glove, 8 values)  from train_models.py
    --static   two-hand static model (16 values)           from train_static.py
    --dynamic  dynamic model (H, J, Y, NONE)               from train_dynamic.py

How the decision is made, every tick:
  1. Motion gate: a burst of motion starts a 2 s window -> dynamic model (H / J / Y / NONE).
     A window ends early once your hands have settled, so changing letters costs ~1 s, not 2 s.
  2. Hands steady -> idle-hand gate: is the LEFT glove resting (close to the rest pose
     measured at start-up)?  resting -> single-hand model on the right glove,
                              active  -> two-hand static model on both gloves.
Because the single-hand model only knows 6 letters, the gate is what stops it from
calling every two-hand letter "C" or "V".

Usage:
    python live_all.py --single ../glove_logger/results/best_model.joblib \
                       --static ../static_signs/results/best_model.joblib \
                       --dynamic ../dynamic_signs/results_dynamic/best_model.joblib \
                       --static-csv ../static_signs/static_dataset.csv
    add --quiz for a scored test of all letters, --spell to fingerspell text.
Start-up: (1) relax both hands, left hand in the pose it has while you sign single-hand letters
(this sets the motion threshold and the left "rest pose"). Ctrl+C quits.
"""

import argparse
import random
import sys
import threading
import time
import warnings
from collections import Counter

import joblib
import numpy as np

warnings.filterwarnings("ignore")

from dyn_common import NONE, GestureTrigger, MotionDetector, calibrate, extract_features
from glove_common import Hands, Smoother, N_FLEX, hand_columns
from text_layer import TextLayer, speak

try:
    import msvcrt  # Windows keyboard polling
except ImportError:
    msvcrt = None

RIGHT, LEFT = slice(0, 8), slice(8, 16)      # positions inside the 16-value paired reading


# ---------------------------------------------------------------- idle-hand gate
class LeftGate:
    """Decides whether the left glove is resting. Rest pose = median of a calibration capture;
    'active' when any flex channel is more than `tol` (fraction of full ADC scale) away from it.
    Hysteresis (needs a few consecutive ticks) stops flicker."""

    def __init__(self, rest, tol=0.10, ticks=4):
        self.rest, self.tol, self.ticks = np.asarray(rest, float), tol, ticks
        self.active, self.run = False, 0

    def deviation(self, left_vals):
        return float(np.max(np.abs(np.asarray(left_vals[:N_FLEX], float) - self.rest) / 4095.0))

    def update(self, vals):
        dev = self.deviation(vals[LEFT])
        want_active = dev > self.tol
        self.run = self.run + 1 if want_active != self.active else 0
        if self.run >= self.ticks:
            self.active, self.run = want_active, 0
        return self.active, dev


def capture_rest(hands, secs=2.0, rate=30.0):
    print(f"Rest pose: hold the LEFT hand the way you do for single-hand letters for {secs:g} s...")
    rows, end, nxt = [], time.time() + secs, time.perf_counter()
    while time.time() < end:
        v = hands.get()
        if v is not None:
            rows.append(v[LEFT][:N_FLEX])
        nxt += 1.0 / rate
        time.sleep(max(0.0, nxt - time.perf_counter()))
    if len(rows) < 10:
        sys.exit("No data from the left glove while capturing the rest pose.")
    rows = np.array(rows, float)
    spread = float(np.max(rows.max(0) - rows.min(0)) / 4095.0)
    rest = np.median(rows, axis=0)
    print(f"  left rest pose {np.round(rest).astype(int).tolist()} (spread {spread:.1%})")
    return rest, spread


def overlap_report(csv_path, rest, tol):
    """How often do the two-hand training samples look like 'left hand resting'?  Those samples
    would be routed to the single-hand model, so a high share for a letter means trouble."""
    try:
        import pandas as pd
        df = pd.read_csv(csv_path)
    except Exception as e:  # noqa: BLE001
        print(f"  (overlap check skipped: {e})")
        return
    cols = hand_columns("L")[:N_FLEX]
    if not all(c in df.columns for c in cols):
        print("  (overlap check skipped: no left-glove columns in that CSV)")
        return
    dev = np.max(np.abs(df[cols].values - rest) / 4095.0, axis=1)
    df["idle"] = dev <= tol
    share = df.groupby("label")["idle"].mean().sort_values(ascending=False)
    bad = share[share > 0.05]
    print(f"  overlap check: {share.mean():.1%} of two-hand training samples look like 'left hand resting'")
    if len(bad):
        print("  letters that would be misrouted to the single-hand model: "
              + ", ".join(f"{l} {v:.0%}" for l, v in bad.items()))
        print(f"  -> lower --gate-tol (now {tol:g}) or re-do the rest pose with the hand more open/relaxed.")
    else:
        print("  no two-hand letter looks like a resting left hand. Gate is safe.")


# ------------------------------------------------------------ dynamic with early finish
class EarlyTrigger(GestureTrigger):
    """GestureTrigger that also ends the window early once the hands have been still for
    `settle_s` (after at least `min_s` of capture). The window is padded with the last reading
    to the normal length, which is what a finished sign followed by stillness looks like in the
    training takes, so the dynamic model sees the same kind of input."""

    def __init__(self, *a, settle_s=0.4, min_s=0.8, rate=30.0, **k):
        super().__init__(*a, rate=rate, **k)
        self.settle, self.min_n, self.still = int(settle_s * rate), int(min_s * rate), 0

    def reset(self):
        super().reset()
        self.still = 0

    def push(self, vals):
        was_capturing = self.state == "capturing"
        seq = super().push(vals)
        if seq is not None or not (was_capturing and self.state == "capturing"):
            if self.state != "capturing":
                self.still = 0
            return seq
        self.still = self.still + 1 if self.energy < self.thr else 0
        if len(self.cap) >= self.min_n and self.still >= self.settle:
            cap = list(self.cap)
            cap += [cap[-1]] * (self.total - len(cap))
            self.state, self.quiet, self.still = "cooldown", self.cool_ticks, 0  # still: no wait
            return np.array(cap[:self.total], dtype=float)
        return None


def classify_dynamic(model, seq, scales):
    f = extract_features(seq, scales).reshape(1, -1)
    p = model.predict_proba(f)[0]
    i = int(p.argmax())
    return model.classes_[i], float(p[i])


# ------------------------------------------------------------------------ static pipeline
def pred(model, x):
    x = np.asarray([x], float)
    if hasattr(model, "predict_proba"):
        p = model.predict_proba(x)[0]
        i = int(p.argmax())
        return model.classes_[i], float(p[i])
    return model.predict(x)[0], None


class Engine:
    """One tick in -> at most one result out. Keeps all the routing state."""

    def __init__(self, models, gate, trigger, scales, args):
        self.m1, self.m2, self.md = models
        self.gate, self.trigger, self.scales, self.args = gate, trigger, scales, args
        self.sm1 = Smoother(args.window, args.min_agree, args.min_conf)
        self.sm2 = Smoother(args.window, args.min_agree, args.min_conf)
        self.route, self.dev = "-", 0.0
        self.status = ""
        self.hold_dyn_until = 0.0

    def clear(self):
        self.sm1.clear()
        self.sm2.clear()

    def _dynamic(self, seq):
        a = self.args
        top, conf = classify_dynamic(self.md, seq, self.scales)
        self.clear()
        if top == NONE:
            return (None, conf, "other movement ignored")
        if conf < a.dyn_conf:
            return (None, conf, f"unsure dynamic ({top} {conf:.0%}), ignored")
        return (top, conf, "dynamic")

    def tick(self, vals):
        """Returns (stable_label_or_None, info dict, dynamic_event_or_None)."""
        a = self.args
        active, self.dev = self.gate.update(vals)
        seq = self.trigger.push(vals)
        dyn = self._dynamic(seq) if seq is not None else None
        if self.trigger.state == "capturing":
            self.clear()
            return None, {"route": "dynamic", "agree": 0.0, "conf": None, "note": "capturing gesture"}, dyn
        if self.trigger.state == "cooldown" and not self.args.no_cooldown_hold:
            # hands still settling after a gesture: keep static output quiet
            self.clear()
            return None, {"route": "settling", "agree": 0.0, "conf": None, "note": "settling"}, dyn
        if active:
            self.route = "two-hand"
            self.sm1.clear()
            stable, agree, conf = self.sm2.push(pred(self.m2, vals))
        else:
            self.route = "single-hand"
            self.sm2.clear()
            stable, agree, conf = self.sm1.push(pred(self.m1, vals[RIGHT]))
        return stable, {"route": self.route, "agree": agree, "conf": conf, "note": ""}, dyn


# ----------------------------------------------------------------------------- modes
def live(hands, eng, rate):
    print("\nMake a sign. Single-hand, two-hand and H/J/Y are all recognised.\n")
    tick, nxt, none_ticks = 1.0 / rate, time.perf_counter(), 0
    last_dyn, last_dyn_t = "", 0.0
    while True:
        vals = hands.get()
        if vals is None:
            none_ticks += 1
            if none_ticks > rate / 2:
                eng.trigger.reset()
                eng.clear()
                print("\r  waiting for glove data (both gloves must be sending)...             ",
                      end="", flush=True)
        else:
            none_ticks = 0
            stable, info, dyn = eng.tick(vals)
            if dyn:
                if dyn[0]:
                    last_dyn, last_dyn_t = dyn[0], time.time()
                    print(f"\r  >> {dyn[0]}   (dynamic, {dyn[1]:.0%} sure){' ' * 30}")
                else:
                    print(f"\r  ({dyn[2]}){' ' * 40}")
            conf = f"{info['conf']:4.0%}" if info["conf"] is not None else " n/a"
            shown = stable or ("-" if info.get("rest") else "?")
            if info["route"] in ("dynamic", "settling"):
                shown = "..."
            extra = (f"  left-hand dev {eng.dev:4.2f} (tol {eng.gate.tol:g})" if hasattr(eng, "gate") else "")
            print(f"\r  Sign: {shown:<4} [{info['route']:<11}] stable {info['agree']:4.0%}  conf {conf}"
                  f"{extra}   ", end="", flush=True)
        nxt += tick
        time.sleep(max(0.0, nxt - time.perf_counter()))


def quiz(hands, eng, labels, rate, secs):
    stats = {l: [0, 0] for l in labels}
    wrong = Counter()
    print("\nQuiz: you're asked for a letter. Single-hand/two-hand letters: hold them after GO.")
    print("H/J/Y: perform the movement after GO. /q to quit.\n")
    while True:
        target = random.choice(labels)
        ans = input(f"Make '{target}'. Press Enter to start (/q to quit): ").strip().lower()
        if ans == "/q":
            break
        hands.flush()
        eng.trigger.arm()
        eng.clear()
        tick, nxt, wait_end = 1.0 / rate, time.perf_counter(), time.time() + 6
        while eng.trigger.state != "idle" and time.time() < wait_end:   # needs a moment of stillness
            vals = hands.get()
            if vals is not None:
                eng.tick(vals)
            print(f"  keep still, then perform '{target}'...", end="\r", flush=True)
            nxt += tick
            time.sleep(max(0.0, nxt - time.perf_counter()))
        print("  GO" + " " * 40)
        votes, dyn_res = Counter(), None
        start = time.time()
        end = start + secs
        while time.time() < end or eng.trigger.state == "capturing":
            vals = hands.get()
            if vals is not None:
                stable, info, dyn = eng.tick(vals)
                if dyn:
                    if dyn[0]:
                        dyn_res = dyn[0]
                        break
                    end = max(end, time.time() + secs)   # movement was a transition: keep listening
                if stable and info["route"] not in ("dynamic", "settling"):
                    votes[stable] += 1
            nxt += tick
            time.sleep(max(0.0, nxt - time.perf_counter()))
            if time.time() > start + 10:
                break
        if dyn_res:
            top, how = dyn_res, "dynamic"
        elif votes:
            top, how = votes.most_common(1)[0][0], "static"
        else:
            print("  nothing recognised, try again\n")
            continue
        hit = top == target
        stats[target][0] += int(hit)
        stats[target][1] += 1
        if not hit:
            wrong[(target, top)] += 1
        print(f"  system says '{top}' ({how}) -> {'CORRECT' if hit else 'WRONG'}\n")
    return stats, wrong


def spell(hands, eng, args):
    print("\nSpell mode. Hold a static letter to add it, perform H/J/Y as a movement,")
    print("relax ~1.5 s for a space, relax ~4 s (or press Enter on Windows) to finish the phrase.")
    print("Backspace = delete, Esc = clear. Finished phrases become words and a sentence.\n")
    layer = TextLayer(args.llm, args.llm_model, args.llm_key)
    print(f"  sentence builder: {layer.provider}" + (f" ({layer.model})" if layer.provider != "none" else ""))

    def finish(raw):
        if not raw.strip():
            return

        def work():
            r = layer.process(raw)
            print(f"\r  letters : {r['raw']}{' ' * 40}\n  words   : {' '.join(r['words'])}\n"
                  f"  sentence: {r['sentence']}   [{r['source']}]\n")
            if args.speak:
                speak(r["sentence"])
        threading.Thread(target=work, daemon=True).start()
    text, hold_label, hold_start = "", None, 0.0
    committed, diff_since, none_since, spaced = None, None, None, True
    tick, nxt = 1.0 / args.rate, time.perf_counter()
    while True:
        now = time.time()
        while msvcrt and msvcrt.kbhit():
            ch = msvcrt.getwch()
            if ch == "\r":
                finish(text)
                text, spaced = "", True
            elif ch == "\x08":
                text = text[:-1]
            elif ch == "\x1b":
                text = ""
        vals = hands.get()
        stable, info, dyn = None, {"route": "-"}, None
        if vals is None:
            eng.clear()
        else:
            stable, info, dyn = eng.tick(vals)
        if dyn and dyn[0]:
            if len(dyn[0]) > 1:                      # a whole word sign (HELLO, THANK_YOU, ...): its own word
                text = (text.rstrip() + " " if text.strip() else "") + "[" + dyn[0].replace("_", " ") + "] "
                committed, diff_since, spaced, hold_label = None, None, True, None
            else:
                text += dyn[0]
                committed, diff_since, spaced, hold_label = None, None, False, None
            none_since = None
        busy = info["route"] in ("dynamic", "settling")      # a movement sign is being made: not a pause
        if busy:
            stable, none_since = None, None
        elif stable is None:
            none_since = none_since if none_since is not None else now
        else:
            none_since = None
        if stable is not None and stable == committed:
            diff_since = None
        elif committed is not None:
            if diff_since is None:
                diff_since = now
            elif now - diff_since >= args.release:
                committed, diff_since = None, None
        if stable is None:
            hold_label = None
        elif stable != hold_label:
            hold_label, hold_start = stable, now
        if hold_label is not None and hold_label != committed and now - hold_start >= args.hold:
            text += hold_label
            committed, diff_since, spaced = hold_label, None, False
        if not spaced and text and none_since is not None and now - none_since >= args.word_pause:
            text += " "
            spaced = True
        if text.strip() and none_since is not None and now - none_since >= args.phrase_pause:
            finish(text)
            text, spaced = "", True
        progress = ""
        if info["route"] in ("dynamic", "settling"):
            progress = "  gesture..."
        elif hold_label is not None and hold_label != committed:
            frac = min(1.0, (now - hold_start) / args.hold)
            progress = f"  holding {hold_label} [{'#' * int(frac * 8):<8}]"
        print(f"\r  Text: {text}|{progress:<30}{' ' * 10}", end="", flush=True)
        nxt += tick
        time.sleep(max(0.0, nxt - time.perf_counter()))


# ------------------------------------------------------------------------------- main
def load(path, what):
    try:
        return joblib.load(path)
    except FileNotFoundError:
        sys.exit(f"{what} model not found: {path}. Train it first, or pass the right path.")


def one_job(model):
    for _, step in getattr(model, "steps", []):
        if hasattr(step, "n_jobs"):
            step.n_jobs = 1


def make_parser():
    ap = argparse.ArgumentParser(description="Combined ISL live recognition")
    ap.add_argument("--single", default="single_hand/best_model.joblib", help="single-hand (right glove) model")
    ap.add_argument("--static", default="static/best_model.joblib", help="two-hand static model")
    ap.add_argument("--dynamic", default="dynamic/best_model.joblib", help="dynamic H/J/Y model")
    ap.add_argument("--static-csv", help="static_dataset.csv, to check the idle-hand gate against your data")
    ap.add_argument("--right-port")
    ap.add_argument("--left-port")
    ap.add_argument("--baud", type=int, default=115200)
    ap.add_argument("--wifi", action="store_true", help="gloves send over Wi-Fi (UDP) instead of USB")
    ap.add_argument("--udp-port", type=int, default=4210)
    ap.add_argument("--mqtt", metavar="HOST", help="gloves publish to this MQTT broker (laptop IP or broker.hivemq.com)")
    ap.add_argument("--mqtt-port", type=int, default=1883)
    ap.add_argument("--mqtt-topic", default="isl-yash", help="topic prefix, same as TOPIC_PREFIX in the firmware")
    ap.add_argument("--gate-tol", type=float, default=0.10,
                    help="left hand counts as active when a flex value moves this fraction of full scale")
    ap.add_argument("--sensitivity", type=float, default=1.0, help="motion trigger: 2 = half the motion")
    ap.add_argument("--threshold", type=float, help="motion threshold (default: auto-calibrated)")
    ap.add_argument("--rate", type=float, default=30.0)
    ap.add_argument("--window", type=int, default=8)
    ap.add_argument("--min-agree", type=float, default=0.7)
    ap.add_argument("--min-conf", type=float, default=0.5)
    ap.add_argument("--dyn-conf", type=float, default=0.6)
    ap.add_argument("--full-window", action="store_true",
                    help="always capture the full 2 s for H/J/Y (exactly as trained; slower letter changes)")
    ap.add_argument("--no-cooldown-hold", action="store_true",
                    help="keep showing static letters while settling after a gesture")
    ap.add_argument("--quiz", action="store_true")
    ap.add_argument("--quiz-secs", type=float, default=2.0)
    ap.add_argument("--spell", action="store_true")
    ap.add_argument("--hold", type=float, default=0.7)
    ap.add_argument("--release", type=float, default=0.3)
    ap.add_argument("--word-pause", type=float, default=1.5)
    ap.add_argument("--phrase-pause", type=float, default=4.0, help="spell: pause that finishes a phrase")
    ap.add_argument("--llm", default="auto",
                    choices=["auto", "groq", "openrouter", "cerebras", "mistral", "github", "gemini", "custom", "none"],
                    help="free LLM for the sentence (see text_layer.py; the key comes from <PROVIDER>_API_KEY)")
    ap.add_argument("--llm-model", help="override the LLM model name")
    ap.add_argument("--llm-key", help="API key (or set the environment variable instead)")
    ap.add_argument("--speak", action="store_true", help="read sentences aloud (pip install pyttsx3)")
    return ap


def main():
    args = make_parser().parse_args()

    b1, b2, bd = load(args.single, "Single-hand"), load(args.static, "Static"), load(args.dynamic, "Dynamic")
    for name, b, n in (("single-hand", b1, 8), ("static", b2, 16)):
        got = len(b.get("features", [])) or n
        if got != n:
            sys.exit(f"The {name} model expects {got} values but needs {n}. Wrong model file?")
    if "".join(b2.get("hands", ["R", "L"])) != "RL" or "".join(bd["hands"]) != "RL":
        sys.exit("Static and dynamic models must be trained with both gloves (hands R+L).")
    for m in (b1["model"], b2["model"], bd["model"]):
        one_job(m)
    l1, l2, ld = list(b1["labels"]), list(b2["labels"]), [l for l in bd["labels"] if l != NONE]
    overlap = sorted(set(l1) & set(l2))
    if overlap:
        print(f"Note: {' '.join(overlap)} are in both static models; the gate decides which one answers.")
    labels = sorted(set(l1) | set(l2) | set(ld))
    if NONE not in bd["labels"]:
        print("Note: the dynamic model has no NONE class, so every movement will be read as H/J/Y.")

    hands = Hands(args.right_port, args.left_port, args.baud, "RL", wifi=args.wifi, udp_port=args.udp_port,
                  mqtt_host=args.mqtt, mqtt_port=args.mqtt_port, mqtt_topic=args.mqtt_topic)
    if "".join(hands.hands) != "RL":
        hands.close()
        sys.exit("Both gloves are needed.")
    print(f"Single-hand: {' '.join(l1)} | two-hand: {' '.join(l2)} | dynamic: {' '.join(ld)}")

    scales, rate = bd["scales"], bd["rate"]
    try:
        thr = (args.threshold or calibrate(hands, scales, rate=rate)) / args.sensitivity
        rest, spread = capture_rest(hands, rate=rate)
        if spread > args.gate_tol:
            print(f"  warning: the left hand moved {spread:.0%} during rest capture; consider restarting.")
        if args.static_csv:
            overlap_report(args.static_csv, rest, args.gate_tol)
        gate = LeftGate(rest, args.gate_tol)
        cls = GestureTrigger if args.full_window else EarlyTrigger
        trigger = cls(scales, thr, rate=rate, window_s=bd["window_s"], pre_roll_s=bd["pre_roll_s"])
        eng = Engine((b1["model"], b2["model"], bd["model"]), gate, trigger, scales, args)
        eng.trigger.arm()
        result = None
        try:
            if args.quiz:
                result = quiz(hands, eng, labels, args.rate, args.quiz_secs)
            elif args.spell:
                spell(hands, eng, args)
            else:
                live(hands, eng, rate)
        except (KeyboardInterrupt, EOFError):
            print()
    finally:
        hands.close()
    if result:
        stats, wrong = result
        tot = sum(t for _, t in stats.values())
        hit = sum(c for c, _ in stats.values())
        print("Quiz results (letters asked):")
        print("  " + "  ".join(f"{l}:{c}/{t}" for l, (c, t) in stats.items() if t))
        if tot:
            print(f"  overall: {hit}/{tot} = {hit / tot:.0%}")
        if wrong:
            print("  mix-ups: " + ", ".join(f"{a}->{b} x{n}" for (a, b), n in wrong.most_common(8)))


if __name__ == "__main__":
    main()
