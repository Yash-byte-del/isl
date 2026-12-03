#!/usr/bin/env python3
"""
One dataset for everything: static letters, single-hand letters, dynamic letters, in ONE session
with both gloves, so every sign is recorded under the same conditions.

    A-Z     all 26 letters. H, J, Y are movements (captured as a 2 s gesture window);
            every other letter is a held sign (2 s hold, sampled at 30 Hz).
    /rest   REST  : relaxed hands (teaches the model that "no sign" is not a letter)
    /none   NONE  : other movement. Mostly MOVE FROM ONE LETTER TO ANOTHER (and back); also wave, reach,
            adjust a glove. This is what stops letter changes being read as H/J/Y. Record 30+ of these.

CSV (long format, one row per time step), also usable later for words:
    take, session, kind, label, t, R1..R5,RX,RY,RZ, L1..L5,LX,LY,LZ
    kind = static | dynamic.  session = one run of this script, so you can test on a session the
    model never saw (the honest check for glove drift).

Usage (from the folder holding glove_common.py and dyn_common.py):
    pip install pyserial
    python collect_all.py                  # both gloves, COM ports found automatically
Type a letter + Enter. Enter alone repeats the last one. Commands: /rest /none /u undo /stats /q quit.
Tip: record in two sittings (take the gloves off between them). Each run is its own session.
"""

import argparse
import csv
import os
import sys
import time
from datetime import datetime

import numpy as np

from dyn_common import NONE, RATE, GestureTrigger, MotionDetector, calibrate, scales_for, tail_motion
from glove_common import Hands

DYNAMIC = ["H", "J", "Y"]
STATIC = [c for c in "ABCDEFGHIJKLMNOPQRSTUVWXYZ" if c not in DYNAMIC]
REST = "REST"
LABELS = STATIC + DYNAMIC + [REST, NONE]
KIND = {**{l: "static" for l in STATIC + [REST]}, **{l: "dynamic" for l in DYNAMIC + [NONE]}}
HEAD = ["take", "session", "kind", "label", "t"]


# ------------------------------------------------------------------------------ file helpers
def load_existing(path, columns):
    """Return (next take id, {label: takes}, {session: takes}). Exits if columns differ."""
    by_label, by_session, seen, last = {l: set() for l in LABELS}, {}, set(), 0
    if os.path.exists(path):
        with open(path, newline="") as f:
            rd = csv.DictReader(f)
            expected = HEAD + columns
            if rd.fieldnames != expected:
                sys.exit(f"{path} has columns {rd.fieldnames}\nbut the gloves you gave produce {expected}.\n"
                         "Use the same gloves as before, or pick a new --out file.")
            for row in rd:
                try:
                    t = int(row["take"])
                except ValueError:
                    continue
                last = max(last, t)
                by_label.setdefault(row["label"], set()).add(t)
                if t not in seen:
                    seen.add(t)
                    by_session[row["session"]] = by_session.get(row["session"], 0) + 1
    return last + 1, {k: len(v) for k, v in by_label.items()}, by_session


def goal_for(label, args):
    return args.goal_dyn if KIND[label] == "dynamic" else args.goal


def show_counts(counts, args):
    stat = "  ".join(f"{l}:{counts.get(l, 0)}" for l in STATIC)
    dyn = "  ".join(f"{l}:{counts.get(l, 0)}" for l in DYNAMIC + [REST, NONE])
    print(f"  static : {stat}\n  other  : {dyn}")
    short = [l for l in LABELS if counts.get(l, 0) < goal_for(l, args)]
    print(f"  below goal ({args.goal} static / {args.goal_dyn} dynamic): "
          f"{' '.join(short) if short else 'none, dataset ready'}")


# --------------------------------------------------------------------------------- capture
def record_static(hands, args, scales, thr, label):
    """Countdown, then hold the sign for args.duration seconds. Returns (rows, moved) or None."""
    for s in range(args.countdown, 0, -1):
        print(f"  get '{label}' ready: {s}...   ", end="\r", flush=True)
        time.sleep(1)
    hands.flush()
    time.sleep(0.1)
    n, tick, nxt = int(args.duration * args.rate), 1.0 / args.rate, time.perf_counter()
    det, rows, energies, start = MotionDetector(scales), [], [], time.time()
    print(f"  HOLD '{label}' ...                 ", end="\r", flush=True)
    while len(rows) < n and time.time() - start < args.duration + 3:
        vals = hands.get()
        if vals is not None:
            rows.append(vals)
            energies.append(det.update(vals))
        nxt += tick
        time.sleep(max(0.0, nxt - time.perf_counter()))
    print(" " * 40, end="\r")
    if len(rows) < 0.8 * n:
        print(f"  only {len(rows)}/{n} readings arrived (glove data dropped). Try again.")
        return None
    moved = bool(energies) and float(np.mean(energies[5:] or energies)) > 2 * thr
    return np.array(rows, float), moved


def record_dynamic(hands, trigger, rate, timeout=20.0):
    """Wait for stillness, say GO, then return the captured window (or None)."""
    trigger.arm()
    told, start, peak = False, time.time(), 0.0
    tick, nxt = 1.0 / rate, time.perf_counter()
    while time.time() - start < timeout:
        vals = hands.get()
        if vals is not None:
            seq = trigger.push(vals)
            if trigger.state != "cooldown":
                told = True
            if told:
                peak = max(peak, trigger.energy)
            msg = {"cooldown": "keep still...", "idle": "GO: perform it now",
                   "capturing": "capturing..."}[trigger.state]
            print(f"\r  {msg:<24} motion {trigger.energy:5.3f} / trigger {trigger.thr:5.3f}   ",
                  end="", flush=True)
            if seq is not None:
                print()
                return seq
        else:
            print("\r  waiting for glove data...                              ", end="", flush=True)
        nxt += tick
        time.sleep(max(0.0, nxt - time.perf_counter()))
    print(f"\n  timed out (highest motion after GO {peak:.3f}, trigger {trigger.thr:.3f}).")
    if not told:
        print("  Your hands never settled below the trigger. Try --sensitivity 0.5.")
    else:
        print("  The movement stayed below the trigger. Move more firmly or use --sensitivity 2.")
    return None


# ------------------------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser(description="Combined ISL dataset collector (static + dynamic)")
    ap.add_argument("--right-port")
    ap.add_argument("--left-port")
    ap.add_argument("--baud", type=int, default=115200)
    ap.add_argument("--wifi", action="store_true", help="gloves send over Wi-Fi (UDP) instead of USB")
    ap.add_argument("--udp-port", type=int, default=4210)
    ap.add_argument("--mqtt", metavar="HOST", help="gloves publish to this MQTT broker (laptop IP or broker.hivemq.com)")
    ap.add_argument("--mqtt-port", type=int, default=1883)
    ap.add_argument("--mqtt-topic", default="isl-yash", help="topic prefix, same as TOPIC_PREFIX in the firmware")
    ap.add_argument("--out", default="isl_dataset.csv")
    ap.add_argument("--session", help="name for this run (default: date and time)")
    ap.add_argument("--rate", type=float, default=RATE)
    ap.add_argument("--duration", type=float, default=2.0, help="seconds held per static take")
    ap.add_argument("--countdown", type=int, default=3)
    ap.add_argument("--window", type=float, default=2.0, help="seconds captured per dynamic gesture")
    ap.add_argument("--goal", type=int, default=15, help="takes wanted per static letter / REST")
    ap.add_argument("--goal-dyn", type=int, default=30, help="takes wanted per H, J, Y, NONE")
    ap.add_argument("--threshold", type=float, help="motion threshold (default: auto-calibrated)")
    ap.add_argument("--sensitivity", type=float, default=1.0, help="2 = triggers on half the motion")
    args = ap.parse_args()

    hands = Hands(args.right_port, args.left_port, args.baud, "RL", wifi=args.wifi, udp_port=args.udp_port,
                  mqtt_host=args.mqtt, mqtt_port=args.mqtt_port, mqtt_topic=args.mqtt_topic)
    columns = hands.columns
    if len(columns) != 16:
        hands.close()
        sys.exit("Both gloves are needed for this dataset.")
    scales = scales_for(columns)
    thr = (args.threshold or calibrate(hands, scales, rate=args.rate)) / args.sensitivity
    trigger = GestureTrigger(scales, thr, rate=args.rate, window_s=args.window)

    session = args.session or datetime.now().strftime("%Y%m%d-%H%M")
    new_file = not os.path.exists(args.out)
    take, counts, sessions = load_existing(args.out, columns)
    last_label, last_take = None, None

    print(f"\n{args.out}  |  session {session}  |  both gloves")
    if sessions:
        print("  earlier sessions: " + ", ".join(f"{k}: {v} takes" for k, v in sessions.items()))
    print("Letter + Enter | /rest relaxed hands | /none other movement | Enter repeat | /u undo | /stats | /q quit")
    print("H, J, Y are movements (wait for GO). Every other letter is held for "
          f"{args.duration:g} s after the countdown.\n")
    show_counts(counts, args)
    print()

    try:
        with open(args.out, "a", newline="") as f:
            w = csv.writer(f)
            if new_file:
                w.writerow(HEAD + columns)
                f.flush()
            while True:
                cmd = input(f"Sign [{last_label or '-'}]> ").strip().upper()
                if cmd == "/Q":
                    break
                if cmd == "/STATS":
                    show_counts(counts, args)
                    continue
                if cmd == "/U":
                    if last_take is None:
                        print("  nothing to undo")
                        continue
                    with open(args.out, newline="") as rf:
                        data = list(csv.reader(rf))
                    data = [data[0]] + [r for r in data[1:] if r[0] != str(last_take)]
                    f.seek(0)
                    f.truncate()
                    csv.writer(f).writerows(data)
                    f.flush()
                    counts[last_label] -= 1
                    print(f"  removed take {last_take} ({last_label})")
                    last_take = None
                    continue
                if cmd == "":
                    if last_label is None:
                        continue
                    label = last_label
                elif cmd == "/REST":
                    label = REST
                elif cmd == "/NONE":
                    label = NONE
                elif len(cmd) == 1 and cmd in LABELS:
                    label = cmd
                else:
                    print("  type one letter A-Z, /rest, /none, /stats, /u or /q")
                    continue

                if label == NONE:
                    print("  NONE tip: mostly go from one letter's shape to another (and back), also wave,"
                          " reach, adjust a glove. This is what stops letter changes being read as H/J/Y.")
                if KIND[label] == "static":
                    got = record_static(hands, args, scales, thr, label)
                    if got is None:
                        continue
                    seq, moved = got
                    note = "  (hands moved during the hold)" if moved else ""
                else:
                    seq = record_dynamic(hands, trigger, args.rate)
                    if seq is None:
                        continue
                    note = ("  (still moving at the end: may be cut off, try --window 2.5)"
                            if tail_motion(seq, scales, thr) else "")
                ans = input(f"  keep this {label} take? [Y/n]{note} ").strip().lower()
                if ans == "n":
                    print("  discarded")
                    continue
                for t, vals in enumerate(seq):
                    w.writerow([take, session, KIND[label], label, t, *[int(v) for v in vals]])
                f.flush()
                counts[label] = counts.get(label, 0) + 1
                last_label, last_take = label, take
                take += 1
                goal = goal_for(label, args)
                print(f"  saved. {label}: {counts[label]}/{goal}"
                      + ("  (goal reached)" if counts[label] == goal else ""))
    except (KeyboardInterrupt, EOFError):
        print()
    finally:
        print("malformed lines skipped:", hands.bad_lines())
        hands.close()
        show_counts(counts, args)


if __name__ == "__main__":
    main()
