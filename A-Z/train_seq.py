#!/usr/bin/env python3
"""
Train the sequence model (one network for every letter, H/J/Y, REST and NONE) from the SAME CSV that
collect_all.py writes. No new recording is needed to try it.

    pip install torch pandas numpy scikit-learn matplotlib
    python train_seq.py                          # reads isl_dataset.csv, writes results_seq/
    python train_seq.py --epochs 80 --csv isl_dataset.csv --out results_seq

How the data is used (this is why it works with few takes):
  * every real take is shifted in time and augmented (small drift, gain and noise per sensor, and an
    occasional 'dead sensor', so a drifting or broken sensor does not break it)
  * synthetic 'letter A -> letter B' windows are built from your own takes: A, a smooth change, then B held.
    B only counts as the answer once held ~0.5 s; under ~0.25 s it is NONE. That is what teaches it transitions.

Honest test: with 2+ sessions it trains on the earlier ones and tests on the LAST session (like train_all.py);
with one session it tests on the latest 30% of each label's takes. Two tests are printed:
  take accuracy   each test take on its own (like the old per-take numbers)
  stream accuracy a long stream made only of test takes, with transitions, run through the live decoder
                  (what you would actually see in spell mode: letters found, missed, or invented)
"""

import argparse
import difflib
import os
import random
import sys
import time
from collections import Counter

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

import seq_common as S

HEAD = ["take", "session", "kind", "label", "t"]


def load(path):
    if not os.path.exists(path):
        sys.exit(f"{path} not found. Record data with collect_all.py first (or pass --csv).")
    df = pd.read_csv(path)
    miss = [c for c in HEAD if c not in df.columns]
    if miss:
        sys.exit(f"{path} is missing columns {miss}. It must come from collect_all.py.")
    df["label"] = df["label"].astype(str).str.strip().str.upper()
    cols = [c for c in df.columns if c not in HEAD]
    return df.dropna(subset=cols), cols


def split_takes(meta, test_frac):
    meta = meta.sort_values("take")
    sess = list(dict.fromkeys(meta["session"]))
    if len(sess) >= 2:
        te, tr = meta[meta["session"] == sess[-1]], meta[meta["session"] != sess[-1]]
        if set(te["label"]) == set(tr["label"]) == set(meta["label"]):
            return set(tr["take"]), set(te["take"]), f"test = last session ({sess[-1]}), train = earlier sessions"
    te_ids = []
    for _, g in meta.groupby("label"):
        k = max(1, int(round(test_frac * len(g))))
        te_ids += list(g["take"].iloc[-k:])
    te_ids = set(te_ids)
    return set(meta["take"]) - te_ids, te_ids, f"test = latest {test_frac:.0%} of each label's takes"


def fit_len(w, n):
    return w[:n] if len(w) >= n else np.concatenate([w, np.repeat(w[-1:], n - len(w), 0)])


# ---------------------------------------------------------------------------- evaluation
class Committer:
    """Turns the engine's outputs into typed letters, like spell mode: a letter is typed once it has been
    stable for `hold` s; the same letter is typed again only after something else (or a pause) came between."""

    def __init__(self, rate, hold=0.4, release=0.3):
        self.hold, self.release, self.rate = hold, release, rate
        self.committed = self.hl = None
        self.hs = self.ds = 0
        self.out = []

    def push(self, t, stable, dyn):
        if dyn and dyn[0]:
            self.out.append(dyn[0])
            self.committed = self.hl = None
            self.ds = None
            return
        if stable is not None and stable == self.committed:
            self.ds = None
        elif self.committed is not None:
            if self.ds is None:
                self.ds = t
            elif t - self.ds >= self.release:
                self.committed, self.ds = None, None
        if stable is None:
            self.hl = None
        elif stable != self.hl:
            self.hl, self.hs = stable, t
        if self.hl is not None and self.hl != self.committed and t - self.hs >= self.hold:
            self.out.append(self.hl)
            self.committed, self.ds = self.hl, None


def make_stream(test, rng, n_items, rate, cut):
    """Concatenate real test takes with smooth changes between them. Returns (frames, expected letters)."""
    static = [l for l in test if l not in S.SPECIAL and l != S.REST]
    gest = [l for l in S.GESTURES if l in test]
    frames, truth, prev, last_label = [], [], None, None

    def add(seg):
        nonlocal prev
        if prev is not None and len(frames):
            frames.extend(S.ramp(prev, seg[0], int(rng.integers(5, 14))))
        frames.extend(seg)
        prev = seg[-1]

    add(np.array(random.choice(test[S.REST]))) if S.REST in test else None
    for _ in range(n_items):
        u = rng.random()
        if u < 0.2 and S.REST in test:
            add(np.array(random.choice(test[S.REST]))[: int(rng.uniform(0.8, 1.5) * rate)])
            last_label = None
        elif u < 0.3 and S.NONE in test:
            w = np.array(random.choice(test[S.NONE]))
            add(w[: cut(w) + 1])                 # stop just after its last movement, before it settles
            last_label = None
        elif u < 0.45 and gest:
            g = random.choice(gest)
            add(np.array(random.choice(test[g])))
            truth.append(g)
            last_label = None
        else:
            l = random.choice([x for x in static if x != last_label])
            w = np.array(random.choice(test[l]))
            add(w[: int(rng.uniform(1.2, 2.0) * rate)])
            truth.append(l)
            last_label = l
    if S.REST in test:
        add(np.array(random.choice(test[S.REST])))
    return np.array(frames), truth


def stream_eval(bundle, test, runs, items, seed, thr, hop=2):
    rng = np.random.default_rng(seed)
    tot_t = tot_e = tot_m = 0
    errors = Counter()
    for _ in range(runs):
        cut = lambda w: min(len(w) - 1, S.last_motion(w, bundle["mean"], bundle["std"], thr) + int(0.1 * bundle["rate"]))
        frames, truth = make_stream(test, rng, items, bundle["rate"], cut)
        frames = np.concatenate([np.repeat(frames[:1], bundle["window"], 0), frames])   # fill the buffer
        eng, com = S.SeqEngine(bundle, hop=hop), Committer(bundle["rate"])
        for i, v in enumerate(frames):
            stable, info, dyn = eng.tick(v)
            com.push(i / bundle["rate"], stable, dyn)
        sm = difflib.SequenceMatcher(None, truth, com.out, autojunk=False)
        tot_t += len(truth)
        tot_e += len(com.out)
        tot_m += sum(b.size for b in sm.get_matching_blocks())
        for op, a0, a1, b0, b1 in sm.get_opcodes():
            if op == "replace":
                for x, y in zip(truth[a0:a1], com.out[b0:b1]):
                    errors[f"{x}->{y}"] += 1
            elif op == "delete":
                for x in truth[a0:a1]:
                    errors[f"{x}->(missed)"] += 1
            elif op == "insert":
                for y in com.out[b0:b1]:
                    errors[f"(extra {y})"] += 1
    return tot_m / max(tot_t, 1), tot_m / max(tot_e, 1), tot_t, errors


# --------------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description="Train the sequence model")
    ap.add_argument("--csv", default="isl_dataset.csv")
    ap.add_argument("--out", default="results_seq")
    ap.add_argument("--test-frac", type=float, default=0.3)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batches", type=int, default=40, help="batches per epoch")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--drift", type=float, default=0.15, help="augmentation: per-sensor drift (in std units)")
    ap.add_argument("--gain", type=float, default=0.05, help="augmentation: per-sensor gain jitter")
    ap.add_argument("--stream-runs", type=int, default=6)
    ap.add_argument("--stream-items", type=int, default=25)
    ap.add_argument("--all-data", action="store_true",
                    help="train on EVERY take (no test split) for the final model; run once after you trust the test")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-plots", action="store_true")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))

    df, cols = load(args.csv)
    if not (any(c.startswith("R") for c in cols) and any(c.startswith("L") for c in cols)):
        sys.exit("The dataset must have both gloves (R and L columns).")
    takes = {}
    for tid, g in df.sort_values(["take", "t"]).groupby("take"):
        takes[tid] = (g["label"].iloc[0], g["session"].iloc[0], g[cols].to_numpy(np.float32))
    meta = pd.DataFrame([(t, l, s) for t, (l, s, _) in takes.items()], columns=["take", "label", "session"])
    print(f"{len(meta)} takes, {meta['session'].nunique()} session(s): {', '.join(dict.fromkeys(meta['session']))}")
    counts = meta["label"].value_counts()
    for need in (S.REST, S.NONE):
        if counts.get(need, 0) < 5:
            print(f"WARNING: only {counts.get(need, 0)} {need} takes. Record more with /{need.lower()} in collect_all.py.")
    few = [l for l, n in counts.items() if n < 3]
    if few:
        print(f"Skipping labels with fewer than 3 takes: {' '.join(sorted(few))}")
        meta = meta[~meta["label"].isin(few)]

    if args.all_data:
        tr_ids, te_ids, how = set(meta["take"]), set(), "ALL takes used for training (no test)"
    else:
        tr_ids, te_ids, how = split_takes(meta, args.test_frac)
    print(how)
    train = {}
    for t in tr_ids:
        l, _, a = takes[t]
        train.setdefault(l, []).append(a)
    test = {}
    for t in te_ids:
        l, _, a = takes[t]
        test.setdefault(l, []).append(a)
    labels = sorted(train)
    W = int(round(S.WINDOW_S * S.RATE))

    allrows = np.concatenate([a for v in train.values() for a in v])
    mean = allrows.mean(0).astype(np.float32)
    scales = S.scales_for(cols)
    std = np.maximum(allrows.std(0), 0.03 * scales).astype(np.float32)

    sampler = S.Sampler(train, W, mean, std, args.seed, drift=args.drift, gain=args.gain)
    net = S.SeqNet(2 * len(cols), len(labels), args.hidden)
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=1e-3)
    total = args.epochs * args.batches
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=total)
    lossf = nn.CrossEntropyLoss(label_smoothing=0.05)
    idx = {l: i for i, l in enumerate(labels)}
    print(f"\nTraining {len(labels)} classes, {args.epochs} epochs x {args.batches} batches of {args.batch_size} "
          f"(windows are generated on the fly)")
    t0 = time.time()
    for ep in range(1, args.epochs + 1):
        net.train()
        run = 0.0
        for _ in range(args.batches):
            xs, ys = zip(*(sampler.sample() for _ in range(args.batch_size)))
            x = torch.from_numpy(np.stack([S.make_input(w, mean, std) for w in xs]))
            y = torch.tensor([idx[l] for l in ys])
            opt.zero_grad()
            loss = lossf(net(x), y)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            opt.step()
            sched.step()
            run += loss.item()
        if ep % 5 == 0 or ep == 1 or ep == args.epochs:
            print(f"  epoch {ep:3d}/{args.epochs}  loss {run / args.batches:.3f}   ({time.time() - t0:.0f}s)")
    net.eval()

    bundle = {"net": net, "labels": labels, "mean": mean, "std": std, "columns": cols, "window": W,
              "rate": S.RATE}
    S.save_bundle(os.path.join(args.out, "seq_model.pt"), net, labels, mean, std, cols, W, S.RATE, args.hidden)

    lines = [f"Sequence model: {len(labels)} classes, {how}", ""]
    if test:
        wins, truth = [], []
        for l, arrs in test.items():
            for a in arrs:
                if l == S.NONE:     # judge it just after its last movement, not after it has settled into a letter
                    wins.append(S.end_padded(a, min(len(a), S.last_motion(a, mean, std, sampler.thr) + 1 + int(0.1 * S.RATE)), W))
                else:
                    wins.append(fit_len(a, W))
                truth.append(l)
        pred = [labels[i] for i in S.predict(bundle, wins).argmax(1)]
        acc = float(np.mean([p == t for p, t in zip(pred, truth)]))
        lines.append(f"TAKE accuracy (each test take on its own): {acc:.1%}  ({len(truth)} takes)")
        lines.append("  per label (recall):")
        rows = []
        for l in labels:
            sel = [i for i, t in enumerate(truth) if t == l]
            if sel:
                rec = np.mean([pred[i] == l for i in sel])
                wrong = Counter(pred[i] for i in sel if pred[i] != l)
                rows.append(f"    {l:<5} {rec:6.1%}  ({len(sel)})" + (f"  confused with {dict(wrong)}" if wrong else ""))
        lines += rows
        rec, prec, n, errs = stream_eval(bundle, test, args.stream_runs, args.stream_items, args.seed, sampler.thr)
        lines += ["", f"STREAM test (letters typed in sequence with transitions, {n} expected letters):",
                  f"  found {rec:.1%} of the expected letters, {prec:.1%} of typed letters were correct",
                  "  most common mistakes: " + (", ".join(f"{k} x{v}" for k, v in errs.most_common(10)) or "none")]
        if not args.no_plots:
            try:
                import matplotlib
                matplotlib.use("Agg")
                import matplotlib.pyplot as plt
                from sklearn.metrics import confusion_matrix
                cm = confusion_matrix(truth, pred, labels=labels, normalize="true")
                fig, ax = plt.subplots(figsize=(9, 8))
                ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)
                ax.set_xticks(range(len(labels)), labels, rotation=90, fontsize=7)
                ax.set_yticks(range(len(labels)), labels, fontsize=7)
                ax.set_xlabel("predicted")
                ax.set_ylabel("actual")
                ax.set_title("Sequence model: test takes")
                fig.tight_layout()
                fig.savefig(os.path.join(args.out, "confusion_seq.png"), dpi=130)
                plt.close(fig)
            except Exception as e:
                print(f"(plot skipped: {e})")
    else:
        lines.append("No test takes (--all-data). Model trained on everything.")
    rep = "\n".join(lines)
    print("\n" + rep)
    with open(os.path.join(args.out, "report.txt"), "w") as f:
        f.write(rep + "\n")
    print(f"\nSaved {args.out}/seq_model.pt and report.txt")


if __name__ == "__main__":
    main()
