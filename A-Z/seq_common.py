"""Shared code for the sequence model (train_seq.py, live_seq.py). Not run directly.

One small network (1D CNN -> GRU) looks at the last WINDOW_S seconds of both gloves (a sliding window)
and outputs ONE class: a held letter, H / J / Y, REST (relaxed hands) or NONE (moving between signs).
So there is no motion trigger and no separate static/dynamic model.

Needs:  pip install torch   (the CPU version is enough)
"""

import math
import random
from collections import deque

import numpy as np

import torch
import torch.nn as nn

REST, NONE = "REST", "NONE"
GESTURES = ["H", "J", "Y"]
SPECIAL = GESTURES + [NONE]
RATE = 30.0
WINDOW_S = 2.0


# ------------------------------------------------------------------------------------ model
def scales_for(columns):
    return np.array([1024.0 if c[1:] in ("X", "Y", "Z") else 4095.0 for c in columns])


def make_input(win, mean, std):
    """(T, C) raw window -> (T, 2C): standardised values plus their step-to-step change."""
    z = (np.asarray(win, np.float32) - mean) / std
    d = np.diff(z, axis=0, prepend=z[:1])
    return np.concatenate([z, d * 3.0], axis=1).astype(np.float32)


class SeqNet(nn.Module):
    def __init__(self, c_in, n_cls, hidden=64, drop=0.3):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(c_in, 48, 5, padding=2), nn.BatchNorm1d(48), nn.ReLU(),
            nn.Conv1d(48, 48, 5, padding=2), nn.BatchNorm1d(48), nn.ReLU())
        self.gru = nn.GRU(48, hidden, batch_first=True)
        self.head = nn.Sequential(nn.Dropout(drop), nn.Linear(hidden + 48, n_cls))

    def forward(self, x):                       # x: (B, T, C)
        h = self.conv(x.transpose(1, 2))        # (B, 48, T)
        o, last = self.gru(h.transpose(1, 2))   # last: (1, B, hidden)  = the most recent moment
        return self.head(torch.cat([last[0], h.max(dim=2).values], dim=1))


def save_bundle(path, net, labels, mean, std, columns, window, rate, hidden, dynamic=None):
    torch.save({"state": net.state_dict(), "labels": list(labels), "mean": mean.tolist(), "std": std.tolist(),
                "columns": list(columns), "window": int(window), "rate": float(rate), "hidden": int(hidden),
                "dynamic": list(dynamic if dynamic is not None else GESTURES)}, path)


def load_bundle(path):
    b = torch.load(path, map_location="cpu", weights_only=True)
    b["mean"] = np.array(b["mean"], np.float32)
    b["std"] = np.array(b["std"], np.float32)
    b["dynamic"] = list(b.get("dynamic", GESTURES))
    net = SeqNet(2 * len(b["columns"]), len(b["labels"]), b["hidden"])
    net.load_state_dict(b["state"])
    net.eval()
    b["net"] = net
    return b


@torch.no_grad()
def predict(bundle, windows):
    """windows: list of (T, C) raw arrays -> (N, n_classes) probabilities."""
    x = torch.from_numpy(np.stack([make_input(w, bundle["mean"], bundle["std"]) for w in windows]))
    return torch.softmax(bundle["net"](x), dim=1).numpy()


# ------------------------------------------------------------------------- live decoding
class _NullTrigger:
    """live_all's quiz/spell loops poke a trigger; the sequence model has none."""
    state = "idle"
    energy = 0.0

    def arm(self): pass
    def reset(self): pass


class SeqEngine:
    """Same interface as live_all.Engine: tick(vals) -> (stable_letter_or_None, info, dynamic_event_or_None).

    Every `hop` ticks the last window is classified. A held letter is 'stable' after the same confident
    answer `stable_s` in a row. Movement signs (H/J/Y, word signs) are reported once, at the peak of a burst of confident answers,
    then the engine stays quiet for `cooldown_s` (the window still contains the gesture)."""

    def __init__(self, bundle, conf=0.75, dyn_conf=0.8, stable_s=0.2, cooldown_s=1.0, hop=2, max_burst_s=1.5):
        self.b, self.W, self.rate = bundle, bundle["window"], bundle["rate"]
        self.dynamic = set(bundle.get("dynamic", GESTURES))
        self.max_burst_s, self.top3 = max_burst_s, []
        self.labels = bundle["labels"]
        self.conf, self.dyn_conf, self.hop = conf, dyn_conf, hop
        self.n_stable = max(1, math.ceil(stable_s * self.rate / hop))
        self.cool_ticks = int(cooldown_s * self.rate)
        self.buf = deque(maxlen=self.W)
        self.trigger, self.dev = _NullTrigger(), 0.0
        self.n = 0
        self.last = (None, {"route": "static", "agree": 0.0, "conf": None, "note": "filling buffer", "top3": []})
        self.clear()

    def clear(self):                       # decision state only; the 2 s of readings stay
        self.hist = []
        self.burst = None                  # {label: summed prob}, peak, count
        self.cool = 0
        self.disarmed, self.quiet, self.last_dyn = False, 0, None

    def _info(self, route, top=None, p=None, rest=False, note=""):
        agree = min(1.0, len(self.hist) / self.n_stable) if self.hist else 0.0
        return {"route": route, "agree": agree, "conf": p, "note": note, "rest": rest, "top": top, "top3": self.top3}

    def _emit(self, bu):
        best = max(bu["sum"], key=bu["sum"].get)
        self.burst, self.cool, self.disarmed, self.quiet, self.last_dyn = None, self.cool_ticks, True, 0, best
        return (best, bu["sum"][best] / bu["n"], "dynamic")

    def _step(self):
        pr = predict(self.b, [np.array(self.buf)])[0]
        i = int(pr.argmax())
        top, p = self.labels[i], float(pr[i])
        self.top3 = [(self.labels[j], float(pr[j])) for j in np.argsort(pr)[::-1][:3]]
        gesture_like = top in self.dynamic and p >= 0.5
        if self.cool > 0:
            self.cool -= self.hop
        if self.disarmed:                  # the gesture is still inside the 2 s window: wait until it has left
            self.quiet = 0 if gesture_like else self.quiet + 1
            if self.quiet >= 3 or (gesture_like and top != self.last_dyn and self.cool <= 0):
                self.disarmed = False       # the window is clear, or a DIFFERENT sign is now showing
        if self.disarmed or self.cool > 0:
            self.hist = []
            self.last = (None, self._info("settling", note="settling"))
            return None
        if gesture_like:
            self.hist = []
            bu = self.burst
            if bu is None:
                bu = self.burst = {"sum": {}, "peak": 0.0, "n": 0, "hit": False}
            bu["sum"][top] = bu["sum"].get(top, 0.0) + p
            bu["n"] += 1
            bu["hit"] = bu["hit"] or p >= self.dyn_conf
            falling = p < bu["peak"] - 0.05
            bu["peak"] = max(bu["peak"], p)
            self.last = (None, self._info("dynamic", top, p, note="gesture"))
            if bu["hit"] and (falling or bu["n"] * self.hop >= self.max_burst_s * self.rate):
                return self._emit(bu)
            return None
        if self.burst is not None:                     # the burst ended
            bu, self.burst = self.burst, None
            if bu["hit"]:
                return self._emit(bu)
            self.last = (None, self._info("static", top, p))
            return (None, p, "other movement ignored")
        if top in (REST, NONE) or top in self.dynamic or p < self.conf:
            self.hist = []
            self.last = (None, self._info("static", top, p, rest=(top == REST)))
            return None
        self.hist = self.hist + [top] if self.hist and self.hist[-1] == top else [top]
        stable = top if len(self.hist) >= self.n_stable else None
        self.last = (stable, self._info("static", top, p))
        return None

    def tick(self, vals):
        self.buf.append(np.asarray(vals, np.float32))
        self.n += 1
        if len(self.buf) < self.W:
            return None, self.last[1], None
        dyn = self._step() if self.n % self.hop == 0 else None
        stable, info = self.last
        return stable, info, dyn


# ------------------------------------------------------------------- training-data builder
def ramp(a_last, b_first, n):
    """n frames easing from a_last to b_first (a hand changing shape takes a few tenths of a second)."""
    t = (np.arange(1, n + 1) / (n + 1))[:, None]
    t = t * t * (3 - 2 * t)
    return (1 - t) * a_last + t * b_first


def _pad(seg, n):
    """n frames that look like `seg` (random picks keep the sensor noise, unlike repeating one frame)."""
    return seg[np.random.randint(0, len(seg), n)]


def fit_end(w, n):
    """Crop or extend a take to n steps (extension = the hand stays as it ended)."""
    return w[:n] if len(w) >= n else np.concatenate([w, _pad(w[-8:], n - len(w))])


def shift_window(w, s):
    """Slide a take in time by s steps, padding with frames like its first/last ones (s>0: later in the window)."""
    T = len(w)
    if s == 0:
        return w
    if s > 0:
        return np.concatenate([_pad(w[:8], s), w[:T - s]])
    return np.concatenate([w[-s:], _pad(w[-8:], -s)])


def motion_energy(take, mean, std, smooth=5):
    """Per-step movement of a take: summed absolute change of the standardised channels, lightly smoothed."""
    z = (np.asarray(take, np.float32) - mean) / std
    e = np.abs(np.diff(z, axis=0, prepend=z[:1])).sum(1)
    k = np.ones(smooth) / smooth
    return np.convolve(e, k, mode="same")


def last_motion(take, mean, std, thr):
    """Index of the last step with real movement (the end of a transition), or 0."""
    e = motion_energy(take, mean, std)
    idx = np.where(e > thr)[0]
    return max(int(idx[-1]) if len(idx) else 0, int(e.argmax()), 15)


def end_padded(take, end, W):
    """The window that ends at step `end` of the take; the start is padded with its first frame."""
    seg = take[:max(end, 2)]
    return np.concatenate([_pad(seg[:8], W - len(seg)), seg]) if len(seg) < W else seg[-W:]


class Sampler:
    """Makes training windows on the fly from the real takes.

    pools: {label: [arrays (T, C)]}. Static labels (held signs + REST) have 'steady' takes; `dynamic` labels
    (H/J/Y and word signs) and NONE are movement takes. Windows are: real takes shifted in time, plus synthetic 'letter A -> letter B' windows
    (A, a short smooth change, then B held). B counts as the answer only once it has been held ~0.5 s;
    shorter holds are NONE. That teaches the net what a transition looks like."""

    def __init__(self, pools, window, mean, std, seed=0, drift=0.15, gain=0.05, noise=0.05, drop_p=0.03,
                 dynamic=None, negatives=None):
        self.W, self.mean, self.std = window, mean, std
        self.neg = list(negatives or [])      # takes of OTHER signs (e.g. A-Z) that this model must call NONE
        self.dynamic = [l for l in (GESTURES if dynamic is None else dynamic) if l in pools]
        self.pools = {l: ([fit_end(w, window) for w in v] if l in self.dynamic else v) for l, v in pools.items()}
        pools = self.pools
        self.rng = np.random.default_rng(seed)
        random.seed(seed)
        self.static = [l for l in pools if l not in self.dynamic and l != NONE]
        self.labels = sorted(pools)
        self.drift, self.gain, self.noise, self.drop_p = drift, gain, noise, drop_p
        self.hold_ok, self.hold_none = int(0.5 * RATE), int(0.25 * RATE)
        # movement threshold from the steady takes: what a still hand looks like
        calm = [motion_energy(w, mean, std) for l in self.static + ([REST] if REST in pools else [])
                for w in pools[l][:10]]
        self.thr = 1.5 * float(np.percentile(np.concatenate(calm), 95)) if calm else 1.0
        self.none_last = {id(w): last_motion(w, mean, std, self.thr) for w in pools.get(NONE, [])}

    def take(self, label):
        return random.choice(self.pools[label])

    def _hold(self, label, n):
        w = self.take(label)
        if n <= len(w):
            s = random.randint(0, len(w) - n)
            return w[s:s + n]
        return np.concatenate([w, _pad(w, n - len(w))])

    def _steady(self, label):
        return self._hold(label, self.W)

    def _transition(self, a, b, b_len, chain=None):
        """window = (a held) -> ramp -> (b held for b_len steps); optional middle sign `chain`."""
        r = random.randint(int(0.15 * RATE), int(0.5 * RATE))
        parts = []
        if chain is not None:
            r2 = random.randint(int(0.15 * RATE), int(0.4 * RATE))
            c_len = random.randint(int(0.1 * RATE), int(0.5 * RATE))
            a_len = self.W - b_len - r - r2 - c_len
            if a_len < 3:
                return None
            A, C, B = self._hold(a, a_len), self._hold(chain, c_len), self._hold(b, b_len)
            return np.concatenate([A, ramp(A[-1], C[0], r2), C, ramp(C[-1], B[0], r), B])
        a_len = self.W - b_len - r
        if a_len < 3:
            return None
        A, B = self._hold(a, a_len), self._hold(b, b_len)
        return np.concatenate([A, ramp(A[-1], B[0], r), B])

    def _succession(self, y, small):
        """The previous movement sign fading out, then sign y starting. y visible >= 60% of the window ->
        label y (small=False); only its first few steps visible -> NONE (small=True)."""
        x = random.choice([d for d in self.dynamic if d != y] or [y])
        X, Y = self.take(x), self.take(y)
        b = random.randint(3, int(0.25 * self.W)) if small else random.randint(int(0.6 * self.W), self.W - 14)
        a = random.randint(4, max(5, min(36, self.W - b - 8)))
        gap = self.W - a - b
        if gap < 3:
            return None
        return np.concatenate([X[-a:], ramp(X[-1], Y[0], gap), Y[:b]])

    def _arr(self, a, n):
        if len(a) >= n:
            st = random.randint(0, len(a) - n)
            return a[st:st + n]
        return np.concatenate([a, _pad(a, n - len(a))])

    def _negative(self):
        """A window from another model's signs (held, or one changing into another): always NONE here."""
        a, b = random.choice(self.neg), random.choice(self.neg)
        if random.random() < 0.4:
            return self._arr(a, self.W)
        n1, r = random.randint(10, self.W - 14), random.randint(3, 10)
        A, B = self._arr(a, n1), self._arr(b, self.W - n1 - r)
        return np.concatenate([A, ramp(A[-1], B[0], r), B])

    def _augment(self, w):
        w = w.astype(np.float32).copy()
        C = w.shape[1]
        z_off = self.rng.normal(0, self.drift, C).astype(np.float32) * self.std       # slow drift
        g = (1 + self.rng.normal(0, self.gain, C)).astype(np.float32)
        w = (w - self.mean) * g + self.mean + z_off
        w += self.rng.normal(0, self.noise, w.shape).astype(np.float32) * self.std * 0.3
        for c in np.where(self.rng.random(C) < self.drop_p)[0]:                        # a dead sensor
            w[:, c] = self.mean[c]
        return w

    def sample(self):
        """Returns (window (W, C), label)."""
        label = random.choice(self.labels)
        w, y = None, label
        if label in self.dynamic:
            if len(self.dynamic) >= 2 and random.random() < 0.3:
                w = self._succession(label, small=False)
            else:
                w = shift_window(self.take(label), random.randint(-8, 8))
        elif label == NONE and self.neg and random.random() < 0.35:
            w = self._negative()
        elif label == NONE:
            u = random.random()
            if REST not in self.pools and u < 0.12:   # no REST class (words only): a hand at rest is NONE
                src = self.take(random.choice(self.dynamic + [NONE]))
                w = _pad(src[:8] if random.random() < 0.5 else src[-8:], self.W)
            elif self.dynamic and u < 0.3:
                if random.random() < 0.7:              # a movement sign that has mostly left the window
                    w = shift_window(self.take(random.choice(self.dynamic)),
                                     -random.randint(int(0.45 * self.W), int(0.8 * self.W)))
                elif len(self.dynamic) >= 2:
                    w = self._succession(random.choice(self.dynamic), small=True)
            elif u < 0.65 or len(self.static) < 2:
                t = self.take(NONE)
                end = self.none_last[id(t)] + 1 + random.randint(0, self.hold_none)   # just after the movement
                w = end_padded(t, min(end, len(t)), self.W)
            else:                                   # a letter change that has not settled yet
                a, b = random.sample(self.static, 2)
                w = self._transition(a, b, random.randint(1, self.hold_none))
        else:
            u = random.random()
            if u < 0.35:
                w = self._steady(label)
            else:
                pool = [l for l in self.static if l != label]
                a = random.choice(pool) if pool else label
                chain = random.choice(pool) if random.random() < 0.3 and pool else None
                w = self._transition(a, label, random.randint(self.hold_ok, self.W - 8), chain)
        if w is None or len(w) != self.W:
            return self.sample()
        return self._augment(w), y
