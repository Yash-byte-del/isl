#!/usr/bin/env python3
"""
Text layer for the fingerspelling output: letters -> words -> natural sentence.

    raw letters   "EATCAT"
    1. split      "eat cat"          (word-frequency segmentation, offline, pip install wordninja)
    2. fix typos  close-match to a vocabulary (misread letters)
    3. sentence   "The cat is eating."   (free LLM API; falls back to the plain words if offline)

Free LLM options (both have a free tier, no card needed for the key; limits are set by the provider):
    Gemini  : key from https://aistudio.google.com/apikey   -> env GEMINI_API_KEY
    Groq    : key from https://console.groq.com/keys        -> env GROQ_API_KEY
Set the key for the current PowerShell window with:  $env:GEMINI_API_KEY="your-key"

Test without gloves:
    python text_layer.py EATCAT
    python text_layer.py "I LOVE" CATS --llm none
"""

import argparse
import difflib
import json
import os
import re
import sys
import urllib.error
import urllib.request

try:
    import wordninja
    _cost = getattr(wordninja.DEFAULT_LANGUAGE_MODEL, "_wordcost", {})
    # the list is ordered by frequency; keep the 20k most common words as "real" words
    COMMON = set(sorted(_cost, key=_cost.get)[:20000]) | set("ai")
except Exception:  # noqa: BLE001
    wordninja, COMMON = None, set()

GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
DEFAULT_MODELS = {"gemini": "gemini-flash-latest", "groq": "llama-3.3-70b-versatile",
                  "openrouter": "meta-llama/llama-3.3-70b-instruct:free", "cerebras": "llama-3.3-70b",
                  "mistral": "mistral-small-latest", "github": "openai/gpt-4o-mini", "custom": None}
# every provider except Gemini speaks the same "OpenAI chat completions" format
CHAT_URLS = {"groq": GROQ_URL,
             "openrouter": "https://openrouter.ai/api/v1/chat/completions",
             "cerebras": "https://api.cerebras.ai/v1/chat/completions",
             "mistral": "https://api.mistral.ai/v1/chat/completions",
             "github": "https://models.github.ai/inference/chat/completions"}
KEY_ENV = {"gemini": "GEMINI_API_KEY", "groq": "GROQ_API_KEY", "openrouter": "OPENROUTER_API_KEY",
           "cerebras": "CEREBRAS_API_KEY", "mistral": "MISTRAL_API_KEY", "github": "GITHUB_TOKEN",
           "custom": "LLM_API_KEY"}
PROVIDERS = ["auto", "groq", "openrouter", "cerebras", "mistral", "github", "gemini", "custom", "none"]

SYSTEM = (
    "You convert fingerspelled sign-language letters into natural English. "
    "The input is the raw letters from a glove-based recogniser, typed one letter at a time. "
    "The recogniser makes mistakes: it often INSERTS extra letters (especially J, Y and H) between "
    "real letters, repeats letters, drops letters, swaps similar letters, and the spaces between words "
    "are unreliable (a word may be split in two, or two words joined). "
    "Work out the most plausible intended words by removing noise letters and re-splitting the letters, "
    "then write one natural sentence. The signer leaves out grammar words (is, the, a) and tense, so add "
    "only the grammar needed. Do not invent new topics or facts. "
    "Examples: 'JTA PP J WAJTJER' -> words [tap, water], sentence 'Tap water.'; "
    "'EATJ CAT' -> words [eat, cat], sentence 'The cat is eating.'; "
    "'I LOVEY MYJ MOM' -> words [i, love, my, mom], sentence 'I love my mom.' "
    "Parts in [square brackets] are WHOLE SIGNED WORDS recognised reliably (for example [HELLO] or [MY NAME IS]): "
    "keep their meaning and never treat them as noisy letters; everything else is fingerspelled letters. "
    "Indian Sign Language word order: time words first, a NOT or a question word last, ME means I or my. "
    "Letters right after [MY NAME IS] or [NAME] are a person's NAME: spell it exactly as typed (keep Y, J, H) "
    "and capitalise it. "
    "Example: '[HELLO] [MY NAME IS] YASH' -> words [hello, my, name, is, Yash], sentence 'Hello, my name is Yash.' "
    "If the letters are too garbled to understand, return your best guess for the words and keep the sentence short. "
    'Reply ONLY with JSON: {"words": ["corrected", "words"], "sentence": "One natural sentence."}'
)


# ------------------------------------------------------------------ offline word handling
def _close(w, cutoff=0.8):
    cand = difflib.get_close_matches(w, [v for v in COMMON if abs(len(v) - len(w)) <= 1], n=1, cutoff=cutoff)
    return cand[0] if cand else None


_SIGN = re.compile(r"\[([^\]]+)\]")


def segments(raw):
    """'[HELLO] EATCAT [THANK YOU]' -> [('sign','HELLO'), ('letters','EATCAT'), ('sign','THANK YOU')]"""
    out, pos = [], 0
    for m in _SIGN.finditer(raw):
        if raw[pos:m.start()].strip():
            out.append(("letters", raw[pos:m.start()]))
        out.append(("sign", m.group(1).strip()))
        pos = m.end()
    if raw[pos:].strip():
        out.append(("letters", raw[pos:]))
    return out


def split_words(raw):
    """Typed letters -> words. A known word stays; a near-miss is corrected ('helow' -> 'hello');
    a long run-together token is split by word frequency ('eatcat' -> 'eat cat')."""
    out = []
    for tok in re.findall(r"[A-Za-z]+", raw):
        low = tok.lower()
        if not COMMON or len(low) <= 2 or low in COMMON:
            out.append(low)
            continue
        near = _close(low)
        if near:
            out.append(near)
        elif wordninja is not None:
            out += [_close(p) or p if len(p) >= 3 and p not in COMMON else p for p in wordninja.split(low)] or [low]
        else:
            out.append(low)
    return out


_TWO_OK = set("is it in on of to go do me my we he am an as at be by if no so up us or oh hi ok".split())
NOISE = {"j": 4.0, "y": 4.0, "h": 4.0}     # letters a false H/J/Y detection tends to insert


def _wc(w):
    c = _cost.get(w) if wordninja is not None else None
    if c is None or w not in COMMON:
        return None
    if len(w) == 1 and w not in "ai":
        c += 8
    elif len(w) == 2 and w not in _TWO_OK:
        c += 7
    return c


_BY_FIRST = {}
for _w in COMMON:
    _c = _wc(_w)
    if _c is not None and len(_w) <= 14:
        _BY_FIRST.setdefault(_w[0], []).append((_w, _c))


def _skip_cost(t, p, i):
    """Cost of ignoring letter t[p] inside a word that started at i (None = not allowed)."""
    if t[p] in NOISE:
        return NOISE[t[p]]
    if p > i and t[p] == t[p - 1]:
        return 3.0          # a held letter that registered twice
    return None


def decode(raw):
    """Cheapest way to read the letters as words when some letters are junk. Noise letters
    (J/Y/H) and repeated letters may be skipped, also in the middle of a word; any other unexplained
    letter costs a lot. 'JTA PP J WAJTJER' -> (['tap', 'water'], 5). Ignores spaces (unreliable)."""
    if wordninja is None:
        return None, 0
    t = re.sub(r"[^a-z]", "", raw.lower())
    n, INF = len(t), float("inf")
    best, back = [INF] * (n + 1), [None] * (n + 1)
    best[0] = 0.0
    for i in range(n):
        if best[i] == INF:
            continue
        c = t[i]
        d = 3.0 if i > 0 and t[i - 1] == c else NOISE.get(c, 12.0)
        if best[i] + d < best[i + 1]:
            best[i + 1], back[i + 1] = best[i] + d, (i, None)
        for w, wc in _BY_FIRST.get(c, ()):
            p, extra, ok = i, 0.0, True
            for k, ch in enumerate(w):
                while p < n and t[p] != ch:
                    sc = _skip_cost(t, p, i)
                    if sc is None:
                        ok = False
                        break
                    extra += sc
                    p += 1
                if not ok or p >= n:
                    ok = False
                    break
                p += 1
            if ok and best[i] + wc + extra < best[p]:
                best[p], back[p] = best[i] + wc + extra, (i, w)
    if best[n] == INF:
        return None, 0
    out, k, dropped = [], n, 0
    while k > 0:
        i, w = back[k]
        if w:
            out.append(w)
            dropped += len(re.sub(r"[^a-z]", "", t[i:k])) - len(w)
        else:
            dropped += 1
        k = i
    return out[::-1], dropped


def looks_wrong(words):
    return any((len(w) == 1 and w not in "ai") or (COMMON and w not in COMMON) for w in words)


def plain_sentence(words):
    s = " ".join(words).strip()
    return (s[:1].upper() + s[1:] + ".") if s else ""


# ------------------------------------------------------------------------------ LLM call
def _post(url, headers, body, timeout):
    req = urllib.request.Request(url, data=json.dumps(body).encode(), method="POST",
                                 headers={"Content-Type": "application/json", "Accept": "application/json",
                                          "User-Agent": "Mozilla/5.0 (compatible; isl-glove/1.0)", **headers})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def _parse(text):
    text = text.strip()
    m = re.search(r"\{.*\}", text, re.S)
    data = json.loads(m.group(0) if m else text)
    words = [str(w) for w in data.get("words", [])]
    sentence = str(data.get("sentence", "")).strip()
    if not sentence:
        raise ValueError("no sentence in reply")
    return words, sentence


class TextLayer:
    def __init__(self, provider="auto", model=None, key=None, timeout=10.0, url=None):
        if provider == "auto":                           # the first provider whose key is set
            provider = next((p for p in ("groq", "cerebras", "openrouter", "mistral", "gemini")   # github only if asked for
                             if os.environ.get(KEY_ENV[p])), "groq" if key else "none")
        self.provider, self.timeout = provider, timeout
        self.model = model or DEFAULT_MODELS.get(provider)
        self.url = url or os.environ.get("LLM_URL") or CHAT_URLS.get(provider)
        env = KEY_ENV.get(provider)
        self.key = key or (os.environ.get(env) if env else None)
        if provider != "none" and not self.key:
            print(f"  (no {env} set: sentences will be plain words only)")
            self.provider = "none"
        elif provider == "custom" and not (self.url and self.model):
            print("  (--llm custom needs --llm-url and --llm-model: sentences will be plain words only)")
            self.provider = "none"
        self.last_error = ""

    def _llm(self, raw, words):
        user = f"Typed letters: {raw}\nOffline word guess: {' '.join(words)}"
        if self.provider == "gemini":
            out = _post(GEMINI_URL.format(model=self.model), {"x-goog-api-key": self.key},
                        {"systemInstruction": {"parts": [{"text": SYSTEM}]},
                         "contents": [{"parts": [{"text": user}]}],
                         "generationConfig": {"temperature": 0.2, "responseMimeType": "application/json"}},
                        self.timeout)
            return _parse(out["candidates"][0]["content"]["parts"][0]["text"])
        Groq = None
        if self.provider == "groq":
            try:
                from groq import Groq
            except ImportError:
                Groq = None
        if Groq is not None:
            r = Groq(api_key=self.key, timeout=self.timeout).chat.completions.create(
                model=self.model, temperature=0.2, response_format={"type": "json_object"},
                messages=[{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}])
            return _parse(r.choices[0].message.content)
        body = {"model": self.model, "temperature": 0.2,
                "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]}
        head = {"Authorization": f"Bearer {self.key}"}
        try:
            out = _post(self.url, head, {**body, "response_format": {"type": "json_object"}}, self.timeout)
        except urllib.error.HTTPError as e:
            if e.code not in (400, 422):               # some free models reject response_format: retry without it
                raise
            out = _post(self.url, head, body, self.timeout)
        return _parse(out["choices"][0]["message"]["content"])

    def process(self, raw):
        """raw: the typed text (letters, spaces where you paused). Returns a dict."""
        raw = raw.strip()
        words, after_name = [], False
        for kind, text in segments(raw):
            if kind == "sign":                                   # a whole word sign: trusted as it is
                words += text.lower().split()
                after_name = text.upper().split()[-1:] in (["NAME"], ["IS"]) and "NAME" in text.upper()
                continue
            if after_name:                                       # a name: keep every letter
                words.append(re.sub(r"[^A-Za-z]", "", text).capitalize())
                after_name = False
                continue
            w = split_words(text)
            cleaned, dropped = decode(text)
            if cleaned and dropped and not looks_wrong(cleaned):   # junk letters were removed to get real words
                w = cleaned
            words += w
        res = {"raw": raw, "words": words, "sentence": plain_sentence(words), "source": "offline"}
        if self.provider == "none" or not words:
            return res
        try:
            w, s = self._llm(raw, words)
            res.update(words=w or words, sentence=s, source=self.provider)
        except Exception as e:  # noqa: BLE001  (any failure falls back to the offline words)
            detail = ""
            if isinstance(e, urllib.error.HTTPError):
                raw_body = ""
                try:
                    raw_body = e.read().decode(errors="ignore")
                    body = json.loads(raw_body)
                    detail = " - " + str(body.get("error", {}).get("message", body))[:300]
                except Exception:  # noqa: BLE001
                    detail = " - " + re.sub(r"\s+", " ", raw_body)[:200]
            self.last_error = f"{type(e).__name__}: {e}{detail}"
            res["source"] = f"offline (LLM failed: {self.last_error[:400]})"
        return res


def speak(text):
    """Optional: read the sentence aloud (pip install pyttsx3). Silent if unavailable."""
    try:
        import pyttsx3
        eng = pyttsx3.init()
        eng.say(text)
        eng.runAndWait()
    except Exception:  # noqa: BLE001
        pass


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Test the letters -> sentence layer without gloves")
    ap.add_argument("text", nargs="+", help="typed letters, e.g. EATCAT or 'EAT CAT'")
    ap.add_argument("--llm", default="auto", choices=PROVIDERS)
    ap.add_argument("--llm-model")
    ap.add_argument("--llm-url", help="chat-completions URL for --llm custom")
    a = ap.parse_args()
    layer = TextLayer(a.llm, a.llm_model, url=a.llm_url)
    r = layer.process(" ".join(a.text))
    print(f"raw:      {r['raw']}\nwords:    {' '.join(r['words'])}\nsentence: {r['sentence']}\nsource:   {r['source']}")
    if len(sys.argv) < 2:
        sys.exit(1)
