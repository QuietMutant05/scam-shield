"""Obfuscations that real scam texts use to dodge filters.

Applied only to spam messages in the test set, to measure how much recall a
model loses when the scammer disguises the words.
"""
from __future__ import annotations

import random

TRIGGER_WORDS = ["free", "win", "winner", "won", "prize", "claim", "cash", "urgent", "call", "txt", "text",
                 "offer", "reward", "award", "guaranteed", "selected", "mobile", "stop", "reply", "now"]

LEET_MAP = {"a": "4", "e": "3", "i": "1", "o": "0", "s": "5", "t": "7"}
GLYPH_MAP = {"a": "а", "e": "е", "o": "о", "p": "р", "c": "с", "x": "х", "i": "і", "y": "у"}


def _words(text: str):
    return text.split(" ")


def _apply(text: str, fn, rng: random.Random, p: float) -> str:
    out = []
    for w in _words(text):
        core = w.lower().strip(".,!?:;")
        if core in TRIGGER_WORDS or (len(core) > 3 and rng.random() < p):
            w = fn(w, rng)
        out.append(w)
    return " ".join(out)


def leet(text: str, rng: random.Random, p: float = 0.3) -> str:
    return _apply(text, lambda w, r: "".join(LEET_MAP.get(c.lower(), c) if r.random() < 0.7 else c for c in w), rng, p)


def homoglyph(text: str, rng: random.Random, p: float = 0.3) -> str:
    return _apply(text, lambda w, r: "".join(GLYPH_MAP.get(c, c) if r.random() < 0.7 else c for c in w), rng, p)


def spacing(text: str, rng: random.Random, p: float = 0.15) -> str:
    return _apply(text, lambda w, r: r.choice([" ", ".", "-"]).join(w), rng, p)


def zero_width(text: str, rng: random.Random, p: float = 0.3) -> str:
    return _apply(text, lambda w, r: "​".join(w), rng, p)


def mixed(text: str, rng: random.Random) -> str:
    for fn in rng.sample([leet, homoglyph, spacing, zero_width], k=2):
        text = fn(text, rng)
    return text


ATTACKS = {"leetspeak": leet, "homoglyphs": homoglyph, "spaced_out": spacing, "zero_width": zero_width, "mixed": mixed}


def attack_all(texts, name: str, seed: int = 0):
    rng = random.Random(seed)
    fn = ATTACKS[name]
    return [fn(t, rng) for t in texts]
