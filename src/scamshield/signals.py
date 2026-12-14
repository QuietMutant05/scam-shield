"""Readable warning signs, used both as model features and as the reasons shown to the user."""
from __future__ import annotations

import re

import numpy as np

from .normalize import normalize

SIGNALS = {
    "has_link": ("contains a link", re.compile(r"urltoken")),
    "asks_to_call": ("asks you to call or text a number", re.compile(r"\b(call|ring|txt|text|send|reply)\b.*\b(phonetoken|shortcodetoken)\b|\b(phonetoken|shortcodetoken)\b")),
    "mentions_money": ("mentions money or a cash prize", re.compile(r"moneytoken|\bcash\b|\bprize\b|\breward\b|\bbonus\b")),
    "claims_you_won": ("says you have won or been selected", re.compile(r"\b(won|win|winner|selected|awarded|congratulations|congrats)\b")),
    "urgency": ("pushes you to act fast", re.compile(r"\b(urgent|now|immediately|today only|expires?|last chance|act fast|limited)\b")),
    "free_offer": ("offers something free", re.compile(r"\bfree\b|\bguaranteed\b|\bno cost\b")),
    "account_threat": ("warns about your account or a payment", re.compile(r"\b(account|kyc|blocked|suspended|verify|otp|bank|upi|card)\b")),
    "opt_out_code": ("uses a marketing opt-out code", re.compile(r"\bstop\b|\bunsubscribe\b|\bopt ?out\b")),
}
NAMES = list(SIGNALS)


def signal_vector(text: str) -> np.ndarray:
    n = normalize(text)
    v = [1.0 if rx.search(n) else 0.0 for _, rx in SIGNALS.values()]
    letters = [c for c in text if c.isalpha()]
    upper = sum(c.isupper() for c in letters) / max(len(letters), 1)
    v.append(float(upper > 0.3))
    return np.array(v)


def reasons(text: str) -> list[str]:
    n = normalize(text)
    out = [desc for desc, rx in SIGNALS.values() if rx.search(n)]
    if normalize(text, placeholders=False) != text.lower().strip() and any(ord(c) > 127 or c == "​" for c in text):
        out.append("uses disguised characters to hide words")
    return out


ALL_SIGNAL_NAMES = NAMES + ["shouting_caps"]
