"""Undo the tricks scammers use to slip past keyword filters.

Steps: Unicode NFKC, remove zero-width characters, map look-alike letters
(Cyrillic/Greek) to Latin, decode leetspeak inside words, re-join words that
were spaced or dotted out ("f r e e", "f.r.e.e"), and replace URLs, phone
numbers and money amounts with placeholder tokens so the model learns the
pattern ("asks you to call a number") rather than one specific number.
"""
from __future__ import annotations

import re
import unicodedata

ZERO_WIDTH = dict.fromkeys(map(ord, "​‌‍⁠﻿­"), None)

HOMOGLYPHS = str.maketrans({
    "а": "a", "е": "e", "о": "o", "р": "p", "с": "c", "у": "y", "х": "x", "і": "i", "ј": "j", "ѕ": "s",
    "А": "A", "В": "B", "Е": "E", "К": "K", "М": "M", "Н": "H", "О": "O", "Р": "P", "С": "C", "Т": "T",
    "Х": "X", "α": "a", "ο": "o", "ν": "v", "ι": "i", "Ο": "O", "Ι": "I", "Α": "A", "Β": "B", "Ε": "E",
})

LEET = str.maketrans({"0": "o", "1": "i", "3": "e", "4": "a", "5": "s", "7": "t", "@": "a", "$": "s", "!": "i"})

URL_RE = re.compile(r"(https?://\S+|www\.\S+|\b[\w-]+\.(?:com|net|org|co\.uk|in|ly|info|biz|xyz)\b\S*)", re.I)
PHONE_RE = re.compile(r"(?<!\w)(?:\+?\d[\d\s-]{7,}\d)(?!\w)")
SHORTCODE_RE = re.compile(r"(?<!\w)\d{4,6}(?!\w)")
MONEY_RE = re.compile(r"(?:[£$€₹]|\brs\.?\s?|\binr\s?)\s?\d[\d,]*(?:\.\d+)?|\d[\d,]*(?:\.\d+)?\s?(?:pounds|rupees|dollars)\b", re.I)
SPACED_RE = re.compile(r"\b(?:[A-Za-z][\s.\-_*]){2,}[A-Za-z]\b")
MIXED_TOKEN_RE = re.compile(r"\b(?=\w*[A-Za-z])(?=\w*[0-9@$!])[\w@$!]+\b")


def _unspace(m: re.Match) -> str:
    return re.sub(r"[\s.\-_*]", "", m.group(0))


def _deleet(m: re.Match) -> str:
    tok = m.group(0)
    letters = sum(c.isalpha() for c in tok)
    # Only decode tokens that are mostly letters ("fr33", "c@ll"); leave "2nite", "08452810075", "4u" alone
    if letters >= 2 and letters >= len(tok) / 2:
        return tok.translate(LEET)
    return tok


def normalize(text: str, placeholders: bool = True) -> str:
    t = unicodedata.normalize("NFKC", text).translate(ZERO_WIDTH).translate(HOMOGLYPHS)
    t = SPACED_RE.sub(_unspace, t)
    if placeholders:
        t = URL_RE.sub(" urltoken ", t)
        t = MONEY_RE.sub(" moneytoken ", t)
        t = PHONE_RE.sub(" phonetoken ", t)
        t = SHORTCODE_RE.sub(" shortcodetoken ", t)
    t = MIXED_TOKEN_RE.sub(_deleet, t)
    return re.sub(r"\s+", " ", t).strip().lower()
