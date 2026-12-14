"""The Scam Shield classifier.

Logistic regression over three views of the message:
  * word 1-2 grams of the normalized text (what the message says)
  * character 2-5 grams of the normalized text (robust to typos and new spellings)
  * the readable warning-sign flags from signals.py
The decision threshold is set from out-of-fold predictions so that at most
`max_ham_fpr` of genuine messages would be flagged.
"""
from __future__ import annotations

import warnings

from dataclasses import dataclass, field

import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

from .normalize import normalize
from .signals import ALL_SIGNAL_NAMES, reasons, signal_vector

# scikit-learn 1.10 renamed C to alpha=1/C; keep C so older versions still work
warnings.filterwarnings("ignore", message="'C' was deprecated", category=FutureWarning)


def pick_threshold(y: np.ndarray, p: np.ndarray, max_ham_fpr: float) -> float:
    ham = np.sort(p[y == 0])[::-1]
    k = int(np.floor(max_ham_fpr * len(ham)))
    t = ham[k] if k < len(ham) else 0.0
    return float(min(max(t + 1e-6, 0.05), 0.95))


@dataclass
class ScamModel:
    use_normalizer: bool = True
    use_signals: bool = True
    use_chars: bool = True
    C: float = 10.0
    max_ham_fpr: float = 0.005
    threshold: float = 0.5
    word_vec: TfidfVectorizer = field(default=None, repr=False)
    char_vec: TfidfVectorizer = field(default=None, repr=False)
    clf: LogisticRegression = field(default=None, repr=False)

    def _prep(self, texts):
        return [normalize(t) if self.use_normalizer else t.lower() for t in texts]

    def _x(self, texts, fit=False):
        prepped = self._prep(texts)
        if fit:
            self.word_vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, token_pattern=r"(?u)\b\w+\b")
            self.char_vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=3, sublinear_tf=True, max_features=60000)
            parts = [self.word_vec.fit_transform(prepped)]
            if self.use_chars:
                parts.append(self.char_vec.fit_transform(prepped))
        else:
            parts = [self.word_vec.transform(prepped)]
            if self.use_chars:
                parts.append(self.char_vec.transform(prepped))
        if self.use_signals:
            parts.append(sparse.csr_matrix(np.vstack([signal_vector(t) for t in texts])))
        return sparse.hstack(parts).tocsr()

    def _new_clf(self):
        return LogisticRegression(C=self.C, max_iter=3000, class_weight="balanced")

    def fit(self, texts, y, calibrate_threshold: bool = True, seed: int = 0):
        texts, y = list(texts), np.asarray(y)
        if calibrate_threshold:
            oof = np.zeros(len(y))
            for tr, va in StratifiedKFold(5, shuffle=True, random_state=seed).split(texts, y):
                m = ScamModel(self.use_normalizer, self.use_signals, self.use_chars, self.C)
                m.fit([texts[i] for i in tr], y[tr], calibrate_threshold=False)
                oof[va] = m.predict_proba([texts[i] for i in va])
            self.threshold = pick_threshold(y, oof, self.max_ham_fpr)
        self.clf = self._new_clf().fit(self._x(texts, fit=True), y)
        return self

    def predict_proba(self, texts) -> np.ndarray:
        return self.clf.predict_proba(self._x(list(texts)))[:, 1]

    def predict(self, texts) -> np.ndarray:
        return (self.predict_proba(texts) >= self.threshold).astype(int)

    def explain(self, text: str, k: int = 5) -> dict:
        p = float(self.predict_proba([text])[0])
        x = self._x([text]).tocsr()
        coef = self.clf.coef_[0]
        nw = len(self.word_vec.vocabulary_)
        words = self.word_vec.get_feature_names_out()
        contrib = [(words[j], float(v * coef[j])) for j, v in zip(x.indices, x.data) if j < nw]
        contrib.sort(key=lambda t: -t[1])
        return {
            "is_scam": p >= self.threshold,
            "scam_probability": round(p, 4),
            "threshold": round(self.threshold, 4),
            "reasons": reasons(text) if p >= self.threshold else [],
            "top_words": [w for w, c in contrib[:k] if c > 0],
        }


SIGNAL_FEATURES = ALL_SIGNAL_NAMES
