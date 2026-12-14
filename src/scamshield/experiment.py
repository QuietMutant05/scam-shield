"""Compare models on clean and disguised scam messages, then save the chosen model."""
from __future__ import annotations

import json
import pickle
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score
from sklearn.model_selection import StratifiedKFold
from sklearn.naive_bayes import MultinomialNB

from .attacks import ATTACKS, attack_all, mixed
from .data import dedupe, load_sms, split
from .model import ScamModel


class NBBaseline:
    """The textbook spam filter: word counts + multinomial naive Bayes, threshold 0.5."""
    threshold = 0.5

    def fit(self, texts, y):
        self.vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
        self.clf = MultinomialNB(alpha=0.1).fit(self.vec.fit_transform([t.lower() for t in texts]), y)
        return self

    def predict_proba(self, texts):
        return self.clf.predict_proba(self.vec.transform([t.lower() for t in texts]))[:, 1]


def augment(texts, y, copies: int = 1, seed: int = 123):
    """Add disguised copies of each training scam (seed differs from the test attacks)."""
    rng = random.Random(seed)
    extra = [mixed(t, rng) for t, lab in zip(texts, y) for _ in range(copies) if lab == 1]
    return list(texts) + extra, np.concatenate([y, np.ones(len(extra), dtype=int)])


def metrics(y, p, t):
    pred = (p >= t).astype(int)
    return {
        "precision": round(precision_score(y, pred, zero_division=0), 4),
        "recall": round(recall_score(y, pred), 4),
        "f1": round(f1_score(y, pred), 4),
        "ham_false_alarm_rate": round(float(((pred == 1) & (y == 0)).sum() / max((y == 0).sum(), 1)), 4),
        "pr_auc": round(average_precision_score(y, p), 4),
    }


def run(cfg: dict, out: Path, artifacts: Path) -> dict:
    t0 = time.time()
    raw = load_sms(cfg.get("data_path", "data/raw/sms.tsv"))
    df = dedupe(raw)
    tr, te = split(df, cfg.get("test_size", 0.2), cfg.get("seed", 42))
    ytr, yte = tr["y"].to_numpy(), te["y"].to_numpy()
    info = {"messages_raw": len(raw), "messages_deduped": len(df), "spam_share": round(df["y"].mean(), 4),
            "train": len(tr), "test": len(te), "test_spam": int(yte.sum())}

    xtr_aug, ytr_aug = augment(tr["text"].tolist(), ytr, cfg.get("aug_copies", 1))
    fpr = cfg.get("max_ham_fpr", 0.005)
    models = {
        "naive_bayes_words": NBBaseline().fit(tr["text"].tolist(), ytr),
        "logreg_raw_text": ScamModel(use_normalizer=False, use_signals=False, max_ham_fpr=fpr).fit(tr["text"].tolist(), ytr),
        "logreg_normalized_signals": ScamModel(max_ham_fpr=fpr).fit(tr["text"].tolist(), ytr),
        "scam_shield_augmented": ScamModel(max_ham_fpr=fpr).fit(xtr_aug, ytr_aug),
    }

    test_sets = {"clean": te["text"].tolist()}
    spam_idx = np.where(yte == 1)[0]
    for name in ATTACKS:
        attacked = attack_all([te["text"][i] for i in spam_idx], name, seed=cfg.get("attack_seed", 7))
        texts = te["text"].tolist()
        for i, a in zip(spam_idx, attacked):
            texts[i] = a
        test_sets[name] = texts

    rows = []
    for mname, m in models.items():
        for sname, texts in test_sets.items():
            r = {"model": mname, "test_set": sname, "threshold": round(m.threshold, 4)}
            r.update(metrics(yte, m.predict_proba(texts), m.threshold))
            rows.append(r)
    res = pd.DataFrame(rows)

    # 5-fold CV of the final recipe on the training split (variance check)
    cv = []
    for k, (a, b) in enumerate(StratifiedKFold(5, shuffle=True, random_state=1).split(tr, ytr)):
        xa, ya = augment(tr["text"][a].tolist(), ytr[a], cfg.get("aug_copies", 1), seed=200 + k)
        m = ScamModel(max_ham_fpr=fpr).fit(xa, ya, calibrate_threshold=False)
        cv.append(f1_score(ytr[b], (m.predict_proba(tr["text"][b].tolist()) >= 0.5).astype(int)))

    out.mkdir(parents=True, exist_ok=True)
    res.to_csv(out / "results.csv", index=False)
    final = models["scam_shield_augmented"]
    summary = {
        "data": info,
        "cv_f1_scam_shield_at_0.5": {"mean": round(float(np.mean(cv)), 4), "std": round(float(np.std(cv)), 4)},
        "results": rows,
        "runtime_seconds": round(time.time() - t0, 1),
    }
    (out / "metrics.json").write_text(json.dumps(summary, indent=2))

    # error analysis: misses and false alarms on the clean test set
    p = final.predict_proba(test_sets["clean"])
    err = te.assign(p=np.round(p, 3))
    err = err[((p >= final.threshold) & (yte == 0)) | ((p < final.threshold) & (yte == 1))]
    err[["label", "p", "text"]].to_csv(out / "errors_clean_test.csv", index=False)

    artifacts.mkdir(parents=True, exist_ok=True)
    final_all = ScamModel(max_ham_fpr=fpr).fit(*augment(df["text"].tolist(), df["y"].to_numpy(), cfg.get("aug_copies", 1)))
    with open(artifacts / "scam_shield.pkl", "wb") as f:
        pickle.dump(final_all, f)
    return summary
