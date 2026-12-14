import pickle

import numpy as np
import pytest
from fastapi.testclient import TestClient

from scamshield.model import ScamModel, pick_threshold

SPAM = ["WINNER! You have won a 1000 cash prize. Call 09061701461 now to claim",
        "Free entry in a weekly comp to win cup final tickets. Text WIN to 87121",
        "URGENT! Your mobile number has been awarded a 2000 bonus. Call 09066364589",
        "Congratulations you are selected for a free holiday. Reply YES to 85023",
        "You have won a guaranteed prize. Claim now at www.prize-claim.com"] * 6
HAM = ["Are we still meeting for lunch tomorrow?", "Ok I will call you when I reach home",
       "Can you send me the notes from class", "Happy birthday! Have a great day",
       "I am running late, see you in 10 minutes", "Did you finish the assignment?"] * 6


@pytest.fixture(scope="module")
def model():
    return ScamModel(max_ham_fpr=0.0).fit(SPAM + HAM, np.array([1] * len(SPAM) + [0] * len(HAM)))


def test_pick_threshold_respects_false_alarm_budget():
    y = np.array([0] * 100 + [1] * 10)
    p = np.concatenate([np.linspace(0, 0.6, 100), np.full(10, 0.9)])
    t = pick_threshold(y, p, 0.01)
    assert ((p >= t) & (y == 0)).sum() <= 1


def test_model_separates_and_explains(model):
    out = model.explain("You have WON a free cash prize! Call 09061234567 now")
    assert out["is_scam"] and out["reasons"]
    assert not model.explain("see you at lunch tomorrow")["is_scam"]


def test_disguised_scam_still_caught(model):
    assert model.explain("Y0u h4ve w0n a fr33 c4sh pr1ze! C a l l 09061234567 n0w")["is_scam"]


def test_api(model, tmp_path, monkeypatch):
    path = tmp_path / "m.pkl"
    path.write_bytes(pickle.dumps(model))
    import scamshield.api as api
    monkeypatch.setattr(api, "ARTIFACT", path)
    api.get_model.cache_clear()
    c = TestClient(api.app)
    assert c.get("/health").json()["model_loaded"]
    r = c.post("/check", json={"text": "WINNER! Claim your free prize, call 09061701461"})
    assert r.status_code == 200 and r.json()["is_scam"]
    assert c.post("/check", json={"text": ""}).status_code == 422
    assert "Scam Shield" in c.get("/").text
