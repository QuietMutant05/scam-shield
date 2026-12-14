import random

from scamshield.attacks import ATTACKS, attack_all
from scamshield.normalize import normalize


def test_undoes_common_disguises():
    assert normalize("F R E E entry") == "free entry"
    assert normalize("f.r.e.e cash") == "free cash"
    assert "free" in normalize("fr33 c4sh")
    assert normalize("w​i​n") == "win"
    assert normalize("рrizе") == "prize"  # Cyrillic р and е


def test_placeholders():
    n = normalize("Call 09061701461 or visit www.win-now.com to claim £1000")
    assert "phonetoken" in n and "urltoken" in n and "moneytoken" in n
    assert "shortcodetoken" in normalize("Text WIN to 87121")


def test_leaves_normal_words_alone():
    assert normalize("see u 2nite at 7") == "see u 2nite at 7"


def test_attacks_change_text_and_are_reversible():
    msg = "URGENT you have won a free prize call now"
    for name in ATTACKS:
        out = attack_all([msg], name, seed=1)[0]
        assert out != msg
        assert "free" in normalize(out) and "prize" in normalize(out)


def test_attacks_deterministic():
    msgs = ["Win a free prize now"] * 3
    assert attack_all(msgs, "mixed", seed=3) == attack_all(msgs, "mixed", seed=3)
    assert random.Random(0)  # sanity
