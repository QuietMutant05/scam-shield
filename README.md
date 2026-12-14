# Scam Shield

**A spam and scam text detector that keeps working when scammers disguise their words, and tells you *why* a message looks dangerous.**

Most spam filters learn the words scammers use ("free", "prize", "claim"). Scammers know this, so they write `fr33`, `F R E E`, use look-alike Cyrillic letters, or hide invisible characters inside words. Scam Shield normalizes those tricks away before classifying, is trained on disguised examples, and answers in plain language: *"contains a link, says you have won, pushes you to act fast"*.

```
$ curl -X POST localhost:8003/check -H 'Content-Type: application/json' \
    -d '{"text": "Congratulations! You won Rs 25,000 in the lucky draw. Claim now: bit.ly/xyz"}'
{"is_scam": true, "scam_probability": 0.9998,
 "reasons": ["contains a link", "mentions money or a cash prize",
             "says you have won or been selected", "pushes you to act fast"], ...}
```

A small web page at `http://localhost:8003/` lets anyone paste a message and check it.

## Results

Data: the **SMS Spam Collection** (Almeida & Gómez Hidalgo, 2011), 5,574 real SMS messages. After removing 415 exact duplicates (mostly repeated spam blasts that would otherwise leak between train and test), 5,159 remain, 12.4% spam. Stratified 80/20 split: 4,127 train, 1,032 test (128 spam, 904 genuine).

The alert threshold is chosen from out-of-fold predictions so that **at most 0.5% of genuine messages get flagged**. Losing a real message is worse than letting one spam through.

**Clean test set**

| Model | Precision | Recall | F1 | Genuine messages wrongly flagged |
|---|---|---|---|---|
| Naive Bayes on words (textbook baseline) | 0.975 | 0.898 | 0.935 | 0.33% |
| Logistic regression, raw text | 0.969 | 0.969 | 0.969 | 0.44% |
| + normalizer + warning-sign features | 1.000 | 0.938 | 0.968 | 0% |
| **Scam Shield** (+ trained on disguised scams) | **1.000** | **0.961** | **0.980** | **0%** |

**Recall when the test scams are disguised** (genuine messages left unchanged)

| Model | Clean | Leetspeak | Look-alike letters | Spaced out | Invisible characters | Two tricks mixed |
|---|---|---|---|---|---|---|
| Naive Bayes on words | 0.898 | 0.844 | 0.852 | 0.859 | 0.820 | 0.805 |
| Logistic regression, raw text | 0.969 | 0.953 | 0.930 | 0.891 | 0.859 | 0.891 |
| **Scam Shield** | **0.961** | **0.961** | **0.961** | **0.953** | **0.961** | **0.961** |

The raw-text models lose up to 11 points of recall under disguise; Scam Shield loses at most one. 5-fold cross-validation on the training split gives F1 0.941 ± 0.029 at a 0.5 threshold, so the test numbers are in a normal range for this data. With only 128 test scams, one message is worth 0.8 points of recall, so small differences between rows are not meaningful.

All numbers come from `results/metrics.json` and `results/results.csv`, written by `make train` (about 40 seconds on a laptop CPU). Misclassified test messages are in `results/errors_clean_test.csv`.

## How it works

1. **Normalize** (`normalize.py`): Unicode NFKC, strip zero-width characters, map Cyrillic/Greek look-alikes to Latin, decode leetspeak only inside mostly-letter words (so `2nite` and phone numbers survive), re-join spaced or dotted letters, and replace links, phone numbers, short codes and money amounts with placeholder tokens.
2. **Features**: word 1–2 grams and character 2–5 grams of the normalized text, plus nine readable warning signs (`signals.py`) such as "contains a link" or "pushes you to act fast".
3. **Model**: class-balanced logistic regression. Simple on purpose: it trains in seconds, runs on a phone-class CPU, and every decision can be traced to words and signals.
4. **Adversarial training** (`attacks.py`): every training scam gets one disguised copy using two random tricks. The test attacks use a different random seed.
5. **Threshold**: chosen on 5-fold out-of-fold predictions to respect the 0.5% false-alarm budget.

## Limitations (read before using this for real)

- **The data is from 2011 UK SMS.** It has no UPI, KYC or OTP messages. In a quick check, a genuine "Your OTP is 482910, do not share it" message was flagged, because short codes and account words only appear in spam in this data. A real deployment needs recent, local labelled messages, including genuine bank and delivery notifications.
- The attacks are synthetic. Real scammers also use new wording, images and links in other languages.
- Reasons come from fixed patterns; the "top words" come from the model's weights. Both are explanations of the score, not proof.

## Project layout

| Path | What it gives you |
|---|---|
| `src/scamshield/normalize.py` | Undoes disguises and adds placeholder tokens |
| `src/scamshield/attacks.py` | The five disguise attacks used for training and testing |
| `src/scamshield/signals.py` | Warning-sign features and plain-language reasons |
| `src/scamshield/model.py` | The classifier, threshold choice and explanations |
| `src/scamshield/experiment.py` | Baselines, attack evaluation, cross-validation, saving the model |
| `src/scamshield/api.py` | FastAPI service and the web page |
| `results/` | Metrics, per-attack results and error list |
| `tests/` | 9 tests: normalizer, attacks, threshold, model, API |

## Run it

```bash
make install     # Python 3.10+
make train       # downloads the dataset, writes results/ and artifacts/
make serve       # http://localhost:8003
make test
```

## Ideas for next steps

- Collect recent Indian SMS (bank, UPI, delivery, OTP and scam) and retrain; measure the drop from 2011 data to today first.
- Hindi and Hinglish support with a small multilingual model, distilled to stay fast.
- Link checking: expand short links and score the destination domain.
- An Android share-sheet app that checks a message without sending it to a server.

## License

MIT
