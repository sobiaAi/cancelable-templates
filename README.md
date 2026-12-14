# Cancelable Biometric Templates for Accident Victim Identification

Fingerprint + iris, with protected templates.

An unconscious accident victim can't give a name, a card or a PIN, so they have to be identified from their body: fingerprint and iris. That needs a database of everyone's biometrics, and a leaked fingerprint can't be changed like a password.

This system identifies a person from a fingerprint and/or iris image while storing nothing a thief can use:

1. **Keyed BioHash.** Each trait becomes a 1024-bit code under a secret root key that stays inside the key box. The code can't be turned back into an image.
2. **Shamir 2-of-3 shares.** Each code is split across three servers. A single server holds uniformly random numbers. Any two servers can score a search, and the key box combines their answers into the exact distance.
3. **Share refresh.** One click changes every stored number in about 20 ms. Search results stay identical, nobody is rescanned, and stolen shares from an older period no longer combine with anything.
4. **Fusion.** Iris and fingerprint scores are fused, so an injured hand or eye doesn't stop identification.

## The web app

![Breach drill](docs/breach-drill.jpg)

- **Identify:** pick a scan of an enrolled person or of someone never enrolled, mark a trait as damaged, and watch the search run through the three servers to a decision: an ID or "not enrolled".
- **Breach drill:** steal a server and see random numbers, refresh every share, then break into a second server and see that the two copies don't combine.
- **System:** take servers offline (two of three still work, one alone is refused), read the key box's event log, and see the measured accuracy.

Every number on screen comes from the real computation, not an animation script.

## Measured results

| Template | EER | FNMR @ FMR 0.01% | Rank-1 |
|---|---|---|---|
| Iris, unprotected (open-iris) | ≈0% | 0% | 100% |
| Iris, BioHash 1024 on shares | 0.18% | 0.42% | 99.96% |
| Fingerprint, unprotected (DeepPrint) | 4.3% | 61% | 95.4% |

CASIA-Iris-Interval (2,614 images, 394 eyes) and FVC2004 DB1_A (800 prints). Scores on shares equal plain BioHash scores exactly. A stolen share matches the true code bits 50.0% of the time, which is a coin toss.

## Run it

Datasets and extracted templates are **not** in this repository: they are biometric data, and CASIA's licence forbids redistribution.

```bash
pip install -r requirements.txt
# 1. extract iris codes    -> cache/interval/templates/   (src/iris_extract.py, open-iris)
# 2. extract finger embeddings -> cache/finger/fvc2004_db1a_v1/ (src/finger_embed.py, DeepPrint)
python app/precompute.py      # builds app/cache/demo.npz
python app/app.py             # http://127.0.0.1:5000
```

## Layout

| Path | What |
|---|---|
| `app/` | Flask web app: `core.py` (servers, key box, fusion), `app.py` (routes), UI in `templates/` and `static/` |
| `src/biohash.py` | keyed BioHash (SHAKE-256 key expansion, sign random projection) |
| `src/shares.py` | Shamir 2-of-3 shares, scoring on shares, refresh, invalid-answer detection |
| `src/iris_*.py`, `src/finger_*.py` | feature extraction and evaluation |
| `tests/` | unit tests |
| `experiments/` | attack simulations (linking, multi-server theft) |

## Status

Rough build for the mid-year review. Next semester: separate share-server processes over HTTPS, a hardware-backed key box, NFIQ 2 / iris-mask quality weights for fusion, damaged-probe tests and an inversion attack test.

Final-year project, Department of CSE, MJCET (Osmania University).
