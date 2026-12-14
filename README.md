# Cancelable Biometric Templates for Accident Victim Identification

Final-year project, Dept. of CSE, MJCET (Osmania University).

If someone is brought in unconscious after an accident, they can't say who they are, so the only way to identify them is from their body (fingerprint, iris). But that means keeping a database of everyone's biometrics, and if that database leaks you can't just reset a fingerprint like a password.

This project tries to fix that. The database never stores the actual fingerprint or iris data:

- Each fingerprint/iris is turned into a 1024-bit BioHash code using a secret key.
- Each code is split into 3 Shamir shares (2-of-3) and stored on 3 different servers. One server on its own only has random-looking numbers.
- To search, 2 servers score their shares and the results are combined to get the exact match score.
- If a server is stolen, the shares can be refreshed. Every stored number changes, search still gives the same results, nobody needs to be rescanned, and the stolen copy no longer works with the new shares.
- Iris and fingerprint scores are combined, so if one of them is injured the other can still be used.

## Results so far

| | EER | FNMR at FMR 0.01% | Rank-1 |
|---|---|---|---|
| Iris, unprotected (open-iris) | ~0% | 0% | 100% |
| Iris, BioHash 1024 on shares | 0.18% | 0.42% | 99.96% |
| Fingerprint, unprotected (DeepPrint) | 4.3% | 61% | 95.4% |

Iris: CASIA-Iris-Interval (2,614 images). Fingerprint: FVC2004 DB1_A (800 prints). Scores computed on the shares are exactly the same as plain BioHash scores. Guessing code bits from one stolen server is right about 50% of the time, i.e. no better than chance. The fingerprint side is still weak and needs work.

## Demo app

A Flask web app with three pages:
- **Identify**: pick a test scan (someone enrolled or not enrolled), optionally switch off the eye or fingerprint, and search.
- **Hack test**: steal a server, refresh the shares, then try combining the stolen copy with a second server.
- **Servers**: turn servers on/off (search works with any 2 of 3) and see the log and accuracy table.

## Running it

The datasets and extracted templates are not included (biometric data, and the CASIA licence doesn't allow sharing it).

```
pip install -r requirements.txt
python src/iris_extract.py      # iris codes -> cache/interval/templates/
python src/finger_embed.py      # fingerprint embeddings -> cache/finger/
python app/precompute.py        # builds app/cache/demo.npz
python app/app.py               # open http://127.0.0.1:5000
```

## Files

- `app/` – web app (`core.py` has the servers, matching and fusion; `app.py` has the routes)
- `src/biohash.py` – BioHash
- `src/shares.py` – Shamir shares, matching on shares, refresh
- `src/iris_*.py`, `src/finger_*.py` – feature extraction and evaluation
- `tests/` – unit tests
- `experiments/` – attack simulations

## To do

- Run the three servers as separate services over HTTPS
- Proper key storage (SoftHSM)
- Quality-based weighting for fusion (NFIQ 2, iris mask)
- Tests with damaged scans and an inversion attack test
