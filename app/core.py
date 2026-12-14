"""The system behind the web app: enrolment, three share servers, and the key box.

  scan -> features -> BioHash (root key, inside the key box) -> 1024-bit code
  code -> Shamir 2-of-3 shares -> one share per server (each server sees random numbers)
  search: each server scores its own shares; the key box combines any two answers,
          fuses iris + fingerprint and lets out only "person ID" or "not enrolled".
  refresh: every stored share changes, the codes inside do not; stolen shares from
           an older period no longer combine with anything.
"""
import sys
import threading
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import biohash as bh  # noqa: E402
import shares as sh  # noqa: E402

BITS = 1024
SHIFT = 15
WEIGHTS = {"iris": 0.75, "finger": 0.25}


class ShareServer:
    """One storage server. Holds one share per bit per person, nothing else."""

    def __init__(self, x: int, name: str):
        self.x = x
        self.name = name
        self.online = True
        self.store = {}  # trait -> (N, k) int64 shares
        self.period = 0
        self.queries = 0

    def score(self, trait: str, probe_bits: np.ndarray) -> np.ndarray:
        if not self.online:
            raise ConnectionError(f"{self.name} is offline")
        self.queries += 1
        return sh.server_score(probe_bits, self.store[trait])


class System:
    def __init__(self, pack: Path):
        d = np.load(pack)
        self.codes, self.masks = d["codes"], d["masks"]
        self.owner, self.names = d["owner"], d["names"]
        self.emb, self.flab, self.fnames = d["emb"], d["flab"], d["fnames"]
        self.classes = d["classes"]
        self.n_enrol = int(d["n_enrol"])
        self.stats = {k: float(d[k]) for k in d.files if k.startswith(("iris_", "finger_"))}
        self.lock = threading.Lock()
        self.servers = [ShareServer(1, "Server A"), ShareServer(2, "Server B"), ShareServer(3, "Server C")]
        self.stolen = None
        self.log = []
        self._enrol()

    # ------------------------------------------------------------------ enrolment
    def _enrol(self):
        t0 = time.perf_counter()
        # Root keys live only here (stand-in for the hardware key box).
        self._key = {"iris": bh.new_key(), "finger": bh.new_key()}
        dim_i = bh.iris_to_signed(self.codes[:1], self.masks[:1]).shape[1]
        self._m = {
            "iris": bh.projection_matrix(self._key["iris"], dim_i, BITS, b"iris-biohash-v1"),
            "finger": bh.projection_matrix(self._key["finger"], self.emb.shape[1], BITS, b"finger-biohash-v1"),
        }
        first = {}
        for j, o in enumerate(self.owner):
            first.setdefault(int(o), j)
        self.enrol_iris = np.array([first[i] for i in range(self.n_enrol)])
        self.enrol_finger = np.array([np.where(self.flab == i + 1)[0][0] for i in range(self.n_enrol)])
        codes = {
            "iris": bh.biohash(bh.iris_to_signed(self.codes[self.enrol_iris], self.masks[self.enrol_iris]), self._m["iris"]),
            "finger": bh.biohash(self.emb[self.enrol_finger], self._m["finger"]),
        }
        self._codes_for_audit = codes  # used only to measure what a thief learns
        for trait, c in codes.items():
            parts = sh.split(c)
            for s in self.servers:
                s.store[trait] = parts[s.x]
        for s in self.servers:
            s.period = 0
        self.period = 0
        self.enrol_seconds = time.perf_counter() - t0
        self._event("enrol", f"{self.n_enrol} people enrolled, shares written to 3 servers")

    def _event(self, kind, text):
        self.log.insert(0, {"t": time.strftime("%H:%M:%S"), "kind": kind, "text": text})
        del self.log[40:]

    # ------------------------------------------------------------------ people / probes
    def person_label(self, i: int) -> str:
        return f"VX-{i + 1:04d}"

    def probes(self):
        enrolled_iris = set(self.enrol_iris.tolist())
        enrolled_finger = set(self.enrol_finger.tolist())
        out = []
        for i in range(len(self.classes)):
            iris_idx = [j for j in np.where(self.owner == i)[0] if j not in enrolled_iris]
            fidx = [j for j in np.where(self.flab == i + 1)[0] if j not in enrolled_finger] if i < self.n_enrol else []
            out.append({
                "person": i,
                "enrolled": i < self.n_enrol,
                "iris": [int(j) for j in iris_idx[:4]],
                "finger": [int(j) for j in fidx[:4]],
            })
        return out

    def iris_image_path(self, j: int) -> Path:
        n = str(self.names[j])  # S1001L01
        return ROOT / "data" / "casia-interval" / n[2:5] / n[5] / f"{n}.jpg"

    def finger_image_path(self, j: int) -> Path:
        return ROOT / "data" / "fvc" / "FVC2004" / "Dbs" / "DB1_A" / str(self.fnames[j])

    # ------------------------------------------------------------------ search
    def _ask_servers(self, trait, probe_bits):
        answers, timeline = [], []
        for s in self.servers:
            t0 = time.perf_counter()
            try:
                a = s.score(trait, probe_bits)
                answers.append((s.x, a, s.period))
                timeline.append({"server": s.name, "ok": True, "ms": round((time.perf_counter() - t0) * 1000, 2)})
            except ConnectionError:
                timeline.append({"server": s.name, "ok": False, "ms": 0})
            if len(answers) == 2:
                break
        if len(answers) < 2:
            raise RuntimeError("fewer than two servers answered: search refused")
        (x, a, pa), (y, b, pb) = answers
        dist = sh.combine_scores(a, x, b, y, BITS)
        invalid = int(np.sum(sh.invalid_share(a, x, b, y, BITS)))
        if invalid:
            raise RuntimeError("servers disagree (mixed periods or a lying server): search aborted, alarm raised")
        return dist, timeline, [x, y]

    def identify(self, iris_j=None, finger_j=None):
        with self.lock:
            t0 = time.perf_counter()
            steps = []
            z = {}
            per_trait = {}
            if iris_j is not None:
                ta = time.perf_counter()
                c, m = self.codes[[iris_j]], self.masks[[iris_j]]
                probe = np.concatenate([bh.biohash(bh.iris_to_signed(c, m, s), self._m["iris"]) for s in range(-SHIFT, SHIFT + 1)])
                steps.append({"step": "iris BioHash at 31 tilts", "ms": round((time.perf_counter() - ta) * 1000, 1)})
                ta = time.perf_counter()
                dist, tl, used = self._ask_servers("iris", probe)
                d = dist.min(axis=0)
                steps.append({"step": "iris shares scored + combined", "ms": round((time.perf_counter() - ta) * 1000, 1), "servers": tl})
                per_trait["iris"] = d
                z["iris"] = (self.stats["iris_imp_mean"] - d) / self.stats["iris_imp_std"] / self.stats["iris_z_thr"]
            if finger_j is not None:
                ta = time.perf_counter()
                probe = bh.biohash(self.emb[[finger_j]], self._m["finger"])
                steps.append({"step": "fingerprint BioHash", "ms": round((time.perf_counter() - ta) * 1000, 1)})
                ta = time.perf_counter()
                dist, tl, used = self._ask_servers("finger", probe)
                d = dist[0]
                steps.append({"step": "fingerprint shares scored + combined", "ms": round((time.perf_counter() - ta) * 1000, 1), "servers": tl})
                per_trait["finger"] = d
                z["finger"] = (self.stats["finger_imp_mean"] - d) / self.stats["finger_imp_std"] / self.stats["finger_z_thr"]
            if not z:
                raise ValueError("no usable trait")
            w = sum(WEIGHTS[t] for t in z)
            fused = sum(WEIGHTS[t] * z[t] for t in z) / w
            order = np.argsort(-fused)[:5]
            best = int(order[0])
            accept = bool(fused[best] >= 1.0)
            total = (time.perf_counter() - t0) * 1000
            cands = [{
                "person": self.person_label(int(i)),
                "score": round(float(fused[i]), 3),
                "iris_d": round(float(per_trait["iris"][i]), 3) if "iris" in per_trait else None,
                "finger_d": round(float(per_trait["finger"][i]), 3) if "finger" in per_trait else None,
            } for i in order]
            result = {
                "decision": self.person_label(best) if accept else "NOT ENROLLED",
                "accepted": accept,
                "confidence": round(float(fused[best]), 3),
                "traits": list(z.keys()),
                "candidates": cands,
                "steps": steps,
                "total_ms": round(total, 1),
                "period": self.period,
                "all": [round(float(v), 3) for v in fused],
                "best_index": best,
            }
            self._event("search", f"search with {' + '.join(z)} -> {result['decision']} ({total:.0f} ms)")
            return result

    # ------------------------------------------------------------------ attacks and refresh
    def steal(self, x: int):
        with self.lock:
            s = self.servers[x - 1]
            self.stolen = {"x": x, "period": s.period, "store": {t: v.copy() for t, v in s.store.items()}}
            shares = s.store["iris"]
            true_bits = self._codes_for_audit["iris"]
            # Best guess a thief can make from one share: its parity, its top bit, whatever.
            guess = (shares % 2).astype(np.uint8)
            agree = float(np.mean(guess == true_bits))
            # Can the thief even tell two people apart? Compare share rows to each other.
            sample = shares[:12, :48]
            self._event("breach", f"{s.name} stolen (period {s.period}); {shares.nbytes // 1024} KB of iris shares")
            return {
                "server": s.name, "period": s.period,
                "people": int(shares.shape[0]), "bytes": int(sum(v.nbytes for v in s.store.values())),
                "sample": sample.tolist(),
                "bit_agreement": round(agree, 4),
                "histogram": np.histogram(shares.ravel(), bins=24, range=(0, sh.P))[0].tolist(),
            }

    def attacker_combine(self, y: int):
        """The thief also steals server y now and tries to combine with the earlier copy."""
        with self.lock:
            if not self.stolen:
                raise ValueError("nothing stolen yet")
            x = self.stolen["x"]
            if y == x:
                raise ValueError("pick a different server")
            sy = self.servers[y - 1]
            a = self.stolen["store"]["iris"]
            b = sy.store["iris"]
            rebuilt = sh.combine(a, x, b, y)
            truth = self._codes_for_audit["iris"]
            agree = float(np.mean(rebuilt == truth))
            # values that are not +-1 mean the pair doesn't decode at all
            inv = pow(y - x, -1, sh.P)
            v = ((y * a - x * b) % sh.P) * inv % sh.P
            valid = float(np.mean((v == 1) | (v == sh.P - 1)))
            same_period = self.stolen["period"] == sy.period
            self._event("breach", f"thief combines {self.servers[x - 1].name} (p{self.stolen['period']}) + {sy.name} (p{sy.period}): "
                                  f"{'codes recovered' if same_period else 'garbage'}")
            return {
                "pair": [self.servers[x - 1].name, sy.name],
                "periods": [self.stolen["period"], sy.period],
                "same_period": same_period,
                "decodable": round(valid, 6),
                "bit_agreement": round(agree, 4),
            }

    def refresh(self):
        with self.lock:
            t0 = time.perf_counter()
            for trait in ("iris", "finger"):
                cur = {s.x: s.store[trait] for s in self.servers}
                new = sh.refresh(cur)
                for s in self.servers:
                    s.store[trait] = new[s.x]
            self.period += 1
            for s in self.servers:
                s.period = self.period
            ms = (time.perf_counter() - t0) * 1000
            self._event("refresh", f"all shares refreshed to period {self.period} in {ms:.1f} ms")
            return {"period": self.period, "ms": round(ms, 2),
                    "sample": self.servers[1].store["iris"][:12, :48].tolist()}

    def set_online(self, x: int, online: bool):
        with self.lock:
            self.servers[x - 1].online = online
            self._event("server", f"{self.servers[x - 1].name} {'back online' if online else 'taken offline'}")

    def status(self):
        return {
            "people": self.n_enrol,
            "period": self.period,
            "bits": BITS,
            "enrol_seconds": round(self.enrol_seconds, 2),
            "servers": [{"x": s.x, "name": s.name, "online": s.online, "period": s.period, "queries": s.queries,
                         "kb": int(sum(v.nbytes for v in s.store.values()) // 1024)} for s in self.servers],
            "stolen": None if not self.stolen else {"server": self.servers[self.stolen["x"] - 1].name, "period": self.stolen["period"]},
            "log": self.log[:14],
        }
