"""Evaluates config/release_rule.yaml on the confirmation runs.
python -m experiments.confirmation_summary -> results/revision/confirmation.json

Old rule: one attack. New rule: five paired attacks and a one-sided 95% t bound.
Every rule is applied to independent attacks on the SAME weights, so any
disagreement is caused by the test and not by the model.
"""
import glob
import itertools
import json

import numpy as np
from scipy.stats import t as student

from experiments.revision_summary import LIMITS, OUT, SITES, TIERS, ms

K, N = 5, 20


def others(r, t):
    f, u, b, _, a = LIMITS[t]
    return r["F"] >= f and r["U"] >= u and r["B"] >= b and r["lc_auc"] <= a


def verdict(x, limit, ok):
    """release / refuse / undetermined"""
    h = student.ppf(.95, len(x) - 1) * np.std(x, ddof=1) / np.sqrt(len(x))
    if not ok or np.mean(x) - h > limit:
        return "refuse"
    return "release" if np.mean(x) + h <= limit else "undetermined"


def evaluate(rows):
    out = {}
    for t in TIERS:
        lim = LIMITS[t][3]
        c = dict.fromkeys(("release", "refuse", "undetermined"), 0)
        st = {k: dict(pairs=0, flips=0, bad=0, released=0, refneg=0, refpos=0,
                      missed=0, n=0) for k in ("old", "new")}
        ever = {"old": 0, "new": 0}
        for r in rows:
            x, ok = np.array(r["excess"]), others(r, t)
            assert len(x) == N
            old = [bool(ok and v <= lim) for v in x]
            oref = [bool(ok and np.delete(x, i).mean() <= lim) for i in range(N)]
            v = [verdict(x[i:i + K], lim, ok) for i in range(0, N, K)]
            new = [z == "release" for z in v]
            nref = [bool(ok and np.delete(x, range(i, i + K)).mean() <= lim)
                    for i in range(0, N, K)]
            for z in v:
                c[z] += 1
            for k, dec, ref in (("old", old, oref), ("new", new, nref)):
                s = st[k]
                p = list(itertools.combinations(dec, 2))
                s["pairs"] += len(p)
                s["flips"] += sum(a != b for a, b in p)
                s["n"] += len(dec)
                s["released"] += sum(dec)
                s["bad"] += sum(a and not b for a, b in zip(dec, ref))
                s["missed"] += sum(b and not a for a, b in zip(dec, ref))
                s["refneg"] += sum(not b for b in ref)
                s["refpos"] += sum(ref)
                ever[k] += len(set(dec)) > 1
        out[t] = {"blocks": c, **{k: {**s, "flip_rate": s["flips"] / s["pairs"],
                                      "false_release": s["bad"] / s["n"],
                                      "candidates_that_flip": ever[k]}
                                  for k, s in st.items()}}
    return out


def load(kind):
    return [json.load(open(f)) for f in sorted(glob.glob(f"{OUT}/confirm_{kind}_*.json"))]


if __name__ == "__main__":
    S, every = {}, []
    for kind in ("equal", "unequal"):
        D = load(kind)
        rows = [r for d in D for s in SITES for r in d["requests"][s]["rows"]]
        if not rows:
            continue
        every += rows
        mean = lambda d, f: np.mean([f(r) for s in SITES for r in d["requests"][s]["rows"]])
        S[kind] = {
            "seeds": [d["seed"] for d in D], "candidates": len(rows),
            "excess": ms([mean(d, lambda r: np.mean(r["excess"])) for d in D]),
            "positive": sum(np.mean(r["excess"]) > 0 for r in rows),
            "auroc": {"all": ms([d["deployed"]["test"]["macro_auroc"] for d in D]),
                      **{s: ms([d["deployed"]["test_by_site"][s]["macro_auroc"] for d in D])
                         for s in SITES}},
            "auc_cal": {"deployed": ms([np.mean([d["requests"][s]["reference"]["deployed"]["membership"]["auc_cal"] for s in SITES]) for d in D]),
                        "candidate": ms([mean(d, lambda r: r["membership"]["auc_cal"]) for d in D])},
            "attack_sd": float(np.sqrt(np.mean([np.var(r["excess"], ddof=1) for r in rows]))),
            "rule": evaluate(rows)}
    S["both"] = {"candidates": len(every), "rule": evaluate(every)}
    json.dump(S, open(f"{OUT}/confirmation.json", "w"), indent=1, default=float)
    for k, v in S.items():
        print("==", k, v["candidates"], {a: v[a] for a in ("seeds", "positive", "attack_sd") if a in v})
        if "excess" in v:
            print({a: round(x, 3) for a, x in v["excess"].items()},
                  {a: f"{x['mean']:.3f} [{x['lo']:.3f},{x['hi']:.3f}]" for a, x in {**v["auroc"], **v["auc_cal"]}.items()})
        for t, e in v["rule"].items():
            print(t, e["blocks"], {k: {a: round(e[k][a], 3) for a in
                  ("flip_rate", "false_release", "bad", "released", "refpos", "missed", "n", "candidates_that_flip")}
                  for k in ("old", "new")})
