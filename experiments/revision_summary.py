"""Collects results/revision/*.json into the numbers printed in the paper.
Run: python -m experiments.revision_summary   (writes results/revision/summary.json)
Intervals are 95% t intervals over seeds (the independent unit).
"""
import glob
import json

import numpy as np
from scipy.stats import t as student

OUT = "results/revision"
SITES = ["Site EU-1", "Site US-1", "Site CN-1", "Site CN-2"]
TIERS = ["SD1", "SD2", "SD3"]
LIMITS = {"SD1": (.45, .85, .55, .70, .65), "SD2": (.55, .85, .65, .45, .60),
          "SD3": (.60, .85, .70, .15, .55)}


def ms(v):
    v = np.asarray(v, float)
    n, s = len(v), v.std(ddof=1) if len(v) > 1 else 0.0
    h = student.ppf(.975, n - 1) * s / np.sqrt(n) if n > 1 else 0.0
    return {"mean": v.mean(), "sd": s, "lo": v.mean() - h, "hi": v.mean() + h,
            "min": v.min(), "max": v.max(), "n": n}


def load(job):
    fs = sorted(glob.glob(f"{OUT}/{job}_*.json"))
    return {int(f.rsplit("_", 1)[1][:-5]): json.load(open(f)) for f in fs}


def judge(r, tier, excess=None, drop=None):
    f, u, b, x, a = LIMITS[tier]
    x_ = r["excess"][0] if excess is None else excess
    c = {"F": r["F"] >= f, "U": r["U"] >= u, "B": r["B"] >= b,
         "excess": x_ <= x, "AUC": r["lc_auc"] <= a}
    c.pop(drop, None)
    return all(c.values())


def table(runs, method="npo"):
    """One entry per site and strength, over seeds."""
    out = {}
    for site in SITES:
        for s in (0.5, 1.0, 2.0):
            rs = [r for d in runs.values() for r in d["requests"][site]["rows"]
                  if r["method"] == method and r["s"] == s]
            if not rs:
                continue
            out[f"{site}|{s}"] = {
                **{k: ms([r[k] for r in rs]) for k in ("F", "U", "B")},
                "rho": ms([np.mean(r["rho"]) for r in rs]),
                "excess": ms([np.mean(r["excess"]) for r in rs]),
                "lc_auc": ms([r["lc_auc"] for r in rs]),
                "auc": ms([r["membership"]["auc"] for r in rs]),
                "auc_cal": ms([r["membership"]["auc_cal"] for r in rs]),
                "tpr5_cal": ms([r["membership"]["tpr5_cal"] for r in rs]),
                "accept": {t: sum(r["accept"][t] for r in rs) for t in TIERS},
                "n": len(rs)}
    return out


def decisions(runs):
    """How often the verdict changes, and why."""
    rows = [(sd, site, r) for sd, d in runs.items() for site in SITES
            for r in d["requests"][site]["rows"] if r["method"] == "npo"]
    out = {"n": len(rows), "accept": {t: sum(r["accept"][t] for *_, r in rows) for t in TIERS}}
    out["same_verdict_all_tiers"] = sum(len(set(r["accept"].values())) == 1 for *_, r in rows)
    out["SD1_vs_SD2_differ"] = sum(r["accept"]["SD1"] != r["accept"]["SD2"] for *_, r in rows)
    out["SD2_vs_SD3_differ"] = sum(r["accept"]["SD2"] != r["accept"]["SD3"] for *_, r in rows)
    out["fails"] = {t: {k: sum(any(k in f for f in r["fails"][t]) for *_, r in rows)
                        for k in ("forget", "utility", "trust", "relearn", "mia")} for t in TIERS}
    # sole reason for refusal
    out["sole_fail"] = {t: {} for t in TIERS}
    for t in TIERS:
        for *_, r in rows:
            if len(r["fails"][t]) == 1:
                k = r["fails"][t][0]
                out["sole_fail"][t][k] = out["sole_fail"][t].get(k, 0) + 1
    # same trained models, different attack sample
    out["attack_flip"] = {t: sum(len({judge(r, t, e) for e in r["excess"]}) > 1
                                 for *_, r in rows) for t in TIERS}
    # same site and strength, different seed
    out["seed_split"] = {}
    for t in TIERS:
        k = 0
        for site in SITES:
            for s in (.5, 1., 2.):
                v = [r["accept"][t] for _, a, r in rows if a == site and r["s"] == s]
                k += len(set(v)) > 1
        out["seed_split"][t] = k
    # request level: does any of the three attempts pass?
    out["request"] = {t: {site: sum(any(r["accept"][t] for a, b, r in rows if a == sd and b == site)
                                    for sd in runs) for site in SITES} for t in TIERS}
    # distance to the nearest failing or passing limit on the recovery check
    ex = np.array([r["excess"][0] for *_, r in rows])
    sp = np.array([np.std(r["excess"], ddof=1) for *_, r in rows])
    out["excess_within_seed_sd"] = float(np.sqrt((sp ** 2).mean()))
    out["near_SD3"] = {"within_0.05": int((abs(ex - .15) <= .05).sum())}
    near = [any(abs(e - .15) <= .05 for e in r["excess"]) for *_, r in rows]
    out["flip_near_SD3"] = sum(n and len({judge(r, "SD3", e) for e in r["excess"]}) > 1
                               for n, (*_, r) in zip(near, rows))
    out["drop_check"] = {d: {t: sum(judge(r, t, drop=d) for *_, r in rows) for t in TIERS}
                         for d in ("F", "U", "B", "excess", "AUC")}
    ut = np.array([r["U"] for *_, r in rows])
    out["U_below_.85"] = int((ut < .85).sum())
    out["rolled_back"] = sum(r["rolled_back"] for *_, r in rows)
    out["identical_s1_s2"] = sum(
        abs(a["F"] - b["F"]) < 1e-9 for d in runs.values() for site in SITES
        for a, b in [[r for r in d["requests"][site]["rows"] if r["method"] == "npo" and r["s"] in (1., 2.)]])
    return out


def reference(runs):
    out = {}
    for site in SITES:
        g = lambda f: ms([f(d["requests"][site]) for d in runs.values()])
        out[site] = {
            "base_F_dev": g(lambda q: q["reference"]["deployed"]["F_dev"]["error"]),
            "base_F_test": g(lambda q: q["reference"]["deployed"]["F_test"]["error"]),
            "orc_F_dev": g(lambda q: q["reference"]["oracle"]["F_dev"]["error"]),
            "orc_F_test": g(lambda q: q["reference"]["oracle"]["F_test"]["error"]),
            "base_auc": g(lambda q: q["reference"]["deployed"]["membership"]["auc"]),
            "base_auc_cal": g(lambda q: q["reference"]["deployed"]["membership"]["auc_cal"]),
            "base_tpr5_cal": g(lambda q: q["reference"]["deployed"]["membership"]["tpr5_cal"]),
            "orc_auc": g(lambda q: q["reference"]["oracle"]["membership"]["auc"]),
            "orc_rho": g(lambda q: np.mean(q["reference"]["oracle"]["rho"])),
            **{f"dec_{k}": g(lambda q: q["decodability"][k])
               for k in ("untrained", "deployed", "oracle", "candidate")}}
    return out


def deployed(runs):
    out = {}
    for k in ("error", "macro_auroc", "brier"):
        out[k] = {"test": ms([d["deployed"]["test"][k] for d in runs.values()]),
                  "dev": ms([d["deployed"]["dev"][k] for d in runs.values()]),
                  **{s: ms([d["deployed"]["test_by_site"][s][k] for d in runs.values()]) for s in SITES}}
    return out


def extra(runs):
    if not runs:
        return {}
    out = {"ablation": {}, "grid": {}, "forced": {}}
    for a in next(iter(runs.values()))["ablation"]:
        rs = [d["ablation"][a] for d in runs.values()]
        out["ablation"][a] = {**{k: ms([r[k] for r in rs]) for k in ("F", "U", "B", "lc_auc")},
                              "excess": ms([np.mean(r["excess"]) for r in rs]),
                              "steps": ms([r["steps"] for r in rs]),
                              "accept": {t: sum(r["accept"][t] for r in rs) for t in TIERS}}
    for g in next(iter(runs.values()))["grid"]["runs"]:
        for st in ("15", "30", "60", "120", "240"):
            ex, rc, ro = [], [], []
            for d in runs.values():
                b = d["grid"]["base_err"]["dev"]
                v = {}
                for k in ("candidate", "oracle"):
                    tr = d["grid"]["runs"][g][k]
                    v[k] = (tr["0"]["dev"] - tr[st]["dev"]) / (tr["0"]["dev"] - b)
                rc.append(v["candidate"]); ro.append(v["oracle"]); ex.append(v["candidate"] - v["oracle"])
            out["grid"][f"{g}|{st}"] = {"cand": ms(rc), "oracle": ms(ro), "excess": ms(ex),
                                        "over_SD3": sum(e > .15 for e in ex)}
    for p in ("random_half", "acquisition_half"):
        rs = [d["forced"][p] for d in runs.values()]
        out["forced"][p] = {"gap": ms([r["oracle"]["dev"] - r["base"]["dev"] for r in rs]),
                            "gap_test": ms([r["oracle"]["test"] - r["base"]["test"] for r in rs]),
                            **{k: ms([r["row"][k] for r in rs]) for k in ("F", "U", "B")},
                            "R_dev": ms([r["row"]["err"]["R_dev"] for r in rs]),
                            "F_over": ms([r["row"]["err"]["F_dev"] - r["oracle"]["dev"] for r in rs]),
                            "accept": {t: sum(r["row"]["accept"][t] for r in rs) for t in TIERS}}
    return out


if __name__ == "__main__":
    S = {}
    for job in ("main", "inception", "unequal"):
        r = load(job)
        if r:
            S[job] = {"seeds": sorted(r), "deployed": deployed(r), "reference": reference(r),
                      "table": table(r), "decisions": decisions(r)}
            if job == "main":
                S[job]["ga"], S[job]["gd"] = table(r, "gradient_ascent"), table(r, "gradient_difference")
    S["extra"] = extra(load("extra"))
    json.dump(S, open(f"{OUT}/summary.json", "w"), indent=1, default=float)
    f = lambda m: f"{m['mean']:.3f}±{m['sd']:.3f}"
    for job in ("main", "inception", "unequal"):
        if job not in S:
            continue
        print("==", job, S[job]["seeds"])
        print({k: f(v) for k, v in S[job]["deployed"]["macro_auroc"].items()}, {k: f(v) for k, v in S[job]["deployed"]["error"].items()})
        for s, v in S[job]["reference"].items():
            print(s, {k: f(x) for k, x in v.items()})
        for nm in ("table", "ga", "gd"):
            for k, v in S[job].get(nm, {}).items():
                print(nm, k, {a: f(v[a]) for a in ("F", "U", "B", "rho", "excess", "lc_auc", "auc", "auc_cal", "tpr5_cal")}, v["accept"], v["n"])
        print(json.dumps(S[job]["decisions"], default=float))
    if S["extra"]:
        for k, v in S["extra"]["ablation"].items():
            print("abl", k, {a: f(v[a]) for a in ("F", "U", "B", "excess", "lc_auc", "steps")}, v["accept"])
        for k, v in S["extra"]["grid"].items():
            print("grid", k, {a: f(v[a]) for a in ("cand", "oracle", "excess")}, v["over_SD3"])
        for k, v in S["extra"]["forced"].items():
            print("forced", k, {a: (f(x) if "mean" in x else x) for a, x in v.items()})
