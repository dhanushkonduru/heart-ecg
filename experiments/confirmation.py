"""Confirmation study: new seeds, stricter patient separation and the
repeated-attack release rule fixed in config/release_rule.yaml.

Patient separation: PTB-XL by patient identifier; Chapman-Shaoxing and Ningbo
hold one recording per patient (45,152 recordings of 45,152 patients), so a
split by recording is a split by patient; Georgia publishes no identifier, so
its test recordings are whole sex and age bands, and development recordings of
the same sex within two years of a test band are dropped.

    python -m experiments.confirmation equal 5
    python -m experiments.confirmation unequal 5
"""
import json
import os
import re
import sys
import time

import numpy as np
import torch

import experiments.revision as R
from experiments.revision import SITES, N_TEST, PER_SITE

N_ATTACK, BAND, GAP = 20, 5, 2
SAVE = "checkpoints/confirmation"


def demographics(pop):
    """Georgia: entity -> (sex, age) from the record headers."""
    from pathlib import Path
    heads = {p.stem: p for p in Path("data/challenge2021/georgia").rglob("*.hea")}
    out = {}
    for e in pop.sites["Site US-1"]:
        t = heads[pop.ad.stem_of[int(e)]].read_text()
        a = re.search(r"# *Age: *(\d+)", t)
        s = re.search(r"# *Sex: *(Male|Female)", t)
        if a and s and int(a[1]) > 0:
            out[int(e)] = (s[1], int(a[1]))
    return out


def georgia_split(pop, demo, seed, n_dev):
    rng = np.random.default_rng([seed, 1])
    ids = np.array(sorted(demo))
    sex = np.array([demo[e][0] for e in ids])
    age = np.array([demo[e][1] for e in ids])
    test = np.zeros(len(ids), bool)
    near = np.zeros(len(ids), bool)
    bands = [(s, b) for s in ("Female", "Male") for b in range(0, 110, BAND)]
    for k in rng.permutation(len(bands)):
        if test.sum() >= N_TEST:
            break
        s, b = bands[k]
        test |= (sex == s) & (age >= b) & (age < b + BAND)
        near |= (sex == s) & (age >= b - GAP) & (age < b + BAND + GAP)
    pool = ids[~near & ~test]
    if len(pool) < n_dev:
        raise SystemExit(f"Georgia pool too small: {len(pool)}")
    dev = np.sort(rng.permutation(pool)[:n_dev])
    tst = np.sort(rng.permutation(ids[test])[:N_TEST])
    for s in ("Female", "Male"):                         # verify the separation
        a = np.array([demo[e][1] for e in dev if demo[e][0] == s])
        b = np.array([demo[e][1] for e in tst if demo[e][0] == s])
        if len(a) and len(b):
            assert np.abs(a[:, None] - b[None]).min() > GAP
    return dev, tst


class Request(R.Request):
    """Same request; twenty paired attacks per model, scored on F only."""

    def attacks(self, model):
        ev, out = {"dev": self.F}, []
        start = self.ad.probe(model, self.F)["error"]
        for s in range(100, 100 + N_ATTACK):
            aw = self.pop.w.for_entities(R.sample_ids(self.fids, 200, s))
            out.append({0: {"dev": start, "test": float("nan")},
                        60: attack(model, self.ad, aw, self.F, s)})
        return out


def attack(model, ad, aw, F, seed):
    """R.relearn without the repeated scoring at step 0."""
    probe, calls = ad.probe, []

    def once(m, w):
        calls.append(1)
        return {"error": 0.0} if len(calls) == 1 else probe(m, w)
    ad.probe = once
    try:
        t = R.relearn(model, ad, aw, {"dev": F}, seed=seed)
    finally:
        ad.probe = probe
    return t[60]


def main(argv):
    kind, seed = argv[0], int(argv[1])
    path = f"{R.OUT}/confirm_{kind}_{seed}.json"
    if os.path.exists(path):
        print("exists", path)
        return
    sizes = {"equal": None, "unequal": [2400, 600, 1200, 900]}[kind]
    R.install_fast_paths()
    t0, pop = time.time(), R.Pop()
    demo = demographics(pop)
    split = pop.split(seed, sizes)
    split["Site US-1"] = georgia_split(
        pop, demo, seed, PER_SITE - N_TEST if sizes is None else sizes[1])
    assert all(len(split[s][1]) >= N_TEST for s in SITES)
    base, perf = R.deployed(pop, seed, split)
    os.makedirs(SAVE, exist_ok=True)
    torch.save(base.state_dict(), f"{SAVE}/{kind}_{seed}_deployed.pt")
    out = {"seed": seed, "kind": kind, "sizes": sizes, "deployed": perf,
           "test_ids": {s: split[s][1].tolist() for s in SITES}, "requests": {}}
    for site in SITES:
        fd, ft = split[site]
        rd = np.concatenate([split[s][0] for s in SITES if s != site])
        rt = np.concatenate([split[s][1] for s in SITES if s != site])
        q = Request(pop, seed, base, split, fd, ft, rd, rt)
        torch.save(q.oracle.state_dict(), f"{SAVE}/{kind}_{seed}_{site[5:]}_oracle.pt")
        rows = []
        for s in (0.5, 1.0, 2.0):
            row, model = q.candidate("npo", s)
            row.pop("relearn")
            rows.append(row)
        torch.save(model.state_dict(), f"{SAVE}/{kind}_{seed}_{site[5:]}_bp2.pt")
        ref = q.reference()
        ref["oracle"].pop("relearn")
        out["requests"][site] = {"reference": ref, "rows": rows}
        print(seed, kind, site, round(time.time() - t0), [
            (r["s"], round(r["F"], 2), round(r["U"], 2),
             round(np.mean(r["excess"]), 3), round(np.std(r["excess"]), 3))
            for r in rows], flush=True)
    out["wall_seconds"] = time.time() - t0
    json.dump(out, open(path, "w"), indent=1, default=float)
    print("written", path, round(out["wall_seconds"]), "s", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
