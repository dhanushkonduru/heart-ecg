"""Cost of one whole withdrawal, stage by stage (Site US-1, BP, tier SD3).

Uses the published code path and the published 6,000-recording population.
Run with nothing else on the machine: python -m experiments.revision_timing 3
"""
import json
import os
import sys
import time

import numpy as np

from adapters.ecg import ECGAdapter
from gate import evaluate
from models.train import train
from unlearn.methods import unlearn
from verify import attacks as VA
from verify.metrics import VerificationReport
from verify.separability import measure


def timed(store, key, fn):
    t = time.perf_counter()
    r = fn()
    store.setdefault(key, []).append(time.perf_counter() - t)
    return r


def once(seed):
    T, ad = {}, ECGAdapter("config/challenge2021.yaml")
    w = ad.windows(ad.frame)
    ids = [e for b in ad.owners() if b.owner == "Site US-1" for e in b.entity_ids]
    rest = sorted(set(w.entity_id.tolist()) - set(ids))
    F, R = w.for_entities(ids), w.for_entities(rest)
    dep = timed(T, "train_deployed", lambda: train(ad, w, seed=seed, verbose=False))
    base = dep.model
    timed(T, "feasibility_probe", lambda: measure(ad, F, R))
    orc = timed(T, "train_oracle", lambda: train(ad, R, seed=seed, verbose=False))
    base_err = ad.probe(base, F)["error"]
    orc_err = timed(T, "score_oracle", lambda: ad.probe(orc.model, F))["error"]
    hold = R.for_entities(np.random.default_rng(7).choice(rest, 300, replace=False))
    o = timed(T, "relearn_oracle", lambda: VA.relearning_attack(
        orc.model, ad, F, base_err, sample_entities=200))
    floor = ad.probe(base, R)["error"] / 0.85
    accepted = []
    for s in (0.5, 1.0, 2.0):                       # the retry schedule
        res = timed(T, "removal", lambda: unlearn(
            base, ad, F, R, "npo", s, ref_model=base, utility_floor=floor))
        T.setdefault("removal_loop", []).append(res.seconds)
        rep = VerificationReport.build(res, orc_err)
        c = timed(T, "relearn_candidate", lambda: VA.relearning_attack(
            res.model, ad, F, base_err, sample_entities=200))
        rep.relearn_recovered, rep.relearn_oracle = c.recovered, o.recovered
        rep.relearn_excess = c.recovered - o.recovered
        rep.mia_auc = timed(T, "loss_comparison",
                            lambda: VA.membership_inference(res.model, F, hold))
        accepted.append(evaluate(rep, ad.cfg, "SD3").accepted)
    return {"seed": seed, "seconds": T, "accepted": accepted,
            "epochs": {"deployed": dep.best_epoch, "oracle": orc.best_epoch}}


if __name__ == "__main__":
    os.makedirs("results/revision", exist_ok=True)
    out = []
    for i in range(int(sys.argv[1])):
        out.append(once([42, 1, 2, 3, 4][i]))
        print(json.dumps(out[-1]), flush=True)
        json.dump(out, open("results/revision/timing.json", "w"), indent=1)
