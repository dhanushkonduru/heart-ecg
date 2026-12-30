"""Is a linear probe enough to call two populations inseparable?

Compares the published screen with stronger probes on twelve partitions, with
folds grouped by recording so windows of one trace never cross folds. CPU only.
Run: python -m experiments.revision_probe SEED
"""
import json
import os
import sys

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from experiments.revision import OUT, SITES, Pop


def models(seed):
    return {
        "linear": make_pipeline(StandardScaler(), LogisticRegression(
            max_iter=2000, class_weight="balanced")),
        "linear_unweighted": make_pipeline(StandardScaler(),
                                           LogisticRegression(max_iter=2000)),
        "boosted_trees": HistGradientBoostingClassifier(
            max_iter=150, class_weight="balanced", random_state=seed),
        "mlp": make_pipeline(StandardScaler(), MLPClassifier(
            (128, 64), alpha=1e-2, early_stopping=True, max_iter=60,
            random_state=seed)),
    }


def score(X, y, g, seed):
    out = {}
    for name, m in models(seed).items():
        r = []
        for tr, te in StratifiedGroupKFold(3, shuffle=True, random_state=seed
                                           ).split(X, y, g):
            a, b = tr, te
            if name == "mlp":              # no class weights: balance by resampling
                rng = np.random.default_rng(seed)
                p, n = tr[y[tr] == 1], tr[y[tr] == 0]
                a = np.r_[rng.choice(p, max(len(p), len(n))),
                          rng.choice(n, max(len(p), len(n)))]
                rng.shuffle(a)
            m.fit(X[a], y[a])
            r.append(balanced_accuracy_score(y[b], m.predict(X[b])))
        out[name] = max(0.0, 2 * float(np.mean(r)) - 1)
    return out


def main(seed):
    pop = Pop()
    split = pop.split(seed)
    dev = pop.w.for_entities(np.concatenate([split[s][0] for s in SITES]))
    X, e = pop.ad.separability_features(dev), dev.entity_id
    rng, out = np.random.default_rng([seed, 5]), {}
    for s in SITES:
        ids = split[s][0]
        half = rng.permutation(ids)[:len(ids) // 2]
        first = np.sort(ids)[:len(ids) // 2]
        out[f"{s}|site"] = score(X, np.isin(e, ids).astype(int), e, seed)
        m = np.isin(e, ids)                       # within one site only
        out[f"{s}|random_half"] = score(X[m], np.isin(e[m], half).astype(int), e[m], seed)
        out[f"{s}|acquisition_half"] = score(X[m], np.isin(e[m], first).astype(int), e[m], seed)
        print(seed, s, {k: {a: round(b, 3) for a, b in v.items()}
                        for k, v in out.items() if k.startswith(s)}, flush=True)
    os.makedirs(OUT, exist_ok=True)
    json.dump(out, open(f"{OUT}/probe_{seed}.json", "w"), indent=1)


if __name__ == "__main__":
    main(int(sys.argv[1]))
