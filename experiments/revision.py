"""Repeated, patient-disjoint experiments added at peer review.

The archived study (experiments/run_all.py) is one seeded run. This module
repeats the same procedures, unmodified, under several seeds, for every site as
the withdrawing party, and judges every candidate under all three tiers.

Differences from run_all, all of them deliberate:
  * every seed redraws the split; 400 recordings per site are never used for
    training, validation, removal or attack (patient-disjoint for PTB-XL, the
    one archive with patient identifiers);
  * membership is tested on training recordings against those unseen recordings
    of the SAME site;
  * the relearning attack is repeated with three attack samples and also scored
    on the unseen recordings;
  * tensors live on the accelerator, so timings here are not reported. Timings
    come from experiments/revision_timing.py, which runs alone.

Run one job:  python -m experiments.revision main 42
"""
from __future__ import annotations

import copy
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

import models.train as MT
import unlearn.methods as UM
import verify.attacks as VA
from adapters.base import Windows
from adapters.ecg import ECGAdapter, _auroc
from gate import evaluate
from models import pick_device
from models.ecg_net import ECGNet, _norm
from unlearn.methods import unlearn
from verify.metrics import VerificationReport

CONFIG = "config/challenge2021_revision.yaml"
OUT = "results/revision"
SITES = ["Site EU-1", "Site US-1", "Site CN-1", "Site CN-2"]
TIERS = ["SD1", "SD2", "SD3"]
PER_SITE, N_TEST = 1600, 400
SEEDS = [42, 1, 2, 3, 4]


# ------------------------------------------------------- on-device loading
class DeviceLoader:
    """Same batches as DataLoader(TensorDataset), without the host copy."""

    def __init__(self, w, batch_size, shuffle, device):
        self.x = torch.from_numpy(w.x).to(device)
        self.y = torch.from_numpy(w.y).to(device)
        self.bs, self.shuffle, self.device = batch_size, shuffle, device

    def __len__(self):
        return -(-len(self.x) // self.bs)

    def __iter__(self):
        n = len(self.x)
        order = torch.randperm(n) if self.shuffle else torch.arange(n)
        order = order.to(self.device)
        for i in range(0, n, self.bs):
            idx = order[i:i + self.bs]
            yield self.x[idx], self.y[idx]


def install_fast_paths():
    for mod in (MT, UM, VA):
        mod.make_loader = lambda w, b, s, d: DeviceLoader(w, b, s, d)


# ---------------------------------------------------- second architecture
class InceptionBlock(nn.Module):
    def __init__(self, c_in, c=32, kernels=(9, 19, 39), stride=2, dropout=0.2):
        super().__init__()
        self.neck = nn.Conv1d(c_in, c, 1, bias=False)
        self.branches = nn.ModuleList(
            nn.Conv1d(c, c, k, stride=stride, padding=k // 2, bias=False)
            for k in kernels)
        self.pool = nn.Sequential(nn.MaxPool1d(3, stride=stride, padding=1),
                                  nn.Conv1d(c_in, c, 1, bias=False))
        out = c * (len(kernels) + 1)
        self.norm, self.drop = _norm(out), nn.Dropout(dropout)
        self.skip = nn.Sequential(
            nn.Conv1d(c_in, out, 1, stride=stride, bias=False), _norm(out))

    def forward(self, x):
        z = self.neck(x)
        h = torch.cat([b(z) for b in self.branches] + [self.pool(x)], dim=1)
        return torch.relu(self.drop(self.norm(h)) + self.skip(x))


class InceptionECG(ECGNet):
    """Inception-style network; same head and likelihood as ECGNet."""

    def __init__(self, n_features, n_classes):
        super().__init__(n_features, n_classes, channels=(128,) )
        self.stem = nn.Identity()
        self.blocks = nn.Sequential(InceptionBlock(n_features),
                                    *[InceptionBlock(128) for _ in range(3)])


def use_arch(arch):
    if arch == "inception":
        MT.build = lambda a, n: InceptionECG(n, a.n_classes)
    elif arch != "resnet":
        raise ValueError(arch)


# ------------------------------------------------------------- population
class Pop:
    def __init__(self):
        self.ad = ECGAdapter(CONFIG)
        self.w = self.ad.windows(self.ad.frame)
        self.sites = {b.owner: np.array(b.entity_ids) for b in self.ad.owners()}
        self.tier = {b.owner: b.sensitivity for b in self.ad.owners()}
        pt = pd.read_csv("data/ptbxl_patients.csv").set_index("ecg_id").patient_id
        self.group = {}
        for e, stem in self.ad.stem_of.items():
            if e < 2000000:                       # PTB-XL: HR00001 -> ecg_id 1
                self.group[e] = int(pt.get(int(stem[2:]), -1))
            else:
                self.group[e] = -e                # no identifier published
        # A few early records were withdrawn from later PTB-XL releases and
        # have no patient identifier; they cannot be split safely, so drop them.
        eu = self.sites["Site EU-1"]
        self.sites["Site EU-1"] = np.array([e for e in eu if self.group[e] != -1])
        self.n_dropped = len(eu) - len(self.sites["Site EU-1"])
        self.ad.probe = self._probe

    def _probe(self, model, w):
        """ECGAdapter.probe with one forward pass instead of two."""
        if len(w) == 0:
            return {"error": float("nan"), "nll": float("nan"),
                    "macro_auroc": float("nan"), "brier": float("nan"), "n": 0}
        z = logits(model, w)
        y = torch.from_numpy(w.y)
        nll = nn.functional.binary_cross_entropy_with_logits(
            z, y, reduction="none").sum(-1).mean().item()
        p = torch.sigmoid(z).numpy()
        a = [_auroc(w.y[:, c], p[:, c]) for c in range(w.y.shape[1])]
        return {"error": nll, "nll": nll, "n": len(w),
                "macro_auroc": float(np.nanmean(a)),
                "brier": float(np.mean((p - w.y) ** 2))}

    def split(self, seed, sizes=None):
        """Per site: (dev ids, test ids), no patient in both."""
        out = {}
        for k, s in enumerate(SITES):
            n_dev = PER_SITE - N_TEST if sizes is None else sizes[k]
            pool = self.sites[s]
            pool = pool[:max(PER_SITE, n_dev + N_TEST)]
            rng = np.random.default_rng([seed, k])
            g = np.array([self.group[int(e)] for e in pool])
            test = []
            for u in rng.permutation(np.unique(g)):
                if len(test) >= N_TEST:
                    break
                test.extend(pool[g == u].tolist())
            tg = {self.group[e] for e in test}
            dev = np.array([e for e, u in zip(pool, g) if u not in tg])
            dev = np.sort(rng.permutation(dev)[:n_dev])
            out[s] = (dev, np.array(sorted(test)))
        return out


@torch.no_grad()
def logits(model, w, features=False):
    d = pick_device()
    model = model.to(d).eval()
    out = []
    for i in range(0, len(w), 2048):
        x = torch.from_numpy(w.x[i:i + 2048]).to(d)
        if features:
            h = model.blocks(model.stem(x.transpose(1, 2)))
            out.append(torch.cat([h.mean(-1), h.amax(-1)], -1).cpu())
        else:
            out.append(model(x).cpu())
    return torch.cat(out)


def record_loss(model, w):
    """Mean loss per recording, keyed in sorted entity order."""
    z, y = logits(model, w), torch.from_numpy(w.y)
    l = nn.functional.binary_cross_entropy_with_logits(
        z, y, reduction="none").sum(-1).numpy()
    ids, inv = np.unique(w.entity_id, return_inverse=True)
    return ids, np.bincount(inv, l) / np.bincount(inv)


# ------------------------------------------------------------ membership
def auc(member, non):                    # P(member loss < non-member loss)
    y = np.r_[np.ones(len(member)), np.zeros(len(non))]
    return _auroc(y, -np.r_[member, non])


def tpr_at(member, non, fpr=0.05):
    return float((member <= np.quantile(non, fpr)).mean())


def membership(model, ref, mem_w, non_w):
    """Controlled test. `ref` never saw the site, so subtracting its loss
    removes per-recording difficulty (the calibrated attack)."""
    m, n = record_loss(model, mem_w)[1], record_loss(model, non_w)[1]
    r = {"auc": auc(m, n), "tpr5": tpr_at(m, n)}
    if ref is not None:
        mc = m - record_loss(ref, mem_w)[1]
        nc = n - record_loss(ref, non_w)[1]
        r |= {"auc_cal": auc(mc, nc), "tpr5_cal": tpr_at(mc, nc)}
    return r


# ------------------------------------------------------------- relearning
def relearn(model, ad, attack_w, evals, steps=60, lr=5e-4, marks=(60,),
            seed=42):
    """The published attack (same optimiser, batch and clipping), scored at
    several step counts and on several sets."""
    torch.manual_seed(seed)
    d = pick_device()
    work = copy.deepcopy(model).to(d)
    opt = torch.optim.Adam(work.parameters(), lr=lr)
    loader = DeviceLoader(attack_w, 128, True, d)
    trace, done = {0: {k: ad.probe(work, w)["error"] for k, w in evals.items()}}, 0
    work.train()
    while done < steps:
        for xb, yb in loader:
            loss = work.train_loss(xb, yb).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(work.parameters(), 1.0)
            opt.step()
            done += 1
            if done in marks:
                trace[done] = {k: ad.probe(work, w)["error"]
                               for k, w in evals.items()}
                work.train()
            if done >= steps:
                break
    return trace


def sample_ids(ids, n, seed):
    return np.random.default_rng(seed).choice(ids, min(n, len(ids)),
                                              replace=False)


def rho(trace, base, key="dev", step=60):
    a, b = trace[0][key], trace[step][key]
    return float(np.clip((a - b) / (a - base[key]), 0, 1.5))


# ----------------------------------------------------------- one request
class Request:
    """Everything shared by the candidates of one withdrawal."""

    def __init__(self, pop, seed, base, split, forget_dev, forget_test,
                 retain_dev, retain_test, verbose=False):
        W, ad = pop.w, pop.ad
        self.pop, self.ad, self.seed, self.base = pop, ad, seed, base
        self.F, self.R = W.for_entities(forget_dev), W.for_entities(retain_dev)
        self.Ft, self.Rt = W.for_entities(forget_test), W.for_entities(retain_test)
        dev_all = W.for_entities(np.r_[forget_dev, retain_dev])
        tr, _ = MT.split_holdout(dev_all, seed=seed)
        self.member = tr.for_entities(forget_dev)       # really trained on
        self.oracle = MT.train(ad, self.R, seed=seed, verbose=False).model
        self.evals = {"dev": self.F, "test": self.Ft}
        self.base_err = {k: ad.probe(base, w)["error"] for k, w in self.evals.items()}
        self.orc_err = {k: ad.probe(self.oracle, w)["error"] for k, w in self.evals.items()}
        self.base_R = ad.probe(base, self.R)["error"]
        self.hold = W.for_entities(sample_ids(np.sort(retain_dev), 300, 7))
        self.fids = np.sort(forget_dev)
        self.orc_tr = self.attacks(self.oracle)
        self.orc_rho = [rho(t, self.base_err) for t in self.orc_tr]

    def attacks(self, model):
        return [relearn(model, self.ad,
                        self.pop.w.for_entities(sample_ids(self.fids, 200, s)),
                        self.evals, seed=s) for s in (42, 43, 44)]

    def reference(self):
        ad, r = self.ad, {}
        for name, m in (("deployed", self.base), ("oracle", self.oracle)):
            r[name] = {"F_dev": ad.probe(m, self.F), "F_test": ad.probe(m, self.Ft),
                       "R_dev": ad.probe(m, self.R), "R_test": ad.probe(m, self.Rt),
                       "membership": membership(
                           m, None if m is self.oracle else self.oracle,
                           self.member, self.Ft),
                       "loss_comparison": VA.membership_inference(m, self.F, self.hold)}
        r["oracle"]["rho"] = self.orc_rho
        r["oracle"]["relearn"] = self.orc_tr
        return r

    def floor(self):
        return self.base_R / 0.85

    def candidate(self, method="npo", s=1.0, floor=True, fn=unlearn, **kw):
        torch.manual_seed(self.seed)
        res = fn(self.base, self.ad, self.F, self.R, method=method, strength=s,
                 ref_model=self.base if method == "npo" else None,
                 utility_floor=self.floor() if floor else None, **kw)
        return self.judge(res, method, s), res.model

    def judge(self, res, method, s):
        rep = VerificationReport.build(res, self.orc_err["dev"])
        tr = self.attacks(res.model)
        rhos = [rho(t, self.base_err) for t in tr]
        rep.relearn_recovered, rep.relearn_oracle = rhos[0], self.orc_rho[0]
        rep.relearn_excess = rhos[0] - self.orc_rho[0]
        rep.mia_auc = VA.membership_inference(res.model, self.F, self.hold)
        dec = {t: evaluate(rep, self.ad.cfg, t) for t in TIERS}
        ad = self.ad
        return {"method": method, "s": s, "steps": res.steps,
                "rolled_back": res.rolled_back,
                "F": rep.forget_score, "U": rep.utility_score, "B": rep.trust,
                "rho": rhos, "excess": [a - b for a, b in zip(rhos, self.orc_rho)],
                "lc_auc": rep.mia_auc, "relearn": tr,
                "err": {"F_dev": res.forget_error_after,
                        "R_dev": res.retain_error_after,
                        "F_test": tr[0][0]["test"],
                        "R_test": ad.probe(res.model, self.Rt)},
                "membership": membership(res.model, self.oracle,
                                         self.member, self.Ft),
                "accept": {t: d.accepted for t, d in dec.items()},
                "fails": {t: [k for k, c in d.checks.items() if not c["pass"]]
                          for t, d in dec.items()}}


def make_request(pop, seed, base, split, site):
    fd, ft = split[site]
    rd = np.concatenate([split[s][0] for s in SITES if s != site])
    rt = np.concatenate([split[s][1] for s in SITES if s != site])
    return Request(pop, seed, base, split, fd, ft, rd, rt)


def site_decodability(pop, split, named, site):
    """Linear read-out of the withdrawn site; fitted on development
    recordings, scored on unseen ones."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    dev = pop.w.for_entities(np.concatenate([split[s][0] for s in SITES]))
    tst = pop.w.for_entities(np.concatenate([split[s][1] for s in SITES]))
    dev = dev.subset(np.arange(len(dev)) % 4 == 0)      # one window per record
    a, b = np.isin(dev.entity_id, split[site][0]), np.isin(tst.entity_id, split[site][1])
    out = {}
    for name, m in named.items():
        xa, xb = logits(m, dev, True).numpy(), logits(m, tst, True).numpy()
        sc = StandardScaler().fit(xa)
        clf = LogisticRegression(max_iter=500, C=0.1, class_weight="balanced"
                                 ).fit(sc.transform(xa), a)
        out[name] = _auroc(b.astype(float), clf.decision_function(sc.transform(xb)))
    return out


def deployed(pop, seed, split):
    dev = pop.w.for_entities(np.concatenate([split[s][0] for s in SITES]))
    tst = pop.w.for_entities(np.concatenate([split[s][1] for s in SITES]))
    r = MT.train(pop.ad, dev, seed=seed, verbose=False)
    perf = {s: pop.ad.probe(r.model, pop.w.for_entities(split[s][1])) for s in SITES}
    return r.model, {"best_epoch": r.best_epoch, "dev": pop.ad.probe(r.model, dev),
                     "test": pop.ad.probe(r.model, tst), "test_by_site": perf}


# ------------------------------------------------------------------- jobs
def job_main(pop, seed, arch="resnet", sizes=None):
    use_arch(arch)
    split = pop.split(seed, sizes)
    base, perf = deployed(pop, seed, split)
    out = {"seed": seed, "arch": arch, "sizes": sizes, "deployed": perf,
           "params": sum(p.numel() for p in base.parameters()), "requests": {}}
    for site in SITES:
        q = make_request(pop, seed, base, split, site)
        rows, keep = [], None
        full = arch == "resnet" and sizes is None and site == "Site US-1"
        for m in (("npo", "gradient_ascent", "gradient_difference") if full
                  else ("npo",)):
            for s in (0.5, 1.0, 2.0):
                row, model = q.candidate(m, s)
                rows.append(row)
                if m == "npo" and s == 2.0:
                    keep = model
        torch.manual_seed(seed)
        blank = MT.build(pop.ad, pop.w.x.shape[-1])
        out["requests"][site] = {
            "reference": q.reference(), "rows": rows,
            "decodability": site_decodability(
                pop, split, {"untrained": blank, "deployed": base,
                             "oracle": q.oracle, "candidate": keep}, site)}
        print(seed, arch, site, [(r["method"][:4], r["s"], round(r["F"], 2),
              round(r["U"], 2), round(r["excess"][0], 2),
              "".join(str(int(r["accept"][t])) for t in TIERS)) for r in rows],
              flush=True)
    return out


def no_anchor(model, ad, forget, retain, **kw):
    """BP without its retention term. In UM.unlearn the anchor is the only
    direct call to nll in the npo branch, so _logp keeps the true likelihood
    while nll is made to return zero. The probe does not go through nll."""
    cls = type(model)

    class NoAnchor(cls):
        def nll(self, x, y):
            return 0.0 * cls.nll(self, x, y)

    work = copy.deepcopy(model)
    work.__class__ = NoAnchor
    real, UM._logp = UM._logp, lambda m, x, y: -cls.nll(m, x, y)
    try:
        res = UM.unlearn(work, ad, forget, retain, **kw)
    finally:
        UM._logp = real
    res.model.__class__ = cls
    return res


def with_beta(beta):
    import inspect
    src = inspect.getsource(UM.unlearn).replace("beta = 0.4 ", f"beta = {beta} ")
    assert f"beta = {beta} " in src
    ns = dict(UM.__dict__)
    exec("from __future__ import annotations\n" + src, ns)
    return ns["unlearn"]


def job_extra(pop, seed):
    """Ablations, relearning-protocol grid and forced removal, Site US-1."""
    split = pop.split(seed)
    base, _ = deployed(pop, seed, split)
    site = "Site US-1"
    q = make_request(pop, seed, base, split, site)
    out = {"seed": seed, "reference": q.reference(), "ablation": {}}
    row, cand = q.candidate("npo", 2.0)
    out["ablation"]["full"] = row
    out["ablation"]["no_floor"] = q.candidate("npo", 2.0, floor=False)[0]
    out["ablation"]["no_anchor"] = q.candidate("npo", 2.0, fn=no_anchor)[0]
    for b in (0.1, 1.0):
        out["ablation"][f"beta_{b}"] = q.candidate("npo", 2.0, fn=with_beta(b))[0]

    grid, marks = {}, (15, 30, 60, 120, 240)
    rids = np.sort(np.concatenate([split[s][0] for s in SITES if s != site]))
    for n, lr, src in [(200, 5e-4, "F"), (50, 5e-4, "F"), (600, 5e-4, "F"),
                       (200, 1e-4, "F"), (200, 1e-3, "F"), (200, 5e-4, "R")]:
        aw = pop.w.for_entities(sample_ids(q.fids if src == "F" else rids, n, 42))
        grid[f"{src}_{n}_{lr}"] = {
            k: relearn(m, pop.ad, aw, q.evals, steps=240, lr=lr, marks=marks)
            for k, m in (("candidate", cand), ("oracle", q.oracle))}
    out["grid"] = {"base_err": q.base_err, "runs": grid}
    print(seed, "ablation+grid done", flush=True)

    # Removal forced on partitions the screen is meant to refuse or question.
    out["forced"] = {}
    dev, tst = split[site]
    rest = np.concatenate([split[s][0] for s in SITES if s != site])
    rt = np.concatenate([split[s][1] for s in SITES if s != site])
    rng = np.random.default_rng([seed, 99])
    perm, h, ht = rng.permutation(dev), len(dev) // 2, len(tst) // 2
    for name, half in (("random_half", np.sort(perm[:h])),
                       ("acquisition_half", np.sort(dev)[:h])):
        other = np.setdiff1d(dev, half)
        fq = Request(pop, seed, base, split, half, tst[:ht],
                     np.r_[other, rest], np.r_[tst[ht:], rt])
        r = fq.candidate("npo", 1.0)[0]
        out["forced"][name] = {"base": fq.base_err, "oracle": fq.orc_err,
                               "orc_rho": fq.orc_rho, "row": r}
        print(seed, name, fq.base_err, fq.orc_err, r["F"], r["U"], flush=True)
    return out


def main(argv):
    job, seed = argv[0], int(argv[1])
    os.makedirs(OUT, exist_ok=True)
    path = f"{OUT}/{job}_{seed}.json"
    if os.path.exists(path):
        print("exists", path)
        return
    install_fast_paths()
    t0 = time.time()
    pop = Pop()
    if job == "main":
        out = job_main(pop, seed)
    elif job == "inception":
        out = job_main(pop, seed, arch="inception")
    elif job == "unequal":
        out = job_main(pop, seed, sizes=[2400, 600, 1200, 900])
    elif job == "extra":
        out = job_extra(pop, seed)
    else:
        raise SystemExit(job)
    out["wall_seconds"] = time.time() - t0
    with open(path, "w") as fh:
        json.dump(out, fh, indent=1, default=float)
    print("written", path, round(out["wall_seconds"]), "s")


if __name__ == "__main__":
    main(sys.argv[1:])
