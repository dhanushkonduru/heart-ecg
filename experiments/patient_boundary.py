"""Experiment 11 — where the single-patient erasure boundary actually sits.

    python -m experiments.patient_boundary

The README asserts that a single patient's withdrawal is not separable and
that the system will refuse it. Until now that was an argument, not a
measurement: the Challenge 2021 repackaging strips PTB-XL's patient linkage,
so with one recording per patient there was no per-patient request to run.

With the linkage recovered (data/fetch_longitudinal.py) the assertion becomes
a curve. For every patient holding n recordings, the feasibility probe is run
exactly as an erasure request would run it — that patient's windows as the
forget set, everyone else's as the retain set — and the separability is
recorded against n.

The probe is a linear probe on summary features and never touches the trained
model, so this measures a property of the signals themselves. A patient whose
recordings are not linearly separable from the population is one whose
influence cannot be localised, and the honest response to their erasure
request is retraining rather than a parameter update.

The site-level number from the main pipeline (0.437, four hospitals) is the
other end of the same axis, and the tier threshold is 0.15.
"""

from __future__ import annotations

import csv
import json
import time
from collections import Counter, defaultdict

import numpy as np

from adapters.ecg import ECGAdapter
from verify import separability

CONFIG = "config/challenge2021_longitudinal.yaml"
PATIENTS = "data/ptbxl_patients.csv"
OUT = "results/patient_boundary.json"

# The main pipeline's site-level measurement, for the far end of the axis.
SITE_LEVEL = {"n_records": 1500, "separability": 0.4368}


def patient_map() -> dict[str, int]:
    """PTB-XL stem -> patient_id. HR##### is ecg_id #####, verified in
    data/fetch_longitudinal.verify_mapping before any of this is trusted."""
    out = {}
    with open(PATIENTS) as fh:
        for r in csv.DictReader(fh):
            out["HR%05d" % int(r["ecg_id"])] = int(r["patient_id"])
    return out


def main() -> None:
    t0 = time.perf_counter()
    print("\n" + "=" * 68)
    print("  EXPERIMENT 11 — SINGLE-PATIENT SEPARABILITY BOUNDARY")
    print("=" * 68)

    adapter = ECGAdapter(CONFIG)
    frame = adapter.load()
    windows = adapter.windows(frame)
    pmap = patient_map()

    # entity_id -> patient_id, via the stem the adapter now carries.
    ent_to_pat, missing = {}, 0
    for eid, stem in adapter.stem_of.items():
        p = pmap.get(stem)
        if p is None:
            missing += 1
        else:
            ent_to_pat[int(eid)] = p

    by_pat: dict[int, list[int]] = defaultdict(list)
    for eid, p in ent_to_pat.items():
        by_pat[p].append(eid)

    counts = Counter(len(v) for v in by_pat.values())
    print(f"\n  recordings loaded : {len(adapter.stem_of):,}")
    print(f"  with linkage      : {len(ent_to_pat):,}"
          + (f"  ({missing} without)" if missing else ""))
    print(f"  distinct patients : {len(by_pat):,}")
    print("  patients by recording count:")
    for n in sorted(counts):
        print(f"    n={n:<3} {counts[n]:5d}")

    multi = {p: v for p, v in by_pat.items() if len(v) >= 2}
    print(f"\n  measuring {len(multi):,} multi-recording patients "
          f"+ a sample of single-recording ones")

    # Single-recording patients: sample rather than measure all ~4k of them,
    # since n=1 is the case the boundary claim is actually about and a few
    # hundred is ample to characterise it.
    rng = np.random.default_rng(42)
    singles = [p for p, v in by_pat.items() if len(v) == 1]
    sampled = list(rng.choice(singles, size=min(200, len(singles)),
                              replace=False)) if singles else []
    targets = [(p, by_pat[p]) for p in sampled] + sorted(multi.items())

    rows = []
    for i, (pid, eids) in enumerate(targets):
        forget = windows.for_entities(eids)
        retain = windows.for_entities(
            [e for e in ent_to_pat if e not in set(eids)])
        if len(forget) == 0 or len(retain) == 0:
            continue
        sep = separability.measure(adapter, forget, retain)
        rows.append({"patient_id": int(pid), "n_records": len(eids),
                     "n_windows": int(len(forget)),
                     "separability": round(float(sep.separability), 4),
                     "feasible": bool(sep.feasible)})
        if (i + 1) % 100 == 0:
            print(f"    {i + 1}/{len(targets)}")

    # Aggregate by recordings-per-patient.
    agg = {}
    for n in sorted({r["n_records"] for r in rows}):
        s = [r["separability"] for r in rows if r["n_records"] == n]
        f = [r for r in rows if r["n_records"] == n and r["feasible"]]
        agg[n] = {"patients": len(s), "mean": round(float(np.mean(s)), 4),
                  "max": round(float(np.max(s)), 4),
                  "p95": round(float(np.percentile(s, 95)), 4),
                  "n_feasible": len(f)}

    thr = float(separability.measure.__defaults__[0]) \
        if separability.measure.__defaults__ else 0.15

    print(f"\n  {'n':<4}{'patients':>9}{'mean sep':>10}{'p95':>9}"
          f"{'max':>9}{'>= 0.15':>9}")
    for n, a in agg.items():
        print(f"  {n:<4}{a['patients']:>9}{a['mean']:>10.4f}{a['p95']:>9.4f}"
              f"{a['max']:>9.4f}{a['n_feasible']:>9}")
    print(f"  {'1500':<4}{1:>9}{SITE_LEVEL['separability']:>10.4f}"
          f"{'—':>9}{'—':>9}{1:>9}   <- whole site, from the main pipeline")

    total_feasible = sum(1 for r in rows if r["feasible"])
    print(f"\n  {total_feasible} of {len(rows)} patients reach the {thr} "
          f"threshold at which removal is attempted.")
    if total_feasible == 0:
        print("  Not one. Across every patient measured, from 1 recording to "
              "10, a\n  single patient's contribution is not linearly "
              "separable from the\n  population — so the feasibility signal "
              "refuses the request before any\n  parameter is touched, and "
              "retraining is the honest discharge. The\n  boundary the README "
              "asserts is now measured.")

    out = {"config": CONFIG, "threshold": thr,
           "recordings": len(adapter.stem_of),
           "patients_measured": len(rows),
           "by_n": agg, "site_level": SITE_LEVEL,
           "any_feasible": bool(total_feasible),
           "rows": rows, "seconds": round(time.perf_counter() - t0, 1)}
    with open(OUT, "w") as fh:
        json.dump(out, fh, indent=1)
    print(f"\n  written: {OUT}   ({out['seconds']}s)")


if __name__ == "__main__":
    main()
