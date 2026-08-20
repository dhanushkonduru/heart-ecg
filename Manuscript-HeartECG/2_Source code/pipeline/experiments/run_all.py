"""Full pipeline: Experiments 1-10, end to end, one command.

  1  baseline model on the whole fleet
  2  retrain-from-scratch oracle without the withdrawing owner
  3  three unlearning procedures across a strength sweep
  4  relearning-resistance attack on every candidate
  5  membership-inference verification
  6  end-to-end erasure cycle through the deployment gate
  7  technical-effect timing: selective removal vs retraining
  8  separability and the entanglement failure boundary
  9  a second request at a lower governance tier
 10  knowledge attribution

Run:  python -m experiments.run_all
"""

from __future__ import annotations

import json
import os
import time

import numpy as np
import torch

from adapters.ecg import ECGAdapter
from gate import ComplianceRecord, evaluate
from models.train import train
from twin.knowledge import KnowledgeStore
from unlearn.methods import METHODS, unlearn
from unlearn.oracle import train_oracle
from verify import separability
from verify.attacks import membership_inference, relearning_attack
from verify.attribution import (attribution_shift,
                                integrated_gradients, owner_influence)
from verify.metrics import VerificationReport

CONFIG = "config/challenge2021.yaml"
ENTANGLED = "config/challenge2021_entangled.yaml"
REQUESTS = [("Site US-1", "high-sensitivity SD3 withdrawal"),
            ("Site CN-2", "routine SD1 withdrawal")]
WITHDRAWING = REQUESTS[0][0]
RESULTS = "results"


def hdr(n: int, title: str) -> None:
    print(f"\n{'=' * 72}\n  EXPERIMENT {n} — {title}\n{'=' * 72}")


def main() -> dict:
    os.makedirs(RESULTS, exist_ok=True)
    out: dict = {}
    t_start = time.perf_counter()

    adapter = ECGAdapter(CONFIG)
    frame = adapter.frame
    windows = adapter.windows(frame)

    store = KnowledgeStore()
    n_objects = store.ingest(frame, adapter)

    # ---------------------------------------------------------------- 1
    hdr(1, "BASELINE MODEL")
    print(f"population: {frame.entity_id.nunique()} recordings, "
          f"{len(windows)} windows, {len(adapter.feature_columns)} leads, "
          f"{adapter.n_classes} scored diagnoses")
    print(f"knowledge repository: {n_objects} provenance-stamped objects\n")
    print(store.inventory().to_string(index=False), "\n")

    base = train(adapter, windows)
    base_metrics = {b.owner: adapter.probe(base.model,
                                           windows.for_entities(b.entity_ids))
                    for b in adapter.owners()}
    fleet_before = adapter.probe(base.model, windows)
    print(f"\nbaseline trained in {base.seconds:.1f}s "
          f"(best epoch {base.best_epoch})")
    print(f"{'owner':14s}{'group':9s}{'NLL':>8s}{'AUROC':>8s}")
    for o, m in base_metrics.items():
        g = next(b.unlearning_group for b in adapter.owners() if b.owner == o)
        print(f"{o:14s}{g:9s}{m['error']:8.3f}{m['macro_auroc']:8.3f}")
    print(f"{'POPULATION':14s}{'':9s}{fleet_before['error']:8.3f}"
          f"{fleet_before['macro_auroc']:8.3f}")

    torch.save({"state_dict": base.model.state_dict(),
                "n_features": windows.x.shape[-1]}, "checkpoints/baseline.pt")

    out["exp1"] = {"seconds": base.seconds, "best_epoch": base.best_epoch,
                   "fleet": fleet_before, "per_owner": base_metrics,
                   "n_assets": int(frame.entity_id.nunique()),
                   "n_windows": len(windows)}

    # ---------------------------------------------------------------- 8a
    hdr(8, "SEPARABILITY — can this request be honoured at all?")
    req = store.resolve(WITHDRAWING, adapter)
    print(req.summary())
    forget_w = windows.for_entities(req.entity_ids)
    retain_w = windows.for_entities(store.retained_entities(
        req.unlearning_group))
    sep = separability.measure(adapter, forget_w, retain_w)
    print(sep.summary())
    if not sep.feasible:
        print("  feasibility signal RAISED — selective removal not advised")
    out["exp8_primary"] = sep.__dict__ | {"partition": "physically grounded"}

    # ---------------------------------------------------------------- 2
    hdr(2, f"ORACLE — retrain from scratch without {WITHDRAWING}")
    oracle = train_oracle(adapter, windows, req.entity_ids,
                          unlearning_group=req.unlearning_group)
    print()
    print(oracle.summary())
    err_before = fleet_before and adapter.probe(base.model, forget_w)["error"]
    err_oracle = oracle.forget_error
    print(f"\n{WITHDRAWING} NLL  baseline {err_before:6.3f}  ->  "
          f"oracle {err_oracle:6.3f}   "
          f"(target gap {err_oracle - err_before:+.3f})")
    out["exp2"] = {"seconds": oracle.seconds,
                   "forget_metrics": oracle.forget_metrics,
                   "retain_metrics": oracle.retain_metrics,
                   "baseline_forget_error": err_before,
                   "target_gap": err_oracle - err_before}

    # holdout for membership inference: assets the model never trained on
    rng = np.random.default_rng(7)
    retained_ids = np.array(store.retained_entities(req.unlearning_group))
    mia_hold = rng.choice(retained_ids,
                          min(int(adapter.cfg["verification"]
                                  ["mia_holdout_units"]), len(retained_ids)),
                          replace=False)
    holdout_w = windows.for_entities(mia_hold)

    # ---------------------------------------------------------------- 3-5
    hdr(3, "UNLEARNING SWEEP + ATTACKS (Experiments 3, 4, 5)")
    ver = adapter.cfg["verification"]
    # The in-loop rollback guard enforces the same utility standard the gate
    # will apply, rather than an unrelated constant. UtilityScore is
    # retain_before / retain_after, so the largest retain error the tier will
    # accept is retain_before / min_utility_score. Setting the guard looser
    # than that — as a fixed multiple of the oracle's error does — lets every
    # procedure run past the acceptance boundary and stop just outside it,
    # which is what happened here: three NPO candidates landed at utility
    # 0.822-0.848 against a threshold of 0.85 and were refused for damage the
    # guard should have stopped.
    tier = adapter.cfg["gate"]["tiers"][req.sensitivity]
    retain_before = adapter.probe(base.model, retain_w)["error"]
    utility_floor = retain_before / float(tier["min_utility_score"])
    strengths = [0.5, 1.0, 2.0]
    rows, best_per_method = [], {}

    # oracle's own relearning recovery = the genuine-absence floor
    orc_relearn = relearning_attack(
        oracle.model, adapter, forget_w, reference_error=err_before,
        steps=ver["relearn_steps"], lr=ver["relearn_lr"],
        sample_entities=ver["relearn_sample_units"])
    orc_mia = membership_inference(oracle.model, forget_w, holdout_w)
    print(f"oracle floor: {orc_relearn.summary()}, MIA AUC {orc_mia:.3f}\n")

    for method in METHODS:
        for s in strengths:
            r = unlearn(base.model, adapter, forget_w, retain_w,
                        method=method, strength=s,
                        ref_model=base.model if method == "npo" else None,
                        utility_floor=utility_floor)
            rep = VerificationReport.build(r, err_oracle)

            att = relearning_attack(
                r.model, adapter, forget_w, reference_error=err_before,
                steps=ver["relearn_steps"], lr=ver["relearn_lr"],
                sample_entities=ver["relearn_sample_units"])
            rep.relearn_recovered = att.recovered
            rep.relearn_oracle = orc_relearn.recovered
            rep.relearn_excess = att.recovered - orc_relearn.recovered
            rep.mia_auc = membership_inference(r.model, forget_w, holdout_w)

            dec = evaluate(rep, adapter.cfg, req.sensitivity)
            row = rep.row() | {"accepted": dec.accepted,
                               "reject_reasons": dec.reasons}
            rows.append(row)
            print(f"  {method:22s} s={s:<4} F={rep.forget_score:.2f} "
                  f"U={rep.utility_score:.2f} T={rep.trust:.2f}  "
                  f"relearn={att.recovered:.2f} MIA={rep.mia_auc:.2f}  "
                  f"{'ACCEPT' if dec.accepted else 'reject'}")

            key = method
            if key not in best_per_method or rep.trust > best_per_method[key][0].trust:
                best_per_method[key] = (rep, r, dec)

    out["exp3_4_5"] = {"rows": rows,
                       "oracle_relearn": orc_relearn.__dict__,
                       "oracle_mia": orc_mia,
                       "utility_floor": utility_floor}

    # ---------------------------------------------------------------- 6-7
    hdr(6, "END-TO-END ERASURE CYCLE THROUGH THE GATE (Experiments 6, 7)")
    accepted = [(m, v) for m, v in best_per_method.items() if v[2].accepted]
    if accepted:
        method, (rep, r, dec) = max(accepted, key=lambda kv: kv[1][0].trust)
    else:
        method, (rep, r, dec) = max(best_per_method.items(),
                                    key=lambda kv: kv[1][0].trust)
    print(f"best candidate: {method} at strength {rep.strength}")
    print(f"gate: {dec.summary()}\n")

    attempts = sum(1 for row in rows if row["method"] == method)
    record = ComplianceRecord(
        request_owner=WITHDRAWING,
        unlearning_group=req.unlearning_group,
        sensitivity=req.sensitivity,
        resolve_ms=req.resolve_seconds * 1000,
        assets_removed=len(req.entity_ids),
        readings_removed=req.n_readings,
        assets_retained=len(store.retained_entities(req.unlearning_group)),
        method=method, strength=rep.strength, attempts=attempts,
        verification=rep.row(), gate=dec.checks, accepted=dec.accepted,
        unlearn_seconds=rep.unlearn_seconds,
        retrain_seconds_avoided=oracle.seconds,
        monitoring_interrupted=False,
    )
    print(record.render())
    record.save(f"{RESULTS}/compliance_record.json")
    with open(f"{RESULTS}/compliance_record.txt", "w") as fh:
        fh.write(record.render())

    out["exp6_7"] = {"chosen_method": method, "decision": dec.accepted,
                     "unlearn_seconds": rep.unlearn_seconds,
                     "retrain_seconds": oracle.seconds,
                     "speedup": oracle.seconds / max(rep.unlearn_seconds, 1e-9),
                     "record": f"{RESULTS}/compliance_record.json"}

    # per-owner impact of the accepted model
    print(f"\n{'owner':14s}{'before':>9s}{'after':>9s}{'change':>9s}")
    impact = {}
    for b in adapter.owners():
        sub = windows.for_entities(b.entity_ids)
        a_ = adapter.probe(r.model, sub)["error"]
        b_ = base_metrics[b.owner]["error"]
        impact[b.owner] = {"before": b_, "after": a_, "delta": a_ - b_}
        tag = "  <- withdrawn" if b.unlearning_group == req.unlearning_group else ""
        print(f"{b.owner:14s}{b_:9.3f}{a_:9.3f}{a_ - b_:+9.3f}{tag}")
    out["exp6_7"]["per_owner_impact"] = impact

    # ---------------------------------------------------------------- 10
    hdr(10, "KNOWLEDGE ATTRIBUTION — whose data drove this prediction?")
    rec_owner = owner_influence(base.model, adapter, windows)
    print(rec_owner.render(adapter))
    # Explain one window from a withdrawing record. With a multi-label head a
    # class has to be named, so pick a diagnosis the record actually carries;
    # attributing an absent one would explain a negative.
    cand = np.where(windows.entity_id == req.entity_ids[0])[0]
    idx = int(cand[len(cand) // 2])
    positive = np.flatnonzero(windows.y[idx] > 0.5)
    target_class = int(positive[0]) if len(positive) else 0
    rec_pred = integrated_gradients(base.model, adapter, windows.x[idx],
                                    target_class)
    rec_pred.entity_id = int(req.entity_ids[0])
    rec_pred.label = adapter.class_names()[target_class]
    print()
    print(rec_pred.render(adapter))
    # Validation: attribution's job here is evidence, not discovery, so the
    # checkable claim is that it registers the removal — the withdrawn owner's
    # information gain must fall furthest between the deployed and unlearned
    # models. r.model is the candidate the gate just ruled on.
    shift = attribution_shift(base.model, r.model, adapter, windows,
                              req.unlearning_group)
    print(f"\n  withdrawn {req.unlearning_group} gain "
          f"{shift['target_gain_delta']:+.3f} nats, largest retained fall "
          f"{shift['largest_retained_gain_delta']:+.3f}")
    print(f"  removal registered by attribution: "
          f"{'yes' if shift['detected'] else 'NO'} "
          f"(rank {shift['rank_of_target']} of {shift['n_owners']})")
    out["exp10_attribution"] = {
        "owner_influence": {o.owner: o.influence for o in rec_owner.owners},
        "owner_gain": {o.owner: o.gain for o in rec_owner.owners},
        "owner_groups": {o.owner: o.unlearning_group for o in rec_owner.owners},
        "owner_seconds": rec_owner.seconds,
        "prediction_ms": rec_pred.seconds * 1000,
        "top_channels": [{"channel": c.channel, "influence": c.influence}
                         for c in rec_pred.top_channels(8)],
        "channel_names": getattr(adapter, "active_channels", []),
        "shift": shift,
    }

    # -------------------------------------------------- second request
    hdr(9, "SECOND ERASURE REQUEST — routine SD1 withdrawal")
    print("Same pipeline, a different governance tier. SD3 demands erasure "
          "that\nsurvives an adversarial recovery attempt; SD1 accepts strong "
          "suppression.\n")
    req2 = store.resolve(REQUESTS[1][0], adapter)
    print(req2.summary())
    f2 = windows.for_entities(req2.entity_ids)
    r2set = windows.for_entities(store.retained_entities(req2.unlearning_group))
    sep2 = separability.measure(adapter, f2, r2set)
    print(sep2.summary())

    orc2 = train_oracle(adapter, windows, req2.entity_ids,
                        unlearning_group=req2.unlearning_group, verbose=False)
    err_before2 = adapter.probe(base.model, f2)["error"]
    orc2_relearn = relearning_attack(
        orc2.model, adapter, f2, reference_error=err_before2,
        steps=ver["relearn_steps"], lr=ver["relearn_lr"],
        sample_entities=ver["relearn_sample_units"])
    print(f"oracle floor: {orc2_relearn.summary()}\n")

    tier2 = adapter.cfg["gate"]["tiers"][req2.sensitivity]
    utility_floor2 = (adapter.probe(base.model, r2set)["error"]
                      / float(tier2["min_utility_score"]))

    rows2, best2 = [], None
    for s2 in strengths:
        r_ = unlearn(base.model, adapter, f2, r2set, method="npo", strength=s2,
                     ref_model=base.model,
                     utility_floor=utility_floor2)
        rp = VerificationReport.build(r_, orc2.forget_error)
        at = relearning_attack(r_.model, adapter, f2,
                               reference_error=err_before2,
                               steps=ver["relearn_steps"], lr=ver["relearn_lr"],
                               sample_entities=ver["relearn_sample_units"])
        rp.relearn_recovered = at.recovered
        rp.relearn_oracle = orc2_relearn.recovered
        rp.relearn_excess = at.recovered - orc2_relearn.recovered
        rp.mia_auc = membership_inference(r_.model, f2, forget_w)
        d2 = evaluate(rp, adapter.cfg, req2.sensitivity)
        rows2.append(rp.row() | {"accepted": d2.accepted,
                                 "reject_reasons": d2.reasons})
        print(f"  npo  s={s2:<4} F={rp.forget_score:.2f} U={rp.utility_score:.2f} "
              f"T={rp.trust:.2f}  relearn={at.recovered:.2f} "
              f"MIA={rp.mia_auc:.2f}  "
              f"{'ACCEPT' if d2.accepted else 'reject'}")
        if d2.accepted and (best2 is None or rp.trust > best2[0].trust):
            best2 = (rp, r_, d2)

    if best2 is not None:
        rp, r_, d2 = best2
        rec2 = ComplianceRecord(
            request_owner=REQUESTS[1][0], unlearning_group=req2.unlearning_group,
            sensitivity=req2.sensitivity, resolve_ms=req2.resolve_seconds * 1000,
            assets_removed=len(req2.entity_ids), readings_removed=req2.n_readings,
            assets_retained=len(store.retained_entities(req2.unlearning_group)),
            method="npo", strength=rp.strength, attempts=len(rows2),
            verification=rp.row(), gate=d2.checks, accepted=True,
            unlearn_seconds=rp.unlearn_seconds,
            retrain_seconds_avoided=orc2.seconds, monitoring_interrupted=False)
        print()
        print(rec2.render())
        rec2.save(f"{RESULTS}/compliance_record_SD1.json")
        with open(f"{RESULTS}/compliance_record_SD1.txt", "w") as fh:
            fh.write(rec2.render())
    out["exp9_second_request"] = {"owner": REQUESTS[1][0],
                                  "sensitivity": req2.sensitivity,
                                  "rows": rows2,
                                  "accepted_any": best2 is not None,
                                  "oracle_relearn": orc2_relearn.recovered}

    # ---------------------------------------------------------------- 8b
    hdr(8, "ENTANGLEMENT FAILURE BOUNDARY (second partition)")
    ent = ECGAdapter(ENTANGLED)
    ef = ent.frame
    ew = ent.windows(ef)
    eb = next(b for b in ent.owners() if b.owner == WITHDRAWING)
    ent_forget = ew.for_entities(eb.entity_ids)
    ent_retain = ew.subset(~np.isin(ew.entity_id, eb.entity_ids))
    esep = separability.measure(ent, ent_forget, ent_retain)
    print(f"physically grounded partition : {sep.summary()}")
    print(f"arbitrary within-site partition: {esep.summary()}")
    if not esep.feasible:
        print("\n  The feasibility signal correctly refuses the second "
              "partition:\n  both owners' records come from one hospital, one "
              "machine, one\n  population, so no parameter update can separate "
              "them. The system\n  says so instead of pretending.")
    out["exp8_entangled"] = esep.__dict__ | {"partition": "arbitrary within-site"}

    out["total_seconds"] = time.perf_counter() - t_start
    with open(f"{RESULTS}/run_all.json", "w") as fh:
        json.dump(out, fh, indent=2, default=str)
    print(f"\n\ntotal runtime {out['total_seconds'] / 60:.1f} min")
    print(f"written: {RESULTS}/run_all.json")
    return out


if __name__ == "__main__":
    main()
