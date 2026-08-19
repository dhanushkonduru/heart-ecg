"""Experiments 11-13: what the model looked at, and what removal changes about it.

The pipeline in `run_all` answers a compliance question: was an owner's
influence removed, and can the removal survive an attack. These three answer a
clinical one: was the model reading the physiology, or reading a shortcut, and
does selective removal move that.

 11  site decodability   is the contributing hospital recoverable from the
                         network's own representation, before and after the
                         site is withdrawn
 12  lead plausibility   do confident conduction-defect calls rest on the
                         leads those defects are visible in
 13  scoped correction   a single reviewer rejection, removed at label scope,
                         measured rather than asserted

Run:  python -m experiments.clinical_unlearning
"""

from __future__ import annotations

import json
import os
import time

import numpy as np
import torch

from adapters.ecg import ECGAdapter
from models import build
from service.clinical import unlearn_label
from twin.knowledge import KnowledgeStore
from unlearn.methods import unlearn
from verify import shortcut

CONFIG = "config/challenge2021.yaml"
CHECKPOINT = "checkpoints/baseline.pt"
RESULTS = "results"
WITHDRAWING = "Site US-1"


def hdr(n: int, title: str) -> None:
    print(f"\n{'=' * 72}\n  EXPERIMENT {n} — {title}\n{'=' * 72}")


def load_model(adapter, windows):
    ck = torch.load(CHECKPOINT, map_location="cpu", weights_only=False)
    model = build(adapter, ck["n_features"])
    model.load_state_dict(ck["state_dict"])
    model.eval()
    return model


def main() -> dict:
    os.makedirs(RESULTS, exist_ok=True)
    out: dict = {}
    t_start = time.perf_counter()

    adapter = ECGAdapter(CONFIG)
    frame = adapter.frame
    windows = adapter.windows(frame)
    store = KnowledgeStore()
    if store.inventory().empty:
        store.ingest(frame, adapter)

    model = load_model(adapter, windows)
    print(f"population: {len(np.unique(windows.entity_id))} recordings, "
          f"{len(windows)} windows")

    # ------------------------------------------------ 11  site decodability
    hdr(11, "SITE DECODABILITY — is the hospital readable from the features?")
    before = shortcut.site_decodability(model, adapter, windows)
    print(f"deployed model: macro balanced accuracy {before.macro_balanced_accuracy:.3f} "
          f"vs chance {before.chance:.3f} (lift {before.lift:+.3f})")
    for owner, auc in sorted(before.per_owner_auc.items(), key=lambda kv: -kv[1]):
        print(f"    {owner:12s} one-vs-rest AUC {auc:.3f}")
    print(f"  {before.n_train_windows} train / {before.n_test_windows} test "
          f"windows, split by recording, {before.seconds:.1f}s")

    # An untrained network of identical architecture is the floor: whatever
    # site signal a random projection of the waveform carries is not something
    # the model learned, and subtracting it is the only way to read the number.
    torch.manual_seed(1234)
    naive = build(adapter, windows.x.shape[-1])
    naive.eval()
    floor = shortcut.site_decodability(naive, adapter, windows)
    print(f"\nuntrained reference of identical architecture: "
          f"{floor.macro_balanced_accuracy:.3f} (lift {floor.lift:+.3f})")
    print(f"  learned component = {before.macro_balanced_accuracy - floor.macro_balanced_accuracy:+.3f}")

    # ------------------------------------------ 11b  after the site is removed
    print(f"\nremoving {WITHDRAWING} and re-measuring...")
    r = store.resolve(WITHDRAWING, adapter)
    forget = windows.for_entities(r.entity_ids)
    retain = windows.for_entities(store.retained_entities(r.unlearning_group))
    retain_before = adapter.probe(model, retain)["error"]
    res = unlearn(model, adapter, forget, retain, method="npo",
                  strength=r.strength, ref_model=model,
                  utility_floor=retain_before / float(
                      adapter.cfg["gate"]["tiers"][r.sensitivity]["min_utility_score"]))
    after = shortcut.site_decodability(res.model, adapter, windows)
    print(f"after removal:  macro balanced accuracy {after.macro_balanced_accuracy:.3f} "
          f"(lift {after.lift:+.3f})")
    for owner, auc in sorted(after.per_owner_auc.items(), key=lambda kv: -kv[1]):
        delta = auc - before.per_owner_auc.get(owner, float("nan"))
        mark = "  <- withdrawn" if owner == WITHDRAWING else ""
        print(f"    {owner:12s} AUC {auc:.3f}  ({delta:+.3f}){mark}")

    out["exp11_site_decodability"] = {
        "deployed": before.row(), "untrained_floor": floor.row(),
        "after_removal": after.row(), "withdrawn_owner": WITHDRAWING,
        "learned_component": round(
            before.macro_balanced_accuracy - floor.macro_balanced_accuracy, 4),
        "withdrawn_auc_before": round(before.per_owner_auc.get(WITHDRAWING, float("nan")), 4),
        "withdrawn_auc_after": round(after.per_owner_auc.get(WITHDRAWING, float("nan")), 4),
    }

    # ------------------------------------------------ 12  lead plausibility
    hdr(12, "LEAD PLAUSIBILITY — is the evidence where the finding lives?")
    cfg = shortcut.load_lead_map()
    print(f"auditing {len(cfg.get('expected_leads', {}))} localisable diagnoses "
          f"at p >= {cfg.get('confidence_threshold', 0.5)}, "
          f"top-{cfg.get('top_k', 2)} leads by absolute influence")
    pl = shortcut.lead_plausibility(
        model, adapter, windows, lead_map=cfg,
        threshold=float(cfg.get("confidence_threshold", 0.5)),
        top_k=int(cfg.get("top_k", 2)))
    if pl.n_examined:
        print(f"\n{pl.n_plausible}/{pl.n_examined} confident calls rested on an "
              f"expected lead ({pl.plausible_fraction:.1%}), {pl.seconds:.1f}s")
        for code, s in sorted(pl.per_code.items(), key=lambda kv: kv[1]["fraction"] or 0):
            print(f"    {code:8s} {s['plausible']:3d}/{s['examined']:<3d} "
                  f"{(s['fraction'] or 0):.1%}")
        if pl.examples:
            print("\n  calls whose evidence sat outside the expected leads:")
            for e in pl.examples[:5]:
                print(f"    record {e['entity_id']} {e['code']} p={e['p']:.2f} "
                      f"drove on {e['top_leads']}, expected {e['expected']}")
    else:
        print("no confident calls on localisable diagnoses in the sample")
    out["exp12_lead_plausibility"] = pl.row()

    # ------------------------------------------------ 13  scoped correction
    hdr(13, "SCOPED CORRECTION — one reviewer rejection, measured")
    names = adapter.class_names()
    target = None
    if pl.examples:
        ex = pl.examples[0]
        target = (int(ex["entity_id"]), names.index(ex["code"]), ex["code"],
                  "attribution fell outside the leads this finding is visible in")
    if target is None:
        ids = np.unique(windows.entity_id)
        i = int(np.where(windows.entity_id == ids[0])[0][0])
        with torch.no_grad():
            p = torch.sigmoid(model(torch.from_numpy(windows.x[i][None])))[0].numpy()
        c = int(np.argmax(p))
        target = (int(ids[0]), c, names[c], "highest-scoring call on the first record")

    eid, cidx, cname, why = target
    print(f"rejecting {cname} on recording {eid} ({why})")
    rep = unlearn_label(model, adapter, windows, eid, cidx)
    print(f"  p({cname}) on this recording {rep['probability_before']:.3f} "
          f"-> {rep['probability_after']:.3f}")
    print(f"  error on this pair          {rep['error_before']:.3f} -> {rep['error_after']:.3f}")
    print(f"  retained-set error          {rep['retain_before']:.3f} -> {rep['retain_after']:.3f}")
    print(f"  rolled back: {rep.get('rolled_back')} · {rep['seconds']:.1f}s")
    print("\n  Staged, not deployed. At one recording the oracle is undefined and\n"
          "  both attacks have no population to work on, so this correction is\n"
          "  computable but not certifiable. It joins the pending queue.")
    # The working copy itself is not part of the record; the measurements are.
    rec = {k: v for k, v in rep.items() if k != "model"}
    out["exp13_scoped_correction"] = {
        "entity_id": eid, "diagnosis": cname, "reason": why, **rec}

    out["total_seconds"] = round(time.perf_counter() - t_start, 1)
    path = os.path.join(RESULTS, "clinical_unlearning.json")
    with open(path, "w") as fh:
        json.dump(out, fh, indent=2, default=float)
    print(f"\ntotal runtime {out['total_seconds'] / 60:.1f} min")
    print(f"written: {path}")
    return out


if __name__ == "__main__":
    main()
