"""Assign patient and recording identities to already-ingested recordings.

    python -m twin.backfill                 # 1 recording per patient (default)
    python -m twin.backfill --group-size 3  # synthetic multi-recording patients
    python -m twin.backfill --show EU1-000001-01

Idempotent: it clears and rebuilds the identity tables, and the assignment is
deterministic, so running it twice produces the same ids. It does not touch
the knowledge repository — entity ids and ingestion provenance are immutable
and this layer sits on top of them.
"""

from __future__ import annotations

import argparse

import numpy as np

from adapters.ecg import ECGAdapter
from twin.identity import IdentityStore, load_linkage

CONFIG = "config/challenge2021.yaml"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=CONFIG)
    ap.add_argument("--group-size", type=int, default=1,
                    help="recordings per synthetic patient; 1 (default) means "
                         "no invented linkage")
    ap.add_argument("--show", default=None, help="look up one display id")
    args = ap.parse_args()

    adapter = ECGAdapter(args.config)
    frame = adapter.load()
    windows = adapter.windows(frame)
    names = adapter.class_names()

    def labels_for(eid: int) -> list[str]:
        i = np.where(windows.entity_id == eid)[0]
        if len(i) == 0:
            return []
        return [names[int(c)]
                for c in np.flatnonzero(windows.y[int(i[0])] > 0.5)]

    store = IdentityStore()

    if args.show:
        eid = store.resolve(args.show)
        print(store.by_entity(eid) if eid else f"not found: {args.show}")
        return

    linkage = load_linkage()
    out = store.backfill(adapter, labels_for, group_size=args.group_size,
                         linkage=linkage)
    print(f"  recordings : {out['recordings']:,}")
    print(f"  patients   : {out['patients']:,}")
    print(f"  group size : {out['group_size']}")
    if out["linked_records"]:
        print(f"  real patient linkage: {out['linked_records']:,} records "
              f"across {', '.join(out['linked_sites'])}")
    print(f"  seconds    : {out['seconds']}")
    if out["synthetic_linkage"]:
        print("\n  WARNING: group-size > 1 invents patient linkage that does "
              "not exist\n  in this dataset. Use only to exercise the "
              "patient-history UI.")
    elif out["linked_records"]:
        print(f"\n  {', '.join(out['linked_sites'])} uses real patient "
              "identity recovered from PTB-XL.\n  The other sites ship no "
              "patient identifier, so they stay one\n  recording per patient "
              "and assert no linkage.")
    else:
        print("\n  One recording per patient. The Challenge 2021 release "
              "carries no patient\n  linkage, so no linkage is asserted.")

    page = store.search(page_size=4)
    print(f"\n  sample of {page['total']:,}:")
    for r in page["recordings"]:
        print(f"    {r['display_id']}  {r['owner']:10s} {r['group']} "
              f"{r['sensitivity']}  {','.join(r['diagnoses']) or '—'}")


if __name__ == "__main__":
    main()
