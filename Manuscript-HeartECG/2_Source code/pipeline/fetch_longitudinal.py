"""Fetch PTB-XL recordings belonging to patients who have more than one.

    python -m data.fetch_longitudinal --plan     # what would be downloaded
    python -m data.fetch_longitudinal --fetch

Why this exists. The Challenge 2021 repackaging of PTB-XL keeps age, sex and
diagnosis in each header and drops `patient_id`, so two recordings from one
person are indistinguishable from two recordings from two people. That is why
the identity backfill assigns one recording per patient and asserts no
linkage.

PTB-XL's own release does carry it: 21,799 recordings from 18,869 patients,
2,111 of whom have between 2 and 10 recordings, with `recording_date`
preserved for longitudinal use. The Challenge record `HR#####` is PTB-XL
`ecg_id` #####, which this module verifies on a sample by cross-checking age
and sex before trusting the mapping.

Recovering the linkage is what makes the single-patient erasure boundary
measurable rather than merely asserted: with real multi-recording patients,
separability can be measured *as a function of how much one patient
contributed*, instead of being argued from the site-level number.

Only PTB-XL is affected. Georgia, Chapman-Shaoxing and Ningbo ship no patient
identifier at all, so those sites stay one-recording-per-patient and the
console must say so rather than implying otherwise.
"""

from __future__ import annotations

import argparse
import csv
import glob
import os
import re
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path

from data.fetch_ecg import ROOT, fetch

PTBXL_META = "https://physionet.org/files/ptb-xl/1.0.3/ptbxl_database.csv"
META_PATH = Path("data/ptbxl_patients.csv")
SOURCE = "ptb-xl"

# How many patients to take at each recording count. Fewer patients exist at
# the high end than the low end, so the plan takes everything available above
# n=3 and caps the abundant buckets.
QUOTA = {2: 150, 3: 150, 4: 999, 5: 999, 6: 999,
         7: 999, 8: 999, 9: 999, 10: 999}


def ensure_meta() -> Path:
    if META_PATH.exists() and META_PATH.stat().st_size > 0:
        return META_PATH
    META_PATH.parent.mkdir(parents=True, exist_ok=True)
    print(f"  downloading {PTBXL_META}")
    req = urllib.request.Request(
        PTBXL_META, headers={"User-Agent": "heart-forget/1.0 (research)"})
    with urllib.request.urlopen(req, timeout=120) as resp:
        data = resp.read()

    # Keep only the columns needed, so the file committed alongside the code
    # is small and its purpose is obvious.
    rows = list(csv.DictReader(data.decode("utf8").splitlines()))
    with open(META_PATH, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["ecg_id", "patient_id", "recording_date", "age", "sex"])
        for r in rows:
            w.writerow([r["ecg_id"], int(float(r["patient_id"])),
                        r["recording_date"], r["age"], r["sex"]])
    print(f"  wrote {META_PATH} ({len(rows):,} rows)")
    return META_PATH


def verify_mapping(rows: list[dict], sample: int = 6) -> bool:
    """Confirm HR##### == ecg_id ##### by cross-checking age and sex.

    The mapping is an inference about how the Challenge repackaged PTB-XL, so
    it is checked against headers already on disk rather than assumed.
    """
    by_ecg = {int(r["ecg_id"]): r for r in rows}
    checked = ok = 0
    for hea in sorted(glob.glob(f"{ROOT}/{SOURCE}/*/*.hea"))[::400]:
        stem = os.path.basename(hea)[:-4]
        if not stem.startswith("HR"):
            continue
        e = by_ecg.get(int(stem[2:]))
        if e is None:
            continue
        txt = open(hea).read()
        m_age = re.search(r"# Age: (\S+)", txt)
        m_sex = re.search(r"# Sex: (\S+)", txt)
        if not (m_age and m_sex):
            continue
        checked += 1
        age_ok = (m_age.group(1) == "NaN" or not e["age"] or
                  abs(float(m_age.group(1)) - float(e["age"])) < 1e-6)
        sex_ok = (m_sex.group(1).lower().startswith("f")) == (e["sex"] == "1")
        ok += bool(age_ok and sex_ok)
        if checked >= sample:
            break
    print(f"  mapping check: {ok}/{checked} headers agree on age and sex")
    return checked > 0 and ok == checked


def plan() -> tuple[dict[int, list[str]], dict]:
    rows = list(csv.DictReader(open(ensure_meta())))
    if not verify_mapping(rows):
        raise SystemExit("HR#### -> ecg_id mapping failed verification; "
                         "refusing to fetch against an unverified mapping")

    counts = Counter(int(r["patient_id"]) for r in rows)
    by_pat: dict[int, list[str]] = defaultdict(list)
    for r in rows:
        p = int(r["patient_id"])
        if counts[p] >= 2:
            by_pat[p].append("HR%05d" % int(r["ecg_id"]))

    taken: dict[int, list[str]] = {}
    used = Counter()
    for p, stems in sorted(by_pat.items()):
        n = len(stems)
        if used[n] < QUOTA.get(n, 0):
            taken[p] = sorted(stems)
            used[n] += 1

    return taken, {"patients": len(taken),
                   "records": sum(len(v) for v in taken.values()),
                   "by_n": dict(sorted(used.items()))}


def group_of(stem: str) -> str:
    """Challenge groups PTB-XL records in folders of 1000: g1 = HR00001.."""
    return f"g{(int(stem[2:]) - 1) // 1000 + 1}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fetch", action="store_true")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    taken, summary = plan()
    print(f"\n  patients : {summary['patients']}")
    print(f"  records  : {summary['records']}")
    print("  by recordings-per-patient:")
    for n, k in summary["by_n"].items():
        print(f"    n={n:<3} {k:4d} patients  ({k * n:5d} records)")

    jobs, have = [], 0
    for stems in taken.values():
        for s in stems:
            g = group_of(s)
            for ext in ("hea", "mat"):
                dest = ROOT / SOURCE / g / f"{s}.{ext}"
                if dest.exists() and dest.stat().st_size > 0:
                    have += 1
                else:
                    jobs.append((SOURCE, g, s, ext))

    print(f"\n  already on disk : {have} files")
    print(f"  to download     : {len(jobs)} files "
          f"(~{len(jobs) * 0.12:.0f} MB)")
    if not args.fetch:
        print("\n  dry run — pass --fetch to download")
        return

    failed = fetch(jobs, args.workers, "longitudinal")
    print(f"  done, {failed} failed")


if __name__ == "__main__":
    main()
