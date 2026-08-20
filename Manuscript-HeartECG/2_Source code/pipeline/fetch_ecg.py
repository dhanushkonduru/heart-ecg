"""Fetch PhysioNet/CinC Challenge 2021 12-lead ECG data.

The challenge training set is eight source databases recorded at different
hospitals, in different countries, on different equipment. That is what makes
it the cardiology analogue of the C-MAPSS multi-subset fleet: ownership is
grounded in the physical recording setup rather than assigned arbitrarily.
Four sources are used here, listed in SOURCES below.

    python -m data.fetch_ecg --index          # enumerate, cache the record list
    python -m data.fetch_ecg --fetch -n 3000  # .hea + .mat for a subsample

The subsample is seeded and drawn uniformly from each source's full record
list, so its label distribution matches the population's; there is no need to
pull all 77,000 records to know what is in them. Enumeration is cached under
_index/ because the server's directory listings are rate-limited and cost far
more than the sampled download that follows.

Licence: Creative Commons Attribution 4.0 International. Open access; no
credentialing required.
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import re
import sys
import threading
import urllib.error
import urllib.request
from pathlib import Path

BASE = "https://physionet.org/files/challenge-2021/1.0.3/training"
ROOT = Path(__file__).resolve().parent / "challenge2021"
INDEX = ROOT / "_index"

# Directory names as they appear on the server. Note the underscore in
# chapman_shaoxing — the published paper hyphenates it, the server does not.
SOURCES = (
    "ptb-xl",            # Physikalisch-Technische Bundesanstalt, Germany
    "georgia",           # Emory / Georgia, southeastern United States
    "chapman_shaoxing",  # Chapman University + Shaoxing People's Hospital, China
    "ningbo",            # Ningbo First Hospital, China
)

_LINK = re.compile(r'href="([A-Za-z0-9_-]+\.hea)"')
_print_lock = threading.Lock()


def _get(url: str, retries: int = 4) -> bytes:
    """GET with retry. PhysioNet resets connections under parallel load; one
    failed record must not abort the whole fetch."""
    last: Exception | None = None
    for _ in range(retries):
        try:
            req = urllib.request.Request(
                url, headers={"User-Agent": "heart-forget/1.0 (research)"})
            with urllib.request.urlopen(req, timeout=60) as resp:
                return resp.read()
        except urllib.error.HTTPError as exc:
            if exc.code == 404:                # genuinely absent, do not retry
                raise RuntimeError(f"404 {url}") from exc
            last = exc
        except (urllib.error.URLError, OSError, TimeoutError) as exc:
            last = exc
    raise RuntimeError(f"failed after {retries} attempts: {url}") from last


def _log(msg: str) -> None:
    with _print_lock:
        print(msg, flush=True)


# --------------------------------------------------------------- enumeration
def build_index(source: str, probe_limit: int = 200) -> list[tuple[str, str]]:
    """Every (group, stem) in one source, cached to _index/<source>.txt.

    Records are split across gN/ subdirectories of 1000; probe upward until one
    404s rather than hardcoding the count.
    """
    cache = INDEX / f"{source}.txt"
    if cache.exists():
        rows = [tuple(line.split("/", 1))
                for line in cache.read_text().split() if line]
        _log(f"{source}: {len(rows)} records (cached)")
        return rows                                     # type: ignore[return-value]

    out: list[tuple[str, str]] = []
    for i in range(1, probe_limit + 1):
        group = f"g{i}"
        try:
            html = _get(f"{BASE}/{source}/{group}/", retries=2)
        except RuntimeError:
            break
        stems = sorted({m.group(1)[:-4] for m in
                        _LINK.finditer(html.decode("utf-8", "replace"))})
        out.extend((group, s) for s in stems)
        _log(f"  {source}/{group}: {len(stems)} records ({len(out)} total)")

    INDEX.mkdir(parents=True, exist_ok=True)
    cache.write_text("\n".join(f"{g}/{s}" for g, s in out))
    _log(f"{source}: {len(out)} records indexed")
    return out


# ---------------------------------------------------------------- downloads
def _fetch_one(source: str, group: str, stem: str, ext: str) -> None:
    dest = ROOT / source / group / f"{stem}.{ext}"
    if dest.exists() and dest.stat().st_size > 0:
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    data = _get(f"{BASE}/{source}/{group}/{stem}.{ext}")
    tmp = dest.with_suffix(dest.suffix + ".part")
    tmp.write_bytes(data)
    tmp.rename(dest)          # atomic, so an interrupted run leaves no stub


def fetch(jobs: list[tuple[str, str, str, str]], workers: int,
          label: str) -> int:
    done = failed = 0
    with cf.ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(_fetch_one, *j): j for j in jobs}
        for fut in cf.as_completed(futures):
            try:
                fut.result()
            except Exception as exc:                       # noqa: BLE001
                failed += 1
                if failed <= 5:
                    _log(f"  ! {futures[fut][2]}: {exc}")
            done += 1
            if done % 2000 == 0 or done == len(jobs):
                _log(f"  {label}: {done}/{len(jobs)}"
                     + (f"  ({failed} failed)" if failed else ""))
    return failed


def pass_fetch(workers: int, per_source: int, seed: int) -> None:
    import numpy as np

    rng = np.random.default_rng(seed)
    for source in SOURCES:
        records = build_index(source)
        if not records:
            sys.exit(f"no records indexed for {source}")
        if per_source and len(records) > per_source:
            idx = sorted(rng.choice(len(records), per_source, replace=False))
            records = [records[i] for i in idx]
        jobs = [(source, g, s, ext) for g, s in records
                for ext in ("hea", "mat")]
        _log(f"{source}: {len(records)} records, {len(jobs)} files "
             f"(~{len(records) * 0.12:.0f} MB)")
        fetch(jobs, workers, source)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--index", action="store_true",
                    help="enumerate and cache record lists only")
    ap.add_argument("--fetch", action="store_true",
                    help="download a subsample of headers and waveforms")
    ap.add_argument("-n", "--per-source", type=int, default=3000,
                    help="records per source; 0 for all")
    ap.add_argument("-w", "--workers", type=int, default=48)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    if not (args.index or args.fetch):
        ap.error("choose --index and/or --fetch")
    if args.index:
        for source in SOURCES:
            build_index(source)
    if args.fetch:
        pass_fetch(args.workers, args.per_source, args.seed)


if __name__ == "__main__":
    main()
