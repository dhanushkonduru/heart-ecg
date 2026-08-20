"""PhysioNet/CinC Challenge 2021 12-lead ECG adapter.

Raw format per record: a WFDB header (.hea) and an int16 waveform (.mat).

    HR05362 12 500 5000                     record, leads, Hz, samples
    HR05362.mat 16x1+24 1000.0(0)/mv ... I   gain(baseline)/units, lead name
    # Age: 49
    # Sex: Female
    # Dx: 425623009,426783006                SNOMED-CT diagnosis codes

Three things this adapter does that a plain loader would not:

1. It assembles one population from several source databases at once,
   offsetting entity ids so they stay unique. The sources were recorded at
   different hospitals, in different countries, on different equipment, and
   their diagnosis distributions differ by an order of magnitude — Ningbo
   contributes 12,670 sinus bradycardias to PTB-XL's 637, and no atrial
   fibrillation at all. That is what gives the four owners genuinely distinct
   populations rather than arbitrary slices of one.

2. It z-scores each lead within each record. Site-specific amplitude and gain
   signatures would otherwise make the owners trivially separable, and a
   separability result that rests on a recording-gain artefact would not
   survive contact with a real deployment. Removing it first means any
   separability that remains is physiological or demographic.

3. It resamples every source onto one rate with an anti-aliasing filter.
   Sources arrive at 500 Hz and 1000 Hz; naive decimation would fold
   high-frequency content down into the QRS band and do so differently per
   owner, manufacturing separability out of a preprocessing choice.
"""

from __future__ import annotations

import csv
import hashlib
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import loadmat
from scipy.signal import resample_poly

from .base import DomainAdapter, OwnerBlock, Windows

# The Challenge scores four pairs of codes as a single diagnosis. Merging them
# is not a simplification — it is what the benchmark defines.
EQUIVALENT = {
    "733534002": "164909002",   # complete LBBB  -> LBBB
    "713427006": "59118001",    # complete RBBB  -> RBBB
    "63593006": "284470004",    # SVPB           -> PAC
    "17338001": "427172004",    # VPB            -> PVC
}


class ECGAdapter(DomainAdapter):

    def __init__(self, config_path: str):
        super().__init__(config_path)
        self._classes: list[str] | None = None
        self._abbr: dict[str, str] = {}
        self._labels: dict[int, np.ndarray] = {}   # entity_id -> multi-hot
        self._site_of: dict[int, str] = {}         # entity_id -> source name

    # ------------------------------------------------------------- classes
    def _load_classes(self) -> None:
        """The 26 scored diagnoses, in the mapping file's order."""
        path = self.cfg["source"]["dx_mapping"]
        rows = list(csv.DictReader(open(path)))
        seen: list[str] = []
        for row in rows:
            code = EQUIVALENT.get(row["SNOMEDCTCode"], row["SNOMEDCTCode"])
            if code not in seen:
                seen.append(code)
        # Name each class after its canonical code's own row. Taking the first
        # abbreviation encountered would label the merged classes after the
        # subsumed member — "CLBBB" for what is scored as LBBB.
        self._abbr = {r["SNOMEDCTCode"]: r["Abbreviation"] for r in rows
                      if r["SNOMEDCTCode"] not in EQUIVALENT}
        self._classes = seen

    @property
    def classes(self) -> list[str]:
        if self._classes is None:
            self._load_classes()
        return self._classes                        # type: ignore[return-value]

    @property
    def n_classes(self) -> int:
        return len(self.classes)

    # Standard 12-lead order, as written in every record's header. Named so
    # that an attribution report reads "V1, aVR" rather than "f_6, f_3".
    active_channels = ["I", "II", "III", "aVR", "aVL", "aVF",
                       "V1", "V2", "V3", "V4", "V5", "V6"]

    def class_names(self) -> list[str]:
        return [self._abbr[c] for c in self.classes]

    # ---------------------------------------------------------- raw reading
    @staticmethod
    def _read_header(path: Path) -> dict:
        lines = path.read_text().splitlines()
        first = lines[0].split()
        n_sig, fs, n_samp = int(first[1]), float(first[2]), int(first[3])

        gains, baselines = [], []
        for line in lines[1:1 + n_sig]:
            field = line.split()[2]                  # e.g. "1000.0(0)/mv"
            gain, _, rest = field.partition("(")
            base = rest.split(")")[0] if rest else "0"
            gains.append(float(gain) or 1.0)
            baselines.append(float(base or 0))

        dx: list[str] = []
        for line in lines[1 + n_sig:]:
            if line.startswith("# Dx:"):
                dx = [c.strip() for c in line[5:].split(",") if c.strip()]
        return {"fs": fs, "n_samples": n_samp, "gain": np.array(gains),
                "baseline": np.array(baselines), "dx": dx}

    def _read_record(self, hea: Path, target_hz: int,
                     n_out: int) -> np.ndarray | None:
        """One record as (n_out, n_leads) float32, or None if unusable."""
        meta = self._read_header(hea)
        mat = hea.with_suffix(".mat")
        if not mat.exists():
            return None

        raw = np.asarray(loadmat(mat)["val"], dtype=np.float64)   # (leads, T)
        if raw.shape[0] != len(meta["gain"]):
            return None

        # ADC counts -> millivolts.
        sig = (raw - meta["baseline"][:, None]) / meta["gain"][:, None]

        fs = int(round(meta["fs"]))
        if fs != target_hz:
            g = np.gcd(fs, target_hz)
            sig = resample_poly(sig, target_hz // g, fs // g, axis=1)

        if sig.shape[1] < n_out:
            return None                              # too short to use
        sig = sig[:, :n_out]                         # leading window

        if not np.isfinite(sig).all():
            return None

        # Per-lead z-score within the record (see module docstring, point 2).
        mu = sig.mean(axis=1, keepdims=True)
        sd = sig.std(axis=1, keepdims=True)
        sig = (sig - mu) / np.maximum(sd, 1e-6)

        return sig.T.astype(np.float32)              # (T, leads)

    # ------------------------------------------------------------- loading
    def _cache_path(self) -> Path:
        """Decoding 12,000 records takes minutes; the experiments load the
        adapter repeatedly, so the decoded population is cached against the
        settings that produced it.

        The per-site file count is part of the key. Entity ids are assigned in
        the order records decode, so a cache built while a download was still
        in flight describes a different population under the same config, and
        silently reusing it would attach the wrong labels to the wrong ids.
        """
        src = self.cfg["source"]
        root = Path(src["path"])
        counts = [len(list((root / s["name"]).rglob("*.mat")))
                  for s in src["sites"]]
        key = repr([src["path"], src["sites"], self.cfg["signal"],
                    sorted(self.classes), counts,
                    src.get("records_per_site", 0)]).encode()
        digest = hashlib.sha1(key).hexdigest()[:12]
        return Path(src["path"]) / "_cache" / f"pop_{digest}.npz"

    def load(self) -> pd.DataFrame:
        sig_cfg = self.cfg["signal"]
        target_hz = int(sig_cfg["resample_hz"])
        n_out = int(round(float(sig_cfg["seconds"]) * target_hz))
        root = Path(self.cfg["source"]["path"])

        cache = self._cache_path()
        if cache.exists():
            z = np.load(cache, allow_pickle=True)
            waves, ids, labels = z["waves"], z["entity_id"], z["labels"]
            sites = [str(s) for s in z["site"]]
            stems = ([str(s) for s in z["stem"]] if "stem" in z.files
                     else [""] * len(ids))
        else:
            waves_l, ids_l, labels_l, sites_l, stems_l = [], [], [], [], []
            index = {c: i for i, c in enumerate(self.classes)}

            # Balancing the sites is a deliberate choice, not a convenience.
            # Owner influence and membership-inference AUC both move with the
            # number of records an owner contributed, so an unequal population
            # would confound "this site was forgotten" with "this site was
            # small". The cap is applied to a sorted list, so the population is
            # the same whatever order the download happened to arrive in.
            cap = int(self.cfg["source"].get("records_per_site", 0))

            for site in self.cfg["source"]["sites"]:
                name, offset = site["name"], int(site["id_offset"])
                heas = sorted((root / name).rglob("*.hea"))
                heas = [h for h in heas if h.with_suffix(".mat").exists()]
                if cap:
                    heas = heas[:cap]
                kept = 0
                for hea in heas:
                    sig = self._read_record(hea, target_hz, n_out)
                    if sig is None:
                        continue
                    y = np.zeros(len(self.classes), dtype=np.float32)
                    for code in self._read_header(hea)["dx"]:
                        j = index.get(EQUIVALENT.get(code, code))
                        if j is not None:
                            y[j] = 1.0
                    waves_l.append(sig)
                    ids_l.append(offset + kept)
                    labels_l.append(y)
                    sites_l.append(name)
                    # The source record's own stem, kept so an entity_id can
                    # be traced back to the file it came from. Recovering
                    # upstream metadata (PTB-XL patient linkage, for one)
                    # needs that mapping and it is cheap to carry.
                    stems_l.append(hea.stem)
                    kept += 1
                print(f"  {name}: {kept} usable records of {len(heas)}")

            if not waves_l:
                raise FileNotFoundError(
                    f"no usable records under {root} — run "
                    f"`python -m data.fetch_ecg --fetch` first")

            waves = np.stack(waves_l)                       # (N, T, leads)
            ids = np.asarray(ids_l, dtype=np.int64)
            labels = np.stack(labels_l)                     # (N, C)
            sites = sites_l
            stems = stems_l
            cache.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(cache, waves=waves, entity_id=ids,
                                labels=labels, site=np.array(sites),
                                stem=np.array(stems))

        self._labels = {int(e): labels[i] for i, e in enumerate(ids)}
        self._site_of = {int(e): sites[i] for i, e in enumerate(ids)}
        self.stem_of = {int(e): stems[i] for i, e in enumerate(ids)}

        n_rec, n_t, n_lead = waves.shape
        frame = pd.DataFrame(
            waves.reshape(-1, n_lead),
            columns=[f"f_{i}" for i in range(n_lead)])
        frame.insert(0, "entity_id", np.repeat(ids, n_t))
        frame.insert(1, "t", np.tile(np.arange(n_t, dtype=np.int32), n_rec))
        # The base contract wants a single scalar `target` per row and the task
        # is multi-label, so this column carries the *primary* (first scored)
        # diagnosis and exists to keep the frame self-describing. The vector
        # the model is actually trained against is attached in `windows`.
        primary = np.array([int(l.argmax()) if l.any() else -1
                            for l in labels], dtype=np.int16)
        frame["target"] = np.repeat(primary, n_t)
        return frame

    def separability_features(self, w: Windows) -> np.ndarray:
        """Shape statistics per lead, because the level carries nothing here.

        Every lead is z-scored within its recording, so the window mean — the
        default feature — is zero by construction and a probe using it calls
        every partition inseparable. What survives z-scoring is morphology and
        rate: how peaked the trace is, how often it crosses its own baseline,
        how much high-frequency content it carries, and where its percentiles
        sit. Those are the quantities that actually differ between a German
        outpatient cohort and an American emergency department.

        Nine statistics per lead, 108 features. Deliberately weak, like the
        default: if a linear model can separate the owners on summary
        statistics, a deep network certainly has.
        """
        x = w.x                                        # (n, T, leads)
        dx = np.abs(np.diff(x, axis=1)).mean(axis=1)   # high-frequency energy
        zc = ((x[:, :-1, :] * x[:, 1:, :]) < 0).mean(axis=1)
        pct = np.percentile(x, [5, 25, 50, 75, 95], axis=1)   # (5, n, leads)
        pct = pct.transpose(1, 0, 2).reshape(len(x), -1)
        sd = x.std(axis=1)
        with np.errstate(invalid="ignore", divide="ignore"):
            centred = x - x.mean(axis=1, keepdims=True)
            m4 = (centred ** 4).mean(axis=1)
            kurt = m4 / np.maximum(sd, 1e-9) ** 4
        feats = np.concatenate([sd, kurt, dx, zc, pct], axis=1)
        # A disconnected electrode leaves a flat lead whose kurtosis is
        # undefined; treat it as a zero feature rather than dropping the
        # record, since the flatness is itself informative.
        return np.nan_to_num(feats, nan=0.0, posinf=0.0, neginf=0.0)

    def knowledge_rows(self, frame: pd.DataFrame) -> pd.DataFrame:
        """One knowledge object per recording, not per sample.

        A recording is the unit a patient consents to and can withdraw; its
        500 samples are not separately consented to and cannot be separately
        erased. Stamping per sample would turn 12,000 objects into 6,000,000
        without making a single erasure request more precise.
        """
        first = frame.groupby("entity_id", sort=True).first().reset_index()
        length = frame.groupby("entity_id", sort=True).size().to_numpy()
        first["t"] = length          # samples in the recording, not an index
        return first[["entity_id", "t", "target"]]

    # ------------------------------------------------------------- windows
    def windows(self, frame: pd.DataFrame) -> Windows:
        """Sliding windows within each record.

        `y` is (n, n_classes) here rather than (n,): the label is a vector of
        independent diagnoses, and the Bernoulli head's log-likelihood is the
        sum over that vector. Windows inherit their record's labels, which is
        why the held-out split must be by record and never by window.
        """
        win = int(self.cfg["task"]["window"])
        stride = int(self.cfg["task"]["stride"])
        feats = [c for c in frame.columns if c.startswith("f_")]

        ids = frame["entity_id"].to_numpy()
        n_t = int(frame["t"].max()) + 1
        n_rec = len(ids) // n_t
        entity = ids[::n_t]

        waves = frame[feats].to_numpy(dtype=np.float32).reshape(
            n_rec, n_t, len(feats))

        starts = np.arange(0, n_t - win + 1, stride)
        if len(starts) == 0:
            raise ValueError(f"window {win} exceeds record length {n_t}")

        # (n_rec, n_win, win, n_lead) -> flatten the first two axes.
        x = np.stack([waves[:, s:s + win, :] for s in starts], axis=1)
        x = x.reshape(-1, win, len(feats))

        y = np.stack([self._labels[int(e)] for e in entity])
        y = np.repeat(y, len(starts), axis=0)
        eid = np.repeat(entity, len(starts))
        t_end = np.tile(starts + win, n_rec)

        return Windows(x=np.ascontiguousarray(x), y=y,
                       entity_id=eid, t_end=t_end)

    # --------------------------------------------------------------- probe
    def probe(self, model, windows: Windows) -> dict[str, float]:
        """Replay windows through the model and measure prediction quality.

        `error` is the mean per-window negative log-likelihood — the same
        quantity the unlearning objectives move, and defined for any subset,
        including ones in which a diagnosis never occurs. AUROC would not be:
        an owner's forget set can easily contain no positives for some class,
        and the verification engine must never divide by an undefined number.
        Macro AUROC is reported alongside for readability only.
        """
        import torch

        keys = ("error", "nll", "macro_auroc", "brier")
        if len(windows) == 0:
            return {k: float("nan") for k in keys} | {"n": 0}

        model.eval()
        device = next(model.parameters()).device
        nlls, probs = [], []
        with torch.no_grad():
            for i in range(0, len(windows), 1024):
                xb = torch.from_numpy(windows.x[i:i + 1024]).to(device)
                yb = torch.from_numpy(windows.y[i:i + 1024]).to(device)
                nlls.append(model.nll(xb, yb).cpu().numpy())
                probs.append(torch.sigmoid(model(xb)).cpu().numpy())
        nll = float(np.concatenate(nlls).mean())
        p = np.concatenate(probs)
        y = windows.y

        brier = float(np.mean((p - y) ** 2))
        aurocs = [_auroc(y[:, c], p[:, c]) for c in range(y.shape[1])]
        aurocs = [a for a in aurocs if a == a]
        macro = float(np.mean(aurocs)) if aurocs else float("nan")

        return {"error": nll, "nll": nll, "macro_auroc": macro,
                "brier": brier, "n": int(len(windows))}

    # --------------------------------------------------------------- owners
    def owners(self) -> list[OwnerBlock]:
        """Ownership blocks resolved by source database rather than by a
        contiguous unit range: a site contributes however many records survived
        decoding, which is not known until the population is loaded."""
        _ = self.frame                       # ensures _site_of is populated
        blocks = []
        for spec in self.cfg["ownership"]:
            members = sorted(e for e, s in self._site_of.items()
                             if s == spec["site"])
            if "fraction" in spec:
                # Used only by the entangled configuration, which splits one
                # site between two owners to produce the infeasible case.
                #
                # The split is a seeded shuffle, not a slice of the sorted
                # ids. Record ids follow file order, which follows acquisition
                # order, so a sorted slice is a split by *when the recording
                # was made* — and that is genuinely separable: the first and
                # second halves of one site measured 0.23 apart, against 0.09
                # for a true random draw of the same records. A failure case
                # built on a sorted slice would therefore be testing batch
                # drift and reporting it as owner separability.
                lo, hi = spec["fraction"]
                order = np.random.default_rng(
                    int(self.cfg.get("seed", 42))).permutation(len(members))
                a, b = int(lo * len(members)), int(hi * len(members))
                members = [members[i] for i in sorted(order[a:b])]
            blocks.append(OwnerBlock(
                owner=spec["owner"], department=spec["department"],
                sensitivity=spec["sensitivity"], contract=spec["contract"],
                unlearning_group=spec["unlearning_group"],
                entity_ids=members,
            ))
        return blocks


def _auroc(y: np.ndarray, p: np.ndarray) -> float:
    """Rank-based AUROC; NaN when only one class is present."""
    pos, neg = y > 0.5, y <= 0.5
    n_p, n_n = int(pos.sum()), int(neg.sum())
    if n_p == 0 or n_n == 0:
        return float("nan")
    order = p.argsort()
    ranks = np.empty(len(p), dtype=np.float64)
    ranks[order] = np.arange(1, len(p) + 1)
    return float((ranks[pos].sum() - n_p * (n_p + 1) / 2) / (n_p * n_n))
