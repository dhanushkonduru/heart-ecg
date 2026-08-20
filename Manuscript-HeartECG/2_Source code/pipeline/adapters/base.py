"""Domain adapter interface.

This is the single domain-specific seam in the system. Everything downstream
— the knowledge manager, the unlearning engine, the verification engine and
the deployment gate — operates on the standard frame produced here and never
learns what kind of machine the numbers came from.

To support a new asset class (wind turbines, boilers, photovoltaic strings)
write one config file and one subclass of DomainAdapter. Nothing else changes.
"""

from __future__ import annotations

import abc
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
import yaml


# The standard frame every adapter must emit:
#   entity_id : int    which physical asset this row came from
#   t         : int    monotonic time index within that asset's history
#   f_0..f_n  : float  sensor feature vector
#   target    : float  the quantity being predicted
STANDARD_COLUMNS = ("entity_id", "t", "target")


@dataclass
class Windows:
    """Sliding windows ready for a sequence model."""

    x: np.ndarray            # (n, window, n_features)
    y: np.ndarray            # (n,)
    entity_id: np.ndarray    # (n,) which asset each window belongs to
    t_end: np.ndarray        # (n,) end cycle of each window

    def __len__(self) -> int:
        return len(self.y)

    def subset(self, mask: np.ndarray) -> "Windows":
        return Windows(self.x[mask], self.y[mask],
                       self.entity_id[mask], self.t_end[mask])

    def for_entities(self, entity_ids) -> "Windows":
        wanted = np.isin(self.entity_id, np.asarray(list(entity_ids)))
        return self.subset(wanted)


@dataclass
class OwnerBlock:
    """One owner's slice of the fleet, as declared in the config."""

    owner: str
    department: str
    sensitivity: str
    contract: str
    unlearning_group: str
    entity_ids: list[int] = field(default_factory=list)


class DomainAdapter(abc.ABC):
    """Maps a raw dataset onto the standard frame, and defines how forgetting
    is measured for this domain."""

    def __init__(self, config_path: str):
        with open(config_path) as fh:
            self.cfg: dict[str, Any] = yaml.safe_load(fh)
        self.name: str = self.cfg["domain"]
        self._frame: pd.DataFrame | None = None

    # ------------------------------------------------------------ required
    @abc.abstractmethod
    def load(self) -> pd.DataFrame:
        """Return the standard frame: entity_id, t, f_*, target."""

    @abc.abstractmethod
    def windows(self, frame: pd.DataFrame) -> Windows:
        """Turn the standard frame into model-ready sliding windows."""

    @abc.abstractmethod
    def probe(self, model, windows: Windows) -> dict[str, float]:
        """Measure how well the model predicts these windows.

        Returns at least {'error': float} where larger means worse. The
        verification engine uses this and nothing else to decide whether an
        asset has been forgotten — which is what keeps it domain-agnostic.
        """

    # ------------------------------------------------------------ provided
    def separability_features(self, w: "Windows") -> np.ndarray:
        """Summary features the feasibility probe should separate owners on.

        The mean over the window by default, which is right when the level of
        a channel is the signal — a degrading engine reads hotter. It is wrong
        wherever preprocessing has removed the level on purpose: a waveform
        z-scored per recording has mean zero by construction, and a probe run
        on that feature reports every partition as inseparable no matter how
        different the owners are. Domains in that position override this.
        """
        return w.x.mean(axis=1)

    def knowledge_rows(self, frame: pd.DataFrame) -> pd.DataFrame:
        """The rows the knowledge manager should promote to knowledge objects.

        One object per frame row by default, which is right when a row is a
        meaningful unit of consent — a sensor reading from an owner's machine.
        A domain whose rows are sub-units of the thing actually consented to
        overrides this: a patient consents to the use of an ECG recording, not
        of its ten-millisecond samples, so stamping provenance per sample
        would inflate the repository a thousandfold without making any
        erasure request more precise.
        """
        return frame

    @property
    def frame(self) -> pd.DataFrame:
        if self._frame is None:
            self._frame = self.load()
            self._validate(self._frame)
        return self._frame

    @property
    def feature_columns(self) -> list[str]:
        return [c for c in self.frame.columns if c.startswith("f_")]

    def owners(self) -> list[OwnerBlock]:
        """Ownership blocks from the config, resolved to entity ids."""
        blocks = []
        for spec in self.cfg["ownership"]:
            lo, hi = spec["units"]
            blocks.append(OwnerBlock(
                owner=spec["owner"],
                department=spec["department"],
                sensitivity=spec["sensitivity"],
                contract=spec["contract"],
                unlearning_group=spec["unlearning_group"],
                entity_ids=list(range(lo, hi + 1)),
            ))
        return blocks

    def owner_of(self, entity_id: int) -> OwnerBlock:
        for block in self.owners():
            if entity_id in block.entity_ids:
                return block
        raise KeyError(f"entity {entity_id} belongs to no declared owner")

    def group_entities(self, unlearning_group: str) -> list[int]:
        """Resolve an unlearning group to its entity ids — the operation an
        erasure request performs, here without the database."""
        for block in self.owners():
            if block.unlearning_group == unlearning_group:
                return block.entity_ids
        raise KeyError(f"unknown unlearning group {unlearning_group!r}")

    def strength_for(self, sensitivity: str) -> float:
        return float(self.cfg["sensitivity_strength"][sensitivity])

    # ------------------------------------------------------------ internal
    @staticmethod
    def _validate(frame: pd.DataFrame) -> None:
        missing = [c for c in STANDARD_COLUMNS if c not in frame.columns]
        if missing:
            raise ValueError(f"adapter emitted frame missing {missing}")
        if not any(c.startswith("f_") for c in frame.columns):
            raise ValueError("adapter emitted frame with no f_* feature "
                             "columns")
        if frame.isna().any().any():
            raise ValueError("adapter emitted frame containing NaN")
