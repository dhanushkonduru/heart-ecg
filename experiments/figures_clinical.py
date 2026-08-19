"""Generate FIG 8 and FIG 9 from results/clinical_unlearning.json.

FIG 8  site decodability from the internal representation, before and after
       the withdrawing site is removed
FIG 9  physiological plausibility of the evidence behind confident calls

Run:  python -m experiments.figures_clinical
"""

from __future__ import annotations

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

RESULTS = "results"
NAVY, BLUE, ACCENT, GREEN, GRAY = (
    "#16324F", "#1F5F8B", "#B3541E", "#1E6B45", "#5A6B7B")

plt.rcParams.update({
    "font.family": "sans-serif", "font.size": 9,
    "axes.edgecolor": "#C8D6E2", "axes.labelcolor": NAVY,
    "xtick.color": GRAY, "ytick.color": GRAY,
    "axes.titlecolor": NAVY, "figure.dpi": 160,
    "axes.spines.top": False, "axes.spines.right": False,
})


def load() -> dict:
    with open(os.path.join(RESULTS, "clinical_unlearning.json")) as fh:
        return json.load(fh)


def fig8(d: dict) -> None:
    e = d["exp11_site_decodability"]
    before, after = e["deployed"], e["after_removal"]
    withdrawn = e["withdrawn_owner"]

    owners = list(before["per_owner_auc"].keys())
    b = [before["per_owner_auc"][o] for o in owners]
    a = [after["per_owner_auc"][o] for o in owners]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.4, 3.5),
                                   gridspec_kw={"width_ratios": [1.5, 1]})

    x = np.arange(len(owners))
    w = 0.36
    ax1.bar(x - w / 2, b, w, label="deployed model", color=BLUE)
    ax1.bar(x + w / 2, a, w, label=f"after {withdrawn} removed", color=ACCENT)
    ax1.axhline(0.5, color=GRAY, ls="--", lw=1)
    ax1.text(-0.45, 0.515, "chance", fontsize=8, color=GRAY, ha="left")

    for i, o in enumerate(owners):
        ax1.text(i - w / 2, b[i] + 0.012, f"{b[i]:.3f}", ha="center",
                 fontsize=7.5, color=NAVY)
        ax1.text(i + w / 2, a[i] + 0.012, f"{a[i]:.3f}", ha="center",
                 fontsize=7.5, color=ACCENT)

    # The withdrawn site is named on the axis rather than inside the bar,
    # where dark italic text on a dark fill was unreadable and clipped.
    ax1.set_xticks(x)
    ax1.set_xticklabels([o.replace("Site ", "") +
                         ("\n(withdrawn)" if o == withdrawn else "")
                         for o in owners])
    ax1.set_ylim(0, 1.0)
    ax1.set_ylabel("one-vs-rest AUC")
    ax1.set_title("(a) Site identity recovered from the representation",
                  fontsize=9.5, loc="left")
    ax1.legend(frameon=False, fontsize=8, loc="upper right")

    bars = ["chance", "untrained\narchitecture", "deployed\nmodel",
            "after\nremoval"]
    vals = [before["chance"], d["exp11_site_decodability"]["untrained_floor"]
            ["macro_balanced_accuracy"], before["macro_balanced_accuracy"],
            after["macro_balanced_accuracy"]]
    cols = [GRAY, "#9BB3C7", BLUE, ACCENT]
    ax2.bar(bars, vals, color=cols, width=0.62)
    for i, v in enumerate(vals):
        ax2.text(i, v + 0.012, f"{v:.3f}", ha="center", fontsize=8,
                 color=NAVY)
    ax2.set_ylim(0, 0.62)
    ax2.set_ylabel("macro balanced accuracy")
    ax2.set_title("(b) Removal barely moves it", fontsize=9.5, loc="left")
    ax2.tick_params(axis="x", labelsize=7.5)

    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS, "fig8_decodability.png"),
                bbox_inches="tight")
    plt.close(fig)
    print("  fig8 ok")


def fig9(d: dict) -> None:
    p = d["exp12_lead_plausibility"]
    per = p["per_code"]
    codes = sorted(per, key=lambda c: per[c]["fraction"] or 0)
    frac = [per[c]["fraction"] or 0 for c in codes]
    lab = [f"{per[c]['plausible']}/{per[c]['examined']}" for c in codes]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.4, 3.2),
                                   gridspec_kw={"width_ratios": [1.35, 1]})

    y = np.arange(len(codes))
    cols = [ACCENT if f < 0.9 else BLUE for f in frac]
    ax1.barh(y, frac, color=cols, height=0.6)
    ax1.axvline(1.0, color=GREEN, ls="--", lw=1)
    for i, (f, l) in enumerate(zip(frac, lab)):
        ax1.text(f + 0.015, i, f"{f:.0%}  ({l})", va="center", fontsize=7.5,
                 color=NAVY)
    ax1.set_yticks(y)
    ax1.set_yticklabels(codes)
    ax1.set_xlim(0, 1.32)
    ax1.set_xlabel("share of confident calls resting on an expected lead")
    ax1.set_title("(a) Evidence located where the finding is visible",
                  fontsize=9.5, loc="left")

    ok, bad = p["n_plausible"], p["n_implausible"]
    ax2.bar(["plausible", "implausible"], [ok, bad], color=[BLUE, ACCENT],
            width=0.55)
    for i, v in enumerate([ok, bad]):
        ax2.text(i, v + 0.8, str(v), ha="center", fontsize=9, color=NAVY)
    ax2.set_ylabel("confident calls")
    ax2.set_ylim(0, max(ok, bad) * 1.22)
    ax2.set_title(f"(b) Overall {p['plausible_fraction']:.1%} of "
                  f"{p['n_examined']} calls", fontsize=9.5, loc="left")

    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS, "fig9_plausibility.png"),
                bbox_inches="tight")
    plt.close(fig)
    print("  fig9 ok")


def main() -> None:
    d = load()
    fig8(d)
    fig9(d)
    print(f"figures written to {RESULTS}/")


if __name__ == "__main__":
    main()
