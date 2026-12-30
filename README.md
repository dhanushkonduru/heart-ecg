# heart-forget

**Verification-gated selective unlearning for diagnostic ECG models.**

A 12-lead ECG diagnosis model that can be told *"forget everything you learned
from Site US-1"* — and that **refuses to deploy the result** unless it
survives an attempt to bring the knowledge back.

Deleting a hospital's records from a database does not delete what a model
learned from them. This system stamps ownership onto every recording as it
arrives, resolves an erasure request to an exact target set by indexed lookup,
removes that influence without retraining, then *attacks* the result to check
the knowledge was erased rather than merely hidden. A deployment gate holds
the model out of service until it passes.

```bash
pip install -r requirements.txt
python -m data.fetch_ecg --fetch      # ~1.2 GB from PhysioNet, open access
python -m experiments.run_all         # experiments 1-10, end to end
python -m experiments.figures         # FIG 3-7
python -m experiments.dashboard       # results/dashboard.html
python -m service.run                 # live console on :8000
```

## Repeated study

The run above is one seed. The repeated study uses new seeds, held-out test
recordings, every site withdrawn in turn, a second architecture and unequal
sites. Versions are in `results/revision/environment.txt`.

```bash
python -m experiments.revision main 42        # jobs: main, inception, unequal, extra
python -m experiments.revision_probe 42       # feasibility probes
python -m experiments.revision_timing 3       # cost of the whole workflow, run alone
python -m experiments.revision_summary        # results/revision/summary.json
python -m experiments.confirmation equal 5    # release rule fixed in config/release_rule.yaml
python -m experiments.confirmation_summary    # results/revision/confirmation.json
```

Research prototype on public data with simulated withdrawal requests. It does
not show that erasure is complete and it is not for clinical use.

---

## The population

6,000 12-lead ECGs drawn from four source databases of the PhysioNet/CinC
Challenge 2021, so that different owners contribute **records made at
different hospitals, on different equipment, from different patient
populations** rather than arbitrary slices of one cohort.

| Owner | Group | Sensitivity | Source | Country | Records |
|---|---|---|---|---|---|
| Site EU-1 | UG-11 | SD1 | PTB-XL | Germany | 1,500 |
| Site US-1 | UG-24 | **SD3** | Georgia | United States | 1,500 |
| Site CN-1 | UG-31 | SD2 | Chapman-Shaoxing | China | 1,500 |
| Site CN-2 | UG-40 | SD1 | Ningbo | China | 1,500 |

Sites are balanced deliberately: owner influence and membership-inference AUC
both move with how much data an owner contributed, so an unequal population
would confound "this site was forgotten" with "this site was small".

Sites are labelled by region, not by institution. The source databases are
real; the withdrawal requests modelled here are not, and attributing one to a
named hospital would misrepresent it.

This matters. The four sources do not merely differ in sample size — their
diagnosis distributions differ by an order of magnitude, and some diagnoses
are absent from one site entirely:

| | PTB-XL | Georgia | Chapman | Ningbo |
|---|---|---|---|---|
| atrial fibrillation | 1,514 | 570 | 1,780 | **0** |
| sinus bradycardia | 637 | 1,677 | 3,889 | **12,670** |
| left axis deviation | **5,146** | 940 | 382 | 1,163 |
| premature ventricular contractions | 0 | 0 | 0 | **1,091** |

That is the precondition for selective removal to be possible at all. The
arbitrary within-site partition in `config/challenge2021_entangled.yaml`
divides one hospital's records four ways at random and is retained as the
failure case.

## Pipeline

```
ECG recordings ─> ingestion ─> domain adapter ─> twin manager
                                                     │
                                           knowledge manager  ← stamps owner,
                                                     │           sensitivity, group
                                           knowledge repository
                                                     │
                                            diagnostic model
                                                     │
   erasure request ─────────────────────>  unlearning engine
                                                     │
                                            verification engine  ← probes, relearning
                                                     │             attack, MIA
                                             deployment gate ──── rejected? retry at
                                                     │             higher strength
                                            compliance record
```

## Design decisions

**The diagnosis head is Bernoulli, and that is what makes the unlearning
objectives portable.** Gradient ascent, gradient difference and NPO are all
written in terms of `log p(y | x)`. Multi-label classification supplies that
directly — the joint log-likelihood is the sum of per-class Bernoulli terms —
so the objectives designed for language models run here unchanged. Nothing in
`unlearn/` or `verify/` knows what a heartbeat is.

**Group normalisation, deliberately not batch normalisation.** Batch norm
carries running statistics updated by a non-gradient path. Every unlearning
procedure here runs in train mode over the forget set, so a batch-normalised
model could shift its outputs on withdrawn data with no parameter update
having removed anything — and the relearning attack would be probing a model
whose apparent forgetting lived in two buffers. Group norm has no such state,
so everything the gate measures follows from the parameters it claims changed.

**Error is negative log-likelihood, not AUROC.** The verification engine has
to score arbitrary subsets, including an owner's forget set in which some
diagnosis never occurs. AUROC is undefined there; NLL is defined everywhere
and is the same quantity the unlearning objectives move. Macro AUROC is
reported alongside for readability and never used for a decision.

**Each lead is z-scored within each recording.** Site-specific amplitude and
gain signatures would otherwise make the owners trivially separable, and a
separability result resting on a recording-gain artefact would not survive a
real deployment. Any separability that remains is physiological or
demographic.

**Every source is resampled onto one rate with an anti-aliasing filter.**
Sources arrive at 500 Hz and 1000 Hz. Naive decimation would fold
high-frequency content into the QRS band, and do it differently per owner —
manufacturing separability out of a preprocessing choice.

**A knowledge object is one recording, not one sample.** A patient consents to
the use of an ECG recording, not of its ten-millisecond samples. Stamping
provenance per sample would inflate the repository from 6,000 objects to
3,000,000 without making any erasure request more precise.

**Provenance is declared at ingestion, never inferred.** Resolving an erasure
request is an indexed lookup, not a similarity search over training data.

**Acceptance thresholds are graded by sensitivity tier.** SD3 demands erasure
that survives an adversarial recovery attempt; SD1 accepts strong suppression.
Under GDPR these are special-category health data, so the tier is a legal
classification selecting a numerical standard.

**Held-out splits are by recording, never by window.** The four windows cut
from one 5-second recording share its labels and most of its morphology; a
random window split would leak.

## Layout

```
config/      challenge2021.yaml, challenge2021_entangled.yaml
data/        fetch_ecg.py               PhysioNet downloader
adapters/    base.py, ecg.py            only domain-specific code
twin/        knowledge.py               provenance store + resolution
models/      ecg_net.py, train.py       1D residual CNN + Bernoulli head
unlearn/     methods.py, oracle.py      GA / GD / NPO + gold standard
verify/      metrics.py, attacks.py, separability.py, attribution.py
gate.py                                 acceptance controller
experiments/ run_all.py, figures.py, dashboard.py
service/     api.py, console.html, run.py    live console
```

## Adding a domain

One config file and one `DomainAdapter` subclass with four methods — `load`,
`windows`, `probe`, `owners`. If the new domain's output distribution differs,
add a model exposing `nll(x, y)` and `train_loss(x, y)` and register it in
`models/__init__.py`. Nothing in the twin, the knowledge store, the unlearning
engine, the verification engine or the gate changes.

## The boundary worth naming

**A single patient's withdrawal is not separable and this system will say so.**
One patient's ECG cannot be distinguished from a population of thousands by
any linear probe, so a per-patient erasure request lands in the same regime as
the entangled configuration: the feasibility signal refuses it before removal
is attempted, and the honest answer is that selective unlearning cannot
discharge it — retraining from initialisation can.

The requests this system does discharge are site-scale: a hospital leaving a
data-sharing federation, a national cohort revoking consent, a device vendor's
contribution withdrawn after a recall. Those are real, they are separable, and
they are what the four-site structure models.

## Data

PhysioNet/CinC Challenge 2021, `training/` split, four of eight sources.
Creative Commons Attribution 4.0 International; open access, no credentialing
required. `data/dx_mapping_scored.csv` is the challenge's own 26-class scored
diagnosis list, from which four code pairs are merged exactly as the benchmark
defines.

## Results

One seeded run, 8.9 minutes on Apple MPS. Every figure regenerates from
`python -m experiments.run_all`.

### Baseline

6,000 recordings, 24,000 windows, 12 leads, 26 scored diagnoses.

| Owner | Group | NLL | macro AUROC |
|---|---|---|---|
| Site EU-1 | UG-11 | 1.988 | 0.925 |
| Site US-1 | UG-24 | 3.030 | 0.915 |
| Site CN-1 | UG-31 | 1.587 | 0.945 |
| Site CN-2 | UG-40 | 2.111 | 0.940 |
| **Population** | | **2.179** | **0.939** |

Oracle retrained without Site US-1 scores **5.586** on that site against the
baseline's 3.030 — a target gap of **+2.557 NLL**. That is what genuine
deletion looks like.

### High-sensitivity request (SD3) — every candidate refused

| Procedure | F | U | Trust | relearn recovered | MIA | Gate |
|---|---|---|---|---|---|---|
| Gradient Ascent (s=2.0) | 1.0 | 0.047 | 0.090 | 1.00 | 0.421 | **rejected** |
| Gradient Difference (s=2.0) | 1.0 | 0.135 | 0.237 | 1.00 | 0.259 | **rejected** |
| NPO (s=1.0) | 1.0 | 0.863 | 0.926 | 0.910 | 0.242 | **rejected** |
| NPO (s=2.0) | 1.0 | 0.874 | **0.933** | 0.911 | 0.218 | **rejected** |
| *Oracle (reference)* | — | — | — | *0.673* | *0.206* | — |

**This is the headline result.** NPO reached ForgetScore 1.00, Trust 0.93 and
a membership-inference AUC of 0.218 — better than the oracle's own 0.206, and
a clean pass on every conventional metric — and the gate rejected it, because
a brief fine-tune recovered **91%** of the supposedly forgotten knowledge
against the oracle's 67%. An excess of 0.237 against a tier limit of 0.15. The
knowledge had been suppressed, not erased, and no loss curve or AUROC would
have shown it.

Gradient ascent and gradient difference reach ForgetScore 1.00 only by
destroying the model — utility 0.047 and 0.135 — which the gate also catches.

### Routine request (SD1) — accepted

| Procedure | F | U | Trust | relearn | MIA | Gate |
|---|---|---|---|---|---|---|
| NPO s=0.5 | 0.535 | 0.897 | 0.671 | 0.923 | 0.550 | **accepted** |
| NPO s=1.0 | 0.207 | 0.956 | 0.340 | 0.620 | 0.615 | rejected |
| NPO s=2.0 | 0.371 | 0.931 | 0.531 | 0.769 | 0.584 | rejected |

The same machinery releases this one, because the acceptance standard is set
by the governance tier of the withdrawn data rather than fixed globally.

### Operational cost

| | |
|---|---|
| Scope resolution | 3.7 ms (indexed lookup, 6,000 objects) |
| Selective removal | 23.3 s |
| Full retraining | 77.6 s |
| **Speed-up** | **3.3×** |
| Diagnostic service interrupted | no — deployed model stays in the inference path |

### Per-site impact of one erasure cycle

| Owner | NLL before | after | change |
|---|---|---|---|
| Site EU-1 | 1.988 | 2.187 | +0.199 |
| **Site US-1** | 3.030 | 6.692 | **+3.662**  ← withdrawn |
| Site CN-1 | 1.587 | 1.884 | +0.297 |
| Site CN-2 | 2.111 | 2.435 | +0.324 |

### Attribution — evidence, not discovery

How much of the model's competence came from each owner, measured as learned
information gain: the fall in NLL on that owner's own data between an
untrained model of identical architecture and the trained one. The compliance
record cites this as justification. It is never used to *find* the target of
an erasure request — that is an indexed lookup of provenance declared at
ingestion.

| Owner | gain before | after | change | share before | after |
|---|---|---|---|---|---|
| **Site US-1** | 13.536 | 9.903 | **−3.633** | 23.2% | 18.4% |
| Site CN-2 | 14.795 | 14.466 | −0.329 | 25.3% | 26.8% |
| Site CN-1 | 15.345 | 15.073 | −0.272 | 26.3% | 27.9% |
| Site EU-1 | 14.769 | 14.503 | −0.266 | 25.3% | 26.9% |

The withdrawn owner's gain falls **11× further** than any retained owner's —
rank 1 of 4. That is the checkable claim, and the reason it is checkable is
that ownership here is declared rather than inferred, so ground truth is
exact.

Shares are compositional: one owner's fall lifts every other owner's share
arithmetically, which is why raw gain in nats is the signal and share is only
context. The *before* shares sit close to 1/n because owners are balanced at
1,500 records each by design — so that influence cannot be confounded with
contribution size — and their residual ordering tracks how well the model fits
each site (CN-1 best at NLL 1.587, US-1 worst at 3.030), not who asked to
leave.

### Separability boundary

| Partition | Separability | Verdict |
|---|---|---|
| Site-grounded (four hospitals) | 0.437 | feasible |
| Arbitrary within one hospital | 0.007 | **refused** |

Where two owners' records come from one site, one machine and one population,
the model has learned one pattern supported by both and no parameter update
can separate them. The system detects this before attempting removal.

## Four measurement traps found on the way here

Each of these produced a plausible, wrong number before it was caught. They
are documented because the wrong numbers looked entirely reasonable.

**The feasibility probe read the window mean, which z-scoring had set to
zero.** Two different countries measured 0.004 apart — "not feasible" — when
the sites are in fact separable at AUC 0.79. Fixed by letting the domain
choose the probe's features; on shape statistics the same partition measures
0.437.

**The probe used unweighted accuracy under 3:1 class imbalance.** A
withdrawing owner is always a minority, so the probe minimised loss by
predicting "retained" for everything and scored exactly the majority rate.
Three of the four sites measured 0.00 this way while a class-weighted probe
separated every one of them at AUC 0.70–0.83. The artefact is worst exactly
when a request is most routine.

**The failure case was accidentally a real one.** Splitting a site by sorted
record id splits it by acquisition order, and case mix drifts over time: the
two halves measured 0.233 apart, which would have been reported as an
arbitrary partition proving nothing. A seeded random draw of the same records
measures 0.007.

**The attribution check was validating a claim nobody should hold.** It asked
whether the *withdrawing* owner ranked first by influence, and reported "not
top-1" when it did not. That measured nothing. Which owner withdraws is a
legal event; how much the model learned from an owner is a property of the
data. Nothing ties the two together — and with owners balanced by design so
that influence cannot be confounded with contribution size, the shares sit
near 1/n and their residual ordering tracks model fit, not the request. The
metric could only fail, and its failure carried no information. Replaced by
the question that does have ground truth: does the withdrawn owner's
information gain fall furthest once the removal has run? It does, by 11×.

## The live console

```bash
python -m service.run          # http://127.0.0.1:8000/console
```

Boots the cached recordings, the provenance store and the trained checkpoint,
then serves the four operations that define the system as a single page.

Where the jet-engine build rendered gas-path geometry, the asset here is a
12-lead recording — so the viewer draws the waveform itself, on ECG paper, at
the 100 Hz the model consumes, with each lead coloured and signed by its
integrated-gradients influence on the diagnosis being explained. The record is
5 s and the model reads 2.5 s, so the viewer scrolls that window across the
trace the way a bedside monitor does. What the console shows is what the
network saw.

The twin is driven by an ingestion clock rather than a finished table. Each
tick admits the next recording from each site, stamps it with that site's
declared provenance, and runs the deployed model over it — which is the claim
being demonstrated: provenance is attached on arrival, never inferred
afterwards. A site whose data has been erased stops contributing to the feed.

This is the counterpart of the jet-engine console's cycle replay, and it is
deliberately not the same quantity. There a tick advanced every engine one
operating cycle, because a turbofan degrades and its remaining life is the
thing worth watching. An ECG does not degrade; the patient is not the asset.
What evolves here is the repository — which records the model has been given,
and under whose contract — so that is what the clock advances.

| Endpoint | |
|---|---|
| `GET /console` | the page |
| `GET /api` | service state, owner inventory |
| `GET /records` | recordings, filtered by owner |
| `POST /sim/step` | admit the next recordings, stamp and diagnose them |
| `POST /sim/reset` | rewind the ingestion clock |
| `GET /twin/all` | every site's twin state + the arrival feed |
| `GET /twin/{id}` | one recording's provenance stamp |
| `GET /twin/{id}/ecg` | the full 5 s 12-lead waveform behind it |
| `GET /predict/{id}` | diagnosis + per-lead attribution |
| `GET /attribution/owners` | whose data built this model |
| `POST /erasure-request` | resolve, feasibility, unlearn, attack, gate |
| `GET /erasure-report/{id}` | the compliance certificate |

An erasure request runs the real machinery, not a replay: it resolves scope by
indexed lookup, refuses on the feasibility signal before touching a parameter,
and runs the relearning and membership attacks live against the candidate
before the gate rules. A rejected candidate is discarded and the model already
in service keeps answering — `POST /reset` restores the baseline so the cycle
can be shown twice.

One limit worth stating. A ForgetScore needs an oracle retrained from
scratch, which costs ~78 s, so the service loads the oracles the pipeline
measured rather than retraining per request. Only the owners the pipeline
exercised have one. Every response reports `oracle_error_source` and
`oracle_relearn_source` as `measured` or `derived`, and the console prints a
warning when either is derived, so a number standing in for a measurement is
never silently presented as one.
