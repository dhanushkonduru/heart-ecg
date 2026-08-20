# Source Code

Three trees. The pipeline is the system, the web console is the interface over
it, and the figure scripts render what the pipeline measured.

| Folder | Contents |
|---|---|
| `pipeline/` | Adapters, model, removal engine, verification engine, gate, experiments, config, tests |
| `web_console/` | The FastAPI service and the single-page console |
| `paper_figures/` | The scripts that produce the figures in `../1_Diagrams/` |

## pipeline/

| Path | Role |
|---|---|
| `adapters/ecg.py` | The only file containing cardiac knowledge. Loads, conditions, windows, and supplies probe features |
| `models/ecg_net.py` | 1-D residual encoder, group normalised, Bernoulli head over 26 diagnoses |
| `twin/knowledge.py` | Provenance store. Stamps owner, group and tier at ingestion; resolves a withdrawal by indexed lookup |
| `twin/identity.py` | Patient identity layer, deterministically backfilled |
| `unlearn/methods.py` | Gradient ascent, gradient difference, negative preference optimisation |
| `unlearn/oracle.py` | Retrains from initialisation without the withdrawn party |
| `verify/attacks.py` | Relearning recovery and membership inference |
| `verify/separability.py` | The feasibility probe run before any parameter moves |
| `verify/shortcut.py` | Site decodability and lead plausibility audits |
| `verify/attribution.py` | Learned information gain per owner, and per-lead attribution |
| `gate.py` | The acceptance controller. Five checks against the tier standard |
| `config/` | Population, tier thresholds, severity rules, lead map |
| `experiments/` | `run_all.py` (ten experiments), `clinical_unlearning.py` (three more), `patient_boundary.py` |
| `tests/test_status.py` | 78 tests over the severity rules |

Nothing in `unlearn/` or `verify/` knows what a heartbeat is. The diagnosis head
is Bernoulli, so the joint log-likelihood is a sum of independent per-class
terms, and objectives written for language models transfer unchanged.

## web_console/

| Path | Role |
|---|---|
| `api.py` | Sixteen endpoints: state, records, waveform, prediction with attribution, reviewer actions, sealed reads, erasure, certificate |
| `console.html` | The single page. Draws the waveform on ECG paper at the rate the model consumes |
| `review.py` | Durable audit trail: verdicts, addenda, sealed independent reads |
| `clinical.py` | Grounded assistant text and scoped label unlearning |
| `status.py` | The four-level severity rules, pure and side-effect free |
| `run.py` | Entry point |

## Running it

```bash
pip install -r pipeline/requirements.txt
python -m data.fetch_ecg --fetch     # about 1.2 GB from PhysioNet, open access
python -m experiments.run_all
python -m experiments.clinical_unlearning
python -m service.run                # console on :8000
```

Paths above assume the repository root rather than this folder. This tree is a
copy taken for submission; the working repository is the authoritative source.
