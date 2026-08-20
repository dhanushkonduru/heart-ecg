# Any Other

Result files and metrics, written by the experiments and read by the figure
scripts and the manuscript.

| File | Produced by | Carries |
|---|---|---|
| `results_and_metrics/run_all.json` | `experiments/run_all.py` | Baseline, oracle, the nine-row sweep, both attacks, timings, separability, attribution |
| `results_and_metrics/clinical_unlearning.json` | `experiments/clinical_unlearning.py` | Site decodability before and after removal, lead plausibility, scoped correction |
| `results_and_metrics/patient_boundary.json` | `experiments/patient_boundary.py` | Separability measured at single-patient scale |
| `results_and_metrics/compliance_record.txt` | `gate.py` | The high-sensitivity certificate, refused |
| `results_and_metrics/compliance_record_SD1.txt` | `gate.py` | The routine-tier certificate, accepted |
| `results_and_metrics/compliance_record*.json` | `gate.py` | The same two records, machine readable |
| `results_and_metrics/dashboard.html` | `experiments/dashboard.py` | Every result in one page |

## The numbers a reader should check first

| Quantity | Value |
|---|---|
| Population error, 6,000 recordings | 2.486 |
| Macro AUROC | 0.921 |
| Oracle target gap on the withdrawn site | +2.265 |
| Best candidate forget score / utility / trust | 1.000 / 0.900 / 0.947 |
| Its membership score against the oracle's | 0.233 against 0.233 |
| Its relearning recovery against the floor | 0.991 against 0.796 |
| Tier ceiling it failed | 0.15, exceeded by 0.195 |
| Site decodability, withdrawn party, before and after | 0.770 to 0.746 |
| Confident calls resting on an anatomically expected lead | 56 of 63 |
| Selective removal against retraining | 23.8 s against 72.3 s |

The third and fourth rows are the point of the work. A candidate cleared every
conventional criterion, matched a genuinely retrained model on membership
inference, and was refused anyway because a sixty-step fine-tune recovered
99.1 percent of what it claimed to have forgotten.
