# Manuscript — Heart ECG

Submission bundle for **System and Method for Intelligent Interactive ECG
Clinical Review with Diagnostic Verification, Data Provenance Tracking, and
Selective Machine Unlearning**.

A twelve-lead ECG diagnosis model that can be told to forget everything it
learned from a contributing hospital, and that refuses to deploy the result
unless it can prove the knowledge is actually gone.

| Folder | Contents |
|---|---|
| [`0_Manuscript&PlagiarismReports/`](0_Manuscript&PlagiarismReports/) | The disclosure, the paper, and the similarity reports |
| [`1_Diagrams/`](1_Diagrams/) | Thirteen figures as the manuscript numbers them |
| [`2_Source code/`](2_Source%20code/) | Pipeline, web console, figure scripts |
| [`3_Execution videos/`](3_Execution%20videos/) | Five screen recordings, with a shot list for each |
| [`4_Datasets/`](4_Datasets/) | Diagnosis taxonomy, patient index, and how to fetch the recordings |
| [`5_Any other/`](5_Any%20other/) | Result files, metrics, and the dashboard |

## What the system does

A withdrawal request passes through five stages. Scope resolves by indexed
lookup over provenance declared at ingestion, measured at 3.4 ms across six
thousand objects. A class-weighted probe then measures whether the withdrawing
party is separable from the rest, and refuses the request before any parameter
moves if it is not. Removal runs under a utility floor. Two attacks interrogate
the result, one fine-tuning the candidate to see how much competence returns and
one comparing loss distributions to test whether the withdrawn records are still
distinguishable. An acceptance controller applies thresholds chosen by the
governance tier of the withdrawn data, and either releases the candidate or
discards it and retries at greater strength while the deployed model keeps
answering.

Running alongside, a review console renders the waveform the network actually
consumed, colours each lead by its signed contribution, seals the reviewer's own
reading before revealing any prediction, and reduces the evidence to a four-level
severity badge.

## Headline results

| | |
|---|---|
| Population, 6,000 recordings, 24,000 windows | error 2.486, macro AUROC 0.921 |
| Every high-sensitivity candidate | refused |
| Best candidate, on conventional metrics | forget 1.000, utility 0.900, trust 0.947 |
| Its membership score against the oracle's | 0.233 against 0.233 |
| Its relearning recovery against the floor | 0.991 against 0.796, refused |
| Routine-tier request, same machinery | accepted |
| Feasible partition against arbitrary one | 0.437 against 0.007 |
| Withdrawn party's information gain | 13.172 to 10.078, 11.5× the largest retained fall |
| Site identity still readable after removal | 0.770 to 0.746 |
| Confident calls on an anatomically expected lead | 56 of 63 |
| Selective removal against retraining | 23.8 s against 72.3 s |

## Reproducing

```bash
pip install -r "2_Source code/pipeline/requirements.txt"
python -m data.fetch_ecg --fetch
python -m experiments.run_all
python -m experiments.clinical_unlearning
python -m experiments.figures
python -m experiments.figures_clinical
python -m pytest tests/test_status.py -q
python -m service.run
```

Run these from the repository root. The tree under `2_Source code/` is a copy
taken for submission.

## Data

PhysioNet/Computing in Cardiology Challenge 2021, four of eight sources,
CC-BY 4.0, open access. Sites are labelled by region rather than by institution.
The databases are real; the withdrawal requests are not.
