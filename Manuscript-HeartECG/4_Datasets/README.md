# Datasets

The recordings themselves are not included. They are public, they are large, and
they are better fetched than mirrored.

| File | What it is |
|---|---|
| `dx_mapping_scored.csv` | The challenge's own 26-class scored diagnosis list, with SNOMED codes. The vocabulary the model emits |
| `ptbxl_patients.csv` | PTB-XL patient index: record id, patient id, recording date, age, sex. Used to group recordings by patient rather than by record |

## The recordings

PhysioNet/Computing in Cardiology Challenge 2021, `training/` split, four of the
eight source databases. Creative Commons Attribution 4.0, open access, no
credentialing required.

| Owner | Source database | Country | Records |
|---|---|---|---|
| Site EU-1 | PTB-XL | Germany | 1,500 |
| Site US-1 | Georgia | United States | 1,500 |
| Site CN-1 | Chapman-Shaoxing | China | 1,500 |
| Site CN-2 | Ningbo | China | 1,500 |

Fetch them with:

```bash
python -m data.fetch_ecg --fetch
```

About 1.2 GB. The four sites are balanced at 1,500 records each on purpose, so
that a party's influence on the model cannot be confused with how much that
party contributed.

## Why the sites differ

The four sources are not slices of one cohort. Their diagnosis frequencies
differ by an order of magnitude, and some findings are absent from one source
entirely. Atrial fibrillation appears 1,780 times in Chapman-Shaoxing and never
in Ningbo; Ningbo carries 12,670 sinus bradycardia labels. That heterogeneity is
the precondition for selective removal to be possible at all, and it is also the
shortcut the site decodability audit exists to detect.

## Note on identifiers

Sites are labelled by region rather than by institution. The source databases are
real; the withdrawal requests modelled in this work are not, and attributing one
to a named hospital would misrepresent it.
