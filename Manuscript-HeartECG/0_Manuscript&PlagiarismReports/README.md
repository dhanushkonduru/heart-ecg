# Manuscript and Plagiarism Reports

| File | What it is |
|---|---|
| `ECG_Unlearning_Patent_Disclosure.docx` | The invention disclosure, IDF-B format, sections 1 to 10 |
| `ECG_Unlearning_Paper.docx` | The systems paper: significance, prior art, the integration gap, results |
| `Turnitin_Similarity_Report.pdf` | To be added after the similarity check is run |
| `Turnitin_AI_Writing_Report.pdf` | To be added after the AI-writing check is run |

## The disclosure

Ten sections following the IDF-B template. Eleven components, paragraphs [0001]
to [0040], thirteen figures, eight tables, nine protection aspects, and the
technology readiness grid ticked through TRL 4.

Section 3 identifies the three closest references rather than surveying the
field, because a four-way split by capability made the prior art harder to read
rather than easier:

| Reference | Direction it approaches from |
|---|---|
| US12475368B2, Adobe, 2021 | The removal operation |
| US20210374247A1, Intel, 2020 | Binding custody to model state |
| US12016694B2, Cardiologs now Philips, 2019 | The ECG reading surface |

None of the three reaches the point where those directions meet, which is the
novelty position the filing rests on.

## The claim that carries the filing

A removal candidate reached a perfect forget score, kept ninety percent of
utility, and matched a genuinely retrained oracle on membership inference at
0.233 against 0.233. Every conventional criterion cleared. A sixty-step
fine-tune then recovered 99.1 percent of the withdrawn competence against an
oracle floor of 79.6 percent, and the acceptance controller refused release.
Suppression and erasure are indistinguishable on a loss curve; they are not
indistinguishable under attack.

## Before submission

Two things in the disclosure need checking that only a person can do.

The **lead map** in `config/lead_map.yaml` and the **high-risk code set** in
`config/severity.yaml` are clinical policy. They were assembled from standard
electrocardiographic localisation and have not been reviewed by a cardiologist.
Both sit in configuration files precisely so they can be corrected.

The **patent numbers** in Section 3 were taken from Google Patents rather than
written from memory, and two were verified against their full pages. The
one-line summaries are readings of each title and abstract, not of the full
claim set. Confirm each one's scope before filing.
