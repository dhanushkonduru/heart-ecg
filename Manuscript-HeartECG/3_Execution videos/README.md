# Execution Videos

Five short screen recordings. Together they show the code, one live erasure that
gets refused, the clinician-facing side, the measured results, and how to
reproduce the whole study. Record them into this folder with these exact names.

| File | Length | What to show |
|---|---|---|
| `project_and_methods.mp4` | 3–4 min | Repository layout, then the three removal objectives and the acceptance controller in the source |
| `live_proof.mp4` | 3–5 min | One high-sensitivity erasure request running in the console, ending in refusal |
| `clinical_review.mp4` | 3–4 min | The review console: waveform, per-lead attribution, severity badge, sealed read |
| `results.mp4` | 3–4 min | The measured numbers, read from the result files |
| `reproducibility.mp4` | 2–3 min | The two commands that regenerate everything, plus the test suite |

Record at 1920 × 1080 or higher, with the terminal font large enough to read at
half scale. No narration is required; if you do narrate, say what is on screen
rather than what it means, since the manuscript carries the argument.

---

## 1. `project_and_methods.mp4`

Start in the repository root.

```bash
ls
tree -L 1 -d
```

Then open, in order, and scroll slowly through the part that matters:

| File | Show |
|---|---|
| `unlearn/methods.py` | The three objectives, and that all are written against the Bernoulli log-likelihood |
| `verify/attacks.py` | The relearning attack and the membership attack |
| `gate.py` | `evaluate()`, the five checks, and that a single failure rejects |
| `config/challenge2021.yaml` | The `gate.tiers` block, so the three sensitivity standards are visible |

The point to land: nothing in `unlearn/` or `verify/` contains any cardiac
knowledge, and the gate is the only component that can release a model.

---

## 2. `live_proof.mp4`

This is the headline clip. Start the service and let the erasure run in real time.

```bash
python -m service.run
```

Open `http://127.0.0.1:8000/console`, then:

1. Show the knowledge repository panel with the four contributing sites
2. Select **Site US-1** as the withdrawing owner, procedure **NPO**
3. Press **Dry run** first, so the scope resolution and separability check appear
   without any parameter being touched
4. Press **Execute** and let it run. Do not cut this part. The wait is the point
5. When it lands, show the verification table and the gate verdict, and read out
   that the relearn excess failed against the tier ceiling
6. Press **Certificate** and scroll the compliance record

Expect roughly 25 to 40 seconds of real compute after Execute. The exact numbers
will differ slightly from the manuscript, because removal is stochastic. The
verdict will not: a high-sensitivity request is refused.

---

## 3. `clinical_review.mp4`

Same console, the other half of the system.

1. Pick any recording and show the twelve-lead trace on ECG paper, with the
   2.5-second analysis window scrolling across it
2. Point out the per-lead attribution values on the trace, blue for evidence
   toward the diagnosis and orange for evidence against
3. Show the diagnosis card and the severity badge, and read the suggested action
4. Move to a recording that returns a different severity level if you can find
   one, so at least two of the four states appear
5. Show the clinician review panel: a grounded sentence with its raw probability,
   then confirm one finding and reject another
6. Show the owner influence measurement

If you want to demonstrate the sealed read, use the API directly, since the
console does not yet expose it as a button:

```bash
curl -X POST http://127.0.0.1:8000/review/blinded/seal \
  -H 'Content-Type: application/json' \
  -d '{"recording_id":"1000000","clinician_id":"your.name","labels":["NSR"]}'
```

Show that the response carries the model output only after the read was sealed,
then call `/review/blinded/sign` and show the movement flag.

---

## 4. `results.mp4`

No console. Read the numbers from the files in
[`../5_Any other/results_and_metrics/`](../5_Any%20other/results_and_metrics/).

| Show | From |
|---|---|
| Baseline error and macro AUROC, per site | `run_all.json` |
| The nine-row removal sweep, and that every high-sensitivity candidate was refused | `run_all.json` |
| The oracle recovery floor against the candidate recovery | `run_all.json` |
| Site decodability before and after removal | `clinical_unlearning.json` |
| Lead plausibility, 56 of 63 | `clinical_unlearning.json` |
| The compliance certificate | `compliance_record.txt` |

Then open `dashboard.html` in a browser and scroll it once, end to end.

The sentence worth saying out loud, once: the strongest candidate matched the
retrained oracle on membership inference and was still refused, because a short
fine-tune brought the knowledge back.

---

## 5. `reproducibility.mp4`

Short and plain.

```bash
python -m experiments.run_all            # ten experiments, about 9 minutes
python -m experiments.clinical_unlearning # three more, about 1 minute
python -m experiments.figures             # figures 3 to 7
python -m experiments.figures_clinical    # figures 8 and 9
python -m pytest tests/test_status.py -q  # 78 tests
```

You do not need to sit through the full pipeline on camera. Start it, cut, and
return for the closing summary and the written result files. Do let the test
suite run to completion, since it takes under a second.
