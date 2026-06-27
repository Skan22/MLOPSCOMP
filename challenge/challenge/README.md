# Challenge: Model-Serving under SLA

> **Your role:** Senior MLOps Engineer @ **Vitalseq Bio**
> **Your job:** take a model the data-science team just shipped and turn it into a
> production inference service that is *correct* and *fast under load*.

---

## The story

It's 2:00 AM and the data-science team finally cracked it. After weeks of feature
engineering, fold-splitting and one increasingly unhinged Optuna run, they landed a
risk model for post-transplant survival, the thing Vitalseq's clinical partners have
been waiting on. They tagged a release, dropped a repo in your lap, posted a single
:rocket: in the channel, and went to sleep.

That repo is in [`repo/`](repo/). It has the trained model, the code that built it, and
their notes. What it does **not** have is anything resembling a service. There's a
`predict_frame()` function and a pile of pickles. That's it.

Clinical partners don't call Python functions. They call an **HTTP endpoint**, they call
it a *lot*, and they call it expecting an answer back before the page finishes loading.
Vitalseq has now promised those partners an **SLA**. Making that SLA real is on you.

This is not a modeling problem. The model is done, frozen, and not your concern to
improve. Your problem is **serving**: stand the model up behind an API and make it hold
its numbers and its latency when traffic stops being polite.

---

## What you're handed

A fresh VM (specs identical for every team, open internet, install whatever stack you
like) and the team's repo:

| Path | What it is |
|------|------------|
| [`repo/`](repo/) | The data-science handover, exactly as they left it |
| [`repo/predict.py`](repo/predict.py) | `predict_frame(df) -> np.ndarray`, **the reference scoring path**. This is the source of truth. |
| [`repo/models/`](repo/models/) | The trained bundle (CatBoost + LightGBM folds, encoders, tuned merge params) |
| [`repo/requirements.txt`](repo/requirements.txt) | The **exact** library versions the bundle was built with |
| [`repo/data/`](repo/data/) | `train.csv` + the data dictionary (for reference; the model is already trained) |
| [`repo/README.md`](repo/README.md), [`repo/DATA.md`](repo/DATA.md), [`repo/TODO.md`](repo/TODO.md) | The team's own docs and breadcrumbs |
| [`contracts/`](contracts/) | The API contract the grader will hold you to (see below) |

Start by reading [`repo/README.md`](repo/README.md) and running the predict self-check
(`python predict.py`). Once you can reproduce a score from the function, your only job is
to wrap it in a service that doesn't fall over.

> **Reproduce, don't re-train.** The grader checks your answers against *this exact
> shipped model*. If you re-train, fine-tune, or "improve" it, your outputs will drift
> from the reference and you'll fail correctness. Serve the bundle as given. Because the
> artifacts are pickled, you must run them under the versions in
> [`repo/requirements.txt`](repo/requirements.txt) to get byte-for-byte identical
> predictions.

### The repo is a starting point, not a finished service

What the team handed you is an honest, unpolished **baseline**, dead-ends and all.
Crucially, the serving path is naive: `predict_frame` reloads the **entire model bundle
from disk on every call**. That's fine for a one-off batch script and fatal for an API
under load.

**This code is yours to tear apart.** Load the models once at startup, restructure
modules, cache what's reusable, parallelise across cores, swap in a faster inference
runtime, whatever makes it hold up. Nothing in `repo/` is sacred *except the answers*.

The one invariant is the **output**: your predictions must stay faithful to
`predict_frame`. "Reproduce, don't re-train" is about the *model*, not the *code around
it*, optimize the **how**, preserve the **what**. The correctness check allows a small
tolerance, so within that margin you may even trade a sliver of numerical precision for
speed (lower-precision math, compiled/exported models, and the like).

---

## What you build: two endpoints

Everything sits behind **one HTTP port** on your VM. The grader speaks only to these two
endpoints, it never reads, runs, or trusts anything else on the box.

### `GET /health`
Returns `200` with `{"status": "ok"}` once the service is up and the model is loaded and
ready to serve. The grader polls this before it starts grading. If `/health` isn't green,
grading doesn't begin.
See [`contracts/example_health.json`](contracts/example_health.json).

### `POST /predict`
Takes a batch of patient records, returns a risk score for each.

**Request**, `{"instances": [ {record}, ... ]}`. Each record is one patient with the
**exact column names from `train.csv`, minus the targets** (`efs`, `efs_time`). `ID` is
included as a stable identifier; the model does not use it as a feature.
Full example: [`contracts/example_request.json`](contracts/example_request.json).

```json
{
  "instances": [
    { "ID": 4, "dri_score": "High", "cyto_score": null, "donor_age": 56.81, "...": "..." }
  ]
}
```

**Response**, `{"predictions": [ {"ID": <id>, "prediction": <float>}, ... ]}`. One object
per input record, **keyed by `ID`** so matching never depends on ordering.
Full example: [`contracts/example_response.json`](contracts/example_response.json).

```json
{ "predictions": [ { "ID": 4, "prediction": 0.8123 } ] }
```

The score is the model's per-patient **risk** (higher = higher risk = shorter expected
event-free survival). It is **per-row**: a record's score never depends on the other
records in the batch.

> The training data has two survival label columns, `efs` (whether an event occurred) and
> `efs_time` (when). The model condenses both into this single risk score, so you return
> **one number per record**, not two. That's also why those two columns are dropped from
> the request: they're the answer.

### Things the contract requires
- **`null` is real.** The features are missing-heavy; the grader sends missing values as
  JSON `null` (see the first instance in the example). Your endpoint must accept them,
  the model already handles them.
- **Unknown categories can appear.** Category values not present in `train.csv` are valid
  input. The reference pipeline already tolerates them; don't add logic that rejects them.
- **Every `ID` in, every `ID` out.** Return exactly one prediction per requested record.

---

## How you're graded

The grader treats your VM as a **black box**. It calls `/predict` and judges two things,
and two things only: **were the answers right**, and **how did the service behave under
load**.

```
score = correctness  ×  behaviour-under-load
```

**Correctness is a gate.** Your `/predict` responses are checked against the reference
model's true outputs within a tight numerical tolerance. Wrong answers cannot be rescued
by speed, behaviour only counts once correctness holds.

**Behaviour under load.** Your service is put under **sustained concurrent traffic** for a
fixed window, and its **throughput** and **tail latency** (how slow the *worst* requests
get, not the average) are measured by the grader on its own side of the wire. Your VM
reports no metrics; only the grader's measurements count.

---

## The grading flow, step by step

Every submission runs through the same four stages, in order. Knowing them tells you
exactly what to build for.

**1. Readiness.** The grader polls `GET /health` until it returns `{"status": "ok"}` (or
times out and aborts the run). Nothing else starts until you're green, so don't answer
`ok` before the model is actually loaded and ready.

**2. Correctness gate.** The grader sends a single batch to `POST /predict` and compares
your scores to the reference `predict_frame`, row by row, within a small tolerance. If too
many rows are off, the run **stops here with a score of 0**, speed never enters the
picture. This is a gate, not a dial: you either clear it or you don't.

**3. Load test.** The grader opens **many clients at once** and, for a fixed window
(about **30 seconds**), each client fires `POST /predict` calls back-to-back, each with a
batch of records. While it runs, the grader measures, on its own side of the wire:
- **throughput**, successful requests per second,
- **tail latency (p99)**, how slow your worst ~1% of requests are,
- **error rate**, the share of requests that time out or don't return `200`.

A random fraction of the responses is re-checked against the truth, so you **can't drop
accuracy once load arrives**.

**4. Score.** The measurements combine *multiplicatively*, scaled to the challenge's point
budget (up to ~**1000** for this challenge):

```
score  =  correctness × throughput × tail-latency × (1 − error_rate)
```

Each factor is rewarded on its own, and because they multiply, **any single factor at
zero zeroes the whole score**: flawless answers served slowly score near nothing; blazing
speed that times out under load scores near nothing. You need all four at once, correct,
fast, low-tail, and reliable.

The bar (target throughput, latency budget, how much concurrency) is calibrated so a
**well-engineered** service on the standard VM can reach the top of the range, while the
repo served as-is cannot. Closing that gap is the whole challenge.

---

## Rules

- **The VM is yours.** Open internet, install any serving stack (FastAPI, Triton,
  BentoML, raw sockets, your call). The hardware envelope is identical for every team,
  so the result measures engineering, not budget.
- **Serve the given model.** Reproduce the shipped bundle's outputs; don't retrain.
- **One port, two endpoints.** `/health` and `/predict`, as specified above. Serve
  on **port `8080`**, that's the only port the grader is allowed to reach.
- **Limited submissions.** Each grade costs you one of a fixed number of tries
  (per team). Don't burn them debugging what a local `curl` would have caught.

---

## Definition of done

A service on your VM where:

1. `GET /health` returns `{"status": "ok"}` when ready, and
2. `POST /predict` reproduces the reference model's scores for any valid batch
   (including `null`s and unseen categories), and
3. it holds both its correctness and its latency while the grader pours concurrent traffic
   onto it.

Get all three and you've done what every real ML team eventually has to: taken something
that "works on my machine" and made it survive contact with production. Good luck. :rocket:
