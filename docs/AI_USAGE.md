# AI usage summary

**CS 4320 Applied Machine Learning, Fall 2026 — Gabe Freeman & Garrett**

This page is written from the actual session logs, not reconstructed afterwards. Every correction below
has a measured number attached, because the interesting question is not "did we use AI" but "where did
it lie to us, and how did we find out".

## Tools used

| Tool | Role |
|---|---|
| Hermes Agent (orchestrator, default profile) | Requirements, context gathering, routing, independent verification, documentation |
| Antigravity `agy` (via a guarded `dev-agent` launcher, `code` profile) | Written plan in read-only consult mode, then implementation |
| Claude (Garrett, earlier work) | Built the Magic card price predictor we later scrapped |
| Claude Code / deep-learning critique pass | External review of our exercise-recognition design |

## Workflow that worked

1. **Plan before code.** The implementer was required to produce a plan in plan mode and return the
   conversation ID, so the build could resume the same context instead of starting cold. The plan was
   reviewed and hash-recorded before any code changed.
2. **Separate the verifier.** The orchestrator never accepted the builder's report as evidence. It
   re-ran the notebook, counted error cells, checked execution counts were monotonic, and re-queried
   the Kaggle API for scores.
3. **Guardrails in code, not in promises.** One evaluation function that only accepts subject-grouped
   folds; the leaky split isolated in a function named `demonstrate_leak` whose JSON output carries
   `"labelled": "LEAKY ... not a generalisation estimate"`. A rule that only lives in a prompt decays;
   a rule that lives in a function signature does not.

## Representative interactions

**Planning prompt (condensed):**
> "Produce the implementation plan for a notebook delivering the 14 course-template sections... Do not
> write any code this run. Use the `agy` CLI in plan mode against this repo, and return its
> `conversation_id` as a named deliverable so the build can resume the same context."

**Verification prompt (condensed):**
> "The build report is a claim, not evidence. Re-run the notebook, report the literal nbconvert exit
> code, count error cells, and quote the Kaggle submissions table unedited."

## AI output we corrected, with evidence

1. **A wrong statistic, caught before it reached the notebook.** The planner reported that 86.8% of
   passengers sat in label-homogeneous groups. Recomputing from the CSV gave **71.78%** of passengers
   (87.18% of *groups*). Its aggregation had mis-aligned a passenger count against a group index. Had
   we trusted it, a false number would have been printed in section 3 of a graded notebook.
2. **A headline that depended on hardware we do not have.** Our first exercise result (0.675) used
   accelerometer + gyroscope + **magnetometer**. A phone or watch has no reliable magnetometer indoors.
   Measured ablation: **0.669 → 0.643** without it (0.675 in the first prototype run). The headline was changed, not the caveat.
3. **A placeholder that survived into the graded artifact.** The first build left the literal text
   ``` `winning_model_name` ``` in section 13 and described six completed submissions as "pending". An
   independent audit caught both; a scoped fix run corrected the prose and re-executed the notebook.
4. **A pre-fitted scaler claim we could test instead of argue about.** A reviewer warned that
   standardisation might be fitted outside the cross-validation folds. It was already inside each fold;
   we verified by running both: **0.419 vs 0.419**. The concern was right in principle and wrong here,
   and we could say which because we measured it.
5. **Orientation vulnerability we would not have found alone.** An external review predicted that raw
   per-axis features would break if the device were rotated. Our first measurement (0.643 → 0.411)
   rotated the training windows too. A later review (Claude Code) measured the case the docs described —
   trained as worn, tested rotated — and it is **0.145**, near chance. Gravity alignment reaches 0.501 and
   full invariance a stable 0.509. We report invariance as a trade-off instead of a fix.
6. **Code that couldn't run from a fresh clone, and a feature bug.** The same review found every script
   read data from a hard-coded `/tmp/ptx` folder that the download script never created, and that the
   fully invariant features mixed accelerometer and gyroscope values in one magnitude. Both were fixed,
   the scripts became two notebooks over one shared module, and every result was regenerated.
7. **Sensor numbers that weren't body positions.** Checking the original physical-therapy paper showed its
   five sensors were moved between a leg setup (exercises 1–5) and an arm setup (exercises 6–8), so
   "sensor u3" meant the thigh for some exercises and the upper arm for others, and the setup itself
   hinted at the answer. We dropped that dataset and rebuilt the project on RecoFit, where one sensor
   stays on the forearm for every exercise.

## AI output we rejected

- **The Magic card price predictor (built with AI, set aside by us).** On its last 12 months the
  forecast missed by **10.09 pts against 10.30 for predicting no change** (9.84 retrained monthly), with a
  fair-value median error of **42.4%**. The edge was real but small, so we chose a problem where a model
  has more to learn.
- **Leaderboard gaming on Kaggle.** The plan proposed and we refused pseudo-labelling and leaderboard
  probing, despite a dense cluster at 0.833–0.841. The graded artifact rewards honest methodology, so
  the extra ~0.03 was not worth undermining the argument.

## What we would tell another team

Front-load the context; make the AI show a plan before it writes anything; keep the model on the
shortest leash for anything irreversible; and verify every number against the file that produced it. AI
was strongest at scaffolding, ablations and documentation, and weakest exactly where it was most
confident — a statistic it had aggregated itself.
