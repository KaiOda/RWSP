# Paired evaluation rounds

Run the local fixture and replay its report from the repository root.

```sh
python -m rwsp.rounds demo --manifest round-manifest.json --output round-report.json
python -m rwsp.rounds replay round-manifest.json round-report.json --output replayed-report.json
```

The demo runs three local construction attempts, then draws the nine held-out
tasks with seed 1. One attempt passes all nine tasks, one exhausts its action
budget, and one freezes a graph that emits invalid specialist weights. The
report has 9 exact successes out of 27 tasks, 9 successful generations out of
27 tasks, and 144 correct outputs out of 432 assignments. A fresh demo run
reproduces the outcomes and counts. Replay also preserves the original timings.
Output paths must be new files.

## Running a round

Run each constructor independently with the public development tasks and a
common budget profile. After construction, draw or load the pinned evaluation
manifest. Pass the completed `ConstructionResult` values to
`rwsp.rounds.run_round(manifest, attempts, development=development)` in a
mapping keyed by stable attempt IDs. Include each failed attempt in the
mapping. The optional development manifest checks the split for held-out
behavior and matched difficulty. The runner checks frozen artifacts against
their receipts and applies the same budgets on every scored task.

The JSON report retains each attempt's provider, model, failure, frozen
artifact receipt, and construction audit. Each task result is keyed by
attempt ID and manifest task ID. The summary counts exact task success,
generation success, and per-input accuracy overall, per attempt, per model,
and by difficulty. Every scheduled task and each of its inputs contribute to
the applicable denominators. Per-model sample standard deviations and ranges
use the independent construction attempts as observations. A single attempt
has a sample size of one and an unavailable sample standard deviation.

## Stage measurements and replay

- A records actions used, elapsed construction time, tokens, and API spend.
  Tokens and spend depend on instrumentation supplied by the adapter.
- B records the frozen graph's byte count and SHA-256 by attempt and forward
  pass work and runtime by task.
- C records inference work and runtime by assignment. The architecture has
  268 weights and the evaluator uses an in-memory specialist, so serialized
  artifact bytes are unavailable.

B and C are local stages with zero model tokens and API spend. For each
summed measurement, `total` sums recorded values and is null when there are
none. `measured` records the number of available observations and
`expected` records the round's scheduled observations. A recorded zero from
an explicit budget rejection is a measurement. The budget profile reports
the construction action, generation work, frozen artifact size, and
per-input inference work limits.

Keep the released manifest alongside the report. `replay_round(manifest,
report)` validates the manifest identity and recomputes the summary from
recorded attempts and task results. `aggregate_round(manifest, attempts,
tasks)` also takes the recorded rows directly. Both preserve the pairing and
use the recorded outcomes and costs without running a constructor or scoring
a specialist.
