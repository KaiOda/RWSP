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
mapping. The required development manifest checks held-out behavior and
matched difficulty. The runner also checks each attempt's recorded public
context against the manifest, instructions, and its configuration. It checks
frozen artifacts against their receipts and applies the same budgets on every
scored task.

The JSON report retains each attempt's provider, model, failure, frozen
artifact receipt, and construction audit. Each task result is keyed by
attempt ID and manifest task ID. The summary counts exact task success,
generation success, and per-input accuracy overall, per attempt, per model,
and by difficulty. Scheduled attempt and construction failure counts include
unavailable attempts. Task scores count observed attempts, including failed
constructions caused by an invalid submission or action exhaustion. Provider,
adapter, and spend-preflight unavailability stay visible in the audit. Scores
are null when no attempts are observed. Per-model sample standard deviations and ranges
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

## Direct baselines and amortized costs

Run the deterministic comparison fixture from the repository root.

```sh
python -m rwsp.baselines --manifest comparison-manifest.json --output comparison-report.json
```

The fixture uses a local constructor, the conventional compiler as a stand-in
for direct weight writing, and local circuit evaluation as a stand-in for direct
task solving. All three solve all nine circuits. Synthetic spend is $6 once
for the reusable constructor and $2 per task for direct weight writing. At
three tasks their estimated API spend per task is $2 each. The fixture makes
zero API calls.

Call `rwsp.baselines.run_comparison(manifest, round_report, direct_weights,
direct_solver)` with two adapter callables. Each call receives a fresh JSON
dictionary with `mode` (`direct_a_to_c` or `direct_a_solver`), `task_id`, and
`circuit`. The circuit uses the public `input_count`, `gates`, and `output`
fields. Only the solving adapter receives `assignments`, a batch of bit lists
in lexicographic order. Each adapter returns `BaselineTurn(data, usage=Usage())`.
Supply the flat 268 weights in the fixed C layout for direct weight writing, or
one integer bit per assignment in the supplied order for direct task solving.
An adapter can return `BaselineTurn(None, usage=usage, failure="provider_timeout")`
to retain usage on a failed call. Invalid model outputs count as failed tasks
and keep their assignments in the denominator. Provider, adapter, and
spend-preflight unavailability appear in scheduled counts and failure totals.

Pass `constructor=(provider, model)` when the round has multiple constructors.
The comparison uses that constructor's observed attempts. Direct baselines
and the generic evaluator retain their own scores when strict scores are null.
The comparison defaults to all manifest tasks. An explicit `task_ids` selection
restricts every method to those IDs in manifest order. Directly constructed
specialists use the recorded round's inference limit. The report includes
their C inference measurements alongside the generic circuit evaluator's wall
time and gate evaluations on the same inputs. Specialist scalar work and
Boolean gate evaluations use different units.

The amortization table uses each prefix of the selected tasks with observed
direct weight-writing outcomes, with one curve per observed RWSP construction
attempt. It divides the sum of one-time A construction,
B generation, and C inference by the number of tasks. The direct path includes
A weight writing and C inference for each task. Both paths must reach at least
`target_accuracy` exact task success on the same prefix for a matched
comparison. The default target is 1.0. The report gives per-stage wall times
and separate USD estimates. The USD estimate adds reported A API spend and
local B/C runtime priced at `local_cost_per_second_usd`. USD is unavailable
when required usage or local pricing is missing. The fixture uses a local
rate of zero so its synthetic spend illustrates the calculation.
