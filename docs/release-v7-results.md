# Mixed v7 release results

`rwsp-mixed-round-v7` **failed its preregistered release gate** on November 29, 2026. Both private rounds completed and passed control admission. Three of four frozen neural programmers produced valid specialists for every task, and each of the three solved all nine tasks. The remaining programmer produced an output of the wrong width on all nine tasks. Offline replay returned `status=complete` and `qualified_for_release=false`. The leaderboard still reflects the earlier pilots. [Benchmark specification](benchmark-spec.md) · [Preregistered protocol](release-v7-protocol.json)

## Configuration and gate

The tested configuration was GPT-6.2 Astra, requested and returned as `gpt-6.2-astra`, with high reasoning at the generous budget. The Responses API used the default service tier, explicit prompt caching, storage disabled, a 600-second timeout, and zero retries. Each independent construction attempt had up to three actions with 16,384 output tokens per action. B had 500,000 work units per task to generate the specialist's weights. C had a family-specific inference limit bounded by the overall ceiling of 2,943,096 work units per instance. [Preregistered protocol](release-v7-protocol.json) · [Mixed task and inference contracts](mixed-round.md)

Each round used one common manifest with three relational, three graph, and three planning tasks, with eight fresh instances per task. Both constructions closed before the runner selected the first eligible recorded seed. The draw checked task IDs, encoded goals, instance IDs, and accepted outputs on pooled witnesses against development and exposed evaluation data. The second draw also excluded the first release round. The behavioral comparison establishes separation on the recorded witnesses. [Preregistered draw protocol](release-v7-protocol.json)

The gate required admitted controls and two fully valid attempts in each round. Each of those attempts had to solve at least six tasks exactly and register at least three behavioral misses on valid specialist execution. The thresholds came from two fully valid calibration attempts that each scored 6/9 and missed the same three graph tasks. Exact task success requires passing all eight instances. [Calibration results](calibration-v7-results.md) · [Release decision rule](adr/0016-validate-frontier-headroom-before-release.md)

| Round | Replicate | Tasks with valid specialists | Exact tasks | Correct instances out of scheduled | Behavioral misses on valid execution |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 1 | 0/9 | 0/9 | 0/72 | 0, with zero valid tasks |
| 1 | 2 | 9/9 | 9/9 | 72/72 | 0 |
| 2 | 1 | 9/9 | 9/9 | 72/72 | 0 |
| 2 | 2 | 9/9 | 9/9 | 72/72 | 0 |
| Total | 4 | 27/36 | 27/36 | 216/288 | 0 |

All four constructions completed and froze. Round 1 replicate 1 emitted 24 finite values where the task envelope required 1,435. The evaluator recorded nine `invalid_weights` failures before specialist inference. Each of the three fully valid attempts solved 24/24 instances per family, including the weighted graph family that had failed in calibration. Round 1 had 1/2 fully valid attempts and round 2 had 2/2, with zero gate-qualifying attempts in either round. Both rounds recorded `behavioral_ceiling`.

Across the three fully valid independent attempts, the exact-task count averaged 9, ranged from 9 to 9, and had a sample standard deviation of 0. The behavioral-miss count averaged 0, ranged from 0 to 0, and had a sample standard deviation of 0. The two round means have the same summaries. These are descriptive statistics from three valid constructions on two private rounds. The instances measure the behavior of each frozen programmer.

## Controls and paired comparisons

Every scored stratum passed admission in both rounds. The reference neural programmer, independent conventional solvers, and standalone analytical specialists were exact on all nine tasks and 72 instances per round. Each family's shared-input conditioning check passed in each round. The fitted hypernetwork emitted nine valid bundles per round and solved 0/9 exact tasks in each, with 9/72 and 14/72 correct instances. The round reports include the constant, random, mismatched-weight, and shortcut results by stratum.

The direct comparisons used the first task in each family and the first recursive replicate in each round. Direct specialist construction used one request per task with a 6,144-output-token ceiling and the same specialist inference engine. Direct solving used one request per observation with a 1,024-output-token ceiling. Both methods solved all 6/6 paired tasks and 48/48 instances. The matched recursive replicates scored 0/3 tasks and 0/24 instances in round 1 and 3/3 and 24/24 in round 2. This subset diagnoses the effect of the round 1 generation failure. It contains six task observations in a single configuration and budget, which limits conclusions about comparative accuracy or cost break-even. [Comparison protocol](mixed-report.md)

## Requests and stage costs

All 58 requests completed, 29 per round. Every returned model identifier matched the requested Astra model, and all input and output usage stayed within its reservations. Each of the four constructions used one action. Request elapsed times below sum the recorded request times.

| Method at A | Completed requests | Input tokens | Output tokens | Request elapsed (s) | Estimated API spend |
| --- | ---: | ---: | ---: | ---: | ---: |
| Recursive construction | 4 | 31,204 | 39,200 | 836.03 | $1.817632 |
| Direct specialist construction | 6 | 5,854 | 25,273 | 371.06 | $1.057752 |
| Direct solving | 48 | 14,096 | 9,666 | 242.47 | $0.499408 |
| Total | 58 | 51,154 | 74,139 | 1,449.56 | $3.374792 |

Recursive B generation measured 392,184 work units over 36 tasks, including nine shape failures, and the four frozen B artifacts totaled 273,920 bytes. Recursive C used 254,145,384 work units over 216 executions. C used 56,476,592 work units over 48 executions for direct specialist construction. B and C incurred zero API spend. `release.json` records local timings, stage coverage, and paired and amortized cost summaries. Each round directory contains its `manifest.json`, `round.json`, and the closure, seed, and scoring evidence used to verify them.

The shared estimated spend reached **$13.777096**. The shared guard accounted for **$14.792896** against the **$25** cap, including $1.015800 in earlier terminal unknown-usage reservations. All release reservations closed.

## Offline reproduction

Extract the replay bundle and run these commands from its root with Python 3.12 or later. The bundle contains the pinned `rwsp/` source, the original registration and calibration report, the shared request journal, and both closed release rounds. Keep the release directory's original name so it matches request identifiers in the journal. Replay uses recorded provider responses and runs locally without credentials.

```powershell
Set-Location 'C:\path\to\extracted-evidence'
$run = 'release-v7-20261129T215336Z'
python -m rwsp.mixed_release replay `
  --registration release-registration-v7.json `
  --calibration-report calibration-v7-20261129T211817Z/calibration.json `
  --ledger requests.jsonl --output $run |
  ConvertFrom-Json | Select-Object run_id, status, qualified_for_release
```

The expected output has run ID `release-v7-20261129T215336Z`, status `complete`, and `qualified_for_release` equal to `False`. Replay checks the saved decision against the rederived result. It verifies the construction closure before each draw, regenerates the manifests, refreezes the saved submissions, regrades the controls and comparisons, and verifies request and spend evidence.

The replay source matches Git revision `f06c1cc933b71b4752eb5cbe4f4a216c181a7315`. Replay checks the preregistration's evaluator sources and rebuilds `plan.json` with the normalized SHA-256 of `rwsp/mixed_release.py`. The runner is pinned separately because it was added after calibration. A runner revision with a different source digest fails the saved-plan check.

| Evidence | SHA-256 |
| --- | --- |
| Preregistration file | `c72fd841df6cdccd5906f41554f8e0174080b12c7833a54cf40ba83ba6e56bf8` |
| Calibration report file | `37004b242d5c649c61f4e0a4613b2b9ad5343d1c09327e4032745de5420eb4ee` |
| Canonical calibration report | `c0247908297a609308a3240d2deac865c84528724d1f805031081900eaf5a3fd` |
| Preregistered evaluator snapshot | `7eddbdc478d7d3e0dd0ddd695ade60db3ecbb7f03b2228fa3337db68b8520ddd` |
| Release runner source, LF normalized | `cbe0145efcd4b029fea1418be825b3b4b3444f503d43df3fe5ea6819bf15252d` |
| Preregistered journal prefix, 368 records and 526,133 bytes | `d663b1bad09b430c41caafebdd2795d6f5a895e4b48f665ea6702364a259df5d` |
| Release `plan.json` file | `53937077fae0da5261bd33c95b2b95b0ff58bc679659858ea2563df1f1131dd1` |
| Round 1 canonical manifest | `84862452ae7767b8fffafc3b01c7461adbee4a825418f38fe0f9208720ef09e3` |
| Round 2 canonical manifest | `5f8988b1a942ac3164dd300df330291d09614accd8503987d7b2178c274ed0cc` |
| Release `release.json` file | `c684baf7a5c1dd68c3373989b9e06f415cbbc03c226a80f46550ed75c72d9651` |

## Scope

The result establishes a behavioral ceiling for the valid GPT-6.2 Astra high-reasoning constructions at the generous budget on these two v7 rounds. It covers v7's fixed architectures, task distributions, and planning constraints under a fixed total-reward objective. Other configurations, budgets, and task distributions require their own evidence.

WeightBench aggregates per-task scores from its weight-space tracks using its own validity rules and scoring formula. ARC-AGI-2 measures exact grid predictions under its two-attempt protocol. Consult each benchmark's native scores and testing rules for context. [WeightBench specification](https://github.com/Aayush-Marasini/WeightBench/blob/main/docs/SPEC.md#3-evaluation-metrics) · [ARC-AGI-2 scoring](https://arcprize.org/competitions/2026/arc-agi-2#scoring-methodology) · [ARC Prize verified testing policy](https://arcprize.org/policy#how-we-run-evaluations-arc-agi-1-arc-agi-2)
