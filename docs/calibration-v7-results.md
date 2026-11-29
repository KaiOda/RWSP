# Mixed benchmark v7 calibration results

The November 29, 2026 calibration tested two independent GPT‑6.2 Astra constructions at high reasoning and the generous budget. Both constructions closed before the common draw. The evaluator excluded all five preceding manifests, including the unavailable v6 draw. The evaluator ran at commit `aedfe1bae50d64b9e109b2ef82ffbcf5a95b4e5f`. The calibration manifest digest is `e4a5a8c5c12fb31e7f90a878ead24e2bcd919f9eda05a366a29bcbaf5c622c0e`.

| Generous attempt | Tasks with valid specialists | Exact tasks | Correct instances |
| --- | ---: | ---: | ---: |
| First | 9/9 | 6/9 | 48/72 |
| Second | 9/9 | 6/9 | 48/72 |

Both programmers solved every relational and planning instance. All six graph specialists executed and returned labelings. Every labeling violated the global graph quota. Both constructions missed the same three tasks. This is evidence of behavioral headroom for this configuration and calibration draw. The graph misses occurred on a new cohort and new goals. The v6 graph scores and v7 graph scores alone cannot isolate why the constructions changed.

All reference and conditioning controls passed. The standalone analytical comparison passed 9/9 exact tasks and all 72 instances. The fitted hypernetwork emitted nine valid bundles and scored 0/9 exact tasks and 3/72 instances. On the paired first task from each family, the first recursive attempt scored 2/3 exact tasks and 16/24 instances. Direct specialist construction and direct solving each scored 3/3 and 24/24.

All 29 requests returned completed status. Estimated v7 usage was **$1.677216**. The shared estimate reached $10.402304, and the guard accounted for $11.418104 against the $25 cap. The difference reflects two earlier reservations without reported usage.

Offline replay verified the calibration report, including its controls, direct comparisons and request ledger. Registration pinned the evaluator, reasoning profile, earlier exposures, minimum coverage, exact successes and behavioral misses before the two private release rounds. This version's planning goals vary constraints under a fixed total-reward objective. [Release preregistration](release-v7-protocol.json)
