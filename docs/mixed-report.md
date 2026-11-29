# Mixed-round performance and cost report

Run from the repository root with Python 3.12 or later.

```sh
python -m rwsp.mixed_report run mixed-report.json --seed 42
python -m rwsp.mixed_report replay mixed-report.json
```

The local fixture freezes one reference programmer, scores all three task families, and runs paired direct weight writing and direct solving on the four relational tasks. The graph and planning direct tasks appear as unscheduled in the fixture. Both commands print the report's summary, and `run` writes the underlying evidence and derived summary to a new file.

## Build from recorded evidence

`rwsp.mixed_report.build_report` creates a `rwsp-mixed-report-v2` report from a sequence of round inputs. Each input has a nonempty `budget_profile` name, a `recursive` document from `rwsp.mixed_round.run_round`, and an optional `comparisons` map from attempt ID to direct comparison evidence. A profile name pins one benchmark protocol and construction configuration. Each profile can include multiple distinct manifests. Independently executed profiles can share a manifest. The builder rejects duplicate execution evidence across profiles, including copies with changed attempt labels.

`rwsp.mixed_report.run_direct_comparison(recursive, attempt_id, open_session, task_ids=...)` runs one paired comparison per selected task, using the specialist inference limit recorded for that family and profile. It returns the task-ID-keyed map to store under `comparisons[attempt_id]`. The default registry handles relational tasks. An additional family can supply `paired_families={family: pairing}` to the Python run, build, and replay functions, where `pairing` takes the pinned `MixedTask` and its recursive task result row and returns a `rwsp.direct.PairedTask`. Use the same pinned family adapters at replay. The report verifies the ordered task and fresh instance identities before accepting evidence.

Save the round input sequence as a JSON array to build from evidence that uses the built-in pairings.

```sh
python -m rwsp.mixed_report build rounds.json mixed-report.json --target-accuracy 0.75 --local-cost-per-second-usd 0.01
```

Replay reconstructs the mixed rounds, regrades direct responses and recomputes the report. It uses the recorded timings and adapter-reported usage as measurements from the original runs. It opens no provider sessions. Version 1 reports replay with their original summary rules. New paired direct comparisons for an unavailable construction carry its verified audit reason in the version 2 direct report.

## Read the summary

- Scheduled coverage counts tasks and instances assigned to each method. Planned coverage counts the full paired manifest. Observed failures, including invalid construction and invalid generation, stay in the scoring denominator. Provider and harness unavailability reduces observed coverage. An unavailable direct solver task can still contribute observed instance results.
- Exact task success, valid generation and correct-instance rates include their numerators and denominators overall, by family and by tier within family. The valid construction rate uses observed construction attempts. The recursive generation rate uses observed stage B tasks after a successful freeze. Its own coverage counts capture which tasks reached B, alongside end-to-end task and instance coverage. Planning rows also show counts and mean objective gap wherever the scorer recorded it.
- Stage A records actions, available request-detail counts, statuses, token usage, elapsed time and estimated API spend. Stage B records frozen artifact bytes, generation work and time, including repeated frozen artifact validation. Stage C records inference work and time and counts semantic relational selection misses. Specialist bytes are unmeasured in this recording format. Resource totals include their measured and expected counts. `null` represents an unknown measurement, an inapplicable field or a rate without observations, as indicated by its surrounding counts.
- Within a round, each observed construction attempt contributes one rate per metric. Each recorded direct comparison set similarly contributes one rate. Across rounds, the estimate uses equally weighted round means. Sample standard deviations require at least two groups. Task and instance counts describe performance within a group.
- Matched-cost rows show exact success on identical ordered task prefixes of the same manifest. Operating points carry replay-verified resource profiles, including the effective inference caps for the ordered tasks. Each budget ceiling is an observed cost. A row requires at least two distinct method and verified profile combinations under the ceiling. Time adds the measured elapsed time of the applicable stages. The USD estimate adds recorded API spend and B/C time at the supplied local price. An unknown required measurement leaves the metric unavailable.
- Amortized rows charge construction once and divide the measured prefix cost by the number of tasks served. Prefixes follow the scheduled paired tasks in manifest order and stop at the first unavailable outcome for either method. A point requires both methods to meet the same exact-success target, which defaults to 100%. The report makes no extrapolated break-even claim.
