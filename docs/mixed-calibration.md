# Mixed benchmark calibration

[Mixed v3 results](calibration-v3-results.md) · [Mixed v4 results](calibration-v4-results.md) · [Mixed v5 results](calibration-v5-results.md) · [Mixed v6 results](calibration-v6-results.md) · [Mixed v7 results](calibration-v7-results.md)

[Mixed v7 release results](release-v7-results.md)

## Recurrent planning v7 candidate

Mixed round v7 retains v6 graph optimization and v5 relational selection. Its planning specialist uses shared dense neural blocks and runs an initial computation before the bound on dispatched actions. Public planning goals each expose a precedence motif and one cost, deadline and capacity profile. Held-out goals combine those motifs and profiles in other pairings. [Local v7 fixture](mixed-round.md#recurrent-planning-contract)

Select v7 with `--schedule` on the `dry-run` and `live` commands. The shared calibration allocation remains $13 within the $25 combined ceiling. Pass all previously exposed manifests with `--exclude`, including draws from unavailable attempts.

## Recurrent weighted graph v6 candidate

Mixed round v6 retains v5 relational selection and v4 planning. It adds weighted three-label graph assignments with two edge constraint tables, vertex permissions, and a global label quota. Held-out goals compose constraint motifs shown separately in development. The graph specialist receives the raw attributed graph and runs fixed shared neural blocks for 768 steps. B supplies all 839 coefficients. [Local v6 fixture](mixed-round.md#recurrent-weighted-graph-contract)

Select v6 with `--recurrent` on the `dry-run` and `live` commands. Pass all exposed manifests with `--exclude`. V6 can draw on up to $13 for calibration across the shared journal, including prior calibration spend. The combined $25 cap reserves at least $12 for potential release runs. Earlier reports retain their recorded $9 calibration allocation.

## Dense recurrent v5 candidate

Mixed round v5 retains the v4 graph and planning families. It replaces v4 relational selection with typed-walk reachability and state-dependent exceptions. The relational specialist uses a fixed, dense residual recurrent architecture. B supplies every affine coefficient. Its wiring specifies the dimensions and update schedule, leaving the mapping between hidden units and task semantics to the submission. [Local v5 fixture](mixed-round.md#dense-recurrent-candidate-contract)

Select v5 with `--dense` on the `dry-run` and `live` commands. Pass exposed v3 and v4 manifests with separate `--exclude` options. V5 uses the profiles below and the same 600-second timeout as v4. Its paid report records the evaluation source digest of every Python module in the calibrated harness.

## Harder v4 candidate

Mixed round v4 keeps three tasks per family and eight observations per task. It reserves compositions of relational quantifiers and exceptions for evaluation, adds signed graph constraints that depend on permitted two-hop paths, and uses five-job planning with precedence, deadlines and a shared resource cap. Each family keeps a shared-input pair with disjoint acceptable outputs. The C work limits per observation are pinned by the family architecture. The construction profiles below also apply to v4. The v4 calibration transport uses a 600-second timeout and zero retries.

Select v4 with `--hard` on the `dry-run` and `live` commands. Replay selects the protocol from the recording. When migrating from v3, pass the prior manifest with `--exclude`. The draw checks encoded goals and task and instance identities across exposed versions, and compares accepted output signatures among goals in the same family version. [Local v4 fixture and control coverage](mixed-round.md#harder-candidate-contract)

## Balanced v3 candidate

Mixed round v3 retains three tasks in each family from the v2 candidate. It keeps the relational interacting, quantifier and exception tasks, the first local graph task and both quota tasks, and all three planning tiers. Each task has eight observations. The relational, graph and planning conditioning pairs retain their shared inputs. The suite drops the invariant relational color-only goal, which prevents goal-disjoint v2 rounds, and the second local graph task to balance the families. The v1 and v2 round commands and replay formats remain supported. [Mixed round](mixed-round.md)

The v3 draw preserves the v2 family seed derivation, then selects the declared tasks in manifest order. A calibration run closes all scheduled construction attempts before drawing one shared manifest. The draw rejects task IDs, encoded goals and observation IDs that appear in development or a supplied exposed manifest. It also compares accepted output signatures over the pooled observations for each family. Relational signatures contain selected entities, graph signatures contain every satisfying labeling, and planning signatures contain every optimal plan. This is a finite witness check. The draw stops after 256 seeds if it cannot find an eligible manifest. For registration, a bounded diagnostic sample checks whether two more disjoint manifests are feasible. Diagnostic seeds are reserved for local probes.

## Named calibration settings

| Profile | A actions per attempt | A output tokens per action | B generation work per task |
| --- | ---: | ---: | ---: |
| Standard | 2 | 8,192 | 250,000 |
| Generous | 3 | 16,384 | 500,000 |

The default schedule runs two independent attempts per model and profile, Astra first and Carbon second, standard before generous within each model. GPT-6.2 Astra uses the Responses API with high reasoning, Standard service, explicit cache mode and storage disabled. Gemini 4 Carbon uses the Interactions API with high thinking and storage disabled. The harness gives both models public development tasks and sends their own previous reply with the latest public test history. It records the requested alias and returned model identifier for every response. The calibration transport uses a 240-second response timeout and zero retries. A provider-wide entitlement or quota failure within a model slot stops further requests for that model in the run and records every skipped slot. [Astra model](https://developers.openai.com/api/docs/models/gpt-6.2-astra) · [Gemini Interactions API](https://aistudio.google.com/api-reference/interactions-api?api-version=v1)

B uses the strict graph contract and C uses the fixed family architectures and inference limits in both profiles. Local controls score the analytical B, conventional solvers, shortcut candidates, constant weights, random weights and weight swaps on the common calibration manifest. The fitted hypernetwork trains only on public development targets and freezes before the draw. The standalone analytical comparison shares the teacher templates. [Construction contract](strict-construction.md) · [Mixed hypernetwork](mixed-hypernetwork.md)

The paid direct comparison takes the first task in each family and pairs it with the first generous attempt for each scheduled model. A-to-C sees the goal and architecture, writes the complete weight vector in one session and is scored by the same C engine. The direct solver has one separate session per observation and uses the same task criterion. The output ceilings are 6,144 tokens for weight writing and 1,024 tokens per direct solve. Reports show the declared three-task coverage and actual request availability. These comparisons are diagnostic because the paired replicate is selected by schedule. [Mixed reporting](mixed-report.md)

## Run and replay

Run in Python 3.12 or later from the repository root. The dry run prints the complete ordered schedule, first-request byte sizes and reservations, output cost ceiling and hard caps without a provider call. For a live run, provide the selected credentials through the local environment as `OPENAI_API_KEY` and `GEMINI_API_KEY`. Use a fresh output directory under the ignored `.rwsp-private/` folder and the same aggregate ledger path for all runs covered by the authorization.

```sh
python -m rwsp.mixed_calibration dry-run
python -u -m rwsp.mixed_calibration live .rwsp-private/calibration --ledger .rwsp-private/requests.jsonl
python -m rwsp.mixed_calibration replay .rwsp-private/calibration/calibration.json --ledger .rwsp-private/requests.jsonl
```

A dry run or calibration can explicitly select a model or budget with `--model` or `--profile`. GPT-6.2 Sol high is an explicit calibration option with its own recorded settings and rates. Pass previously exposed manifests with `--exclude` when making another draw. The relational pool has three color-pair compositions, so consuming a second disjoint calibration draw can make two future rounds infeasible. Reusing the same results directory fails. For an offline fixture, run `python -m unittest discover -s tests -p test_mixed_calibration.py`.

The shared journal reserves at most one input token per UTF-8 request byte plus 1,024 overhead tokens and the full output ceiling. It writes and syncs the reservation before sending. It applies the higher Carbon tariff to the guard and records the available date-specific rate for the spend estimate. An unknown outcome keeps its full reservation. Reported usage above a token reservation stops subsequent requests. The authorized combined guard is $25. The calibration allocation is recorded with each run. The guard locks the journal while a run is active. The command reports progress through stdout and writes each closed construction audit before opening the holdout. [Astra and Sol rates](https://developers.openai.com/api/docs/pricing) · [Carbon rates](https://aistudio.google.com/docs/pricing#gemini-4-carbon)

Calibration replay refreezes each programmer, checks round identities, verifies admissibility and conditioning controls, refits and scores the trained control, and regrades direct comparisons. It reports scheduled, available and valid attempts separately from exact tasks and behavioral misses. Each exact task requires every observation to pass. A behavioral miss requires a valid frozen B and valid C execution that returns an incorrect result or takes an illegal, nonterminating or suboptimal plan. A numerical inference failure, invalid construction or unavailable request lacks behavioral evidence. Paired reporting uses counts and descriptive means, ranges and sample standard deviations across independent attempts and round means. It keeps missing attempts visible and leaves unsupported rates unset. Include the shared journal to verify request counts, usage, spend and provider statuses against the run.

## Offline provenance audit

Use the original run name for the report's parent directory. The expected sequence file contains a JSON array of canonical manifest SHA-256 digests in exposure order. Prepare it from independent records and use `[]` when the expected history is empty. The audit rejects any difference from that sequence.

```sh
python -m rwsp.calibration_audit .rwsp-private/calibration/calibration.json \
  --expected-exposed expected-exposed.json \
  --ledger .rwsp-private/requests.jsonl --run-root .rwsp-private \
  --source-dir /path/to/calibration-revision-checkout
```

The journal and run root work together. For every calibration or release run recorded through the target run, the audit reads the original manifest and redraws it from its recorded seed. It looks for `<run-root>/<run>/manifest.json` or, for a release journal ID ending in `-round-1` or `-round-2`, the runner's nested `<run-root>/<release-directory>/round-<number>/manifest.json`. It rejects a run with manifests at both paths. It requires the target draw to match and all earlier draws to appear in order in the report's exposed sequence. An unavailable run counts if it drew a manifest. A missing original manifest leaves the journal history unverified. Additional exposures outside the journal can be pinned with the expected sequence file. The audit records the literal journal prefix digest, the original manifest file digests and the report file digest. It also checks each recorded direct response against the provider output in the journal. With neither history input, the exposure sequence comes from the report itself.

V5 and later recordings include a source snapshot. The audit validates the snapshot format and uses offline replay to regrade compatible recordings from past revisions. To verify an exact source pin, point the audit at the checkout used for calibration. It compares the complete Python module snapshot under that checkout's `rwsp/` directory, normalizing CRLF line endings. An integration checkout may also include the standalone audit and release commands, which the audit excludes if they are absent from the recording. V3 and v4 recordings lack this source pin. Release registration still requires the exact current evaluator source for v5 and later.

The audit derives direct solver objective gaps from the verified responses and the original instances. For weighted graph tasks it measures the gap for legal assignments. For planning tasks it measures the gap for legal plans that stop within the horizon. Scheduled and available attempts remain visible when a response lacks a measurable gap. Counts, totals and means are grouped by model and budget cohort, family and family version. Weighted graph reward and completed planning reward use separate units.

## Release registration

Generate an immutable registration only from verified observed calibration evidence.

```sh
python -m rwsp.mixed_calibration register .rwsp-private/calibration/calibration.json .rwsp-private/release-registration.json --ledger .rwsp-private/requests.jsonl
```

A single observed perfect attempt is a saturation result and blocks registration of this version. Registration also requires admitted controls and two completed, fully valid generous attempts from a named configuration with meaningful exact success and recurrent behavioral misses. The two attempts must have a shared missed task, the same returned model identifier and complete C coverage. If they qualify, their observed lower bounds determine the minimum exact successes, minimum behavioral misses and minimum valid-attempt coverage for that configuration. Both future private rounds must satisfy the frozen criteria. Registration pins the code digest, returned model, eligible profiles, sample sizes, limits, direct coverage, score definitions, overlap and uncertainty rules. Each private round independently draws its own common manifest after construction closes and excludes every previously exposed split. The release transport allows 600 seconds per response and records its zero-retry policy.

An empty cohort, a construction or generation floor, too little valid evidence, a ceiling, or an exhausted draw pool is a calibration blocker. Keep the audited attempts and document the measured blocker. Revise the candidate and recalibrate before registering a new version. Use diagnostic fixtures for harness verification. [Benchmark specification](benchmark-spec.md) · [Frontier headroom decision](adr/0016-validate-frontier-headroom-before-release.md)
