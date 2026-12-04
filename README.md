# RWSP v2 research results

Read the [capability profile](docs/capability-profile-v2.md) for the scientific findings and limitations. The [final learning replication](docs/results/learn-late-r2/README.md) reports both rounds in order and records the disposition of the current research cycle.

| Question | Evidence |
|---|---|
| Which instruments passed public calibration? | [Original v2 MVP](docs/v2-reconciliation.md) and [successor instruments](docs/successor-public-calibration.md) |
| Can a model construct a programmer that generates a graph-specific optimizer? | [MWIS-EXEC-R1](docs/results/mwis-exec-r1/README.md) |
| Can a model construct a learner that uses unequal priors and later observations? | [First learning cohort](docs/results/learn-late-r1/README.md) and [independent replication](docs/results/learn-late-r2/README.md) |
| Why did three original learners return the wrong target? | [Retrospective R1 audit](docs/audits/learn-late-r1-interface/README.md) |
| What exactly did the models receive? | [Shared participant brief](docs/registrations/learning-frontier-proposal/common-brief.txt), [executable ABI](docs/registrations/learning-frontier-proposal/executable-abi.txt), [neural ABI](docs/registrations/learning-frontier-proposal/neural-abi.txt) |
| What was the earlier three-track benchmark's release status? | [Immutable v1.0 research preview disposition](https://github.com/KaiOda/RWSP/blob/release/rwsp-v1.0-preview/FINAL-DISPOSITION.md) |

## Reproduce the public results

Download or check out this public results branch. From its root, with Python 3.12 and its standard library, run

```shell
python -B -m experiments.learn_public_verify
```

This checks the exported file digests, rebuilds the 24 individual learning construction entries from the two original cohorts, checks the per-cell counts and exact binomial intervals, and reconciles settled and unresolved charges. It needs no network, API credentials or model calls. Inspect the [full comparison table](docs/results/learn-late-r2/round-comparisons.json) for per-learner coverage, losses, masked-query contrasts and measured resource use. An unavailable construction has no behavioral score. Realized zero probability on an observed outcome retains its infinite loss.

## Operator-only verification

Complete forecast receipts, provider responses, submitted sources and custody journals are restricted. An authorized custodian can independently verify predictions and verified usage from the original sealed data on an offline machine. Supply each unchanged archive at its original relative path, verify its inventory against the public evidence receipt, then run the commands for the corresponding sealed behavioral round.

```shell
python -B -m experiments.learn_paid_independent_replay .rwsp-private/learn-late-r1/cohort/round
python -B -m experiments.learn_paid_finance
python -B -m experiments.learn_r2_independent_replay .rwsp-private/learn-late-r2/cohort/round
python -B -m experiments.learn_r2_finance
```

Individual latency and memory values pertain to the registered Windows deployment. The statistical and financial replays read recorded measurements. Repeating timing on another host would constitute a different measurement. The reports distinguish scripted controls, independent one-shot constructions and predictions made by a frontier model itself.

Historical reports also describe workflows in their original full source checkouts. The public command above is the supported entry point for this compact release.

The public export contains organizer-authored documentation, aggregate measurement tables, original public participant packets and offline verification code. Internal links to material outside this export are labeled “operator repository.” Original source-byte digests are in [SOURCE-SHA256.json](SOURCE-SHA256.json); final export digests are in [SHA256.json](SHA256.json). Project-owned code is distributed under [MIT](licenses/MIT.txt), and original reports and measurement data under [CC BY 4.0](licenses/CC-BY-4.0.txt), attributed to RWSP contributors. Provider services, marks and third-party components retain their respective terms.
