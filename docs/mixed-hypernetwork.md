# Mixed-round trained hypernetwork comparison

Run the provider-free comparison from the repository root with Python 3.12 or later.

```sh
python -m rwsp.mixed_hypernetwork run mixed-fit.json --seed 42
python -m rwsp.mixed_hypernetwork replay mixed-fit.json
python -m rwsp.mixed_round run mixed-strict.json --seed 42
```

The two run commands produce the same `manifest_sha256` when given the same seed and benchmark revision. Each scores the same tasks and instances with the fixed specialist architectures and graders. Omit `--seed` to draw a fresh 128-bit round seed after fitting and freezing B. Both commands write new files. `--fit-seed` controls the random features independently of the round seed.

## Fitting and comparison contract

The fitter reads the six public development tasks returned by `rwsp.mixed_round.development_tasks()`. It fits to the vectors emitted by the public analytical family templates on those six encoded goals. Each teacher target is padded to the 1,435-scalar B output width. Development instances identify the split and the fitter uses only the task specifications and teacher weights as fit data. It has no evaluation manifest input. The round validates the frozen artifact before drawing the holdout. After the draw only the frozen B runs on the held-out task envelopes in the fitted arm.

The fit uses 32 seeded random affine–ReLU features and one ridge regression solve for the dense readout with a ridge penalty of `1e-6`. The training receipt records the development task and instance IDs, the development and teacher target digests, the fit seed, both the zero-readout and fitted mean squared error, the fixed work parameters, elapsed time, and frozen artifact byte count and digest. Loss is averaged over all 8,610 scalars including padding. Fitting uses only the Python standard library and incurs zero API spend.

The standalone arm uses the same public analytical templates directly on each held-out encoded goal and fixed C layout. It produces one C per task with no scored instance access during construction. It covers all three fixed architectures in this fixture under a per-task preparation limit of 250,000 work units and the same C inference limits as the fitted arm. Its shared teacher templates make it an analytical control. Learned and provider-constructed standalone specialists are outside this comparison.

The report includes emitted C bundles and digests, per-task and per-instance results, planning objective gaps, and measured work and elapsed nanoseconds for weight preparation and inference. Work measures neural execution. Standalone preparation time includes building and validating the template. A second metered B pass captures the fitted bundle for the audit and verifies its digest against the evaluator's receipt. The family totals account for one generation per task, with audit capture work recorded separately. Planning inference work varies with the number of steps before termination or failure.

Offline replay refits B from public data, verifies its exact bytes and receipt, redraws the common manifest, and checks both methods' recorded bundles, outcomes and work. Replay checks that elapsed times are nonnegative integers and leaves the original measurements in the report. Reproduce exact floating-point receipts with the same Python runtime and benchmark revision.

## Seed-42 fixture

The manifest digest is `b737f4117035dae6928760789b2bc50af6cca207d08b9abb195eceb568af2fd1`. With default fit seed `1381454672`, all six fitted bundles passed validation. The fit drove training MSE from `12.19` to `1.42e-11`. One Python 3.12 run took 99 ms, including 3,136 teacher generation work units, and produced a 357,756-byte artifact under the 2 MiB limit.

| Family | Fitted exact | Fitted instances | Fitted preparation work | Fitted inference work | Standalone exact | Standalone instances | Standalone preparation work | Standalone inference work |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Relational | 0/4 | 5/32 | 192,876 | 7,296 | 4/4 | 32/32 | 1,232 | 7,296 |
| Graph | 0/1 | 1/8 | 48,219 | 1,528 | 1/1 | 8/8 | 432 | 1,528 |
| Planning | 0/1 | 0/8 | 48,219 | 27,342 | 1/1 | 8/8 | 1,472 | 31,899 |

This fixture measures transfer from six public teacher bundles to one shared mixed manifest. The fitted comparison scored 0/6 exact tasks and 6/48 instances. The analytical control and the separately run strict reference both scored 6/6 exact tasks and 48/48 instances on that manifest.
