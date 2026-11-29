# Trained hypernetwork comparison

Run the comparison from the repository root with Python 3.12 or later.

```sh
python -m rwsp.hypernetwork > hypernetwork-calibration.json
python -m rwsp.hypernetwork --evaluation /private/round.json --artifact frozen-hypernetwork.json > hypernetwork-round.json
```

The default run trains on `fixtures/development.json` and scores on the separate public calibration suite. With `--evaluation`, the command freezes the graph before reading the supplied round manifest. The optional artifact path preserves the approved `rwsp-neural-v1` bytes and must be a new file. The command emits a report for every valid comparison, including runs with zero exact successes. [Circuit rounds](circuit-rounds.md)

## Fitting and replay

The reference B receives the same numeric task encoding as all neural programmers. It uses 32 random affine–ReLU features with a fixed seed, then fits a dense affine readout with ridge regression (`λ = 10⁻⁶`) against the 268 specialist weights that the conventional compiler produces for each development circuit. The training report records the configuration, development seed and ordered task IDs, error against compiler weights, local elapsed time, artifact size and limit, and artifact digest. Fitting uses Python's standard library with zero API calls.

The trained hypernetwork has its own comparison report, separate from strict construction attempts. Replay checks the evaluation manifest against development for matched difficulty and distinct truth tables. Only the frozen graph receives encoded evaluation specs. The shared evaluator instantiates the same C and compares every input assignment to the oracle. The report gives exact task totals, per-input accuracy, generation failures, and measured generation and inference costs by task ID.

Python callers can run `train_hypernetwork(development)` before the evaluation draw and retain `trained.artifact` with its `trained.training` record. Call `evaluate_hypernetwork(trained, manifest)` when the operator supplies a held-out manifest. [Hypernetwork module](../rwsp/hypernetwork.py)

## Public calibration result

The fitted B reproduced all nine development circuits exactly. On the separate public calibration suite, it solved **0 of 9** circuits exactly and returned the correct Boolean output on **77 of 144** assignments (53.47%). All nine generations produced valid weights. Fitting took about 30 ms in one local run. The artifact occupied 110,682 bytes of the 2,097,152-byte ceiling, B used 9,708 of 250,000 work units per task, and C used 285 of 285 work units per input. This run illustrates the gap between fitting the development weights and generalizing to distinct circuit compositions. [Calibration controls](calibration.md)
