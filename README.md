# Recursive Weight-Space Programming

The [benchmark page source](docs/index.html) explains what RWSP tests and shows the published model leaderboard. Open `docs/index.html` in a browser to preview it locally.

Run the local proof of concept from the repository root with Python 3.12 or later. It uses only the standard library.

```sh
python -m rwsp
python -m unittest discover -s tests
```

The demo reports `exact_success` as true and 16 of 16 assignments correct. The JSON output includes the expected and observed bits for every assignment. The command exits with status 1 if the generated specialist disagrees with the oracle on any assignment.

The [sequence-rule pilot](docs/sequence-pilot.md) adds behavior-to-weights tasks and exhaustively checks all 256 input assignments for each rule. The Boolean circuit demo serves as the smoke test.

The [relational fixture](docs/relational-demo.md) runs the strict construction, freeze, holdout, and replay workflow on a relational selection task without credentials.

The [mixed round](docs/mixed-round.md) runs a single frozen programmer on held-out relational, graph, and planning tasks and verifies the scored report offline.

The [mixed calibration protocol](docs/mixed-calibration.md) defines the balanced candidate, named budget profiles, controls, spend guard and release registration criteria.

## Public circuit and encoding

A circuit has one to four input wires and up to eight gates in topological order. It selects one input or gate wire as its output. Number wires from zero with the inputs first, then one wire per gate. Gate operands must refer to earlier wires. Binary gates take two operands and `NOT` takes one.

| Gate | Encoded ID | Behavior |
| --- | ---: | --- |
| `AND` | 1 | Both operands are 1 |
| `OR` | 2 | At least one operand is 1 |
| `XOR` | 3 | Exactly one operand is 1 |
| `NOT` | 4 | The operand is 0 |

The evaluator encodes each slot as three integers for the gate ID and two operand indices. The second operand index is zero for `NOT`. Gate wires in the encoding start at index 4 so the specialist layout is independent of the circuit's input count. Unused slots are `(0, 0, 0)`. A final integer selects the output wire. The 25 integers describe the circuit structure.

The public fixture computes `((x0 AND x1) AND x2) AND x3`. Its output is 1 on `1111`. The evaluator checks all 16 assignments against a Boolean oracle. A constant-zero programmer gives 15 correct assignments and fails the task.

## Neural programmer and specialist

The human-engineered neural programmer (B) is a frozen stack of affine, ReLU, and affine layers. The affine matrices have shapes `(350, 26)` and `(268, 351)`, counting the bias in each row's final column. For each encoded integer field, the first affine layer and ReLU compute hinge functions around possible integer values. The second affine layer combines their activations into wire selectors and gate-template coefficients. B's matrices are computed once from the public architecture and gate formulas. The evaluator runs those same matrices on each encoded specification.

The evaluator packs B's 268 outputs into the fixed specialist (C) parameter layout in row-major order. Each of the eight gate slots has the first three parameter groups below, followed by one final readout for the whole specialist.

| Parameter group | Shape | Forward pass |
| --- | --- | --- |
| Input routing | `(2, 12)` per slot | Two dot products against the 12 current signals |
| Hidden affine | `(2, 3)` per slot | Two affine neurons with a bias in each row's final column, then ReLU |
| Output combination | `(2,)` per slot | A dot product against the two hidden activations, stored at the slot's signal index |
| Readout | `(12,)` once | A dot product against the final signals, thresholded at `>= 0.5` |

C starts with the fresh input bits, pads the input area to four with zeros, and initializes the eight gate signals to zero. It runs all eight slots in order using only its generated parameters and the input assignment.

### Frozen submissions and evaluation budgets

Submit B as UTF-8 JSON with `"format": "rwsp-neural-v1"` and a `layers` array in execution order. The first layer receives the 25 encoded fields. The last layer must emit the 268 finite specialist weights.

| Layer | JSON fields | Output |
| --- | --- | --- |
| Dense affine | `"op": "affine"`, `"rows": [[w0, w1, ..., bias], ...]` | One output per row. The row includes a weight for each input, then a bias. |
| Sparse affine | `"op": "sparse_affine"`, `"rows": [[bias, column, weight, ...], ...]` | One output per row. Include the bias, then zero or more (column, weight) pairs in increasing column order. Omitted columns have weight zero. |
| ReLU | `"op": "relu"` | The input vector with negative entries set to zero. |

The loader caps artifacts at 2 MiB, 32 layers, 4,096 outputs per layer, and 1,000,000 scalar work units per graph. The evaluator accepts immutable artifact bytes, a frozen programmer from `rwsp.neural.load_programmer`, or `None` for a missing submission. The graph runs in a fresh forward pass for every circuit. Its operation set has no file, network, external model, or callback interface.

The default budgets are 250,000 work units per B generation and 285 per C inference. One unit covers a weight term (including a bias), a ReLU activation, or the C readout threshold. The evaluator checks each stage's work against its own budget before running that stage. Results report the work performed, work limit, and elapsed nanoseconds for the generation and each attempted inference. Timing measures the forward passes.

Missing or invalid artifacts, invalid emitted weights, and rejected generations yield failed tasks with every assignment in the denominator. Inference failures yield a missing observed bit for the affected assignment and also count as incorrect. The `failure` field identifies the stage failure when present, and `generation_success` indicates whether valid specialist weights were available for scoring.

[Pilot specification](docs/rwsp-pilot-spec.md) · [Design decisions](docs/pilot-design.md) · [Glossary](GLOSSARY.md)

The strict frontier runner is documented in the [pinned protocol](docs/frontier-pilot-protocol.md). See the [Flash-Lite pilot results](docs/frontier-pilot-flash-lite.md) and the [earlier Carbon and Argon launch report](docs/frontier-pilot-blocked.md).
