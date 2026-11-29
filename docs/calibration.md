# Pilot calibration

Run the controls from the repository root with Python 3.12 or later.

```sh
python -m rwsp.calibration > calibration-report.json
python -m unittest discover -s tests
```

The command reports the public development suite and nine separately seeded public calibration tasks. It uses seed `525753502d43414c4942524154494f4e` for calibration and excludes every development truth table from that draw. Both suites have three circuits at each size and depth pair of `(3, 3)`, `(5, 4)`, and `(8, 5)`. Keep these public behaviors out of later private scored rounds. [Circuit rounds](circuit-rounds.md)

## Pinned evaluation choices

| Choice | Pilot setting |
| --- | --- |
| Circuit grammar | One to four input bits, up to eight topologically ordered gates, and one output wire. All scored tiers use four inputs and at most depth five. |
| Gate vocabulary | Binary `AND`, `OR`, and `XOR`, plus unary `NOT`. |
| B input | 25 numeric fields, with three fields for each of eight gate slots and one final output-wire field. |
| B operations | Feed-forward dense affine, sparse affine, and ReLU in `rwsp-neural-v1`. |
| B admission bounds | 2,097,152 artifact bytes, 32 layers, width 4,096, and 1,000,000 structural work units. |
| B generation budget | 250,000 work units per task. The positive control uses 103,518 units on every tested circuit, leaving room for other bounded graphs. |
| C architecture | Eight fixed gate slots. Each uses two length-12 routing vectors, two affine ReLU rows of two inputs plus bias, and two output coefficients. The final length-12 readout is thresholded at 0.5. B supplies all 268 weights. |
| C inference budget | 285 work units per assignment, covering the fixed 268 parameters, 16 hidden ReLUs, and one threshold. |

The human-engineered B uses an affine–ReLU–affine graph to convert each integer field to routing selectors or gate-template coefficients. Its JSON artifact runs through the same validation, budget checks, and exhaustive specialist scoring as a submitted B. The exact result for every four-bit assignment supports the architecture and vocabulary through size eight and depth five.

## Reference outcomes and costs

| Control | Development exact | Calibration exact | Generation work per task |
| --- | ---: | ---: | ---: |
| Human-engineered B | 9/9 | 9/9 | 103,518 |
| Conventional compiler | 9/9 | 9/9 | 293 |
| Precomputed lookup | 9/9 | 0/9 | 293 on a hit, 25 on a miss |
| Constant zero | 0/9 | 0/9 | 268 |
| Swapped specialist weights | 0/9 | 0/9 | 268 |

The two positive controls solve all three tasks in every tier of both suites. The lookup precomputes only the nine development circuits. It matches encoded specifications, stores 5,410 canonical JSON bytes under the same 2 MiB artifact ceiling, and returns a generation failure on a miss. The constant specialist gets 15 of 16 assignments right on the four-way conjunction and fails exactly at `(1, 1, 1, 1)`. For swapped weights, each circuit receives the compiler output for the next circuit in the same manifest, with wraparound. All weights validate and every swapped task has an assignment mismatch.

The compiler and lookup use the same 250,000-unit generation limit and the same C inference budget as the human control. Their generation work proxies count 25 task fields plus 268 emitted scalars where available. The swapped control charges the 268 forwarded scalars. B's graph work counts affine coefficients and biases plus per-value ReLUs. These counts document the work proxies for each method. Compare measured durations for the host and neural paths on the same machine.

In one local run, the calibration tasks took a median of about 3.64 ms to generate with the human B and 4.4 µs with the compiler. The median lookup miss took 1.5 µs. Each valid run's median C inference took about 29–30 µs per assignment. Setup creates and serializes the 208,397-byte human B, the 1,142-byte constant B, and the lookup table. The report includes setup duration, byte counts, and SHA-256 digests. Generation timing covers execution after encoding and artifact validation for B, or the host generation operation for the comparators. Inference timing covers C's forward pass. All controls run locally without construction tokens or API spend.

Two consecutive runs reproduced task IDs, assignment results, work counts, and artifact digests. The report contains the per-task and per-assignment evidence and exits unsuccessfully if a control violates its expected outcome. Python callers can use `compile_weights(circuit)` for canonical compiler targets and `evaluate_controls(development, manifest)` to apply the same controls to a supplied round manifest. [Calibration module](../rwsp/calibration.py)
