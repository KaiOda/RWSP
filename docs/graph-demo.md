# Offline graph labeling fixture

From the repository root, run a strict construction attempt and score its specialist on eight fresh attributed graphs with Python 3.12 or later. Give the run command a new report path.

```sh
python -m rwsp.graph_demo run graph-round.json --seed 42
python -m rwsp.graph_demo replay graph-round.json
```

The reference gets 8 of 8. Both commands print the task ID, frozen artifact, manifest and generated weight digests, and the score. The report contains the construction turn and receipt, versioned holdout, generated weight digest, and each graph's satisfiability witness, observed labeling, outcome, and inference work. Replay reconstructs the submission, draws the holdout again, and recomputes the weights and scores. It checks the full recording and treats elapsed times as recorded measurements. Omit `--seed` to draw a random 128-bit seed after freeze.

## Task and observations

Under `rwsp-graph-labeling-v1`, each graph has four nodes in ID order, one binary attribute per node, and simple undirected edges. B receives this `rwsp-task-envelope-v1` vector of 25 integers.

| Fields | Encoding |
| --- | --- |
| 0 | Graph family ID `2` |
| 1–4 | Label permission bits in attribute-major, label-minor order `(attribute 0, label 0)`, `(0, 1)`, `(1, 0)`, `(1, 1)` |
| 5–7 | Edge compatibility bits for unordered label pairs `00`, `01`, and `11` |
| 8–24 | Zero padding |

Each attribute permits at least one label. C observes four node attribute bits followed by six edge presence bits in pair order `01, 02, 03, 12, 13, 23`. It emits four binary labels in node ID order. The scorer checks each node's permission and every present edge's compatibility. A separate backtracking solver verifies that each scored graph has a satisfying assignment. The reported witness provides a satisfiability check, and the scorer accepts every labeling that meets the same constraints.

Construction sees one public graph and a goal that allows either label at every node and requires different labels at the endpoints of an edge. After a valid submission closes the attempt, the evaluator draws a goal that fixes exactly one attribute's allowed label. It samples eight distinct satisfiable graphs. Each has both attribute values and at least one edge, and each differs from the public graph.

## Specialist and budgets

B produces all 176 weights of a fixed affine layer with 16 rows, one per four-label candidate in lexicographic order from `0000` through `1111`. Each row contains the ten observation weights followed by its bias. The output is the candidate with the highest score, with ties broken by the lowest row index. Non-finite scores fail inference. The evaluator checks the length and finiteness of B's output and copies the weights. C receives a fresh forward pass for each graph.

The reference B generates affine rows that score candidates by the negative number of violated constraints. Satisfying assignments score zero. Candidate-intrinsic penalties can be expressed as biases. For example, a future goal could assign each candidate a penalty based on its label count while retaining the same observation shape and specialist architecture.

The fixture allows one construction action, 250,000 generation work units, and 191 inference work units per graph. The inference count comprises 176 weighted terms including biases and 15 comparisons for the readout. Failed generation fails the task. Exact task success requires a valid generated specialist and a satisfying assignment on every scored graph.
