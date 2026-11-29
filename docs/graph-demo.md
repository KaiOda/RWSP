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

The reference B generates affine rows that score candidates by the negative number of violated constraints. Satisfying assignments score zero. The quota round below adds a bias penalty based on the candidate's label count.

The fixture allows one construction action, 250,000 generation work units, and 191 inference work units per graph. The inference count comprises 176 weighted terms including biases and 15 comparisons for the readout. Failed generation fails the task. Exact task success requires a valid generated specialist and a satisfying assignment on every scored graph.

## Tiered graph constraints round

```sh
python -m rwsp.graph_round run graph-constraints-round.json --seed 42
python -m rwsp.graph_round replay graph-constraints-round.json
```

The `rwsp-graph-labeling-v2` task contract keeps the four-node observation, 176 specialist weights, and 191 inference work units. An inclusive interval constrains the number of nodes labeled `1` and thereby also the number labeled `0`. The envelope keeps fields 0–7 above. Field 8 is the version bit `1`, fields 9–13 allow counts of `1` from zero through four, and fields 14–24 are zero padding. B subtracts one from a candidate's score when its count falls outside the interval. The fixed specialist applies the same affine rows and readout on every graph.

The `rwsp-graph-round-manifest-v2` draw starts after construction freezes. The seed selects which attribute has a fixed label, the fixed label, and a compatibility rule for the quota pair. The local tier uses the two remaining edge rules and the full quota interval `[0, 4]`. The quota tier uses the sampled edge rule and two different exact label counts with the same node permissions. The round scores eight graphs per task. Each graph has both attribute values and at least one edge. The quota pair shares its eight graphs, and the local batches are distinct from those graphs, each other, and the public graph.

A backtracking solver prunes infeasible prefixes using the node domains, earlier neighbors, and remaining capacity for label `1`. The evaluator checks its witness by inspecting the completed assignment directly before admitting the graph. It grades specialist outputs by the same direct constraints and accepts every satisfying assignment. The draw compares the accepted sets of all 16 assignments for each development and held-out goal on the selected graphs and the public graph, admitting the round only when all goal signatures differ. The manifest includes the exact accepted sets for the quota pair on its first shared graph. Both sets are nonempty and disjoint.

With seed 42, the provider-free reference passes all four tasks. A control generates the original local-constraint weights under the same budget, so the quota can reject an output that meets every node and edge constraint.

| Tier | Reference exact tasks | Reference correct instances | Local-only exact tasks | Local-only correct instances | Local-only failures |
| --- | ---: | ---: | ---: | ---: | --- |
| Local | 2/2 | 16/16 | 2/2 | 16/16 | 0 |
| Quota | 2/2 | 16/16 | 1/2 | 8/16 | `quota_constraint` on 1 task and 8 instances |
| Total | 4/4 | 32/32 | 3/4 | 24/32 | `quota_constraint` on 1 task and 8 instances |

The report records per-task generation and per-instance solver witnesses, observed labels, work, and failure reasons. Task failure counts use the task's generation failure or first failing instance. Instances skipped because generation failed have their own count. Replay rebuilds the frozen programmer, relaunches the seeded draw, and verifies the manifest, weights, and breakdowns while retaining recorded elapsed times. The four-node candidate tiers establish offline solvability and sensitivity to the quota.
