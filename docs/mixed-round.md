# Provider-free mixed round

Run and replay the reference construction from the repository root with Python 3.12 or later.

```sh
python -m rwsp.mixed_round run mixed-round.json --seed 42
python -m rwsp.mixed_round replay mixed-round.json
```

Omit the seed to draw a fresh 128-bit seed after construction closes. The run writes a new file with the shared manifest, the public prompts and construction audits, every task result, and family totals for each attempt. Both commands print the verified manifest identity, construction receipts, and family scores.

The [mixed-round performance and cost report](mixed-report.md) combines verified round evidence with paired direct results and compares coverage, accuracy and measured cost across profiles.

## Version 1 contract

The round uses relational selection v2, graph labeling v1, and resource planning v1. The manifest always orders four relational tasks (color, any, all, unless), one graph labeling task, and one precedence planning task. Each task has eight scored instances. Relational Any and Unless share a batch with at least one distinguishing scene. Each family draw uses the first 16 bytes of the SHA-256 digest of the canonical JSON array containing the protocol ID, round seed as an integer, and family ID. The family fixtures exclude development goals and instance IDs.

Each construction attempt sees only the public development split. The round closes every attempt before it draws the private manifest. Each successful attempt supplies one frozen B and one submission receipt. Evaluation starts B afresh with the 25 fields of each task envelope. The first field identifies the family.

| Family | Family ID | Prefix length | Specialist scoring |
| --- | ---: | ---: | --- |
| Relational | 1 | 188 | Compare the selected entity set with the relational oracle. |
| Graph | 2 | 176 | Check the chosen labeling against the node and edge constraints. |
| Planning | 3 | 1,435 | Check rollout legality, termination, and independently computed optimal reward. |

B emits exactly 1,435 finite values for any task. The evaluator validates the entire output and copies the family prefix into the fixed specialist layout. The reference B uses ReLU to pass the encoded fields and a constant to the matching family readout. During C inference, every instance has fresh observations and a fresh initial state.

## Offline verification

Replay reconstructs each construction from its recorded actions, freezes the submissions again, and redraws the ordered manifest from the round seed. It reruns B and the specialist evaluators and compares the resulting audit, receipts, generated-weight digests, task outcomes and family counts with the saved report. Elapsed times remain measurements from the original run and are checked for valid format. The replay uses the local evaluation code and recorded actions.

The Python entry points are in `rwsp.mixed_round`. `development_tasks()` returns the public split, `draw_mixed_manifest(seed)` returns the pinned private tasks, and `evaluate_mixed_task(programmer, task)` scores a frozen B on one such task.

## Full candidate contract

`rwsp.mixed_round.CANDIDATE_PROTOCOL` selects `rwsp-mixed-round-v2`. The candidate preserves the envelope and weight prefix lengths above. It uses all four relational v2 strata, graph labeling v2 with two local and two quota tasks, and all three resource planning strata. It draws eight instances per task using the published family generators. The family seed derivation includes the selected protocol. The family generators exclude development inputs and compare task behavior on sampled witnesses to check composition overlap.

Pass `protocol=CANDIDATE_PROTOCOL` to `development_tasks`, `draw_mixed_manifest`, `run_round`, or `reference_programmer` to use the candidate. `evaluate_mixed_task` takes the family version from the task. `mixed_round.replay` selects the protocol from the recording. The default entry points continue to use version 1.

## Candidate admission controls

```sh
python -m rwsp.candidate_controls run candidate-controls.json --seed 42
python -m rwsp.candidate_controls replay candidate-controls.json
```

The run freezes one analytical B using the candidate construction config, then scores it on the same manifest and runtime limits used for submissions under that config. The JSON contains the construction audit and per-task runtime results, conventional and shortcut outputs, independent certificates, negative-control outcomes, and admissions by stratum. Replay refreezes B and recomputes every result offline.

Admission requires all reference tasks and conventional outputs to pass, all reference outputs and trusted checks to agree with independent solutions, a scored shortcut on every instance, and passing conditioning checks for the family. The independent checks use set algebra for relational goals, enumerate all 16 graph assignments, and enumerate feasible planning orders by completed-job subset. The planning check compares both the optimal certificates and the simulator's behavior on every nonrepeating order ending with stop. The checks cover the sampled manifest.

The conditioning witnesses are the first shared input from each published pair generator. The Any and Unless goals share a scene, the two quota goals share a graph, and deadline-precedence and coupled planning share a scenario. Their acceptable outputs must be nonempty and disjoint. Reference weights must pass for both goals. A zero weight vector and a single vector of independently sampled -1 or +1 weights (seed 48120) must each fail at least one goal. Both directions of the weight swap must fail. Swaps cover these six paired tasks, and the report counts the other five tasks as unscored for that method.

For seed 42, the manifest digest begins `fd04d0a3` and the B receipt begins `2758433a`. All nine strata passed admission. The one reference B solved all 11 tasks and 88 instances. Conventional outputs and independent checks agreed on all 88 instances.

| Family | Stratum | Reference exact tasks | Shortcut correct instances |
| --- | --- | ---: | ---: |
| Relational | Simple | 1/1 | 8/8 |
| Relational | Interacting | 1/1 | 6/8 |
| Relational | Quantifier | 1/1 | 7/8 |
| Relational | Exception | 1/1 | 5/8 |
| Graph | Local | 2/2 | 16/16 |
| Graph | Quota | 2/2 | 8/16 |
| Planning | Resource | 1/1 | 6/8 |
| Planning | Deadline and precedence | 1/1 | 5/8 |
| Planning | Coupled | 1/1 | 7/8 |

The nearest-entity shortcut checks only the nearest outgoing neighbor, with entity ID breaking ties because the scene supplies no geometric distance. The local graph method solves the node and edge constraints with the quota removed. The greedy planner chooses the legal job with the largest immediate reward. Its misses were legal but suboptimal plans. On the three conditioning witnesses, the constant and swapped weights passed zero of six evaluations, and random weights passed one graph evaluation.

Across the 64 local checks with seeds 0 through 63, all nine strata passed admission on every draw. The nearest-entity shortcut sometimes solved a whole interacting, quantifier, or exception task. Local-only labeling always missed at least one quota instance, and greedy planning always missed at least one instance in each planning stratum.

## Harder candidate contract

`rwsp-mixed-round-v4` combines three held-out relational compositions, one signed graph task and two two-hop graph tasks, and three planning precedence structures. The planning specialist can choose up to five jobs and must choose a stop action. The evaluator accepts any graph labeling that satisfies the constraints and any legal plan that achieves the certified optimum. B still emits 1,435 finite values. The graph specialist uses 1,072 of them and the planning specialist uses 1,328.

```sh
python -m rwsp.mixed_round run mixed-v4.json --hard --seed 42
python -m rwsp.mixed_round replay mixed-v4.json
python -m rwsp.candidate_controls run controls-v4.json --hard --seed 42
python -m rwsp.candidate_controls replay controls-v4.json
```

All 32 diagnostic seeds from 0 through 31 passed admission for every stratum. The reference and conventional solutions agreed on all 2,304 instance evaluations. All eight family strata had instances where their shortcut missed. These checks establish reference feasibility and exercise the controls on sampled inputs. [Paid calibration protocol and release criteria](mixed-calibration.md)

## Dense recurrent candidate contract

`rwsp-mixed-round-v5` applies a typed-walk query to three-entity relational scenes. The task specification supplies an automaton over edge labels and positive and forbidden target predicates. A source is selected when it satisfies the positive reachability condition and avoids the forbidden condition. Walks can revisit entities in different automaton states.

The relational specialist uses 1,417 B-supplied weights and 19,581 inference work units per scene. A shared dense neural update runs for five steps. C receives the scene and the fixed source index for each evaluation. The scoring oracle checks reachability in the scene and automaton product graph. The independent control enumerates typed walks, and a four-edge shortcut tests whether the fifth step can change the result.

```sh
python -m rwsp.mixed_round run mixed-v5.json --dense --seed 42
python -m rwsp.mixed_round replay mixed-v5.json
python -m rwsp.candidate_controls run controls-v5.json --dense --seed 42
python -m rwsp.candidate_controls replay controls-v5.json
```

All strata passed admission on the 32 diagnostic seeds from 0 through 31. Every relational task had at least one instance where the four-edge shortcut disagreed with the exact answer. The v5 generator also left room for two disjoint draws after excluding the exposed v3 and v4 calibration manifests and a v5 diagnostic draw.

## Recurrent weighted graph contract

`rwsp-mixed-round-v6` replaces the signed graph task with six-vertex weighted graph optimization. Task goals encode permissions by vertex type, two edge compatibility tables, a global quota for label two, and two reward multipliers. C assigns one of three labels to each vertex. Any feasible assignment with maximal certified reward passes.

The graph specialist takes 839 B-supplied weights and runs for a fixed 768 recurrent steps. Fixed computation supplies raw graph fields, shared affine and ReLU blocks, state updates, sum pooling, and output decoding. The reference encodes exhaustive search inside the generated recurrent network. The evaluator checks the result against an external exact optimization control. The per-graph limit is 2,943,096 inference work units.

```sh
python -m rwsp.mixed_round run mixed-v6.json --recurrent --seed 42
python -m rwsp.mixed_round replay mixed-v6.json
python -m rwsp.candidate_controls run controls-v6.json --recurrent --seed 42
python -m rwsp.candidate_controls replay controls-v6.json
```

## Recurrent planning contract

`rwsp-mixed-round-v7` uses the published five-job goal envelope, observation fields, and six-decision environment. The specialist receives 823 B-supplied weights and embeddings. It runs 192 neural updates on the initial observation before the per-decision readout begins. Its prior state and the current raw observation feed the readout of the five dispatch scores and the stop score. Each proposed plan is replayed and compared with a separately certified optimum. The rollout limit is 567,290 inference work units.

The reference scans job subsets and uses backward precedence and deadline scheduling. The certificate enumerates legal ordered plans. The dense specialist topology supplies shared job layers, job-axis mixing, pooling, and global and local state. B chooses what those state channels represent. [Lawler's single-machine sequencing algorithm](https://pubsonline.informs.org/doi/10.1287/mnsc.19.5.544)

```sh
python -m rwsp.mixed_round run mixed-v7.json --schedule --seed 42
python -m rwsp.mixed_round replay mixed-v7.json
python -m rwsp.candidate_controls run controls-v7.json --schedule --seed 42
python -m rwsp.candidate_controls replay controls-v7.json
```
