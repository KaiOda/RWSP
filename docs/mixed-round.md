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
