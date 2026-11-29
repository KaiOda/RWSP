# Offline relational fixture

From the repository root, use Python 3.12 or later to run one strict construction attempt and score its specialist on eight fresh scenes. The report path must be new.

```sh
python -m rwsp.benchmark run relational-round.json
python -m rwsp.benchmark replay relational-round.json
```

Both commands print the same manifest, frozen artifact and generated weight digests, along with exact task success and the number of correct scenes. The fixture's reference gets 8 of 8. The report contains the construction turn and receipt, the versioned holdout, and per-scene expected and observed entity IDs. Replay freezes the recorded submission locally, regenerates the holdout from its recorded seed, and verifies the full report. It preserves recorded elapsed times and recomputes work and scores. For repeatable draws from a chosen seed, add `--seed 42` to the run command.

## Task and scene contract

The construction fixture receives the public runtime and task contract plus one development example with source and target colors both zero. A valid submission closes the construction attempt and freezes B. Only then does the evaluator draw a holdout seed, choose one of the other three color pairs, and draw eight distinct scenes that each have both selected and unselected entities. Each scene differs from the public scene.

The `rwsp-task-envelope-v1` input to B has 25 scalars. The first is the relational family ID `1`, followed by source and target colors in `{0, 1}` and 22 zeros. All three fields have integer encoding. Each `rwsp-relational-selection-v1` scene has four indexed entities with binary colors and a directed link relation. Self-links are outside the schema. A source is selected when it has the goal's source color and has at least one outgoing link to an entity of the goal's target color. The interpreter evaluates the selection directly on the entities and links. Grading compares sets of entity IDs and accepts any order.

## Specialist and budgets

C observes four entity-color bits in ID order and 12 directed link bits in source-major, target-minor order. B supplies all 64 of C's weights in the following forward order.

| Rows | Inputs and parameters | Operation |
| --- | --- | --- |
| One row for each of the 12 directed pairs, in observation order | Source color, target color, link bit, then a bias | Affine and ReLU |
| One row for each of the four entities, in ID order | The three outgoing pair activations in target ID order, then a bias | Affine and select the entity if the result is at least 0.5 |

The fixture allows one construction action. The existing `rwsp-neural-v1` artifact limits are 2 MiB, 32 layers, 4,096 outputs per layer and 1,000,000 scalar work units. B has a 250,000-unit generation limit, and C has an 80-unit limit per scene. The evaluator checks B's output for the declared length and finite numeric values before copying it to C's parameter layout. Each scene is a fresh forward pass. An invalid generation fails the task, and exact success requires every scene to score correctly.
