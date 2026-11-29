# Offline relational fixture

From the repository root, use Python 3.12 or later to freeze one neural programmer and score four relational tasks on eight fresh scenes each. The report path must be new. Omit `--seed` to draw a fresh 128-bit seed after the construction attempt closes.

```sh
python -m rwsp.benchmark run relational-round.json --round --seed 42
python -m rwsp.benchmark replay relational-round.json
```

Both commands print the frozen artifact and manifest digests, exact task and instance counts overall and by tier, and the scores from swapping the paired tasks' weights. The reference solves all four tasks and all 32 task-scene cases. The report records the construction receipt, the versioned manifest, each task's generated weight digest and work, and the expected and observed entity sets. Replay freezes the recorded submission locally, redraws the manifest from the recorded seed, and verifies the full report, including both weight swaps. It recomputes work and scores while allowing elapsed times to differ.

## Version 3 composition split

Use the version 3 fixture to evaluate rules that combine quantification and a reciprocal exception.

```sh
python -m rwsp.benchmark run relational-composition.json --composition-round --seed 42
python -m rwsp.benchmark replay relational-composition.json
```

`rwsp-relational-fixture-v3` publishes worked goals for `color` and `any`, both with the exception disabled. The public contract explains the primitives. The private draw uses four tasks in order: `color`, `any` with the exception, `all`, and `all` with the exception. The same color pair can appear in development and in a held-out composition. The reciprocal exception excludes a source whenever an outgoing target of the specified target color links back to it. Under `all`, the source must still have an outgoing link and every outgoing target must have that color.

`rwsp-relational-selection-v3` uses family ID 1, the two colors, and rule bits in `color`, `any`, `all` order. Index 6 is the exception bit, index 7 is the version marker 1, and indices 8 through 24 are zero. The specialist uses the same 188-weight layout and 228-unit per-scene limit as v2. The v3 reference detects reciprocal matching targets in one of the three pair rows. The interpreter walks links directly to check the quantifier and exception independently.

Each task has eight fresh scenes. The two exception tasks share a batch whose first scene makes the quantifier affect the selected set. The plain `all` batch begins with a scene where applying the exception would shrink the selected set. The sampler checks for distinct observed signatures across all six public and held-out goals using the union of their scenes. A distinct signature supplies a concrete witness that two goals differ. The reference solves all 32 task-scene cases, and swapping the two exception specialists fails in both directions.

A later mixed protocol can use `rwsp.relational_demo.composition_development_tasks()`, `draw_relational_composition_round(seed)`, `composition_tier(goal)`, and `COMPOSITION_FAMILY_INSTRUCTIONS`. `rwsp.relational` supplies `RelationalCompositionGoal`, `composition_reference_programmer()`, and the shared evaluator and interpreter. `rwsp.relational_comparison.paired_task` handles direct comparisons under the v3 contract. Existing mixed protocols and relational v1 and v2 use their original contracts.

## Version 2 task and split contract

In `rwsp-relational-selection-v2`, a scene contains four indexed entities with binary colors and up to 12 distinct directed links. Self-links are outside the schema. The goal specifies binary source and target colors and one rule. The interpreter selects sources of the specified source color using the following conditions.

| Tier | Rule | Condition on the source |
| --- | --- | --- |
| Simple | `color` | The source color suffices. The envelope encodes its unused target color as zero. |
| Interacting | `any` | At least one outgoing link ends at an entity of the target color. |
| Quantifier | `all` | The source has at least one outgoing link and every outgoing link ends at an entity of the target color. |
| Exception | `unless` | The `any` condition holds and the source has no reciprocal link with an entity of the other color. |

The `rwsp-task-envelope-v1` input to B has 25 integers. Index 0 is family ID `1`. Indices 1 and 2 encode the source and target colors. Indices 3 through 6 contain a one-hot rule in `color`, `any`, `all`, `unless` order. The remaining 18 indices are zero. All tasks return sets of entity IDs. The independent interpreter walks the scene's directed links directly. Grading compares semantic sets, accepting equivalent orderings and repeats of the same ID and rejecting missing or extraneous entities.

The `rwsp-relational-fixture-v2` development split publishes all four rules with color pair `(0, 0)` on two public scenes. After freeze, `color` uses source color `1`. The other three tasks share a color pair drawn from `(0, 1)`, `(1, 0)`, and `(1, 1)`. The sampler skips public scenes and uses distinct scenes within each task. The `any` and `unless` tasks share their full batch. The simple batch starts with a scene containing both colors. The quantifier batch starts with a scene where `all` selects a nonempty proper subset of `any`. The shared batch starts with a scene where the exception removes some of the entities that `any` selects and retains at least one. Later scenes are sampled without filtering their expected outputs. The round accepts a draw only when every development and held-out goal has a distinct signature over the sampled scenes. This establishes distinguishing witnesses on the recorded draw.

Both directions of the `any`–`unless` weight swap score the source task's generated weights against the other task on the shared batch. The first shared scene witnesses the change in correct behavior. Each swap fails exact task success for the reference. Swap scores are recorded alongside the scored round.

## Version 2 specialist and budgets

C observes four entity-color bits in ID order and 12 directed link bits in source-major, target-minor order. B emits all 188 specialist weights in forward order.

| Rows | Inputs and parameters | Operation |
| --- | --- | --- |
| Three rows for each directed pair, in observation order | Target color, outgoing link bit, reverse link bit, and a bias per row | Affine and ReLU |
| One row for each entity, in ID order | Source color, the nine outgoing activations in target and row order, and a bias | Affine and select the entity when the result is at least 0.5 |

Each scene is a fresh forward pass with a 228-unit inference limit. The three pair rows in the reference detect a matching neighbor, a nonmatching neighbor, and a reciprocal nonmatching neighbor. The goal fields set the readout weights that combine these activations with the source color. The evaluator validates the emitted shape and finite values, then copies the generated weights into the published layout. The fixture allows one construction action and 250,000 work units for B per task. The existing `rwsp-neural-v1` artifact limits apply.

## Version 1 compatibility

The original single-task fixture scores one held-out goal on eight fresh scenes. Run it without `--round`. Replay reads the report's protocol version and selects its matching contract.

```sh
python -m rwsp.benchmark run relational-v1.json
python -m rwsp.benchmark replay relational-v1.json
```

Both commands print the same manifest, frozen artifact and generated weight digests, along with exact task success and the number of correct scenes. The fixture's reference gets 8 of 8. The report contains the construction turn and receipt, the versioned holdout, and per-scene expected and observed entity IDs. Replay freezes the recorded submission locally, regenerates the holdout from its recorded seed, and verifies the full report. It preserves recorded elapsed times and recomputes work and scores. For repeatable draws from a chosen seed, add `--seed 42` to the run command.

### Task and scene contract

The construction fixture receives the public runtime and task contract plus one development example with source and target colors both zero. A valid submission closes the construction attempt and freezes B. Only then does the evaluator draw a holdout seed, choose one of the other three color pairs, and draw eight distinct scenes that each have both selected and unselected entities. Each scene differs from the public scene.

The `rwsp-task-envelope-v1` input to B has 25 scalars. The first is the relational family ID `1`, followed by source and target colors in `{0, 1}` and 22 zeros. All three fields have integer encoding. Each `rwsp-relational-selection-v1` scene has four indexed entities with binary colors and a directed link relation. Self-links are outside the schema. A source is selected when it has the goal's source color and has at least one outgoing link to an entity of the goal's target color. The interpreter evaluates the selection directly on the entities and links. Grading compares sets of entity IDs and accepts any order.

### Specialist and budgets

C observes four entity-color bits in ID order and 12 directed link bits in source-major, target-minor order. B supplies all 64 of C's weights in the following forward order.

| Rows | Inputs and parameters | Operation |
| --- | --- | --- |
| One row for each of the 12 directed pairs, in observation order | Source color, target color, link bit, then a bias | Affine and ReLU |
| One row for each of the four entities, in ID order | The three outgoing pair activations in target ID order, then a bias | Affine and select the entity if the result is at least 0.5 |

The fixture allows one construction action. The existing `rwsp-neural-v1` artifact limits are 2 MiB, 32 layers, 4,096 outputs per layer and 1,000,000 scalar work units. B has a 250,000-unit generation limit, and C has an 80-unit limit per scene. The evaluator checks B's output for the declared length and finite numeric values before copying it to C's parameter layout. Each scene is a fresh forward pass. An invalid generation fails the task, and exact success requires every scene to score correctly.
