# Offline resource planning fixture

From the repository root, use Python 3.12 or later to freeze one strict construction submission and score the generated specialist on eight fresh scenarios. The report path must be new.

```sh
python -m rwsp.planning_demo run planning-round.json --seed 42
python -m rwsp.planning_demo replay planning-round.json
```

Omit `--seed` for a random draw. Both commands print the artifact, manifest, and generated weight digests, along with the exact score. The report records the construction context and submitted artifact, the versioned manifest, stage work and elapsed time, and each rollout's actions, objective, independently verified optimum, and objective gap. Replay refreezes the submission, redraws the manifest using the recorded seed, regenerates weights, and checks actions, work, and scores. It validates and preserves the recorded elapsed times.

## Task and scenario

The `rwsp-task-envelope-v1` input to B contains 25 integers. It starts with family ID 3, then three costs from 1 to 4, three deadlines from 1 to 9, a resource cap from 0 to 12, and six precedence bits in this order `(0, 1), (0, 2), (1, 0), (1, 2), (2, 0), (2, 1)`. A bit of 1 requires the first job to complete before the second. The remaining 11 fields are zero. The evaluator draws one held-out goal and eight distinct scenarios after construction freezes. The public goal and scenario are excluded from the draw.

In a `rwsp-resource-planning-v1` scenario, three optional jobs each have a duration from 1 to 3 and a positive reward from 1 to 9. Each dispatch is atomic. A job can run once, must follow all its predecessors, and must finish by its deadline within the resource cap. The objective is to maximize the sum of completed job rewards and explicitly stop. The simulator checks each action before updating state. An independent search certifies the optimum by enumerating every ordered subset and checking precedence, deadlines, and total cost. Every legal plan achieving that optimum passes.

For example, with durations `(2, 1, 1)`, rewards `(5, 3, 3)`, costs `(2, 1, 1)`, deadlines `(2, 2, 2)`, and resource cap 2, either order of jobs 1 and 2 earns 6. Dispatching only job 0 earns 5 and fails the objective. Requiring job 1 before job 2 removes the reverse order. Increasing job 2's cost to 3 then makes dispatching only job 0 optimal.

## Specialist and budgets

C receives an 11-scalar observation with time and resources spent, three completed-job bits, three durations, and three rewards in that order. All job fields are in job ID order. Time, spending, and completed-job bits reset before each scenario. C selects one of four actions by its greatest output logit, breaking ties by lowest action ID. IDs 0 through 2 dispatch the corresponding job and ID 3 stops.

The fixed specialist uses dense affine layers with widths `11 → 31 → 16 → 16 → 10 → 7 → 4` and a ReLU after each hidden layer. B supplies all 1,435 finite weights in forward layer order, with each affine matrix flattened row by row and the bias last in each row. The fixture allows one construction action and 250,000 scalar work units for B. C has four decisions per scenario, including stop, at 1,519 work units per decision and at most 6,076 per rollout. The evaluator checks the remaining work budget before each decision.

The reference supplies neural weights that score all 16 remaining job orders, including the empty order. It reduces each group with the same first action to its maximum feasible reward and chooses the best next action. At each subsequent observation it replans from the updated state. The evaluator runs the simulator and oracle separately.

## Tiered held-out round

The `rwsp-planning-round-v1` protocol uses the same envelope, specialist architecture, transition rules and budgets. It records one frozen programmer and scores three tasks with eight scenarios per task.

```sh
python -m rwsp.planning_round run planning-tiered.json --seed 42
python -m rwsp.planning_round replay planning-tiered.json
```

The seed is sampled after construction freezes unless supplied for local reproduction. It permutes jobs into a distractor, a prerequisite, and a dependent job. Prerequisite and dependent costs are drawn independently from 1 to 2. The distractor costs their sum. One scenario batch is reserved for the resource tier, and the deadline and coupled tiers share the other batch.

| Tier | Resource cap | Deadlines and precedence |
| --- | --- | --- |
| `resource` | The distractor's cost | Every deadline is 9. There are no prerequisites. |
| `deadline_precedence` | The sum of all job costs | A seeded window of 1 or 2 sets deadlines at the window for the prerequisite, one later for the dependent, and two later for the distractor. The prerequisite must complete before the dependent. |
| `coupled` | The distractor's cost | Same deadlines and prerequisite as the paired task. |

The public development examples exercise spending, deadlines and precedence. Scored batches exclude every public scenario and share instances only within the declared pair. The draw compares each goal's set of optimal plans on the sampled scenarios and requires a difference between every pair of goals, including development goals. This check covers the sampled scenarios. Each scored scenario has a positive optimum and a manifest certificate listing all optimal action sequences, including the explicit stop.

The first resource scenario has two equally optimal job orders. The first paired scenario forces different first actions under the two caps. The second paired scenario gives the distractor the highest immediate reward, but completing the prerequisite and dependent pays more under the tighter cap. The third paired scenario makes the prerequisite miss its deadline, which blocks the dependent. The report includes the greedy control on every scenario. It records whether each executed action prefix is legal, whether it stops, its completed reward, and its gap to the certified optimum. A legal, stopped plan passes when its gap is zero.

At seed 42 the reference solves 24 of 24 instances. The greedy policy solves 20 of 24 and earns 5 against an optimum of 8 on the coupled counterexample. Replay regenerates the frozen artifact, manifest certificates, action traces, work and scores offline. It accepts nonnegative elapsed times as recorded observations.
