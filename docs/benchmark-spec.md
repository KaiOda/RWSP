# Comprehensive RWSP benchmark

## Problem statement

The Boolean circuit and sequence-rule pilots establish a working constructor → neural programmer → specialist pipeline. Both tested Sol submissions solved the entire sequence holdout by building compact general compilers. The current suite distinguishes construction failures from working submissions, but offers little separation once a constructor finds the compiler. RWSP needs a broader test that measures behavioral errors from valid generated specialists at realistic budgets.

## Solution

Build a versioned strict benchmark in which one frozen neural programmer must generate specialists across relational transformations, graph constraint solving, and sequential resource planning. Give the programmer explicit goals and constraints after freezing it and disconnecting the constructor. Evaluate every specialist on fresh instances. Use human-engineered reference programmers and independent evaluators to establish solvability. Run named strong model configurations on at least two fresh private rounds at the generous budget before calling the version a frontier benchmark.

## User stories

1. As a benchmark maintainer, I want each construction attempt to produce one frozen programmer for all scored families, so that family-specific submissions cannot stand in for a reusable programmer.
2. As a constructor operator, I want a public task schema, architecture contract, budget, and development cases, so that I can construct and test an artifact against a known interface.
3. As a constructor operator, I want to derive weights with bounded construction-time arithmetic, so that I can express structured neural designs concisely.
4. As a maintainer, I want task specs to reach the programmer only after construction ends, so that the submitted graph cannot be adapted to the scored tasks by the constructor.
5. As an evaluator, I want all specialist parameters to come from B, so that the grader cannot perform task-specific compilation on B’s behalf.
6. As an evaluator, I want a public fixed specialist architecture per family, so that constructors are compared using the same parameter and inference constraints.
7. As an evaluator, I want bounded recurrent execution when a task needs iterative computation, so that specialists can plan and refine solutions while respecting a predictable budget.
8. As a researcher, I want previously unseen combinations of goals and constraints, so that repetition of development task parameters alone cannot explain performance.
9. As a researcher, I want fresh inputs for every specialist, so that fitting a finite set of scored instances is ineffective.
10. As a researcher, I want some pairs of tasks that share inputs and require different behavior, so that I can check whether the generated weights respond to the task specification.
11. As a researcher, I want structured-input tasks with interactions between rules, so that I can test relational selection, binding, and transformation.
12. As a researcher, I want graph tasks whose local choices interact with global constraints, so that I can test coordination across the graph.
13. As a researcher, I want planning tasks with deadlines, resource use, and precedence, so that I can test whether a generated specialist can make trade-offs over multiple steps.
14. As a submitter, I want every valid output that meets the objective to pass, so that equivalent colorings, plans, or output representations receive equal credit.
15. As a maintainer, I want independent validators and trusted reference solutions across the scored tiers, so that impossible tasks and broken graders are visible during calibration.
16. As a maintainer, I want negative controls and task swaps, so that I can catch a grader that accepts trivial outputs or ignores the task specification.
17. As a researcher, I want construction validity, generation success, exact task success, and partial progress reported separately, so that I can locate failures.
18. As a researcher, I want direct specialist construction and direct solving on paired tasks, so that I can measure the effect of adding the reusable programmer.
19. As a researcher, I want resource use by stage and performance-versus-cost curves, so that I can compare one-off costs and the cost of serving more tasks.
20. As a researcher, I want independent construction attempts on shared private rounds, so that uncertainty reflects independent model samples.
21. As a release maintainer, I want a published headroom criterion fixed before release evaluation, so that the required margin cannot shift in response to results.
22. As a reader, I want calibration failures, unavailable runs, and unsuccessful configurations documented, so that I can interpret what the released evidence supports.
23. As a contributor, I want a local, provider-free run and offline replay, so that I can verify an experiment without credentials.
24. As a contributor, I want the circuit and sequence suites to remain runnable, so that changes to the general evaluator cannot silently break existing pilots.

## Implementation decisions

### Task families

These are the initial task families and candidate distributions. Admit a difficulty tier to the scored benchmark after its reference programmer and validators pass. Version the bounds and encodings that pass calibration.

| Family | What B receives | What C receives and must produce | How the evaluator checks it |
| --- | --- | --- | --- |
| Relational transformations | A typed goal over entities, attributes, and relations. Include interacting predicates, bounded quantified conditions, and exceptions. | A fresh structured scene. Emit its transformed entity or relation set. | Evaluate the goal with a trusted relational interpreter. Compare semantic sets, with canonicalization for ordering and equivalent identities where specified. |
| Graph constraint solving | A graph constraint schema specifying admissible labels, edge compatibility and, in harder cases, global label quotas. | A fresh attributed graph. Emit an assignment that satisfies all active local and global constraints. | Check the assignment directly. Independently establish satisfiability for admitted instances. Accept any satisfying assignment. |
| Sequential resource planning | Transition and objective parameters that define task-specific constraints such as resource costs, precedence, deadlines and the optimization objective. | A fresh scenario and permitted observations during a bounded rollout. Emit actions that reach the goal at the required objective value. | Replay actions in the trusted simulator, check every constraint and termination, and compare the objective with an independent solver or certificate. Accept all qualifying plans. |

Use escalating difficulty through interacting rules and constraints, then through larger or longer instances where the control still succeeds. Examples include a relational exception whose applicability depends on a comparison across a neighborhood, a graph whose local assignments compete for a quota, and a planning objective that changes which legally available action is optimal. Retain simpler strata to expose meaningful partial success. Test shortcut candidates such as local-only labels, nearest-entity rules, and greedy schedules during calibration. Increase task complexity based on observed failures and reference feasibility.

### Construction and evaluation contract

- Run one audited strict construction session per independent attempt. A may use published development feedback and allowable weight arithmetic. Freeze one B artifact and record its digest. Disconnect A and exclude its provider, tools, and state from B evaluation. Keep the two existing smoke tests usable through their current entry points.
- Use a versioned, bounded neural runtime. Specify input layouts, shape and finite-value validation, allowed operations, parameter and work limits, static step caps, and reset boundaries. Prefer the existing affine and ReLU runtime when the reference fits. Add statically bounded neural recurrence where a family requires it. Validate and meter all operations and recurrent steps. Reject unsupported operators and external calls. Preserve existing artifact format semantics for earlier pilots.
- A task envelope identifies the family and contains the encoded goal and constraints. The evaluator serializes only the published task fields, with fixed padding and declared types. B starts from its frozen state for every task. It emits the parameter tensor bundle for the family’s public architecture. Layout selection, validation and copying are the evaluator’s only steps between B output and C weights.
- C resets before each fresh instance or rollout. Its inputs are the family’s documented observation interface. Task-specific decisions enter through weights from B. Its execution has no network, filesystem, host callbacks, or further calls to B. Trusted environment transitions and scoring are evaluator operations outside the specialist.
- Define each task’s exact criterion and instance set before scoring. Under optimization, specify whether exact means a verified optimum or another explicitly declared objective target. Document arithmetic and tolerances where needed. Each test instance must be legal, solvable and attributable to the generator version. Reject unverified instances. Accept every output that meets the same criterion.

### Rounds and experimental controls

- Maintain separate development, calibration and private release splits. Split by rule and constraint composition, with independent seeds, and compare behavior on shared witness inputs to reject equivalent tasks on supported finite domains. Where exhaustive equivalence is impractical, use canonicalized semantics and discriminating witnesses. Describe the overlap check and its limits. Draw private tasks and instance seeds after every A attempt closes. Give all constructors in a round the same ordered, balanced manifest. Pin and audit benchmark, schema, evaluator and budget versions.
- Keep at least one admissible human-engineered reference B that covers the whole scored manifest under the declared limits, and a separate oracle or verifier for the behaviors it solves. Run a conventional solver, standalone specialist where feasible, and an appropriate fitted hypernetwork as additional comparisons. Run random, constant and mismatched-weight controls. Include task-conditioning pairs with common inputs and at least one witness where correct behavior differs between tasks. A general algorithm embodied in a valid artifact remains an admissible solution.
- Evaluate direct A-to-C and A-to-answer baselines on the same preregistered tasks and fresh instance sets with separate sessions. Direct A-to-C shares C's architecture and instance access contract. For direct solving, give A the task and the allowed instance observations. Count model usage and tools allowed by the declared comparison protocol. Pair and report results by task. Compare end-to-end cost at a matched accuracy target over increasing task counts. Report a break-even point only when measurements support one under the stated budget and task distribution.
- Record validation failures, incomplete responses and provider unavailability. Observed invalid constructions or invalid generations contribute failed tasks. Infrastructure and authorization failures are recorded as unavailable, with explicit denominators. Publish stage measurements for actions, tokens, request statuses, estimated spend, bytes, measured work, elapsed time and coverage. Include observed headroom separately from missingness. Report exact task success overall and by family and tier. Report instance success, objective gap and resource use alongside it.
- Use the paired manifests and independent attempts as the experiment design. Report counts and uncertainty at the attempt and round level. Treat many instances from one B as measurements of that artifact. Rank only within the same versioned test and budget profile, including the same evaluation round. As budget grows, display the full comparison and its coverage rather than selecting only the winning operating point.

### Calibration and release evidence

- First, deliver a provider-free vertical slice and controls for each family. Second, run one full frozen B across all three families on a paired calibration round. Select standard and generous budget profiles using calibration. Use candidates that show meaningful partial success and repeatable failures of valid specialists. Include a generous profile that can test whether the gap persists with additional construction and neural computation.
- Before the private release rounds, register the model snapshots, harness and reasoning settings, per-stage resource limits, reference eligibility checks, the minimum behavioral margin below 100%, minimum valid-attempt coverage, the number of independent attempts and rounds, and the exact score and uncertainty calculations. Determine numeric thresholds from calibration. Freeze these choices and use at least two fresh private rounds. Set an authorized API spend cap for paid runs.
- Release a frontier-tested version only when every admitted stratum has verified positive controls, the strongest tested setups repeatedly miss the preregistered behavioral margin, and the scored suite exhibits meaningful partial success. If the version saturates or produces a floor effect, record that outcome and revise with new calibration tasks and fresh release holdouts. Never tune tasks against a release holdout and reuse its score as confirmation.
- Report results as headroom for the named tested model configurations and budgets. WeightBench and ARC-AGI-2 use distinct metrics and protocols. Cite their native results for context. Use the paired RWSP comparisons to substantiate claims about the impact of the recursive pipeline. [WeightBench scoring](https://github.com/Aayush-Marasini/WeightBench/blob/main/docs/SPEC.md) · [ARC Prize testing policy](https://arcprize.org/policy)

## Testing decisions

- Exercise the highest seam through a provider-free construction, freeze, private-draw, scoring and replay run across all three families. The fixture should end with a common B receipt, verifiable generated weights and results in every family. Test that the scoring inputs are absent from the construction context and are sampled after the last construction attempt closes.
- Add small exact fixtures for each family with hand-checked semantics. Include relational rules with changed semantics, multiple valid graph assignments, several equally optimal plans and a legal but suboptimal plan. Use exhaustive checks where state spaces permit them, and cross-check the grading oracle and reference using an independently written solver on small cases.
- Verify boundary behavior with malformed and over-budget graphs, wrong-shaped or non-finite emitted tensors, forbidden operations, recurrent-step exhaustion, single-instance failures that invalidate a task, invalid and unavailable construction attempts, and no provider access during replay.
- Replay altered manifests, modified artifacts and inconsistent report scores and check rejection. Verify stage accounting, paired direct adapters, task-conditioned weight swaps, and group-level aggregation on mixed success. Use existing circuit and sequence end-to-end tests as compatibility checks.
- Treat calibration evidence as an acceptance test for each task stratum. Unit and integration tests establish correctness of the harness. Held-out model experiments establish the measured difficulty.

## Out of scope

- Unrestricted recursion, self-improvement, or calls to external services from evaluated artifacts.
- Examples-only induction, weight fitting, and architecture search in the primary strict track.
- Copying ARC tasks or WeightBench datasets into the scored suite, or making a universal claim about benchmark difficulty from their native percentages.
- A new website or public ranking before the version has scored evidence and verified replay.
