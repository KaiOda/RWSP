# RWSP strict weight-space programming pilot

## Problem Statement

As a researcher, I want to know whether a frontier LLM can build a neural network that independently generates specialist neural networks for held-out tasks. Direct weight-writing benchmarks can evaluate a model that writes one specialist after seeing its task. RWSP asks whether the constructor can do the work of creating a reusable neural programmer before the evaluation tasks are revealed.

The first experiment needs a task family with explicit behavior, a reliable oracle, and controls that expose where the computation happens. Otherwise a high score could come from a conventional compiler in the evaluator, reused development behavior, or a trivial predictor that gets most assignments right.

## Solution

Build a local, reproducible strict weight-space programming pilot for small Boolean circuit compositions. A frontier LLM, the constructor (A), builds a neural programmer (B) from a design under a shared development budget. Freeze B and disconnect A before revealing any held-out task specification. For each task, reset B to its frozen state, supply the encoded specification, and run B once within budget to obtain the weight tensors of a specialist (C). Run C using the public, evaluator-owned architecture, B's weights, and fresh input assignments.

Score a task as solved only if B produces valid weights and C matches the Boolean oracle on every assignment. First establish feasibility with a human-engineered B and controls. Use independent construction attempts on shared private tasks to evaluate model differences after the feasibility checks pass.

## User Stories

1. As a benchmark maintainer, I want a local development workflow, so that I can reproduce the pilot without frontier-model API access.
2. As a constructor operator, I want public instructions and a common construction environment, so that model comparisons reflect the same opportunity to build B.
3. As a constructor operator, I want a public gate vocabulary, circuit grammar, and development suite, so that I can design and debug B against known behaviors.
4. As a constructor operator, I want to compute B's weights with code from a design, so that analytical construction is admissible in the strict track.
5. As a reviewer, I want construction logs that capture tool use and development feedback, so that I can distinguish design revisions from fitting B's weights.
6. As a constructor operator, I want to choose B's graph within an approved operation set, so that I can explore different neural programming designs.
7. As a constructor operator, I want the specialist architecture, parameter shapes, and forward pass published before construction, so that I know what B must emit.
8. As a benchmark maintainer, I want to freeze a specific B artifact before revealing held-out tasks, so that A's construction is independent of the scored task set.
9. As a benchmark maintainer, I want to disconnect A from evaluation, so that the frozen B generates specialists independently.
10. As a benchmark maintainer, I want the evaluator to encode each task specification, so that every B gets the same description of the requested behavior.
11. As a reviewer, I want B's neural computation to determine C's parameter values, so that a host-side compiler cannot receive credit for weight generation.
12. As a constructor operator, I want B to be able to encode a circuit for an interpreter or compute and store a truth table in C's weights within budget, so that valid analytical designs can compete.
13. As a benchmark maintainer, I want B to start from its frozen state on each task and emit one specialist, so that task order and evaluator feedback cannot help later generations.
14. As a benchmark maintainer, I want evaluation to admit only valid bounded neural artifacts, so that I can run generated submissions in isolation.
15. As a benchmark maintainer, I want C to receive only its weights and fresh bit assignments, so that it can execute independently of A, B, and the task specification.
16. As a task designer, I want circuits made from familiar gates at several sizes and depths, so that I can test composition without conflating it with difficulty.
17. As a task designer, I want held-out circuits to differ behaviorally from every development task, so that equivalent rewrites cannot inflate evidence of generalization.
18. As a task designer, I want private task draws from public generation and split rules, so that a round evaluates tasks reserved for scoring.
19. As an experimenter, I want every construction attempt in the comparison to face the same held-out tasks, so that comparisons are paired.
20. As a researcher, I want each specialist checked on every assignment, so that errors on rare inputs count.
21. As a researcher, I want invalid or missing specialists to count as failed tasks, so that reporting reflects the reliability of the full pipeline.
22. As a researcher, I want exact task success, generation success, per-input accuracy, and results by difficulty, so that I can see where a system succeeds and fails.
23. As a researcher, I want separate construction, generation, and inference budgets and measurements, so that I can locate the costs in the pipeline.
24. As a benchmark maintainer, I want a human-engineered B under the same submission rules to solve through the hardest admitted difficulty tier, so that the target architecture and operation set have a demonstrated positive control.
25. As a researcher, I want conventional compiler and precomputed lookup baselines, so that I can see what simpler approaches achieve under comparable budgets.
26. As a benchmark maintainer, I want random or constant outputs and swapped specialist weights as negative controls, so that I can catch scoring and task-conditioning errors.
27. As a researcher, I want a trained hypernetwork baseline on the same tasks, so that I can compare direct construction with fitting where that comparison is claimed.
28. As a researcher, I want direct A-to-C construction and direct A task solving on the same tasks, so that I can evaluate the contribution of a reusable B.
29. As a researcher, I want a comparison with a generic circuit evaluator, so that any claim about specialization efficiency has a reference point.
30. As a researcher, I want amortized cost comparisons at a matched accuracy target across task counts, so that I can assess when building B pays off.
31. As a researcher, I want repeated independent construction attempts and uncertainty across those attempts, so that one B's assignments do not masquerade as independent LLM trials.
32. As a reproducing researcher, I want the round manifest after the round closes, together with versioned protocol, artifacts, results, and failures, so that I can reproduce the evaluation.
33. As a benchmark maintainer, I want explicit feasibility criteria before interpreting frontier-model results, so that claims reflect the evidence the pilot actually provides.

## Implementation Decisions

- **Construction contract.** Give A the same instructions, public development tasks, local tools, and isolated execution environment under a common construction budget. Analytically computing B's weights and revising a design after inspecting development failures are allowed. Fitting B's weight values to task examples or performance, including automated score-based sweeps and closed-form fitting, belongs in the separate training-assisted track. Retain logs and the submitted artifact for audit.
- **Freeze and evaluation contract.** Freeze the submitted B before revealing any held-out specifications and disconnect A. Reset B to that snapshot for each task. Supply the encoded specification once and evaluate one emitted C. Keep prior task state, hidden results, and scoring feedback outside B's generation process.
- **Neural programmer runtime.** Allow A to arrange approved neural operations into a bounded graph. Run the graph and tensors in isolation from networks, filesystems, other models, and user-supplied callbacks. Prefer feed-forward graphs if the human-engineered control fits. Consider bounded recurrence if the pilot requires it. Isolate untrusted construction code from the host and all scored task data.
- **Weight-generation boundary.** The evaluator encodes the requested behavior as input data, validates emitted tensors, and packs them for C. B's neural computation determines all of C's weight values supplied for the task. Use one public, evaluator-owned C architecture with fixed parameter shapes and forward pass. A shared interpreter or a B-computed truth table encoded in emitted weights is valid within budget. Run C on fresh assignments with those weights and without a task descriptor or a call back to B.
- **Circuit generation and splits.** Use one family of small Boolean circuits built from public gates. Draw compositions privately for each evaluation round and share the draw across the comparison. Use complete truth tables to require each held-out behavior to differ from every development task on at least one valid assignment. Compare circuits at similar sizes and depths across development and holdout. Publish the grammar, generation and split rules, and development suite upfront. Release the scored manifest after the round closes.
- **Budgets and reporting.** Apply separate limits to A's construction, B's per-task generation, and C's per-input inference. Establish limits with development runs and freeze them before scoring. Record tokens, API spend, runtime, and artifact size by stage where applicable. Compare the cost of construction, generation, and inference with direct A-to-C construction at matched accuracy across task counts.
- **Scoring and replication.** The primary score is the fraction of held-out circuits with exact task success. All input assignments must agree with the oracle for a task to pass. Missing, invalid, or over-budget artifacts count as failures at their applicable stage. Report generation success, per-input accuracy, results by difficulty, and costs separately. Compare independent construction attempts on paired tasks and estimate uncertainty across attempts.
- **Controls and claims.** Require a human-engineered B, a conventional compiler, a precomputed lookup baseline, and negative controls. Include the trained hypernetwork, direct A-to-C construction, and direct A task solving for the relevant comparative claims, using the same tasks where applicable. Compare specialization efficiency with a generic circuit evaluator. Treat the pilot as evidence of feasibility when the positive control succeeds, the negative controls behave as expected, and evaluation is reproducible. Make a model-differentiation claim only when the difference holds across independent construction attempts on fresh tasks.
- **Open calibration choices.** Select the concrete specialist architecture, graph operations, gate vocabulary, circuit bounds, resource caps, and numbers of tasks and attempts using reference implementations and development runs. Record the choices before a scored round. Choose implementation tooling that supports local reproducibility, a common provider-agnostic construction harness, and automated testing.

## Testing Decisions

Use one primary end-to-end test seam through the public evaluator. Supply a frozen B and a small deterministic task manifest, then assert on generated-specialist validity, task results, score denominators, failure states, and stage measurements. Tests should depend on externally observable behavior, so equivalent internal implementations can pass the same tests.

- Run the human-engineered B through the evaluation boundary and require exact solutions across the admitted difficulty range. Use a small deterministic subset for routine automated testing.
- Check every assignment in the test circuits, including a rare positive case that a constant predictor would miss. Verify that one wrong assignment makes the circuit fail exact scoring.
- Verify that the scored suite rejects differently written circuits with the same development truth table and admits qualifying behavior-distinct compositions.
- Verify that reversing task order preserves the result for each task, and that B and C receive only the inputs authorized for their stage. Verify one emitted specialist is evaluated per task.
- Submit malformed tensors, out-of-budget artifacts, and artifacts using operations outside the approved set through the same evaluator boundary. Verify bounded failure and inclusion in the score denominator. Check that the isolated evaluator cannot grant artifacts access to external resources.
- Verify the scorer detects swapped weights for two tasks with distinct truth tables and gives expected results for simple negative controls.
- Re-run a pinned manifest and frozen artifact to verify reproducible task results and failure classifications. Treat measured durations and billed costs as observations. Check stage attribution and reporting rather than requiring identical timings.
- Verify that report aggregation treats independent construction attempts as replicates and preserves the pairing on held-out tasks. Verify that a failed construction remains visible in attempted-run counts.
- The checkout has no existing tests. Use evaluator-owned execution from WSPBench and the fixed-target specialist evaluation in Meta-GNN as prior art for the testing boundary. [WSPBench protocol](https://www.wspbench.com/#protocol) · [Meta-GNN](https://proceedings.iclr.cc/paper_files/paper/2026/hash/d1e2f808a51842eedaf6ef0099d716c6-Abstract-Conference.html)

## Out of Scope

- Training-assisted RWSP as a scored track in the first pilot. A trained hypernetwork remains a comparison baseline.
- Rule inference from examples, unfamiliar task families, flexible specialist architectures, and open construction.
- Additional recursive stages, self-modification, and recursive self-improvement.
- A public leaderboard, website, distributed infrastructure, and broad provider integrations.
- Claims about general intelligence, novelty, or scientific validity before supporting evidence exists.

## Further Notes

The first deliverable is a reproducible feasibility experiment. Publish versioned protocol and artifacts, stage costs, and failed experiments so readers can assess the result. If the strict pilot establishes feasibility, run the training-assisted track on the same suite next. Study example-based task inference and transfer to unfamiliar families separately, and add open construction when it answers a distinct research question.

The closest prior work already demonstrates task-conditioned specialist generation. RWSP evaluates whether a frontier LLM can construct the generator before the held-out tasks are revealed. [Meta-GNN](https://proceedings.iclr.cc/paper_files/paper/2026/hash/d1e2f808a51842eedaf6ef0099d716c6-Abstract-Conference.html) · [Fehr and Torr](https://arxiv.org/html/2610.00820v1#S4.SS4)
