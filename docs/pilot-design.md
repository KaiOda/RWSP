# RWSP pilot design decisions

The first pilot tests whether a frontier LLM can build a frozen neural programmer that generates specialist weights for explicit, held-out Boolean circuit compositions. The evaluator checks each specialist on every input assignment. The accepted decisions below define the experiment and the evidence needed to interpret it.

| Question | Accepted decision |
| --- | --- |
| Q1 | [Give explicit specifications after freezing B and disconnecting A](adr/0001-specify-held-out-tasks-after-freeze.md) |
| Q2 | [Construct B without fitting in the strict track](adr/0002-construct-the-neural-programmer-without-fitting.md) |
| Q3 | [Generate C’s weight values inside B](adr/0003-generate-specialist-weights-in-the-neural-programmer.md) |
| Q4 | [Hold out behavior-distinct compositions within one task family](adr/0004-hold-out-compositions-with-distinct-behavior.md) |
| Q5 | [Use small Boolean circuits and check every input assignment](adr/0005-use-boolean-circuits-and-check-every-assignment.md) |
| Q6–Q7 | [Use one public specialist architecture and permit task encodings in its generated weights](adr/0006-fix-the-specialist-architecture.md) |
| Q8–Q9 | [Bound B’s computation and reset it between tasks](adr/0007-bound-and-reset-the-neural-programmer.md) |
| Q10 | [Give constructors a common environment and retain construction logs](adr/0008-standardize-and-audit-construction.md) |
| Q11–Q12 | [Vary difficulty and draw shared private tasks for each evaluation round](adr/0009-draw-private-tasks-at-matched-difficulty.md) |
| Q13 | [Budget construction, generation, and inference separately](adr/0010-budget-the-three-stages-separately.md) |
| Q14, Q16 | [Score exact task success and replicate construction](adr/0011-score-exact-tasks-and-replicate-construction.md) |
| Q15, Q17 | [Require controls and base claims on pilot evidence](adr/0012-require-controls-and-calibrate-claims.md) |
| Q18 | [Test training-assisted construction next if the strict pilot works](adr/0013-test-training-assisted-construction-next.md) |

The agreed design leaves the operator set, specialist architecture, gate vocabulary, circuit bounds, resource caps, and sample sizes for calibration with reference implementations and development runs. Feasibility and model differentiation remain empirical questions.

[Glossary](../GLOSSARY.md) · [Prior-art review](../RWSP-prior-art.md)
