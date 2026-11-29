# Comprehensive RWSP design

The comprehensive benchmark extends the strict constructor → neural programmer → specialist pipeline across task families. It measures whether one reusable programmer can turn held-out goals and constraints into specialist weights. The Boolean circuit and sequence-rule suites establish regression coverage. Both Sol attempts solved all nine held-out sequence rules, so the sequence pilot also provides a recorded ceiling case. [Sequence pilot](sequence-pilot-results.md)

## Accepted decisions

| Decision | Benchmark consequence |
| --- | --- |
| [One programmer across task families](adr/0015-use-one-programmer-across-task-families.md) | Score relational transformations, graph constraint solving, and sequential resource planning using the same frozen B from each construction attempt. |
| [Validate frontier headroom before release](adr/0016-validate-frontier-headroom-before-release.md) | Evaluate strong named configurations on at least two private rounds at a generous published budget. Require informative behavioral misses and reference solutions. |
| [Paired direct comparisons](adr/0010-budget-the-three-stages-separately.md) | Evaluate direct specialist construction and direct problem solving on the same tasks. Measure stage cost and compare performance at matched cost or accuracy over increasing task counts. |
| [One public specialist architecture per family](adr/0017-fix-a-specialist-architecture-per-task-family.md) | Keep weight generation comparable across constructors. Permit bounded recurrent steps in the public architectures that need them. |
| [Accept every solution that meets the objective](adr/0018-accept-any-solution-that-meets-the-task-objective.md) | Verify constraints and objective values independently. Award exact task success when all scored instances pass. |

Separate development and calibration data from the release rounds. Use calibration to set the published resource profiles and headroom threshold before scoring the release holdouts. Follow each external benchmark’s native protocol when reporting external scores. [WeightBench scoring](https://github.com/Aayush-Marasini/WeightBench/blob/main/docs/SPEC.md) · [ARC Prize verified testing policy](https://arcprize.org/policy)

[Implementation specification](benchmark-spec.md)
