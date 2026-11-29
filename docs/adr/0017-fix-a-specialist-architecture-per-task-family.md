---
status: accepted
---

# Fix a public specialist architecture per task family

The evaluator owns the specialist architecture, tensor shapes, operations, and computation limits for each family. All constructors in a budget profile use the same architecture for that family. A family may use bounded recurrent computation when successive neural steps are part of the task. The programmer supplies every specialist weight, so architecture search stays outside the main comparison.

An admissible reference programmer must show that each architecture can generate effective specialists across its scored tiers under the same limits. This extends the fixed-architecture contract of the circuit pilot to a suite with multiple specialist interfaces.
