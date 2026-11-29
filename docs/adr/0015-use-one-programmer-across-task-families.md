---
status: accepted
---

# Use one frozen programmer across task families

Each construction attempt produces one frozen neural programmer for the entire scored suite. Giving each family its own submission would let the constructor specialize before evaluation and would measure a different kind of reusability. Each task supplies a family identifier and an explicit specification after the constructor is disconnected. The evaluator starts the same programmer from its frozen state for each task.

The initial suite covers relational transformations on structured inputs, graph constraint solving, and sequential resource planning. Hold out combinations of goals and constraints, and score the generated specialists on fresh problem instances. Keep the Boolean circuit and sequence-rule suites as regression tests.
