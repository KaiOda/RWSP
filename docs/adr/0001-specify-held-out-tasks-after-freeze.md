---
status: accepted
---

# Specify held-out tasks after freezing the neural programmer

The first RWSP benchmark freezes the neural programmer (B) and disconnects the constructor (A) before revealing any held-out task specification to B. For each task, B receives an explicit specification and generates the specialist’s weights, and the evaluator runs the specialist (C) using those weights and fresh inputs only. This tests the ability to generate a specialist for a specified behavior and reserves rule inference from examples for a separate experiment.
