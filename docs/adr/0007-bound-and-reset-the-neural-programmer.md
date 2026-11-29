---
status: accepted
---

# Run a bounded neural programmer from the frozen state for each task

The constructor may design the neural programmer’s graph using an evaluator-approved operation set. The evaluator runs the graph and tensors in isolation with bounded computation and without access to the network, filesystem, or user-supplied callbacks. Use feed-forward graphs if the positive control fits within them, and consider bounded recurrence if the pilot needs it.

For each held-out task, the evaluator starts the programmer from the submitted frozen state, supplies the encoded specification, and evaluates one emitted specialist. The programmer may use internal computation within its budget. Resetting between tasks and withholding evaluator scores keeps each generation independent of prior tasks and scoring feedback.
