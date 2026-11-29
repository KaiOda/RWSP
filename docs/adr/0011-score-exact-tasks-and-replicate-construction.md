---
status: accepted
---

# Score exact task success and replicate construction

The primary pilot score is the fraction of held-out tasks for which the programmer emits a valid specialist that matches the oracle on every input assignment. Invalid or missing specialists count as failures. Report generation success, per-input accuracy, results by difficulty, and cost separately.

Run each constructor independently multiple times and use the same held-out tasks for paired comparisons. Estimate uncertainty across independent construction attempts. Task and input counts characterize each programmer’s performance, while construction attempts provide replication for model comparisons.
