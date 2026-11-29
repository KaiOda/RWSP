---
status: accepted
---

# Require pilot controls before interpreting model scores

Use a human-engineered neural programmer as a positive control under the same submission rules. Include a conventional compiler and a precomputed lookup baseline as comparisons, plus negative controls using random or constant outputs and swapped specialist weights. For comparative claims, include a trained hypernetwork, direct LLM construction of specialists, and direct LLM task solving on the same tasks.

The first pilot establishes feasibility when the positive control succeeds, the negative controls behave as expected, and the evaluation reproduces across runs. Claim model differentiation only if differences hold across independent construction attempts on fresh tasks. Publish the protocol, versioned artifacts, stage costs, and failures.
