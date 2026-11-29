---
status: accepted
---

# Budget construction, generation, and inference separately

Give the constructor a common construction budget, the neural programmer a per-task generation budget, and the specialist a per-input inference budget. Set initial limits using development runs and freeze them before scoring. Report tokens, API spend, runtime, and artifact size by stage where applicable.

Compare amortized cost with direct LLM construction of specialists at a matched accuracy target across different numbers of tasks. This comparison includes both the initial cost of building the programmer and the ongoing costs of generating and running specialists.
