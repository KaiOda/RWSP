# Gemini 3.5 Flash-Lite pilot

The November 29, 2026 pilot ran two independent Gemini 3.5 Flash-Lite construction attempts. Both returned responses and used their two allowed actions. Neither produced a valid frozen neural programmer (B). The evaluator scored each attempt against the same nine held-out Boolean circuits, including the failed submissions in the denominator. The circuit manifest was drawn after both construction attempts ended.

| Method | Exact tasks | Assignment results |
| --- | ---: | --- |
| Flash-Lite strict construction, attempt 1 | 0/9 | No specialist generated. Final artifact failed validation. |
| Flash-Lite strict construction, attempt 2 | 0/9 | No specialist generated. Final numerical row program failed compilation. |
| Human-engineered B | 9/9 | 144/144 correct |
| Conventional compiler | 9/9 | 144/144 correct |
| Budgeted precomputed lookup | 1/9 | One exact lookup hit |
| Development-trained hypernetwork | 0/9 | 79/144 correct with 9 valid generations |
| Constant-zero specialist | 0/9 | 9 valid generations |
| Swapped specialist weights | 0/9 | 9 valid generations |

The direct baseline subset used the first task in each difficulty tier from the same manifest. Flash-Lite wrote valid direct specialist weights for two of the three circuits, solved **0/3** exactly, and scored **15/48** assignments with failed generations included. Direct Boolean task solving also solved **0/3** exactly and scored **31/48** assignments. The generic evaluator solved **3/3** exactly. The strict and direct-construction methods both missed the pinned 100% accuracy target at every paired prefix, so the round yields no matched-accuracy break-even point.

Google returned usage on all ten benchmark requests. At the published standard paid rates, their estimated cost was **$0.010502**, including **$0.004959** for the two construction attempts. This is an estimate from returned token usage. Google lists free-tier usage for this model as free. [Gemini 3.5 Flash-Lite pricing](https://aistudio.google.com/docs/pricing#gemini-3.5-flash-lite)

The result establishes an end-to-end feasibility run and documents a construction failure for both attempts under this model, budget, and interface. The experimental sample is two independent construction attempts on one shared task draw. It supports a descriptive result and leaves comparisons between models open.

The [release artifacts](../results/2026-11-29-flash-lite/) include the pinned protocol, released manifest, preflight and round controls, frozen trained baseline, construction audit, direct results, request journal, and spend ledger. The runner was pinned at [e44c7d6](https://github.com/KaiOda/RWSP/commit/e44c7d61834f76a1b8085f3f54216e44b6e4e808). Replay the strict report locally from the repository root.

```sh
python -m rwsp.rounds replay results/2026-11-29-flash-lite/manifest.json results/2026-11-29-flash-lite/strict-round.json
```
