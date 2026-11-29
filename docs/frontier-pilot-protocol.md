# Strict frontier pilot v2 protocol

The pilot tests whether Gemini 4 Carbon or Gemini 4 Argon can construct a reusable neural programmer for circuit tasks. The primary endpoint is exact success on an entire truth table. The construction attempt is the independent observation. Two attempts per model on one private draw support descriptive results.

## Pinned design

Use the public AND, OR, XOR, and NOT grammar, 25-field encoding, fixed 268-weight specialist, and bounded affine, sparse affine, and ReLU graphs established in the public calibration. The held-out sample consists of nine four-input circuits, with three per size/depth tier (3/3, 5/4, 8/5), and all 16 literal input assignments per circuit. Before any paid construction, verify the public development and calibration controls using the pinned B and C budgets. Train and freeze the comparison hypernetwork on development only. [Public calibration](calibration.md) · [Circuit protocol](circuit-rounds.md) · [Fixed interfaces](../README.md)

| Stage | Limits and measurements |
| --- | --- |
| A | Run two independent attempts per model, Carbon first, then Argon. Allow two declarative actions per attempt. Each call allows 8,192 output tokens including thinking, with Gemini's low thinking level and a 240-second connection timeout. Record returned token usage, estimated API spend, action count, and elapsed construction time. |
| B | Apply the same graph loader limits of 2 MiB, 32 layers, width 4,096, and 1,000,000 structural work units. Allow 250,000 work units per generation. Record frozen graph bytes and digest, per-task work, and elapsed generation time. |
| C | Allow 285 work units per input using the fixed specialist. Record per-input work and elapsed inference time. Each circuit passes only if all 16 predictions match the oracle. |

The constructor receives the public instructions and development suite through the strict construction adapter. Each declarative test or submit action takes either a literal neural graph or a bounded numerical row program. The local compiler calculates literal weights from the program before a development test or freeze. The audit retains the program source, artifact, and receipt. Each stateless REST call returns one JSON value, optionally enclosed in a single Markdown JSON block, with unique names in every object. A second action receives its own previous reply and the development feedback. Record all scheduled outcomes and restrict scores to observed attempts. After a provider-wide HTTP 401 or 402, record later slots as unavailable for that credential without sending more requests. [Construction interface](strict-construction.md)

Before construction, fill the lookup artifact from the public development suite and a seeded public circuit sample under its 2 MiB limit. Freeze that table before the private draw and record its setup spend and coverage. Draw a fresh 128-bit seed only after all four attempts have closed. Reject draws that overlap the development or public calibration truth tables and use the first eligible draw. The independent lookup sample can hit eligible circuits. Reuse the full manifest for all strict attempts, local controls and the trained hypernetwork. [Public calibration](calibration.md)

After construction closes, both Gemini models receive the same paired direct baseline subset of one circuit per tier, the first eligible task in manifest order. Make one direct weight-writing call and one all-assignment solving call per model and selected task. These calls have output limits of 1,800 and 900 tokens respectively, including thinking. Include the generic evaluator on the same selected circuits. Compare each model's direct calls with its own observed construction attempts. Check amortization at an exact-task target of 100 percent using only tasks with observed direct weight-writing results. Local machine cost per second is unpriced, so runtime and known API charges remain visible while unavailable totals stay null. [Reporting and direct comparisons](paired-rounds.md)

## Running the pilot

From the repository root, use Python 3.12 or later with a funded Gemini project configured in the `GEMINI_API_KEY` environment variable. Pass a new directory under the Git-ignored `.rwsp-private/` folder or an operator-owned directory outside the checkout.

```sh
mkdir .rwsp-private
python -m rwsp.pilot .rwsp-private/frontier-round
```

For a single-model feasibility round, use `python -m rwsp.pilot --model gemini-3.5-flash-lite .rwsp-private/flash-lite-round` or select `gemini-4-hydrogen` with `--model` or `--hydrogen`. Each round retains two independent construction attempts, nine held-out circuits, and three direct comparison circuits. The guard and reported USD estimates use the selected model's standard paid rates as a ceiling on free-tier usage. [Flash-Lite pricing](https://aistudio.google.com/docs/pricing#gemini-3.5-flash-lite) · [Hydrogen pricing](https://aistudio.google.com/docs/pricing#gemini-4-hydrogen)

Run GPT-6.2 Sol with `OPENAI_API_KEY` configured locally. This command uses the same manifest, task selection, action and output token limits, and $2 cap as the Flash-Lite pilot.

```sh
python -m rwsp.pilot --model gpt-6.2-sol --manifest results/2026-11-29-flash-lite/manifest.json .rwsp-private/openai-sol-round
```

The OpenAI adapter uses the Responses API with high reasoning effort, standard service, storage disabled, and no prompt caching. The published standard short-context rates are $2 per million input tokens and $10 per million output tokens. Output usage includes reasoning. The constructor receives only public development material. The reused manifest was already public before this run, and the providers' reasoning settings differ, so score differences are descriptive. [OpenAI pricing](https://developers.openai.com/api/docs/models/gpt-6.2-sol) · [Responses API](https://developers.openai.com/api/reference/resources/responses/methods/create)

## Spend and evidence

Use the Gemini Developer API standard text rates current on the UTC request date. Google's published rates for both models are $2 input and $10 output per million tokens through November 30, 2026, then $4 and $20 starting December 1. Count delivered and thinking tokens as output. Estimates apply full input rates, so eligible implicit caching can reduce provider charges. Before every request reserve one input token per UTF-8 byte plus 1,024 overhead tokens, and the full requested output limit, all at the higher tariffs. Admit a request only when the sum of existing guarded spend and its reservation fits the authorized $2 cap. Preserve the full reservation when billable usage is unknown and stop subsequent calls if reported usage exceeds a token reservation. The runner does not retry calls. [Carbon pricing](https://aistudio.google.com/docs/pricing#gemini-4-carbon) · [Argon pricing](https://aistudio.google.com/docs/pricing#gemini-4-argon) · [Interactions API](https://aistudio.google.com/api-reference/interactions-api?api-version=v1)

Record the versioned protocol, task manifest, returned responses, failure classes, freeze receipts and artifacts, controls, report rows, and spend ledger in a fresh local directory. Publish them after a scored round closes. Keep the manifest and task-level audit of an entirely unavailable round private. Provider model versions and hardware runtime may change when rerunning an API experiment. Local evaluation and aggregation use the released inputs or recorded rows.
