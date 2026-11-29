# Sequence-rule pilot v1

The sequence pilot tests whether a constructor can build a reusable neural programmer that turns behavioral rules into specialist weights. The Boolean circuit evaluator remains available as a smoke test. A circuit specifies its gates and wiring. A sequence rule specifies which eight-bit inputs to accept, and the programmer must generate the computation that implements the rule.

[First shared-holdout results](sequence-pilot-results.md)

## Rules and scoring

A rule combines two counted clauses with a first- or last-bit check. A counted clause checks whether the number of occurrences of a two- or three-bit pattern is exactly, at least, or at most a threshold from one to three. Every contiguous starting position counts, including overlapping matches. For example, `11100000` has exactly two occurrences of `11` and ends in `0`, so it passes the public example.

The three tiers cover one count with an anchor, two counts combined with AND, OR or XOR and an anchor, and a conditional that picks a count clause based on the anchor. They represent different rule structures. Their relative difficulty is a pilot question.

B receives a 25-field encoding of the rule and emits 320 weights for a fixed dense `8 → 15 → 7 → 8 → 1` network. C uses ReLU in the hidden layers and thresholds its final output at 0.5. The specialist receives eight input bits. The evaluator checks all 256 assignments, and any wrong output or failed generation makes the entire task a failure. Report exact tasks, valid generations, and assignment accuracy separately.

## Shared holdout

The six public development rules use two tasks per tier. After all four constructor attempts end, the evaluator draws a single fresh 128-bit seed and nine shared rule specifications. It chooses three rules per tier. A holdout rule must have a different structure and truth table from each development rule and each other holdout rule. Structure here means the connective, active pattern lengths and comparison operators, and anchor side. The generator rejects rules with fewer than eight positive or eight negative inputs and checks that each active predicate can change the output.

A human-engineered B acts as the positive control. It generates pattern detectors, threshold comparisons, and a Boolean readout using only affine and ReLU operations. Constant-zero and mismatched-weight controls must fail every rule's truth table. All three checks run on development before API construction and again on the holdout.

## Running and replaying

From the repository root, configure `OPENAI_API_KEY` and `GEMINI_API_KEY` in the local process environment. The pilot schedules two independent attempts per model, up to two actions each, using GPT-6.2 Sol and Gemini 3.5 Flash-Lite. Each call has an 8,192-token output limit including reasoning. Both providers receive their high reasoning setting. The labels are provider-specific. One $2 guard covers both models, and reported costs use published standard paid rates applied to API usage. Each B forward pass has a 250,000-work-unit limit and each C forward pass uses 351 units. Provider-unavailable attempts are recorded without a model score. Invalid submissions and wrong weights count as failures in observed attempts. [OpenAI model documentation](https://developers.openai.com/api/docs/models/gpt-6.2-sol) · [Gemini thinking controls](https://ai.google.dev/gemini-api/docs/thought-signatures)

```sh
python -m rwsp
python -m unittest discover -s tests
python -m rwsp.sequence_pilot run .rwsp-private/sequence-round
python -m rwsp.sequence_pilot replay .rwsp-private/sequence-round
```

The run retains the public prompts and construction audit, frozen artifacts, request journal, spend ledger, rule manifest, controls, and per-assignment outcomes. Replay regenerates the manifest from its seed, checks the artifact digests, and re-scores every result without API access. The independent sample is two construction attempts per model. The rules share a single draw, so the result describes this pilot and provides limited evidence about repeatability.
