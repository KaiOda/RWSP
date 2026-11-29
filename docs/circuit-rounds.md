# Boolean circuit rounds

The public development suite is in [`fixtures/development.json`](../fixtures/development.json). It contains three tasks each at size 3 and depth 3, size 5 and depth 4, and size 8 and depth 5. Size counts gates. Depth is the longest input-to-output path measured in gates. Each evaluation round draws the same number of tasks in each tier as the development suite.

## Generation and split rules

The public grammar admits one to four input wires and up to eight gates. Inputs start at wire zero, followed by one wire per gate in topological order. The gate vocabulary is `AND`, `OR`, `XOR`, and `NOT`. `NOT` takes one operand and the other gates take two. Operands refer to earlier wires. The circuit selects one wire as its output.

All round circuits use four input bits. The generator starts with an input-only gate and extends a chain to the required depth. It adds one input-only branch at each of `size - depth` randomly selected chain positions after the first gate. At those positions a binary gate joins the chain and branch. At other positions the chain can use `NOT` or a binary gate with a raw input as its second operand. The last chain gate is the output, so every gate is on a path to it. The development draw starts with the public four-way conjunction and fills the remaining slots using seed zero.

The oracle visits all 16 assignments in lexicographic order, with `0` before `1`. A held-out candidate is admitted only if its complete truth table differs from every development task and every evaluation task already drawn. This also excludes equivalent rewrites. The generator uses Python's `Random.random()` with an independently sampled 128-bit seed for each private draw. The versioned manifest records the grammar, generator, split rules, seed, circuit specifications, task IDs, size, depth, and truth tables. The task ID is the SHA-256 of the canonical JSON circuit specification. Replay preserves the manifest order and checks the recorded IDs and truth tables against the pinned circuits.

## Operator workflow

Generate an evaluation manifest once for the round in an evaluator-controlled directory. Use the same file for every construction attempt. Keep the private file, its seed, and replay output out of the constructor's accessible files and context and out of source control until the round closes. Pass only the public development suite to the constructor. The draw command writes to the path you supply and refuses to overwrite an existing file.

```sh
python -m rwsp.manifest replay fixtures/development.json
python -m rwsp.manifest draw-evaluation fixtures/development.json /private/round.json
python -m rwsp.manifest replay /private/round.json --development fixtures/development.json
```

These replays use the human-engineered neural programmer. Python callers can use `load_manifest` and `replay_manifest` with their frozen programmer. Pass the development manifest to `replay_manifest` as `development=` to audit behavior distinctness and matched difficulty before scoring.

After the round closes, release the original evaluation manifest and its associated results. Readers can replay its exact circuits or regenerate the draw with the released `seed` field. They can also regenerate the public suite.

```sh
python -m rwsp.manifest draw-evaluation fixtures/development.json regenerated-round.json --seed RELEASED_HEX_SEED
python -m rwsp.manifest generate-development regenerated-development.json
```
