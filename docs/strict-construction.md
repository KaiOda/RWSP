# Strict construction

Run the deterministic local fixture from the repository root with Python 3.12.

```sh
python -m rwsp.construction --artifact frozen-b.json --audit construction-audit.json
```

The first development check exposes a flaw in the constructor's fixed output
selector. The fixture derives a replacement from the public gate and routing
formulas, checks the replacement, and submits it. The command then evaluates
the frozen artifact on the first task drawn using the public demo seed
`00000000000000000000000000000001`. The draw runs after construction returns.
The output paths are optional and must be new files.

`run_construction(adapter, development_tasks, config=...)` takes a mapping
from public task IDs to circuits. The trusted adapter receives a fresh
JSON-compatible context with the versioned instructions, development tasks,
configuration, and prior action feedback. It returns one `ConstructorTurn`
with a declarative action and optional `Usage`. A provider failure can return
`ConstructorTurn(None, usage=usage, failure="provider_http_402")` to end the
attempt and retain usage for that turn. The constructor can call
`test` on a public task or `submit` to end the attempt. An invalid action
or failed development check consumes one action. The local evaluator runs
only the bounded neural graph.

## Calculating graph weights

Both actions accept `artifact` for literal graph data or `program` for a
numerical row program with the same format and layer structure. A program
can use an object like the following inside an affine `rows` list.

```json
{"repeat":3,"rows":[[0,["+",5,"i0"],1]]}
```

This produces three sparse affine rows, `[[0,5,1],[0,6,1],[0,7,1]]`. Groups
run in row order, with zero-based indices `i0` through `i3` bound from the
outermost to the innermost group. A row term can be a finite numeric constant,
a bound index, or an expression `[operator,left,right]` using `+`, `-`, or `*`.
Each group repeats 1 to 4,096 times. A program has at most four group levels,
16 expression levels, 2 MiB of source, and 1,000,000 compilation steps, counting
row and group visits and expression terms. Compiled rows are checked against the
same frozen graph limits, including sparse index order. Compilation uses only
the supplied terms and indices. Testing and frozen evaluation receive the
resulting literal `rwsp-neural-v1` graph.

The caller owns the provider connection and its request limits. Supply only
public development tasks to construction, then load or draw the private
evaluation round after construction returns. The evaluator takes the result's
immutable `artifact` bytes directly. A failed attempt has `artifact=None`
and a failure code, so it can be kept in the round.

The audit records public inputs, the construction limit and actions used,
each retained candidate and rationale, the evaluator's feedback, and the
run's elapsed time. A numerical row program is retained in `source` and the
expanded graph in `candidate`. Per-action token and API spend measurements come from the
adapter when available. A total is available when every action reports that
measurement. The final receipt contains the SHA-256 and byte count of the
exact artifact passed to evaluation. Candidates in the audit are serialized
with sorted keys, ASCII escaping, and compact JSON separators to recover
their original bytes.

Review rationales, source, and candidate changes against development feedback
to assess whether the submitted weights were derived analytically.
