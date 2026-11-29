# Paired relational comparison

Run from the repository root with Python 3.12 or later. The report path must be new. Omit `--seed` to draw a fresh holdout after the construction attempt closes.

```sh
python -m rwsp.relational_comparison run direct-round.json --seed 42
python -m rwsp.relational_comparison replay direct-round.json
```

The fixture uses the four-task relational round and its 32 task-scene cases. It freezes and audits the reference B before drawing the manifest. The direct weight writer receives the task and the fixed C architecture in a fresh session for each task. The evaluator runs the returned weights using C's normal observations, scorer, and inference limit. The direct solver receives the task and one C observation in a fresh session for each scene. Both direct methods allow one request per session and zero tools. These local adapters are deterministic controls and record zero model tokens and spend. [Relational round and architecture](relational-demo.md)

The report stores the frozen construction evidence, manifest, task and instance IDs, direct responses, per-request usage and elapsed time, and scores. Exact success requires every scene to pass the same semantic-set criterion. A malformed output counts as a failure. A missing provider response removes the task from exact-score coverage, and the solver's per-instance score still includes its other available responses. Replay verifies the recursive round, reruns the direct specialist, and regrades the recorded answers without calling any session adapter. It preserves recorded elapsed times.

`rwsp.direct.run_comparison` takes one `PairedTask` per already-scored task and a factory that opens a session for the specified method, session ID, and budget profile. A family supplies the published goal and architecture, its ordered permitted observations and output checks, the live recursive result row keyed by its task ID, and its existing specialist scorer. `rwsp.direct.replay_comparison` takes those same pinned tasks and verified recursive rows with the saved comparison. The caller owns validation and replay of the recursive round.
