# RWSP experimental intelligence leaderboard

[Open the website](https://kaioda.github.io/RWSP/) · [Explore the leaderboard](https://kaioda.github.io/RWSP/leaderboard.html) · [Reproduce or submit evidence](https://kaioda.github.io/RWSP/participate.html)

This branch publishes the public website for Recursive Weight-Space Programming. The explorer presents learning, construction, optimization, generalization and efficiency under their original experimental protocols. It provides no aggregate intelligence score. It runs entirely in the browser using local static files and needs no accounts, API keys, tracking or server backend.

## Evidence

- [Direct Learning forecasts](direct-learning.html) presents the OAI1 study separately from construction results. Its [reproduction guide](evidence/dl-threshold-oai1/README.md) includes the public episode-level verification command and the scope of restricted replay.

- The [v2 release](https://github.com/KaiOda/RWSP/releases/tag/rwsp-v2-research-cycle) is pinned to commit `08f7834f91c4d9613a682d76bf8d36234dc46737`. The site includes all 24 registered learning slots and all six MWIS construction slots. Rows can have valid finite or infinite loss, or unavailable behavior.
- The [v1 research preview](https://github.com/KaiOda/RWSP/tree/6eaf765b500885ccebd6256a3045272d535293b8) supplies the 21 historical profile rows. Some rows are study cells containing several constructions. Their denominators, roles, exposure rules and resource profiles differ from v2. All original evidence archives retain their published bytes.
- On this deployment branch, the original v1 homepage is `v1-preview.html` and the original explanatory README is `v1-preview-README.md`. The historical `SHA256SUMS.txt` belongs to that original export. Map its `index.html` and `README.md` entries to these preserved copies when checking the old manifest here. Historical URLs for the replay guide, downloads, licenses and study 44 remain available.

## Local use and checks

Serve the branch from its root with Python 3.12:

```shell
python -m http.server 8000 --bind 127.0.0.1
```

Open http://127.0.0.1:8000/. Browser fetch requires HTTP. The HTML, CSS, scripts and data are already built. To rebuild page shells and check local links, data invariants and the original v1 archive:

```shell
python -B tools/build.py
python -B tools/verify.py
```

Use `python -B tools/verify.py --online` to check the public evidence destinations. To regenerate the v2 JSON, clone the public tag into a separate directory and pass that checkout to both importers:

```shell
git clone --depth 1 --branch rwsp-v2-research-cycle https://github.com/KaiOda/RWSP.git ../rwsp-v2-evidence
python -B tools/import_learning.py ../rwsp-v2-evidence
python -B tools/import_mwis.py ../rwsp-v2-evidence
```

For optional development browser checks, install `playwright-core` and `@axe-core/playwright` in a separate Node environment. Make it available via `NODE_PATH`, set `CHROME_BIN` to a Chrome executable and `SITE_URL` to the running preview's root URL (including the final slash), then run `node tools/check-browser.cjs`. The production website has no npm dependencies.

## Extending the catalog

`data/catalog.json` declares model identities, providers, dataset paths, dataset kinds and protocol display names. Add a distinct model ID when configuration identity requires it. Each dataset has stable row IDs, a protocol key, provenance and scientific units. Add providers, models and protocols as data. An external result with a different information contract or scorer must have its own protocol. For a new measurement type, add its unit, eligibility and direction to its view before enabling sorting or Pareto comparison.

- Learning rows distinguish scheduled, executing and exact. `loss` is cumulative stream bits per episode. `regret` is expected Bayesian KL in bits per episode. `null` means unavailable and the string `"Infinity"` preserves infinite loss. The stream and withheld-probe curves have separate schedules. Each original interval carries its sampling unit in the dataset. Construction reliability uses scheduled slots. Aggregated quality conditions on executing artifacts and retains infinite outcomes.
- Optimization rows use the registered budgeted legal-optimal rate. Size, width, baselines, reuse, timing and paired intervals are separate records. Source bytes and worker RSS here differ from serialized learner bytes and service commit in the learning track.
- Historical rows retain verbatim scores and stage-specific cost labels. Generic numeric metrics are sortable within the selected protocol. External evidence and submissions require review and a link to a replayable release. Never publish raw credentials, unreleased panels or restricted participant material.
- Every view retains the source experiment and its date semantics. The learning records expose a verified replay date. Other missing dates remain unavailable. Missing charges with a reservation are distinct from zero-dollar unsent requests.

## Activate or restore GitHub Pages

1. In **KaiOda/RWSP**, open **Settings → Pages**. The account needs permission to manage Pages.
2. Under **Build and deployment**, set **Source** to **Deploy from a branch**.
3. Choose **codex/rwsp-observatory** and **/ (root)**. Click **Save**.
4. Wait for **pages build and deployment** to complete. Open [the homepage](https://kaioda.github.io/RWSP/) and [the leaderboard](https://kaioda.github.io/RWSP/leaderboard.html). To restore the previous homepage, select **release/rwsp-v1.0-preview** and **/ (root)**.

[GitHub Pages publishing documentation](https://docs.github.com/en/pages/getting-started-with-github-pages/configuring-a-publishing-source-for-your-github-pages-site). Project-owned code uses MIT; original data and reports use CC BY 4.0 with attribution to RWSP contributors. See [rights](rights.html).
