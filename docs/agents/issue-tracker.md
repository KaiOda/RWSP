# GitHub Issues

Use the `gh` CLI. Before the first write, verify that
`gh repo view --json nameWithOwner` identifies `KaiOda/RWSP`.

- Publish a spec or ticket with `gh issue create --title "..." --body-file <file>`.
- Fetch a ticket with `gh issue view <number> --json number,title,body,labels,comments`.
- Find issues with `gh issue list` and the relevant `--state` and `--label` filters.
- Create a child issue with `gh issue create --parent <parent> ...` or attach an existing child with `gh issue edit <parent> --add-sub-issue <child>`.
- Record blockers with `gh issue create --blocked-by <numbers> ...` or `gh issue edit <child> --add-blocked-by <blocker>`. A ticket is ready to start when all its blockers are closed.
- Apply or remove labels with `gh issue edit <number> --add-label <label>` or `--remove-label <label>`.
- To resolve a ticket, record the outcome with `gh issue comment <number> --body-file <file>`, then run `gh issue close <number>`.

## Pull requests as a triage surface

**PRs as a request surface: no.**

## Wayfinding

Use a GitHub issue labeled `wayfinder:map` for the map and sub-issues for its tickets. Label tickets with the applicable `wayfinder:research`, `wayfinder:prototype`, `wayfinder:grilling`, or `wayfinder:task` label. Find the frontier among open child issues with no open blockers. Claim a ticket with `gh issue edit <number> --add-assignee @me`. When resolving a ticket, close it and add a pointer to the decision in the map.
