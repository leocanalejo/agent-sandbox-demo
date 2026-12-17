# CI with an agent in the loop (week 3, day 6)

An agent in CI is the same problem as the agent in the sandbox: code you did not write, running with
credentials. The approach is also the same. Safety is not in the agent's prompt. It comes from what
surrounds the agent: permissions, branch rules and human approval, all of which the agent cannot change.

Everything below was measured on this repository's pull requests #2 to #8 (2026-12-16 and 17).

## What runs

| Workflow | Trigger | Does | Permissions |
|---|---|---|---|
| `checks.yml` | every PR, every push to `main` | runs the 12 checks that need no API keys (`python -m tests.check_*`), including the Docker sandbox and pgvector | `contents: read` |
| `claude-code-review.yml` | every non-draft PR, also commits pushed by `@claude` | reviews with a repo-specific prompt, leaves a summary comment and inline comments; may install the dependencies and run the checks | `contents: read`, `pull-requests: write`, `id-token: write` (exchanged for the Claude App's token) |
| `claude.yml` | `@claude` in an issue, a PR comment or a review | does the task in its own branch (an issue) or the PR's branch, and answers in one comment | `contents/pull-requests/issues: write`, `id-token: write`, `actions: read` (CI results) |

The full loop, as it happened on issue #5 and PR #7:

```
issue #5 "@claude write a check for market_data.py"
   └─► @claude writes tests/check_market_data.py and pushes claude/issue-5-…   (it could not run it)
         └─► PR #7 (the CI step added by hand: the agent cannot edit workflows)
               ├─► checks: RED, 104/105 (the test assumed an order of warnings the code does not promise)
               ├─► review: "Blocking", with the cause and the line (it installed the deps and ran the check)
               └─► "@claude fix it, without changing agent/market_data.py"
                     └─► new commit by github-actions[bot] ─► human approves the run ─► checks GREEN 106/106
                           └─► human merges (rebase)
```

## The controls, and what each one stops

| Control | Where | Stops |
|---|---|---|
| Ruleset "protect main": PR required, `checks` job required, linear history, no force-push or deletion, **no bypass, not even for admins** | repo settings | anything reaching `main` without CI and a human merge, whoever pushes it |
| The Claude GitHub App has no workflows permission | the app | the agent editing its own CI (it told us to add the `check_market_data` step ourselves) |
| A workflow that differs from `main` does not get the app token | the action | a PR changing the review prompt or tools to make the agent do something else (PR #3 and #8 could not review themselves) |
| Runs triggered by a first-time contributor wait for approval | repo settings (`first_time_contributors`, the default on public repos) | code written by the agent (pushed as `github-actions[bot]`) running in CI before a human looks |
| The action ignores bots unless listed in `allowed_bots` | the action | agents triggering agents: a loop, or an injection hopping from one to the next |
| `allowed_bots: "github-actions[bot]"` only in the review, never `'*'` | `claude-code-review.yml` | the agent's own commits going unreviewed, without opening the review to any external App |
| With `allowed_bots` set, auto mode is off: only `--allowedTools` runs | the action | the review running arbitrary commands; it may run `gh pr diff/view`, `pip install -r requirements.txt` and `python -m tests.check_*`, nothing else |
| Least privilege per workflow | `permissions:` | `checks` cannot push or comment; the review cannot push |
| Pull requests from forks are skipped, and get no secrets | the action, GitHub | strangers running the agent with this repo's token |
| No API keys in CI | `checks.yml` | key theft through a PR: the checks that call Voyage or Anthropic (`check_filings_mcp`, `check_filings_injection`, `check_agent_container`) stay local |
| `track_progress` and "always review, say what you could not verify" | the review prompt | a silent review that looks like a pass |

## What we learned, PR by PR

**Green is not reviewed.** On PR #2 the default code-review plugin decided by itself that the PR did not
need a review: 3 turns, $0.17, no comment, green check. It did the same on the next push, because its
first step stops if Claude has already commented. The workflow validation (PR #3, #8) and the bot block
(the first fix on PR #7) are also green or red without a review behind them. Only the comment tells you a
review happened, so the new prompt always leaves one.

**A review is wrong where it can be checked.** The PR #2 review flagged four things. Three were real and
were fixed: `choose()` broke ties toward the loosest threshold, `decision_verdicts` could raise, and a
judge timeout dropped the audit trail. The fourth, the most alarming, said the decision-judge result was
probably made by rate limits. The JSONL in the same PR showed no errors at all. In the re-review it said
"my claim was wrong". On PR #6 it doubted that the fix would work ("the 403 may come from the app's
permissions"), and the fix did work. The rule added to the prompt: verify before you claim, and say which
conclusions come from reading only.

**CI finds what the author's machine hides.** The first CI run (PR #4) failed on two of my assumptions:
one check needed a git-ignored HTML cache, and another used the database although it looked offline. The
review of that same commit said "Blocking: none". It was honest that it had not run anything, and CI is
what found both problems.

**The agent writes plausible tests with false assumptions.** On issue #5, `@claude` wrote a 105-check test
without running it. It claimed the frozen CSVs have no empty values (9 of 11 do), and its test assumed the
injected warning comes last (it does not: the unfinished-session warning is added after it). The first
claim did no harm, because the test computes its expected values from the CSV. The second turned CI red.
Two rules from the issue mattered here. "Do not modify `agent/market_data.py`" stopped the agent from
fixing the code to match the test. "Say that you have not run it" made the failure an expected one.

**The review can run code, which is useful and a risk.** On PR #7 the review installed `requirements.txt`
and ran the check, so it found the failing test with its cause and line. It could do that because the action's
auto mode let a safety review pass commands outside `--allowedTools`. Allowing the bot (PR #8) turns auto
mode off, so this is now an explicit list: the repo's checks and nothing else.

## Risks that remain

- **The review and `@claude` run code from the PR**, including code the agent wrote and a `requirements.txt`
  the PR can change (supply chain). Approval of bot-triggered runs and the lack of secrets in those jobs
  bound the damage. Neither job holds any key but the Claude token, and the review cannot push.
- **Text in an issue or comment is input to an agent with write scope** (raised by the PR #6 review). Only
  users with write access can trigger `@claude`, and whatever it pushes still needs CI and a human merge.
  The ruleset protects `main` only: the agent could rewrite its own branches.
- **Actions are pinned by tag** (`@v7`, `@v1`), not by commit SHA (raised by the PR #4 review). `@v1` of the
  Claude action is kept floating on purpose, so it gets security fixes.
- **Logs are public** in a public repository: the action hides the model's full output by default
  (`show_full_output` stays off).

## Numbers

| Run | Count | Time | Cost (from the subscription) |
|---|---|---|---|
| `checks` | 13 runs | ~2 min (117-175 s) | free (public repo) |
| Review (plugin, PR #1-#2) | 3 | 42-60 s | $0.17-0.18, 3-4 turns, no comments |
| Review (repo prompt, PR #4-#7) | 5 | 37-54 s reading only; 288 s when it ran the checks | $0.20-0.31, 4-11 turns |
| `@claude` | 5 | ~1 min | $0.25-0.39, 6-10 turns |
| Runs blocked before the model (validation, bot) | 4 | 14-57 s | $0 |
