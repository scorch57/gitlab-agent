# gitlab-agent

Autonomous agents for self-managed or SaaS GitLab. Each runs as a long-lived container
under its own GitLab user and polls every *N* seconds. A deployment has one of three roles:

* **developer** (default): works issues assigned to its user in a fresh clone and submits
  the result **only** as a branch plus a merge request for human review. It then **follows up
  on its own merge requests**, fixing failed pipelines and answering review feedback, by pushing
  to the MR's own `agent/` branch. It never pushes anywhere else. See
  [Following up on merge requests](#following-up-on-merge-requests).
* **reviewer**: does a cursory first-pass review of every open merge request it can see,
  once per head commit, after that commit's pipeline succeeds. If it finds nothing to raise,
  it **approves** and hands off to a human; otherwise it comments and doesn't approve. It is
  read-only and can never push. See [Reviewer role](#reviewer-role).
* **manager**: a project manager. It knows the end goal of each project it manages (or of the
  current stage, a milestone), compares it with the code and the issues, and **creates the issues**
  still needed to get there, assigned to the developer. It never writes code. See
  [Project manager role](#project-manager-role).

The developer can also use **two models**: a planning model that explores read-only and writes a
plan, and an execution model that does the work. See [Planning model](#planning-model-planning).

Models are reached through any OpenAI-compatible gateway. [LiteLLM](https://docs.litellm.ai/)
is the reference setup and is bundled as an optional compose service.

```
            ┌──────────────── every poll.interval_seconds ────────────────┐
            ▼                                                             │
  list issues assigned to agent user ──► eligible? (labels, projects) ──► claim
                                                                          │  label agent::in-progress
                                                                          ▼
   fresh clone ─► branch agent/<iid>-<slug> ─► tasking layers + setup ─► agent loop (LLM + tools)
                                                                          │
              ┌─────────────── finish ──────────────┬──── give_up ────────┤
              ▼                                      ▼                     ▼ error / limits
   verify cmds ─► revert forbidden paths      agent::needs-info       agent::failed
   ─► commit ─► push branch ─► open MR        + questions comment     + error comment
   ─► agent::review + link comment
```

## Quick start

```bash
cp .env.example .env            # GitLab URL + agent token, gateway URL/key/model
docker compose --profile litellm up -d --build    # agent + bundled LiteLLM
# or, with an existing gateway:
docker compose up -d --build
docker compose --profile reviewer up -d --build   # add the merge request reviewer
docker compose --profile manager up -d --build    # add the project manager (config/manager.yaml)
docker compose exec agent gitlab-agent check      # verifies GitLab auth + gateway
docker compose logs -f agent
```

`check` also tests what a run depends on, for the chat model and (developer) the planning model:

| Line | What it tests | When it fails |
|---|---|---|
| `Tool calling (<model>)` | asked to call one tool with a code word, the model does so through the tool-calling interface | the model answered in text: the gateway or server isn't passing tool calls through (vLLM needs `--enable-auto-tool-choice` and a `--tool-call-parser`; Ollama behind LiteLLM needs the `ollama_chat/` prefix), or the model is too small. `ONLY AS TEXT` means it wrote the call as text: runs still work through `runner.parse_text_tool_calls`, but native tool calling isn't set up |
| `Long prompt (<model>, ~N tokens)` | the code word at the start of a long message still reaches the model, and the gateway's token count matches what was sent | the server is cutting long requests, e.g. Ollama's default `num_ctx`: raise it to `runner.max_context_tokens`, or lower that setting to the model's real window |

The long prompt is 8,000 tokens by default (at most 80% of `runner.max_context_tokens`). Test the full budget with
`check --context-tokens 90000`, skip it with `--context-tokens 0`, or skip both with `--skip-tool-check`. Either
failure makes `check` exit with 1; without it, runs end with "model stopped without calling …".

Assign an issue to the agent's GitLab user. Within one poll interval it gets the
`agent::in-progress` label, and when the work is done a draft MR appears that says
`Closes <issue>`.

## GitLab setup for the agent identity

1. **Create a dedicated user** (for example `coding-agent`). Give it the **Developer** role on
   the projects or groups it should work in. In `pull_request` mode it only needs Reporter on
   upstream, plus somewhere to fork into.
2. **Create a personal access token** for it with the scopes `api`, `read_repository` and
   `write_repository`. Put it in `GITLAB_TOKEN`, or mount it as a file and set `GITLAB_TOKEN_FILE`.
3. **Protect your branches.** Make sure `main`/`release/*` only allow merges by Maintainers.
   This is the authoritative guardrail, because the agent's code-level guardrails can't
   override server-side rules. For defence in depth you can also add a push rule restricting
   the agent user to branch names matching `^agent/`.
4. Labels (`agent::in-progress`, `agent::review`, `agent::failed`, `agent::needs-info`) are
   created automatically the first time they're applied. On Premium/Ultimate the `::` makes
   them mutually exclusive scoped labels.

## Issue lifecycle

| Label | Meaning | How a human moves it on |
|---|---|---|
| *(none)* | Eligible, if assigned and matching `selection` | – |
| `agent::in-progress` | Claimed, being worked | – |
| `agent::review` | MR opened, waiting for review | Review/merge the MR |
| `agent::needs-info` | Agent gave up and posted questions, or made no changes | Answer, then remove the label to retry |
| `agent::failed` | Error, iteration/time limit, or verification failed | Fix the cause, then remove the label to retry |
| `agent::human_override` | **Set by a human:** you're taking over (see below) | Remove the label to hand it back |

Labels are the source of truth for task state. The only local state is a small claims file
in the data volume: if the container is killed mid-task, it uses that file on the next start
to release its own claims and retry them.

## Automatic retries (`auto_retry`)

When the developer marks an issue `agent::failed`, it records **why**: a hidden marker in the failure
comment, and an entry in its state (`failures.json`). The comment says what happens next. Failures that
look recoverable are retried by the developer itself:

| Kind | Examples | Automatic retries (default) |
|---|---|---|
| `temporary` | model gateway unreachable, timed out, rate-limited (429) or 5xx; GitLab 5xx; network errors on clone/fetch/push | 3, after about 10, 30 and 120 minutes, and only once the gateway answers again |
| `budget` | iteration or time limit, stuck in a loop | 1, after 30 minutes, starting from its hand-off notes |
| `checks` | its own build/lint/tests still failing at the end | 1, after 30 minutes, from its notes |
| `spend` | the gateway's dollar budget ran out during the work | 3, from its saved work, each once there is budget again (see [Budget from the gateway](#budget-from-the-gateway-spending)) |
| `human` | protected test changed, permission denied or protected branch, setup command failed, model not making real tool calls, request errors (e.g. unknown model), anything it can't classify | never |

When it retries, it removes `agent::failed` itself and comments, for example "🔁 Retrying automatically
(attempt 2 of 3): the last failure looked recoverable (model gateway: APIConnectionError)". It then
picks the issue up in the same poll. Once the retries for that kind are used up, the issue stays failed
for a person, and the failure comment says so.

* For `temporary` failures it first checks that the model gateway answers. While it doesn't, the issue
  keeps waiting and no retry is used up (`auto_retry.check_services_first`).
* Removing `agent::failed` by hand works as before, and resets the automatic retry counts.
* `agent::human_override` wins: an overridden issue is never retried.
* Failures recorded before this feature have no reason, so they stay failed until you remove the label.
* Follow-up rounds on merge requests already retry up to `followup.max_attempts` times. A round that
  fails because the gateway or GitLab is down no longer uses up one of those attempts.

Set the retries for a kind to 0, or `auto_retry.enabled: false`, to leave every failure to a person.

## Skills (`skills/`)

Put know-how you've already built into **skills**: one folder per skill, each with a `SKILL.md` in the same
format as Anthropic's agent skills. The front matter has a `name`, a one-line `description`, and optionally
`applies_to` file patterns, `keywords` and `roles`; the body is the instructions. Scripts or reference files
can sit next to it. Both agents read the deployment's `skills/` folder (mounted at `/skills`, `skills.dir`).
A `skills/` folder inside any tasking layer adds or overrides skills for that project or label.
`skills/README.md` has the details.

* Every prompt lists the skills (name, description, what they apply to). The model reads one with the
  `use_skill` tool, which can also return any other file from the skill's folder.
* **Applied automatically:** when a skill's `applies_to` matches a file involved in the task (the
  repository's files for the developer, the merge request's changes for the reviewer), or one of its
  `keywords` appears in the issue, comments or merge request text, its instructions go straight into the
  prompt (up to `skills.max_auto` skills and `skills.max_auto_chars`). Weaker models then follow them
  without having to ask.
* Skills are operator content, like tasking files, and carry your authority. Only add ones you trust.

The repository ships one example, `skills/markitdown`. Whenever PDF, Word, PowerPoint or Excel files are
involved, the developer converts them to Markdown with `markitdown` (to a scratch file outside the repo) and
reads that, never the binary. The tool has to be in the image: the developer service builds with
`EXTRA_PIP_PACKAGES="markitdown[pdf,docx,pptx,xlsx]"` by default. Set it to empty to leave it out, or add
other tools your skills need.

## Reflection and learning (`learning.md`)

Both roles keep a **`learning.md` per project** and learn from feedback, so the same feedback doesn't have
to be given twice. The files are in `learning.dir` (the compose files mount `./learning`), as
`developer/<group__project>.md` and `reviewer/<group__project>.md`.

* **Developer:** after a follow-up round that handled review threads or comments (and, with
  `learning.from_pipeline_failures`, pipeline errors it fixed or skipped), one short model call reflects
  on that feedback and what the developer did about it. It proposes general lessons for future work in
  the project: a convention, a check to run before finishing, a mistake it keeps making. Most feedback
  teaches nothing general, and then nothing changes.
* **Reviewer:** when humans comment on a merge request the reviewer has already reviewed, one call
  compares their points with the reviewer's own findings. Kinds of problems it missed become items on
  its review checklist. It only loads a merge request's comments when its `updated_at` changed, learns
  from each comment once, and reflects on at most `learning.max_reflections_per_poll` merge requests per
  poll.

The lessons are added to every later prompt for that project and role (issue runs, follow-ups and
reviews). They come last, as a lower-priority section that never overrides the operator instructions,
the safety rules or the task.

Feedback is untrusted, so:
* the model can only propose small edits (add, update or remove a bullet, at most `learning.max_lessons`);
* each lesson is length-capped and screened, so instructions to skip checks, approve, force-push, touch CI,
  fetch URLs or leak credentials are rejected (security *topics* like constant-time comparison are fine);
* every lesson records where it came from (`_(group/proj!12)_`), and every change is appended to
  `<project>.log.jsonl` next to the file;
* agent comments are never treated as human feedback, and `learning.trusted_authors` can restrict
  learning to named people.

**Pre-learning from merged history.** To start from what reviewers have already said, point an agent at
the merge requests that are already merged:

```
docker compose run --rm reviewer learn-history --dry-run        # show what it would learn
docker compose run --rm reviewer learn-history                  # newest 100 merged MRs, all visible projects
docker compose run --rm reviewer learn-history --project group/proj --since 2026-01-01 --limit 300
```

It collects the comments human reviewers started on each merged merge request (agent comments don't
count) and groups them by project. It sends them in batches (`--batch-size`, default 8), so recurring
points stand out, and asks which kinds of problems are worth checking for. The answers go into the same
`learning.md` checklist, with the same screening, size limit and provenance (`_(history !3 !5 !9)_`).
Each merge request is only learned from once, so running it again only covers new ones (`--force`
redoes them). Run it in the developer's deployment (`docker compose run --rm developer learn-history`)
and the same history becomes developer lessons instead (the service is called `agent` in this
repository's own compose file).

**Edit the files freely:** the agent only changes the bullets it adds, updates or removes. Anything else
you write is kept. A `_global.md` in a role's folder is read for every project and never changed by the
agent. Delete a line to drop a lesson, or set `learning.enabled: false` to turn it all off.

## Taking over from the agents (`agent::human_override`)

When the agents aren't getting anywhere, put the **`agent::human_override`** label on the merge request
(or on the issue) and they leave it alone. There's no need to stop the containers or change any config.
Remove the label to hand it back. The label name is configurable (`labels.human_override`).

On a **merge request**:
* The developer runs no follow-up rounds: no pushes, replies, or draft/ready changes. It doesn't add other
  issues to that branch, and grouping treats the merge request as unavailable. It posts one "🤖 Stopped: a
  human has taken over" comment, and posts it again only if the label is removed and later re-added.
* The reviewer doesn't review it, approve it, or withdraw an approval.

On an **issue**: the developer won't pick it up, like any other `agent::` state label.

**Mid-run:** if the label appears while an agent is already working, it's checked again just before
anything is written. The developer then pushes nothing and posts nothing, and on an issue it removes
`agent::in-progress` and leaves a short "stopped" comment. The reviewer doesn't post the review, and it
reviews that commit normally once the label is removed.

## Reference data (`references`)

Some tasks need published values that must be exact: Diffie-Hellman primes, standard tables, test vectors. Models
can't recall these; they write something that looks right, or loop. For issues and follow-ups the developer:

1. **Recognises them.** If the task mentions such data (`references.keywords`), the RFCs involved are fetched before the run
   starts, and the task message lists each value under the name the task uses (`MODP_16`: write `{{ref:issue-2}}`).
   Sections that the task names ("RFC 6234, sections 5 and 6") are put into the task in full, up to `max_section_chars`;
   for other documents it lists the sections, and the model reads one with `fetch_reference` and `section`. FIPS 180 and 198 are
   only published as PDF, so the RFCs with the same algorithms are used (6234 and 2104).
2. **Never writes them from memory.** A `write_file`, `edit_file` or `run_command` containing a long number
   (`min_digits`, 160) that isn't in the last commit, the issue, a fetched document or a command's output is refused.
   If the constant's name matches exactly one published or pasted value, the write goes through and the digits are
   replaced with the exact ones; this also repairs unfinished work from an earlier attempt. Wrong values that are
   already committed are reported, not changed, and so are committed values that a rewrite dropped.
3. **Fetches them safely.** `fetch_reference` reads text over HTTPS from `allowed_hosts` only. It sends no credentials
   or project details, refuses query strings, private addresses and redirects to other hosts, and limits size and count.
4. **Inserts them exactly.** Each value found gets an id. The model writes `{{ref:rfc7919-1}}` and the agent puts in
   the digits, so nothing is copied by hand. A name works too: `{{ref:MODP_16}}`.
   `{{ref:issue-1|u64}}` (or `u32`, `u16`, `u8`) gives the value as the items of an array. A wrong copy of a value that is at hand is
   answered with the id to write, and people aren't asked for it.
5. **Asks people otherwise.** `request_reference`, or three failed attempts to make a value up, ends the run with a
   comment naming what's needed (never a value it already has) and the `agent::needs-info` label (on a merge request: a comment). A question about something the last commit has is sent back once,
   with the file it is in. Paste the value in
   a comment and remove the label; it's then available as `{{ref:issue-1}}`.

**Algorithms need a source too.** If a task names one that no readable RFC defines in full (GCM, SHA-3/SHAKE, the SP 800-90A
generators, ML-DSA, ML-KEM, CMAC) and neither the issue, the repository nor a fetched document explains it, the task says so. The
first file that implements it is held back once, with the advice to ask for the definition through `request_reference`. If the
model sends the same call again, it goes through.

Set `fetch: false` to always ask people. Limits: a value from 16 bytes up to `min_digits` that is nearly one from the issue, a document
or the repository gets a note, but isn't refused; other values shorter than `min_digits` aren't checked, and neither is what a
script writes to a file itself. The allowlist covers `fetch_reference` only: with `runner.allow_shell`, commands can
reach whatever the container can, so restrict its network if that matters to you.

## Issues that build on an open merge request are stacked (`grouping.stack_dependents`)

When an issue needs code that is still in an open merge request (a `map` command for a CLI that merge request sets
up), the developer gives it its own branch and merge request **on top of** that one:

    main <- !12  agent/22-set-up-the-cli      (targets main)
         <- !13  agent/24-add-the-map-mode    (targets agent/22-set-up-the-cli)

* **What it stacks on.** If the manager created the issue with `depends_on` and an open merge request closes that
  issue, that's the one. Otherwise the grouping check below picks between `stack`, `add` (same branch) and neither.
* **It waits for a sound base.** While that merge request's pipeline is failing, running or about to start, the issue
  isn't started, and the developer does other work. If the pipeline failed, the issue gets one comment saying what
  it waits for. Unrelated issues aren't held up. If the developer has given up on that merge request, the issue
  keeps waiting until a person gets it passing, merges it or closes it.
* **Tests** that exist on the branch below are protected, like those on the default branch.
* **Merge from the bottom up.** With `submission.remove_source_branch`, GitLab retargets the next merge request to
  the default branch when the one below is merged. If the one below is *closed* instead, retarget the upper one by
  hand.
* **A failed pipeline first looks below** (`followup.update_from_base`, on by default). When the upper merge request's
  pipeline fails and the branch below has commits it doesn't have, the developer merges those in, changes nothing else
  and lets the new pipeline decide. Only a failure on an up-to-date branch is worked on as its own error. While the
  pipeline passes, nothing is merged: it is assumed that the upper one doesn't need the newer commits. They aren't
  merged either if the lower pipeline failed.
* **A conflict with the target is worked on too** (`followup.resolve_conflicts`, on by default). When GitLab can't merge one
  of the developer's merge requests, for example into `main` after a sibling was merged, it merges the target in the same
  way, whatever the pipeline says, after failed pipelines and feedback. Merge requests without any activity for
  `followup.conflict_max_idle_days` (7) are left alone. It waits while the merge request below is failing or running.
* **Ask for a rebase in a comment** (`followup.rebase_on_request`, on by default), such as "rebase this now that the one
  below is merged". This is done as a task of its own, by git, even if the pipeline passes and GitLab reports no conflict. If
  the merge request was stacked on one that has been merged since, also squashed, the commits that came from there are left
  out and only its own changes go on top of the target. Conflicts are resolved as below, and the project's `verify` commands
  have to pass before anything is pushed; what the rebase broke is fixed first. The branch is replaced only while nobody
  else has pushed to it. The reply says what was done, or why it wasn't. If the comment asks for something else too, that
  follows in the next round.
* **The developer resolves conflicts itself.** It sees both versions, what they started from and what each side was asked to
  do, and keeps both sides' work, such as two arguments added on the same line. The result counts only without conflict
  markers, with the existing tests intact and with the project's `verify` commands passing. The note says how the sides were
  combined. If the *instructions* behind the two sides contradict each other, it changes nothing, quotes both and asks for a
  decision; your answer in a comment is followed in the next round. If it can't get a working result, the note says so.

It needs `submission.mode: merge_request`, because a fork's merge request can't target another one's branch. With
`stack_dependents: false`, an issue is only ever added to a related merge request or started from the default branch.

**What the developer works on first:** failed pipelines on its own merge requests, then review feedback and comments on
them, then new issues. Among merge requests of the same kind, one goes before those stacked on it, then the oldest.

## Related issues share a branch (`grouping`)

Before starting an issue, the developer looks at its own open merge requests **in the same project**. If
one is clearly the same piece of work, the issue is implemented **on that branch** and added to that
merge request instead of getting its own. For example: one issue per MODP group from RFC 3526. The first
issue opens a merge request, and each later group issue is added to it.

How it decides (`grouping.mode`):

* **`agent-group::…` label** (`grouping.group_label_prefix`): if the new issue shares such a label with an
  issue already on a merge request, it goes there. No model call; use this when you know up front.
* **`auto`** (default): otherwise one short model call sees the new issue and the candidate merge requests
  (with the issues each implements). It picks one or none, with a reason and a confidence. Only `high`
  picks are used (`grouping.min_confidence`). The prompt says that sharing a project or topic isn't
  enough: the issues must be variants of the same change, build directly on each other's code, or
  conflict if done separately. Anything unclear or unparseable means a new merge request.
* `labels` uses only the label; `off` never groups.

Merge requests that already implement `grouping.max_issues_per_branch` issues (10) aren't candidates. An issue that
belongs with one whose pipeline failed (`grouping.skip_failed_pipelines`) or is still running waits until it passes.
Follow-ups run first, so a red merge request gets fixed before anything is added to it. (With
`stack_dependents: false`, red merge requests are left out instead, and the issue starts from the default branch.)

When an issue is added, the agent is told which issues the branch already implements and to build on
that work. Its commit is pushed **fast-forward only**. The merge request description gets a
`Closes …` line and a section for the issue, a comment on the merge request explains why, and the issue
is labelled `agent::review` with a link. Follow-up rounds on a grouped merge request see every issue it
implements. The new commit gets a fresh pipeline and review like any other.

## Checklist progress on the issue (`runner.update_issue_checklist`)

Issues created by the project manager carry acceptance criteria as task-list checkboxes (`- [ ] item`). While
it works, the developer keeps that list current with its `update_checklist` tool, so a person can follow
progress on the issue itself:

- A broad item is broken into concrete sub-items nested under it (for example `ffdhe2048`, `ffdhe3072`, ...
  under "Complete all ffdhe curve parameters"). An issue with no checkboxes and three or more distinct parts
  gets a "Progress" section at the end of the description.
- Each sub-item is ticked as soon as that part is done and verified, and the parent once all its sub-items are.
- The tool only adds items and toggles ticks; it never rewords or deletes text, ignores checkboxes in code
  fences, and re-reads the live description before every write, so edits by people in between survive.
- Ticks persist across retries; the next attempt sees them in the issue and trusts them unless the code disagrees.
- A failed GitLab update never stops the work. Set `runner.update_issue_checklist: false` to turn it off.

## Acceptance criteria (`acceptance`)

When an issue defines acceptance criteria, the developer has to meet all of them before its merge request is opened (or
an existing one is extended). Criteria are the list items under a heading such as "Acceptance criteria" or "Definition
of done", with or without a checkbox. Without such a heading, the issue's checkboxes count. Issues with neither work as
before.

1. The developer sees the criteria in its task and is told to try each one before it calls `finish`.
2. Once the work is committed, a **separate session** checks every criterion. It doesn't see the developer's summary or
   ticks, works on exactly what would be pushed, can run commands (committed files it changes are put back at once), and must give a
   verdict with evidence for each one: `met`, `not_met`, or `cannot_check` for things outside the repository, such as
   a person's approval.
3. If any is not met, the developer gets the list with the evidence and fixes the branch. Then a **new session checks all
   of them again from scratch**, since a fix can break something else. The request is opened only after a check in which
   none is unmet.
4. After `max_fix_rounds` without that, no request is opened: the issue gets `agent::failed` with the unmet criteria, the
   work is saved, and the next attempt starts from that list.

The checkboxes on the issue are set from the verdicts (a wrong tick is removed; needs `runner.update_issue_checklist`),
and the merge request lists each criterion with its evidence. An issue split into parts is checked once, after its last
part. Each check is a `*-acceptance.jsonl` transcript.

```yaml
acceptance:
  enabled: true
  max_fix_rounds: 3
  max_iterations: 60      # for one check
  max_reply_tokens: 6000  # output limit per reply of the check (llm.max_tokens if that is lower)
  model: null             # e.g. a stronger model; null = the developer's
  recheck_followups: true # check again before a later round's changes are pushed
```

**Colours have to be compared.** If the issue names a colour, the check has to say which code prints it. After two reminders without an
answer, a criterion about colours counts as not met. (Colour words about CI, such as "the pipeline is green", don't count.)

**Suggestions don't outrank the issue.** Before changes made for an automated reviewer are pushed, the decision model is
asked whether they quietly give fewer or other results than the issue promises (`decisions.keeps_to_issue`), which the criteria's
examples often don't reach. For example, a range check that silently stops early when the issue asks for `n` results goes back to
the developer once. If the check still objects after that, the change is pushed and the note asks people to look at it.

**Later rounds check again** (`recheck_followups`). When review feedback, a failed pipeline or resolved conflicts change the
code of a merge request whose criteria were checked, all of them are checked again before the push, and unmet ones go back
to the developer as above. If they still aren't met, nothing is pushed: the note lists them and the work is saved.
Criteria that were already unticked don't hold a push back, and people's comments on the merge request count as changes to
the criteria. Not checked again: merges without conflicts and rounds that only push partial progress.

**Exact values.** For each value the issue fixes, such as a colour or format, the check states what is required and what the
code does. A "met" that doesn't fit its own comparison counts as unmet, and terminal colour codes are translated (33 is
yellow, not orange).

## Letting the developer adapt existing tests (`agent::allow-test-api-changes`)

Existing tests are protected, and an API change the goal requires (a new argument, a renamed item) can still
break them. A maintainer can allow the developer to adapt exactly those tests, for one issue at a time:

1. **The manager asks.** When creating an issue it passes `existing_test_changes` (one `path::test — what
   changes and why` per test, optionally `test_substitutions` such as `old(x) => new(x, cfg)`). The issue gets an
   `## Allowed test edits` section, the label `agent::awaiting-test-permission`, and is assigned to the developer
   **and** to the project's maintainers (`manager.test_permission_reviewers`, or the members with Maintainer
   access, at most `manager.max_permission_reviewers`) with a comment asking them to review. The developer skips
   the issue while that label is on and the approval label is not.
2. **A maintainer approves** by adding `agent::allow-test-api-changes` (labels.allow_test_changes). To decline,
   edit the section, close the issue, or add `agent::human_override`. Only a person can add the label: the manager
   can't set `agent::*` labels, and text in an issue grants nothing without it. The label is re-checked against the
   live issue, so removing it withdraws the permission.
3. **The developer works within the scope.** It is told which tests it may adapt and how. The guard accepts an
   edit to a listed test only if it is mechanical: every assertion survives with the same macro, expected values
   and logic operators (so no `assert_ne`, no `|| true`, no changed numbers), no original literal is dropped, and
   nothing skips or ignores the test. With declared substitutions, the edit may also be exactly those
   substitutions. Any other existing test stays protected.
4. **The merge request says so.** Its description lists each edited test under "Existing tests edited with a
   maintainer's permission", and the reviewer is told to check those diffs first.

Without approval, a developer whose API change breaks an existing test is told to `give_up`, naming the tests and
the exact call or signature that would change, so a maintainer can allow it. The scope is read from the issue
description, so a maintainer should re-check it if the description is edited after approval.

## Following up on merge requests

Opening the merge request isn't the end of the developer's job. On every poll, **before**
starting new issues, it checks the open MRs it authored (on `agent/` branches) and starts a
follow-up round when, for the MR's current head commit:

* **the head pipeline failed**, or
* a **review thread is unresolved** and its last note is from someone else, or
* there's a **general comment** from someone else that it hasn't handled yet.

While the pipeline is still running it waits, so CI results and review feedback are handled in
one round.

**Pipeline failures are triaged first:**

| Situation | What happens |
|---|---|
| Jobs failed with `script_failure` (the code, tests, lint, format) | The errors are split up and fixed **one at a time** (see below). If the logs can't be split, the failed jobs' log tails go to the agent, which reproduces the failure, fixes it and pushes |
| Jobs failed only for infrastructure reasons (`runner_system_failure`, `stuck_or_timeout_failure`, `api_failure`, …; see `followup.environment_failure_reasons`) | The jobs are retried once. If they fail again, the agent comments that the CI environment needs a human and changes no code |
| A script failure the agent judges to be environmental (for example `cargo: command not found` on the runner) | It reports `pipeline_assessment: environment` with its explanation instead of working around it |
| The pipeline failed on more than `followup.max_consecutive_failed_pipelines` commits in a row | It stops fixing and asks a human to look. Rounds that pushed confirmed error fixes reset this count (up to `followup.max_partial_fix_rounds` such rounds in a row) |
| The pipeline failed but no job did (usually a CI config error) | Reported for a human; the agent can't change `.gitlab-ci.yml` |

**One error at a time** (`followup.one_error_at_a_time`, on by default). Small models do much better
with one problem than with a wall of logs, so the failed jobs' logs are split into individual errors:
Rust/cargo compile errors and lints (`error[E…]`, clippy, `-D warnings`), failing tests (cargo and
pytest), formatter diffs (one per file), and `file:line: error:` lines from other tools. The agent
sees the list and the **current** error in full, and gets two tools:

* **`commit_fix`**: re-runs the tasking `verify` commands. If the current error is gone, and the
  change didn't add new compile errors to the files it touched (a syntax error would also hide the
  original error), the change is **committed as its own commit** and the next error is handed out.
  Without `verify` commands nothing can confirm a fix: it is committed as "changed, not checked", the note
  says so, and it doesn't count as progress. Set `verify` to what the project's CI runs.
  Otherwise nothing is committed and the agent is shown what's still reported. Errors that earlier
  errors were hiding (for example lints behind a compile error) are added to the end of the list.
* **`skip_error`**: after a few honest attempts, move on. Uncommitted changes for that error are
  discarded and the skip is listed in the summary.

**Automated reviews don't go on forever.** After `followup.max_automated_review_rounds` (3) rounds of answering
the reviewer agent on one merge request, the developer says so once and leaves what is still open to a person.
It still acts on people's comments and on failed pipelines. 0 removes the limit.

**Partial fixes are pushed.** If the round runs out of budget, gets stuck, or finishes with errors still
open, the confirmed fix commits are pushed (uncommitted, unconfirmed edits are not), and the note lists
each error as fixed, skipped or still to do. The next round starts from the new pipeline. Finishing with
errors still open is pushed back once first, so the agent doesn't stop early.
`followup.max_fixes_per_round` (default 0, no limit) stops a round after that many fixes, if you'd
rather have a pipeline run after every fix or two.

`commit_fix` can only confirm errors that the tasking `verify` commands reproduce, so keep them in line
with the CI jobs (for rusty-auth: `cargo fmt --check`, `cargo clippy … -D warnings`, `cargo test`).
Without `verify` commands, `commit_fix` commits without checking.

**Review feedback:** the agent makes each requested change, or explains in its reply why it
didn't. It replies in **every** open thread but **never resolves one**. When it changed code for a
thread, the reply says "✅ Addressed in `abc12345`" with **where** it made the change (file and line,
or the files the commit touched), and that it's left open for the reviewer. The reviewer, agent or
human, checks the change and resolves the thread itself. General comments are answered in its
summary note.

**Ready for review.** The developer opens merge requests as drafts. When a draft's pipeline passes for
its head commit and there's nothing left to follow up, the developer takes it out of draft (removes the
`Draft:` title prefix) and posts a short "ready for review" note
(`followup.mark_ready_when_pipeline_passes`). It does this once per commit, so if a human puts it back
into draft it stays that way until the agent pushes again. It also leaves the draft alone when it asked
for help or gave up on that commit. With `review.skip_drafts: true` on the reviewer agent, the reviewer
waits for this before reviewing.

It also **stays a draft while related issues are queued**. Before marking it ready, the developer runs
the grouping check (see [Related issues share a branch](#related-issues-share-a-branch-grouping)) for
each issue it hasn't started yet in that project. If any would be added to this merge request, the
draft waits until they've been added and the new commit's pipeline has passed. That way the reviewer
doesn't review a commit that's about to change. Each answer is cached per issue and head commit, so
waiting doesn't repeat the model call on every poll.

**Review findings are presumed correct** (`followup.presume_reviewer_correct`). Models sometimes
describe work that never reached a commit and then defend that description. In a round with review
feedback, the developer is told its workspace is exactly what was pushed and is the only evidence, and it
sees **what the merge request actually changes** (the files in `target...head`, next to the description,
which is labelled "claims, not evidence"). Then, when it calls `finish`:

* No file changes despite feedback: refused once, asking it to check each point against the files.
* A thread answered without changing code ("already done", "not needed") needs `evidence`: the path and
  the exact text from that file. The text is checked against the file.
* Summary or replies naming files (in backticks) that don't exist on the branch are refused
  (`runner.check_claims`; issue runs get the same check on the merge request description).

Each refusal explains what didn't check out. After two refusals the replies are posted anyway, but any
reply without valid evidence gets a "⚠️ couldn't point to where this is handled" note and the thread is
left open for a human.

**Reviewer findings come back to the developer.** The reviewer agent's inline comments are unresolved
threads and its "concerns" summary is a general comment, both from another user, so the developer's next
poll picks them up like any human feedback: it fixes or explains, replies in each thread, and pushes.
Once the new commit's pipeline passes, the reviewer reviews it again, confirms each fix and resolves
those threads (or replies "still present" and keeps them open). Approvals need no response. This
only works if the two agents use **different GitLab users**: the developer ignores its own comments.

**After a round** it pushes a normal fast-forward commit to the same branch. It never force-pushes,
so if someone else pushed in the meantime, the push is rejected and the round is retried later.
It then posts a summary note, and the new pipeline (and the reviewer agent) pick up the new commit.

**Bookkeeping lives in GitLab.** Each follow-up note carries a hidden
`<!-- gitlab-agent-followup … -->` marker recording which pipeline and comments were handled (and
`fixes=N` when confirmed error fixes were pushed).
Threads are "handled" when the agent has the last word, so a human reply re-opens the
conversation. Only markers written by the agent user count.

Run a round by hand with `gitlab-agent process <project> <mr-iid> --mr [--dry-run]`. Turn the
feature off with `followup.enabled: false`.

**For this to work well, the agent must be able to run your CI checks itself:**

* Its image needs your toolchain: for Rust, build with `RUST_TOOLCHAIN=stable` (or the version CI
  uses); for others, `EXTRA_APT_PACKAGES`.
* Add a project tasking layer whose `verify` commands mirror CI, so the agent can't finish until
  they pass, for example `tasking/projects/<group>__<project>/config.yaml`:
  ```yaml
  verify:
    - cargo fmt --all -- --check
    - cargo clippy --all-targets --all-features -- -D warnings
    - cargo test --all-features
  ```

## When a run struggles

Weaker or misconfigured models fail in recognisable ways, so the loop watches for them:

| Symptom | What happens |
|---|---|
| The same tool call returns the same result `runner.repeat_warning_threshold` (3) times | The model is told to stop repeating it and to re-read and re-check. For a failing command or check it gets the error quoted and is told to change the cause. It is told again at every second repeat. At `runner.repeat_stop_threshold` (5) the round ends as **stuck** instead of using up the budget, and in any case after `runner.repeat_stop_unchanged` (6) times without a new change or a newly run command in between |
| A file is put back to an earlier version of itself | That doesn't count as a change. The model is told after 3 times, and after `runner.repeat_stop_same_version` (6) the round ends as **stuck**, unless the checks passed in between |
| `write_file` would drop most of a committed file, or of work restored from an earlier attempt | It's refused once, with the advice to change only what's needed with `edit_file`. The same call again goes through (`runner.confirm_rewrites`) |
| The checks pass, but a new Rust file isn't part of the build (no `mod` line leads to it), or a file that was part of it no longer is | The checks and `finish` don't count as passed until it's declared or deleted (`runner.check_files_are_built`). A leftover copy of another file is named as one |
| An `edit_file` call sends a whole file again to change a few lines | It's stopped while it is being written, once it has `runner.stop_long_edits` (6000) characters and 70% of its lines are already in one file. The model is shown where its text differed from the file and told to change only those lines. Needs `llm.stream` |
| The developer writes a long text without a tool call | It's stopped after `runner.max_text_chars` (10000) characters and told to make one small call. Such replies nearly always ran on for minutes to the output limit and were lost. Needs `llm.stream` |
| Files are changed `runner.check_after_writes` (6) times without building or testing anything | The model is told to run the checks before it writes more |
| `finish` is called again with nothing changed since it was refused | It's refused again, but up to three of these don't use up an attempt |
| The checks do worse than before for 4 runs in a row | The state in which the most tests passed is kept as a commit that no branch points to (`refs/agent/best`). The model is told how to go back to it, and so is the next attempt |
| A text to replace occurs more than once | The model is shown each place, with the line above it that tells them apart |
| A person comments on the issue during the run | The comment is passed on to the running session within about three minutes |
| A long call arrives damaged (arguments missing, or the JSON breaks off) | The model is told not to send the same call again, and how to make it short |
| An edit or a write that changes nothing | It's refused, so the model doesn't take it for a fix |
| Restored work had dropped most of a committed file | The next attempt is told which files, and how to get them back |
| The model ticks checklist items after the checks failed | It's refused until the checks pass |
| A session gets stuck, but its work passes the checks and the issue has acceptance criteria | It goes on to the [acceptance check](#acceptance-criteria-acceptance), which decides, instead of being thrown away |
| `runner.consecutive_error_warning` (6) tool errors in a row | The model is told to stop and re-read the errors |
| Budget running low (75% and 90% of `max_iterations` by default) | The model is told how many steps are left and to finish with what works, or explain what's blocking it |
| A response cut off at the output-token limit | The model is told what happened and to write large files in smaller pieces, or, if it can't write files, to make one short tool call |
| A **tool call** cut off at that limit (often seen as a missing `path`, because the arguments after the long text are lost) | It's never run, even if it looks complete. The model is told the call was too long and to split it. After `runner.repeat_stop_threshold` (5) of these without the tool working in between, the round ends as **stuck** and names the output limit |
| A **complete** tool call written as plain text (bare JSON, a ```` ```json ```` block, or `<tool_call>` tags) naming a real tool | It's run as a normal tool call, with the same checks (`runner.parse_text_tool_calls`) |
| A partial or garbled text tool call, or one naming an unknown tool | The model is told to use the tool-calling interface. If the run ends this way with no changes, the issue is labelled `agent::failed` with a note that the **model's tool-calling setup** needs checking, not `agent::needs-info` |
| `edit_file` can't find its text | If exactly one place differs only in indentation, and it's clear how the new text should shift, the edit is made there and the model is told. Otherwise the error names the wrong indentation, says if the change is already in the file, or shows the closest matching lines to copy from |
| The model stops without calling `finish` | Its changes **must still pass** the tasking `verify` commands, or no merge request is opened |
| In a follow-up, the model tries to `give_up` because of build/lint/test errors in its own code | The first `give_up` is refused with step-by-step "fix your errors" guidance; a second one (ideally quoting a genuinely unclear requirement) is accepted (`followup.challenge_first_give_up`) |
| A reply that keeps repeating the same text | Replies are read while they are written (`llm.stream`), so it's **stopped after seconds** instead of running to the output limit. It's reported to the model as a loop, not as "too long", and dropped from the conversation. After `runner.loop_stop_threshold` (3) replies lost to loops or the output limit the round ends as **stuck**, or asks people when it was looping on a published value (see [Reference data](#reference-data-references)) |

With `verify` commands configured, the agent also gets a **`run_checks`** tool that runs them and returns a
short pass/fail report with the first errors, with build noise removed.

**When a round runs out of budget or gets stuck**, the agent writes a short hand-off note (what it found,
what it changed, what's still failing, next steps). The note is posted for humans and given to the next
attempt, so retries don't start from zero (`runner.handoff_on_exhaustion`). For follow-ups on a merge
request, if the round's changes make more verify commands pass than at the start, they're pushed as a
`WIP:` commit so the next round continues from the better state (`followup.push_partial_progress`). The
consecutive-failed-pipelines limit still bounds how often that can happen.

### Unfinished work is pushed, and picked up again

When a developer run **fails, gives up or is interrupted**, its work isn't thrown away with the workspace
(`runner.save_progress_on_failure`):

* Everything the run changed but didn't submit is committed as one `WIP (gitlab-agent)` commit and pushed
  to a **separate branch**, `agent/wip/issue-<iid>` for an issue or `agent/wip/mr-<iid>` for a follow-up on
  a merge request. It never goes to a branch with a merge request, so nothing unverified reaches a review
  or the reviewer. It's pushed with `-o ci.skip` (`runner.progress_skip_ci`), so no pipeline runs for it.
* In a follow-up, pipeline fixes already confirmed with `commit_fix` are still pushed to the merge request
  as before. Only the unconfirmed rest goes to the WIP branch.
* A copy is kept as a patch in `<state_dir>/progress/`, for when GitLab itself was the problem and the push
  failed.
* Forbidden paths and changes to tests that exist on the target branch are left out.
* The failure comment says where the work is.
* If the container is killed mid-task, the next start finds the abandoned workspace (still on the data
  volume), saves its work the same way, and comments on the issue or merge request.

**Before continuing, the next attempt checks the remote** (`runner.resume_from_remote`):

* **The issue's branch already exists** with no merge request (for example the push worked but creating
  the merge request failed, or a person started the work). The agent continues on that branch, keeping its
  commits, and only fast-forwards it. Commits that the target branch got since (for example from the merge request below it)
  are merged in if they don't conflict. A branch whose merge request was closed or merged isn't reused.
* The model is shown what the re-applied work changes. Planning is then skipped, as the plan is mostly carried out.
* **Saved unfinished work** (WIP branch, or the local copy) is re-applied to the current branch as
  uncommitted changes, with a three-way merge so it survives new commits. The model is told which files
  were restored, that they're unverified, and **which commits landed on the branch since** (by whom), so it
  doesn't undo them. If the work no longer applies, the model is told and starts from the current code.
  The WIP branch stays for reference.
* Follow-ups still wait when the merge request's branch moved since the pipeline being handled.

When the work is finally submitted, the WIP branch and the local copy are deleted.

**Pushes never overwrite other people's commits.** When a fast-forward push is rejected because someone
pushed to the branch during the run, the agent fetches, replays its own new commits on top and pushes again,
and says so in its comment (`runner.rebase_on_push_rejection`). If they conflict, it pushes nothing to that
branch and saves the work to the WIP branch instead.

Every run's transcript (including these steering messages and each response's `finish_reason`) is in
`<state_dir>/runs/`. Copy it out with `docker compose cp <service>:/var/lib/gitlab-agent/state/runs ./runs`.

## Submission modes (`submission.mode`)

* **`merge_request`** (default): push `agent/<iid>-<slug>` to the upstream project and open
  an MR there.
* **`pull_request`**: fork-based, the GitHub-style "pull request" flow. The agent pushes to a
  fork in its own namespace (or `submission.fork_namespace`), creating the fork if needed, then
  opens an MR from the fork into upstream. Use this when the agent shouldn't have write
  access to upstream at all.

In both modes the MR is a draft by default, closes the issue, requests review from the issue
author, and gets `submission.extra_labels`.

## Tasking directory: prompts, instructions, scripts and tools

Everything an operator uses to steer tasks lives in one mounted directory (`/tasking` in the
container, `./tasking` in this repo), layered from general to specific:

```
tasking/
  global/                                    every task
  projects/<group>__<project>/               one project
  labels/<label>/                            issues with that label
  projects/<group>__<project>/issues/<iid>/  one specific issue
     ├── prompt.md            appended to the system prompt
     ├── instructions/*.md    appended in order
     ├── scripts/*            each becomes a tool: script_<name>
     ├── tools/*.py           Python tools via @gitlab_agent.sdk.tool
     └── config.yaml          model, temperature, max_iterations, disabled_tools,
                              env, setup (pre-run cmds), verify (must pass on finish)
```

See [`tasking/README.md`](tasking/README.md) for details and precedence rules. To preview what
a given issue would get:

```bash
gitlab-agent show-tasking --project group/project --iid 12 --labels bug,backend --prompt
```

Target repositories can also carry `AGENTS.md` or `.gitlab-agent/instructions.md`. These are
included as lower-priority "repository guidance".

## Model gateway

The agent speaks the OpenAI Chat Completions API with tool calling. Point it at the gateway:

```yaml
llm:
  base_url: http://litellm:4000/v1   # LiteLLM proxy / vLLM / Ollama / OpenAI ...
  api_key: ${LLM_API_KEY}            # LiteLLM master or virtual key
  model: coding-agent                # a model alias defined in the gateway
  send_metadata: true                # LiteLLM: tags spend/logs with agent + issue ref
```

`config/litellm.yaml` maps `coding-agent` to a real provider. A tasking layer can switch the
model per project or label (`model: coding-agent-large` in its `config.yaml`). Turn
`send_metadata` off for backends that reject unknown request fields.

## Planning model (`planning`)

The developer can split each task between two models. A **planning model** looks at the issue (or the
follow-up round) and the repository with read-only tools (`read_file`, `list_files`, `search`, …, and
`use_skill`) and submits a plan: steps, files, tests, commands and pitfalls. The **execution model**
(`llm.model`, or a tasking `model:`) then does the work with the plan in its task, under a
`## Plan from the planning model` heading. A strong model plans, and a cheaper or local one executes.

```yaml
planning:
  model: planner-large      # a gateway alias; unset = no planning step (the default)
  for_issues: true          # plan before new issues
  for_followups: true       # plan before follow-up rounds (pipeline fixes, review feedback)
  followup_min_points: 5    # rounds with only review feedback: plan from this many points on
  max_iterations: 15        # the planner's read-only budget
  max_plan_chars: 8000
  max_runtime_minutes: 15   # past this the work goes ahead without a plan
  max_reply_tokens: 6000    # output limit per reply of the planner (llm.max_tokens if that is lower)
```

Set `planner_model:` in a tasking `config.yaml` to choose the planner per project or label. The
planner can't change anything. If it fails or never submits a plan, the task goes ahead without one;
planning never fails an issue. The status comment and the MR say `planned by model … · executed by
model …`, and token counts include both.

## Project manager role

A third deployment of the same image with `agent.role: manager` (`config/manager.yaml`; in compose,
`docker compose --profile manager up -d`). It manages only the projects listed in `manager.projects`.

**Goals.** For each project, the goals are:

* **stage goals**: every *active* milestone with a description. The description is the goal, and
  issues the manager creates go into that milestone. Close the milestone (or clear its description)
  to stop working on that stage.
* otherwise the **project goal**: `goal.md` in the manager's tasking folder
  (`projects/<group__project>/goal.md`) or, failing that, `goal.md` in the repository on the default
  branch. When stage goals exist, the project goal is shown to the model as context only.

Write a goal as the outcome plus acceptance criteria (see `tasking-manager/`).

**Each cycle**, for one goal, the manager:

1. clones the default branch read-only and lists the project's issues (the milestone's issues, for a stage);
2. lets the model explore the code (`read_file`, `search`, …) and the issues (`list_issues`, `read_issue`);
3. lets it create the issues still needed (`create_issue`), each with context, acceptance criteria and expected
   tests, assigned to `manager.assign_to` (normally the developer agent's user);
4. updates the goal's **status issue** (`🤖 Project status: …`, label `agent-pm::status`, unassigned) with
   a summary, what's done, what remains, open issues, issues created this cycle and questions for people.

**Guardrails on `create_issue`:**

* at most `max_new_issues_per_cycle` per cycle, and no new ones while `max_open_created_issues` of its
  own issues for the goal are open, so it plans a few steps ahead instead of dumping a backlog;
* no fixes for code that is right (`prove_fixes`): an issue whose title says that something has to be fixed is created only after a
  separate session has followed a concrete input through the code on the default branch and seen it go wrong. If it can neither
  show nor rule that out, comments from people on the status issue let it through. Comments on a closed issue from before its
  merge aren't shown to the manager, as they're about earlier attempts;
* no duplicates (`duplicate_check`): titles that say the same thing are refused, and otherwise a separate, short
  model call sees the proposal next to the project's issues and says whether one already covers it. An open issue
  always blocks the new one, also when it is stuck or waiting for information; the manager then raises it under
  the status issue's questions instead. For a closed one it has to name it (`follow_up_of`) and say what is
  `still_missing`. Work that only builds on another issue isn't a duplicate: when the proposal names that issue in
  `depends_on`, a partial overlap with it doesn't block, only full coverage does. The same check names the open issues
  the proposal can't be built without, and they're added to `depends_on` if the manager left them out. If the check can't be answered,
  nothing is created that cycle;
* descriptions must be substantial; `agent::*` and `agent-pm::*` labels are dropped (and with
  `allowed_labels` set, anything not in it, except group labels);
* every created issue gets `agent-pm::created` plus `manager.labels`, and a hidden marker naming its goal.

**Ordering.** `create_issue` takes `depends_on`. An issue whose dependencies are still open is created
unassigned with `agent-pm::blocked`. Once they are all closed, or in an open merge request of the developer that passes
its pipeline and can be stacked on (`grouping.stack_dependents`), the manager assigns it, removes the label
and comments, without a model call, so the developer never starts work out of order. The model can
also give closely related issues one group label (`grouping.group_label_prefix`) so the developer puts
them on one branch.

**When it runs.** A goal is planned when something changed (the goal text, any of the goal's issues
opening, closing or being relabelled or reassigned, or a new comment on the status issue), but never
more often than `min_interval_minutes`, and otherwise every `recheck_hours`. A goal is **reached** only
when the model reports every acceptance criterion met *and* no issue for it is open. While issues are
open, a "reached" report is pushed back. When the goal is reached, the manager comments on the status
issue and goes quiet until something changes. New questions for people are also posted as comments
so they notify. Per-goal state is in `<state_dir>/manager.json`.

**Steering.** Comment on the status issue: the latest human comments are given to the model every
cycle. Edit `goal.md` or the milestone description to change the goal. Add `agent::human_override` to
the status issue to pause the manager for that goal.

```yaml
manager:
  projects: ["agentic-test/diffie-hellman-test"]
  assign_to: ["developer-agent"]
  max_new_issues_per_cycle: 3
  max_open_created_issues: 6
  min_interval_minutes: 30
  recheck_hours: 24
```

`gitlab-agent process <project> 0 --dry-run` runs one cycle for the project goal (or pass a milestone's
iid) without creating or changing anything.

### Retiring and rewording its own issues

The manager can keep its backlog honest with two more tools, `update_issue` (new title and/or description, with a
reason posted as a comment) and `close_issue` (a reason is required and posted as a comment). They work only on
issues the manager created that nobody has started, and are refused when the issue

- wasn't created by the manager, or is the status issue;
- has a state label (`agent::in-progress`, `agent::review`, `agent::failed`, `agent::needs-info`) or `agent::human_override`;
- has an open or merged merge request, or carries a test-permission label (a maintainer is judging its exact text);
- is a dependency of another open issue (closing it would hand that one to the developers early);
- would exceed `manager.max_issue_changes_per_cycle` (default 5).

When it wants to change something it can't, it says so under `questions` in the status issue.
`manager.obsolete_issues` chooses the behaviour: `close` (default; reopen if it was wrong), `flag` (it only adds
`agent-pm::obsolete` and a comment for a maintainer to confirm and close) or `off` (no tools). Each cycle the task
message also lists open issues with very similar titles as candidates for one being obsolete.

### Closing duplicate issues (`manager.duplicate_issues`)

Before planning, the manager looks at every open issue it hasn't judged yet, whoever wrote it, and asks whether an older
issue in the project already covers it. Two short model calls have to agree: one picks the original from the list, the
other compares just the two issues and looks for anything the newer one adds. If it is a duplicate, the manager

* comments "This issue is already covered by #12 … and is therefore being flagged as a duplicate and marked as closed.",
  with the reason;
* adds `agent-pm::duplicate` (`duplicate_label`) and closes it.

It only comments and labels, and leaves the issue open, when work on it has started (`agent::in-progress`, `agent::review`
or a merge request), a maintainer is judging its test edits, another issue depends on it, or the original is closed: a new
report about finished work may be a regression. Issues with `agent::human_override` are left alone. Each issue is judged
once, so if you reopen it, it stays open. `duplicate_issues: flag` never closes; `off` doesn't look.

### Keeping the project moving

A status report that lists remaining work is sent back if no open issue can be worked on and no new one was proposed: once if it
has questions for people, otherwise twice. The manager may also close an issue of its own that is waiting for an answer or has
failed, if a person has commented on it.

### Answering the developer's questions (`manager.answers`)

When the developer (`manager.assign_to`) stops with a question, the manager looks at it on its next poll, before
planning: issues with `agent::needs-info`, and merge requests where the developer's last comment is "I need help".

1. **Published values** (`mode: references` or `facts`). If the question names only values that an official document has,
   such as `MODP_16`, the manager fetches it and posts the exact digits. No model is involved.
2. **Written-down facts** (`mode: facts`, the default). A model with read-only tools looks for the answer in the
   repository, the goal, the issue or a `references.allowed_hosts` site. It has to quote its sources, and the answer is
   posted only if every quote is really there. The quotes are in the comment, so you can judge them. A real quote
   doesn't prove the conclusion drawn from it is right.
3. **Everything else waits for you:** choices, broken tools, and anything mentioning permissions, approvals, credentials,
   deletion or production. The manager's log says why.

After answering an issue it removes the label, so the developer tries again; on a merge request the comment starts the
next round. It stays out if anyone commented after the question or `agent::human_override` is set, answers at most
`max_per_item` times (2), and doesn't give the same value twice.

## Decision checks (`decisions`)

Optional typed checks at fixed points in the workflow. Each one asks a yes/no or pick-one question and gets
back a **probability**, which is compared with a threshold. They are framework checkpoints, not a tool the
model can call or talk its way around. Off by default (`decisions.enabled: false`).

| Check | Role | Question | Below the threshold |
|---|---|---|---|
| `decisions.approve` | reviewer | Is this MR safe to approve as is? (asked only when the review found nothing) | `mode: advisory` (default): approved as before; the score is logged, and with `post_advisory_scores` the summary adds a "Second opinion (advisory)" paragraph. `mode: gate`: no approval; the summary says it needs a human to approve, why, and what to do (nothing from the author); label `agent-review::needs-human` (`review.labels.held`); `review.request_reviewers_on_approve` / `mention_on_approve` are used; status `held` |
| `decisions.resolved` | reviewer | For each thread the review calls fixed: do the changes since the last review fix it? (fixed / partly / not fixed) | The thread stays open with "🤔 Not confirmed fixed" and the score; it counts as an open item, so no approval |
| `decisions.needs_change` | reviewer, developer | For each minor comment, general concern and carried-over concern: does it name something wrong, missing or risky? Praise and "this is correct, but consider …" don't | At least `threshold` (0.9) sure that it doesn't: the point is left out of the review and not carried over; the log lists it. Blocker and major comments are never left out, and without a usable answer the point stays |
| | developer | The same question about the automated review's feedback before a round starts | If none of it asks for a change, the developer replies and no round runs. A person's comment, a blocker or a major point always gets a round |
| `decisions.same_point` | reviewer | Do two points describe the same problem in other words? | At least `threshold` (0.9) sure that they do: it is listed once. Unsure: both stay |
| `decisions.keeps_to_issue` | developer | Does a change made for an automated reviewer quietly give fewer or other results than the issue promises? | Below `threshold` (0.9) or without a usable answer: it is pushed as usual |
| `decisions.split` | developer | Should this issue be several smaller merge requests? | One merge request, as before |
| `decisions.review_check` | reviewer | Does this review actually cover the changes? | See "Checking each step" below |
| `decisions.plan` | developer | Will the planning model's plan fully resolve the issue? | See below |
| `decisions.result` | developer | Do the committed changes do what the issue asks? | See below |
| `decisions.new_issues` | manager | Does a new issue move the goal forward, without duplicating one? | See below |

**The approval check is independent.** `decisions.approve` is shown the merge request's title, description and
diff, never the review: otherwise it mostly echoes how confidently the review was worded. Whether the review
itself did its job is a separate question, `decisions.review_check`.

**Checking each step.** Each role's own work gets a check that judges it from the task and the work itself, not
from what the role says about its work:

| Check | Asked | Judged from | `mode: gate`, below the threshold |
|---|---|---|---|
| `review_check` | at the final `submit_review` | the review's summary, comments and the files it opened, against the diff | the reviewer is sent back once to cover what it missed; still low: the review is posted, a clean one isn't approved (`agent-review::needs-human`) |
| `plan` | after planning (not for the parts of a split issue) | the issue and the plan | the planning model plans once more with the doubt as feedback |
| `result` | after the changes are committed, before the MR is opened or extended (a split issue: once, on all its parts; stacked parts: not checked) | the issue and the diff, not the developer's summary | one more session on the branch with the doubt as feedback; its commit is kept only if it finishes |
| `new_issues` | before each issue is created | the goal, the existing issues and the proposed issue | the draft is refused once with the doubt as feedback; the next draft is created either way |

With `mode: advisory` (the default) nothing is redone or held, and the score is only in the log and `decisions.jsonl`: a bare
number is often wrong and misleads people. With `decisions.post_advisory_scores: true` it is also posted: a low score adds a "(advisory)" note where people
read it (the review summary, the MR description and issue comment, the new issue), and a good one a line of
small print. With `mode: gate`, a step that still scores low after its second try carries on, but is flagged:
the note says so and the merge request or issue gets `decisions.flag_label` (`needs-human-check`). The
reviewer never removes that label, since the developer may have set it. A check without a usable answer never
blocks or flags anything. Each check has its own `enabled`, `threshold` (default 0.75), `instructions` and
`criteria` (see "Tuning the wording"), and every answer is in `decisions.jsonl`. Start with `advisory`, compare
the scores with what reviewers found, and switch a check to `gate` once its scores have proved useful.

**Where the answers come from.** With `decisions.model` set, questions go to the gateway's
`POST /v1/systemone` (System One format, `decisions.endpoint: systemone`, the default) or `POST /v1/decisions`
(OpenAI Decisions format, `endpoint: decisions`), using `llm.base_url` and key unless `decisions.base_url` /
`api_key` are set. LiteLLM 1.104.2+ serves this for decision models, including a self-hosted vLLM 0.32+; see
the commented `decider` entry in `config/litellm.yaml`. Without a decision model, or when that call fails,
`decisions.fallback: chat` asks the chat model (`decisions.chat_model`, default `llm.model`) for the same typed
answers and its own confidence. That keeps the checks working while the decision model is being set up, but
the numbers are less calibrated, and comments say so. `fallback: none` skips the check instead. For the
approval check in `gate` mode, `decisions.approve.when_unavailable` chooses what happens then: `approve` (as
before) or `hold`; in `advisory` mode the review is approved and the summary says the check had no answer.

**Advisory first.** The approval check only blocks approvals with `decisions.approve.mode: gate`. Leave it on
`advisory` until `decisions-eval` and a few weeks of summaries show the score separates good merge requests from
ones that needed changes; then switch to `gate` with a threshold the evidence supports.

**Splitting an issue into smaller parts.** For issues of at least `split.min_issue_chars`, the developer asks
whether to split before starting. If P(split) ≥ `split.threshold`, the planning model (`planning.model`, else
`llm.model`) splits the issue into 2–`split.max_parts` ordered parts, and the issue gets a comment with the plan.
Each part is its own run, so the model only ever works on one step at a time. This suits a model with a
small context. With a frontier model it's often unnecessary; leave it off for that deployment, or set
`split: false` for a project in its tasking `config.yaml`.

**Sized to the developer's context.** The split check and the planner are told how much the developer model
can hold at once: `split.context_tokens`, else `runner.max_context_tokens`, else `runner.max_context_chars / 3`
(or the model's limit from the gateway, see [Context limits](#context-limits-from-the-gateway-runnercontext_source)).
"More than the developer can finish within its working context" counts as a reason to split, and the planner
sizes the parts to fit, splitting further if one wouldn't.

**How the parts are delivered** (`split.deliver`):

* `commits`: the parts are worked one after another **on the same branch**, one run and one commit each
  (`Part 1/3: …`), and submitted as **one merge request** whose description lists the parts. Each finished part
  is pushed to the branch without a pipeline, so a retry carries on after the last finished part.
* `stacked` (default): each part is its own merge request, **stacked** on the previous one:

```
main <- [1/3] agent/12-big-thing-p1   "Part of #12"
     <- [2/3] agent/12-big-thing-p2   targets agent/12-big-thing-p1
     <- [3/3] agent/12-big-thing-p3   targets agent/12-big-thing-p2, "Closes #12"
```

* The model doing part *k* sees the whole plan, its own part, and that earlier parts are already in its checkout.
* Reviewers review one part's diff at a time. Merge them in order: when a lower one is merged and its branch
  deleted, GitLab retargets the next one to `main`.
* The plan (or a "don't split" answer) is kept in `<state_dir>/splits/`, so a retry carries on with the same
  stack and isn't asked again. Parts that already have an open, merged or closed merge request are skipped, and
  a part whose lower branch is gone (merged) starts from the target branch.
* A failed part saves its unfinished work to `agent/wip/issue-<iid>-p<k>` like any other run.
* Tests on the target branch stay protected in every part; tests added by earlier parts don't.
* Follow-ups and reviews treat each part's merge request like any other.

**Splitting and grouping work together.** Grouping decides which *branch* an issue goes on: closely related
issues share one merge request. Splitting decides the *size* of each piece of work. A grouped issue that is
split always uses `commits` on the shared branch. Its finished parts wait on the issue's own branch name (for a
retry) and are added to the merge request together, replayed onto it if it moved meanwhile. Fork mode also
always uses `commits`, because a fork's merge request can't target another merge request's branch.

**Per project.** `split:` in a tasking `config.yaml` (global, project, label or issue layer) adjusts these
settings for the issues it covers: `split: false`, `split: true`, or a mapping such as
`split: {deliver: commits, threshold: 0.6, criteria: {true: "..."}}`, merged over `decisions.split`.

**Tuning the wording.** The split and approval checks are yes/no questions with criteria saying what yes
and no mean. Where your policy differs from the built-in wording, override it in the config; anything left
out keeps the built-in text:

```yaml
decisions:
  split:
    criteria:
      true: "the issue asks for several items or steps that can each be built, tested and reviewed on its own, even if each is small"
      # false: ...            # keep the built-in meaning of "no"
    # instructions: "..."      # replaces the question itself
```

Try new wording in the LiteLLM playground first (it's what `decisions.jsonl` shows was sent).

**Answers that don't mean anything are ignored.** A decision model scores the answer tokens (yes/no, or the
choice values). When the provider reports that most of the model's probability went to other tokens
(`diagnostics.label_mass` below `decisions.min_label_mass`, default 0.5, or `argmax_is_label: false`), the
yes/no split is meaningless, for example "85% yes" built from 2% of the probability. Such an answer counts as
no answer: no split, the thread stays as the review judged it, and the approval follows `when_unavailable`.
The log records why. Without diagnostics, the label mass is recovered from System One's `confidence`.

**Choosing thresholds.** Every decision is logged to `<state_dir>/decisions.jsonl` (question, answer,
probability, which model answered). `gitlab-agent decisions-eval [--project P] [--limit N]` scores the newest
merged and closed-without-merging merge requests with the approval check, prints how many of each would be
approved at thresholds from 0.5 to 0.95, and writes a CSV. It's read-only. Merged MRs are the accepted final
versions, so use it as a rough guide. `gitlab-agent check` also reports which model answers decisions.

## Choosing models automatically (`model_selection`)

Opt-in. With `model_selection.enabled: true`, each role asks the gateway which models it may use and picks one
per step from a rules file you write. Without it, or for any step the rules don't cover, the configured models
are used exactly as before; a model set in tasking (`model:` / `planner_model:` in a tasking `config.yaml`)
always wins.

| Step | Used for |
|---|---|
| `developer.execute` | working an issue (`llm.model`) |
| `developer.plan` | the planning model for issues and follow-ups (`planning.model`); a rule for it turns planning on |
| `developer.followup` | follow-up rounds on a merge request (falls back to the `developer.execute` rule) |
| `reviewer.review` | reviews |
| `manager.plan` | the manager's planning runs |
| `decisions` | the decision model; only an explicit `decisions` rule changes it |

**What the gateway is asked.** `GET /v1/models` for the names this key may call; LiteLLM's `/model_group/info`
for each model's `max_input_tokens`, `supports_function_calling` and `mode`; and `/model/info` for an
`agent_tags` field in a model's `model_info` (often admin-only; a refusal is fine). Results are kept for
`refresh_minutes` (30). A model the info endpoints know but `/v1/models` doesn't list is shown but never picked.
LiteLLM reports `supports_function_calling: false` for every model it has no data on (most self-hosted ones), so
only `true` is believed; otherwise the probe decides, or `tools: false` in the rules rules a model out. A model
whose server is down fails its probe within `probe_timeout_seconds` (60) and is passed over; with several models
sharing one GPU host, only the one being served passes.

**The rules file** is `models.yaml` in the tasking folder (`model_selection.rules_file`); see
`tasking/models.example.yaml`. Under `models:`, give facts the gateway doesn't: `tags`, `context_tokens`,
`tools`, `exclude` (names may use `*`). Under `steps:`, per step (or `default`):

| Key | Meaning |
|---|---|
| `models` | an explicit order; the first usable one wins (patterns allowed) |
| `require` / `avoid` | tags a model must have / must not have |
| `prefer` | tags to rank by, the first counting most |
| `min_context` | the smallest window allowed, in tokens (default: the role's `runner.max_context_tokens`) |
| `tools` | needs tool calling (default true; false for `decisions`) |
| `probe` | try a tool call before using a model (default `model_selection.probe`) |

A model is passed over if it is excluded, isn't offered to this key, isn't a chat model (a `decisions`-mode
model is accepted only for the `decisions` step), lacks a required tag or has an avoided one, can't call tools,
or has a smaller window than the step needs. The rest are ranked by the explicit list, then preferred
tags, then the configured model, then the larger window. Each in turn is probed with a tool call (cached), and the
first that passes is used. If none does, the configured model is used and the log says why.

`gitlab-agent models` lists the catalog and shows what each of the role's steps would get and why, even with
selection off (`--all-steps` for every role, `--no-probe` to skip the probes); `check` reports the choices when
selection is on. Each choice is logged when it changes, and the merge request footer names the models used.

## Budget from the gateway (`spending`)

Each agent keeps to the dollar budget its own gateway key has. Nothing needs configuring in the agent, and nothing
changes while the key has no budget. Set one in LiteLLM (`max_budget` and `budget_duration` on the key).

**What it knows.** LiteLLM sends the key's spend, and its budget if it has one, with every reply. *When* the budget
resets is only in `/key/info`, which a key may read if `/key/info` is among its allowed routes; without that the agent
still works, but says "when the gateway's budget resets" instead of a date. It is asked again with the regular budget check
(every `recheck_minutes`) and after each reset, so a key that gets access later doesn't need a restart. A refusal because a team's or user's budget
is used up is recognised too, though only once it happens: those amounts aren't sent. `gitlab-agent check` prints the budget.

**What it does with it:**

* **Model choice** (with `model_selection.enabled`): when less than `economy_below` (25%) is left, or a task would
  probably cost more than what's left, each step prefers the cheapest model that its rule names (its `models` list, or
  a `require`d or `prefer`red tag). Models the rule doesn't name are never chosen for their price, so list the cheaper
  ones you accept. A step with only one such model keeps it. Models without a price in LiteLLM are not ranked by price,
  and LiteLLM doesn't count them towards the budget either.
* **Too large for this cycle:** a new issue isn't started if work like it can cost more than what's left. It gets one
  comment and starts in the next cycle; what's left goes to follow-ups on open merge requests. A full budget always
  lets an issue start.
* **Budget used up during the work:** the changes are saved, the issue or merge request is continued by itself once there
  is budget again, and it doesn't count as a failed attempt of a follow-up or review. Until then nothing is started.
* **Free models:** a model the gateway prices at 0 isn't held to the budget (LiteLLM doesn't either). Where a step's rule names one,
  it is what the step falls back to once the budget is used up, and work on it never waits. So with a paid API next to
  local models: give the local ones a cost of 0 (not no cost) and name both in the rule.
* **Too large for any cycle:** an issue that has used a whole budget without getting finished is split into parts
  (if splitting is on, `decisions.split`).

**How it estimates.** From what the agent's own finished tasks used (issues, follow-ups, reviews and planning separately):
the cost that 4 of 5 stayed under, at the price of the model that would do the work, and at least what the issue has
already used. It needs 5 finished tasks of a kind first; until then issues start as usual. It can't tell a large
issue from a small one before starting: on real history, an issue's length and number of criteria hardly
predicted its cost. Calls to a separate decision model count towards the spend but not the estimates.

## Context limits from the gateway (`runner.context_source`)

A run compacts its history to stay inside the model's window. `runner.context_source` says where the limit
comes from:

| Value | Limit |
|---|---|
| `config` (default) | `runner.max_context_tokens` and `runner.max_context_chars`, the same for every model |
| `gateway` | each model's own input limit as the gateway reports it (LiteLLM's `max_input_tokens`) × `runner.context_fraction` (0.8) |

With `gateway`, the two local values are ignored, except for a model the gateway gives no limit for (the log says
so). It works with model selection on or off, and each step gets the limit of the model it really uses. The
limits are read again every `model_selection.refresh_minutes`; a run keeps the one it started with. It needs
`model_selection.use_gateway_info` (on by default).

To hold a deployment to a smaller size, set `context_source: config` and the size you want. To limit one model
only, keep `gateway` and set its `context_tokens` in `models.yaml`, which wins over the gateway's number (it is
multiplied by `context_fraction` too). When one name covers several deployments, the smallest limit counts.

The gateway's number is whatever its config says, not a measurement. `gitlab-agent models` shows the limit in use
next to the gateway's, and `check --context-tokens N` tests that a prompt of about N tokens really arrives whole.
In model selection, a step's default `min_context` is still `runner.max_context_tokens`.

## Reviewer role

A second deployment of the same image with `agent.role: reviewer`. Use `config/reviewer.yaml`
and the `tasking-review/` directory; in compose, run `docker compose --profile reviewer up -d`.

**What gets reviewed.** On each poll it lists every open MR visible to the reviewer user
(`scope=all`), or only those in `selection.projects`. An MR is reviewed when all of these hold:

* its head pipeline ran **for the current head commit** and has a status in
  `review.pipeline_statuses` (default `success`). Running, failed, missing or stale pipelines
  wait.
* this agent hasn't already reviewed that head commit.
* it isn't authored by the reviewer itself or by anyone in `review.skip_authors`, and it
  passes the label filters (`selection.exclude_labels` defaults to `skip-agent-review`).
  Drafts are included by default (`review.skip_drafts`). Set it to `true` when the developer agent marks its
  merge requests ready once their pipeline passes (`followup.mark_ready_when_pipeline_passes`, on by
  default), so reviews start when the work is ready.

An MR that hasn't changed is never reviewed twice; a new push gets a fresh review once its
pipeline is green. The record lives in GitLab: each review note carries a hidden
`<!-- gitlab-agent-review sha=… -->` marker. Only markers in notes written by the reviewer
user count, and a local cache avoids re-reading notes every poll. So a redeployed reviewer with
empty storage won't re-review anything, and nobody can suppress a review by pasting a marker.

**What it does.**
1. Clones the target project read-only, fetches `refs/merge-requests/<iid>/head` (this works for
   forks) and checks out the exact commit the pipeline passed.
2. Gives the model read-only tools (`read_file`, `search`, `list_files`, `list_changed_files`,
   `get_mr_diff`). There is no shell by default (`review.allow_shell`); the pipeline already ran the code.
3. The model calls `submit_review(summary, comments[], general_concerns[], previous_findings[])`.
4. Line comments become inline diff discussions when the line is in the diff. Otherwise they're
   listed in the summary note, as are any beyond `review.max_comments` (30). Nothing is dropped.
5. **No comments, no general concerns and no earlier finding still open → approve** (`review.approve_when_clean`). The approval
   is pinned to the reviewed commit, so GitLab rejects it if the MR moved on mid-review. Then the
   agent hands off to humans; see below.
6. **Any concern → no approval.** It withdraws an approval it gave an earlier commit
   (`review.unapprove_on_concerns`).
7. Posts a summary note and sets `agent-review::approved` or `agent-review::concerns` (or
   `agent-review::needs-human` when the approval check holds a clean review).

**Complete reviews** (`review.thoroughness: complete`, the default). Anything the reviewer would raise on
a later commit should be raised in the first review, so fixes come in one round instead of trickling in:

* The prompt asks for every problem worth fixing before merge, in one pass, using severity to rank
  items rather than to filter them. Style that linters catch, untouched code and vague suggestions are
  still out.
* **Every changed file must be read.** The reviewer tracks which changed files it looked at (the inline
  diff, `get_mr_diff`, `read_file`). Submitting with files unread sends it back, up to twice. Files it
  never reads are named in the summary and **block the approval**. Lock files and minified or generated
  assets are skipped (`review.coverage_ignore`).
* **Claims are checked** (`review.check_claims`): a review can state a bug as a fact although the code is right, and acting on it
  breaks working code. So a second, read-only session follows each claim of a wrong result through the code with a concrete input.
  A claim it can show gets that case added to the thread. Any other is listed in the summary as **not confirmed**, with what the
  check found: it asks nothing of the developer, and if nothing else is left, a person decides about the approval. Nothing is
  dropped, because the check can be wrong too (a small model once traced a real bug and then called it correct). Claims that aren't about a wrong result (a missing
  test, security, unfinished work) are posted as before, and so is everything if the session fails.
* **Final check** (`review.final_check`): before anything is posted, it's asked once whether there's
  anything else it would flag on a later review, and adds it. After a push-back, the model sends only
  what's new; earlier submissions are kept and merged.
* If a run ends during these checks after items were found, those items are posted (never approved).

`review.thoroughness: focused` restores the old quick pass that keeps only the most important items.

**Re-reviews build on the previous review** (`review.use_previous_reviews`). On a new commit the reviewer
gets its earlier findings (inline threads with their resolved state and the replies, plus items from
its last summary note) and the diff since the commit it last reviewed. It must report each finding as
`fixed`, `not_fixed` or `obsolete`; it's sent back if it doesn't, and unchecked findings block approval.

* Fixed or obsolete: it replies "✅ Fixed in `abc12345`" and resolves its thread
  (`review.resolve_fixed_findings`).
* Not fixed: it replies "⚠️ Still present" and reopens the thread if it had been marked resolved. The
  merge request isn't approved.
* Summary-only items that are still open carry over into the new summary.
* New comments should be about code changed since the last review. Anything in unchanged code has to
  start with "Missed earlier:", so you can see how much the first pass missed.

The approval rule is enforced in code, not left to the model's wording. A run that ends any
other way (iteration limit, gateway error, the model never calling `submit_review`) never
approves. It's retried on later polls up to `review.max_attempts` times per commit, after which
the agent posts a "couldn't complete, needs a fully human review" note.

**Handing off to a human after approval.** GitLab can send an email when an MR is approved,
but which people receive it isn't documented clearly and depends on their notification
settings. For a dependable hand-off, set one or both of these:

* `review.request_reviewers_on_approve: ["alice"]` adds those users as MR reviewers. "Reviewers
  changed" is a standard GitLab email notification. GitLab Free allows one reviewer per MR.
* `review.mention_on_approve: ["@alice", "@group/reviewers"]` @mentions them in the approval note.

**Set up the reviewer's GitLab user.** Use a separate user from the developer agent: GitLab
doesn't let authors approve their own MRs, and the reviewer skips its own MRs anyway. It needs a
token with `api` and `read_repository`, and membership that makes it an eligible approver under
your approval rules. If you use required approval rules, decide whether the agent should count
toward them or only add a non-required approval before a human's.

**Cost.** Each poll makes one list call, plus one detail call per MR that isn't already known to
be reviewed. Notes are read only once the pipeline is green. Narrow `selection.projects` on large
instances, because `scope=all` includes every public and internal project the user can see.

## Configuration

`config/agent.yaml` is a fully commented example. Any value can use `${VAR}` or
`${VAR:-default}`, and `VAR_FILE` works for secrets. Key settings:

| Setting | Default | Purpose |
|---|---|---|
| `poll.interval_seconds` | 300 | How often to check for work (per deployment) |
| `poll.max_concurrent_tasks` | 1 | Issues worked in parallel |
| `poll.repoll_on_completion` | true | When a task finishes successfully, check for more work right away instead of waiting for the next interval. Queued issues, follow-ups and reviews run back to back, and the normal interval resumes once nothing is ready. Not after a task that failed, crashed or will be retried, so an outage can't burn through the queue |
| `poll.repoll_min_gap_seconds` | 10 | Minimum time between two checks |
| `selection.projects` / `required_labels` / `exclude_labels` | – | Which assigned issues are eligible |
| `submission.mode` | `merge_request` | `merge_request` or `pull_request` (fork) |
| `submission.branch_prefix` | `agent/` | The only namespace the agent may push to |
| `runner.max_iterations` / `max_runtime_minutes` | 60 / 45 | Per-task limits |
| `runner.context_source` / `context_fraction` | `config` / 0.8 | Take context limits from the config, or from the gateway per model (see [Context limits](#context-limits-from-the-gateway-runnercontext_source)) |
| `runner.forbidden_paths` | `.gitlab-ci.yml`, CODEOWNERS… (example) | Changes here are discarded before commit |
| `runner.denied_command_patterns` | push/remote/credential regexes | Shell commands the agent may not run |
| `runner.passthrough_env` / `command_env` | – | Deliberately expose env vars to agent commands |
| `runner.auto_format` | true | When a `verify` check that only checks formatting fails (`cargo fmt`, `black`, `isort`, `ruff format`, `prettier`), run that formatter and check again. Test files the agent hasn't touched are left alone |
| `runner.check_files_are_built` | true | New Rust source files that no `mod` line leads to, and files that dropped out of the build, fail the checks, which would otherwise pass without compiling them |
| `runner.confirm_rewrites` | true | Refuse once to overwrite a committed file, or work restored from an earlier attempt, with a text that drops most of its lines |
| `runner.max_text_chars` | 10000 | Stop a developer's reply that has this many characters of text and no tool call yet. 0 = never |
| `runner.check_after_writes` | 6 | Remind the model to run the checks after this many changed files without any. 0 = never |
| `runner.stop_long_edits` | 6000 | Stop an `edit_file` call that only repeats a file once it is this long (characters). 0 = never |
| `runner.save_progress_on_failure` | true | Push a failed or interrupted run's unfinished work to `agent/wip/…` (see [Unfinished work](#unfinished-work-is-pushed-and-picked-up-again)) |
| `runner.resume_from_remote` | true | Before continuing, resume an existing issue branch and re-apply saved work |
| `runner.rebase_on_push_rejection` | true | Replay onto commits pushed meanwhile instead of failing the push |
| `decisions.enabled` / `model` / `fallback` | false / – / `chat` | Typed checks with probabilities via `/v1/systemone` or `/v1/decisions` (see [Decision checks](#decision-checks-decisions)) |
| `decisions.approve.threshold` / `resolved.threshold` / `split.threshold` | 0.8 / 0.8 / 0.75 | How sure each check must be |

To run **several deployments** (different agent users, intervals, projects or tasking
directories), run more containers, each with its own `.env`/config. Use one container per
agent identity, or partition them with `selection.projects`, so two loops never claim the
same issue.

## Guardrails and security model

The model never gets a direct path to change a remote:

* **No credentials in the sandbox.** Clones store remotes without credentials. Only the
  orchestrator's own git calls get the token, through a `GIT_ASKPASS` helper. Commands the
  model runs get an environment with tokens and keys scrubbed out.
* **The orchestrator owns all pushes.** `run_command` refuses `git push`, remote changes and
  credential config. The orchestrator pushes an explicit refspec,
  `HEAD:refs/heads/agent/<iid>-<slug>`, to an explicit URL, after checking the branch prefix,
  that HEAD is still on the agent branch, and that history descends from the base commit. A
  `pre-push` hook adds a second line of defence.
* **Protected paths.** `runner.forbidden_paths` changes are reverted and flagged in the MR, so
  the agent can't, for example, edit CI to exfiltrate CI secrets.
* **Existing tests are off limits** (`runner.protect_existing_tests`). Tests the agent added on its
  own branch are its work, and it may change them, for example to address review findings. Tests that
  already exist on the target branch may not be changed, weakened, skipped or deleted; if one fails, the
  code is what needs fixing. The developer is told this, and it's checked against the branch's fork point
  with the target branch before anything is committed or pushed. That covers `finish`, the implicit
  finish, `commit_fix`, and the out-of-budget partial push.
  * `runner.existing_test_policy` (default `additive`) lets the agent *extend* an existing test but never
    reduce it: every line the test already has must remain in order, new lines are fine (extra assertions or
    cases), and a line may gain extra list or argument items (for example another curve in a table). Replacing
    or removing a line, changing an expected value, or adding `#[ignore]`, `#[should_panic]`, a skip/xfail or an
    early `return` is refused. `strict` allows no change to an existing test at all.
  * **Damage is repaired, not just refused.** When the agent finishes (or its progress is saved) and an existing
    test was removed or altered beyond what the policy allows, the orchestrator puts that test back exactly as it
    is on the target branch: a removed test returns to its original position, a changed one gets its original
    text, a deleted test file is restored. Everything else the agent did is kept. The agent is told which tests
    were restored and to fix the code instead; its next `finish` then passes the check. This matters for small
    models that rewrite a whole test file and can't reproduce every test.
  * Test functions are compared one by one, ignoring formatting: Rust `#[test]` functions (including
    `mod tests` inside source files), Python `test_*` and Go `TestXxx`. Removing a test, or its `#[test]`
    attribute, counts as a change.
  * The code beside the tests in a test file (tables of expected values, constants, helper functions, fixtures,
    types) is protected and restored the same way, in Rust, Python and Go: a test that is put back without its
    table doesn't compile. Adding rows and new items is fine. With a maintainer's permission for a test in the
    file, a helper may follow the API change too, as long as its values stay.
  * In other languages' test files (`runner.test_file_patterns`), existing lines may not change, but new
    tests may be added.
  * A violation is refused twice with a list of what changed. After that the run fails without pushing
    anything (issue: `agent::failed`). If a pre-existing test really is wrong, the agent has to say so
    and leave it to a human.
* **Prompt-injection hygiene.** Issue text, comments and repo files are framed as untrusted
  data. Operator instructions outrank repository guidance, and repository scripts are never
  auto-registered as tools.
* **Human review.** Output is always a (draft) MR that a human merges.

Limits to be aware of: commands the model runs execute as the same OS user as the agent
process inside the container. A determined model could, in principle, find the token in
process memory. Treat the agent user as you would a junior contributor: least-privilege
project membership, protected branches, and a token you can revoke. If you need hard
isolation, run tasks in a separate sandbox (gVisor, Kata, or a per-task container). The
`ToolContext.run` method is the single place to add that.

## CLI

```
gitlab-agent run                         # the polling loop (container default)
gitlab-agent once                        # one poll, work eligible issues, exit (cron/CI style)
gitlab-agent process <project> <iid> [--dry-run]   # work one issue (developer) or review one MR (reviewer) now;
                                                   # dry-run = no labels/comments/push/approval
gitlab-agent process <project> <mr-iid> --mr       # developer: run a follow-up round on one of its MRs
gitlab-agent process <project> <0|milestone-iid>   # manager: one planning cycle for the project goal or a stage
gitlab-agent check [--skip-llm]          # validate config, dirs, GitLab auth, gateway
gitlab-agent show-tasking --project p --iid n [--labels a,b] [--prompt] [--tasking-dir DIR]
gitlab-agent decisions-eval [--project p] [--limit n]   # score finished MRs with the approval check
gitlab-agent healthcheck                 # used by Docker HEALTHCHECK (heartbeat freshness)
```

Each run's full transcript (messages, tool calls, results) is written as JSONL under
`<state_dir>/runs/<project>/<iid>/` for audit.

## Container notes

* `BASE_IMAGE` is a build argument, so you can point it at an internal registry mirror.
* The agent runs your projects' build and test tools, so add them with
  `--build-arg EXTRA_APT_PACKAGES="nodejs npm golang"`, `--build-arg RUST_TOOLCHAIN=stable`
  (rustup with rustfmt and clippy), or build `FROM gitlab-agent`.
* Put internal or proxy CA certificates (`*.crt`) in `certs/` before building. git, pip,
  python-gitlab and the gateway client all trust them.
* Run with `--init` (`init: true` in compose) so processes started by agent commands are reaped.
* `/var/lib/gitlab-agent` holds workspaces, transcripts and the heartbeat. Mount a volume.

## Development

```bash
pip install -e ".[dev]"
pytest                                   # unit + end-to-end tests (fake GitLab + fake gateway over HTTP)
docker build -t gitlab-agent:test . && python3 scripts/container_e2e.py gitlab-agent:test
```

The end-to-end tests drive the real `python-gitlab` and `openai` clients against HTTP fakes,
with real git pushes into local bare repositories. `scripts/container_e2e.py` runs the built
image in loop mode twice. First the developer completes an assigned issue; then, once that MR's
pipeline is marked green, a reviewer container with its own user and config approves it.

### Layout

```
src/gitlab_agent/
  cli.py            commands
  config.py         YAML + env interpolation + validation
  service.py        polling loop, eligibility, crash recovery, heartbeat
  app.py            wires components for the configured role
  sources.py        developer work sources (follow-ups on its MRs first, then assigned issues)
  followup/         developer follow-up: source (which MRs need work), worker (triage, agent round,
                    push, thread replies), errors (split logs into single errors, track fixes), prompts
  worker.py         one issue: claim → clone → agent → commit → push → MR → labels/comments
  review/           reviewer role: source (ready MRs), worker (review → comments → approve),
                    proof (is a claimed bug real?), diff parser + inline positions, prompts, read-only tools
  manager/          project manager role: goals (goal.md / milestones, markers, state), source (which
                    goals are due, releasing blocked issues), worker (cycle, guarded create_issue,
                    status issue), prompts
  git_ops.py        workspace + push guardrails
  progress.py       unfinished work: save to agent/wip/… on failure, re-apply on the next attempt, crash salvage
  decisions.py      typed checks with probabilities: /v1/systemone + /v1/decisions client, chat fallback, decisions.jsonl
  stacking.py       split a big issue into stacked merge requests (plan, state, part context)
  llm.py            OpenAI-compatible gateway client
  tasking.py        tasking-directory layer resolution
  forge/            Forge interface + GitLab implementation (add others here)
  agent/loop.py     role-agnostic tool-calling loop + developer role (verify-on-finish)
  agent/prompts.py  system/task prompt assembly
  agent/sections.py the sections of an RFC that a task names
  agent/build_files.py  new source files that the build doesn't include
  agent/tools/      built-in tools, script/Python tool loaders
  sdk.py            import surface for operator-written tools
```
