# Tasking directory

This is where operators shape what the agent does: prompts, instructions, scripts and
tools. It's mounted read-only into the container at `/tasking` (set by `agent.tasking_dir`).

```
tasking/
  global/                                    every task
  projects/<group>__<project>/               one project ("/" in the path becomes "__")
  labels/<label>/                            issues carrying that label
  projects/<group>__<project>/issues/<iid>/  one specific issue
```

Layers apply from least to most specific: **global → project → labels → issue**.

## What a layer can contain

| Path | Effect |
|---|---|
| `prompt.md` | Appended to the system prompt under "Operator instructions" |
| `instructions/*.md` | Also appended, in filename order (use `00-`, `10-` prefixes) |
| `scripts/*` | Each file becomes a tool named `script_<name>` that the model can call with `args`. Runs in the repo root. Describe it with a `# description:` comment near the top or a sidecar `<file>.yaml` (`description:`, `timeout:`) |
| `tools/*.py` | Python tools written with `@gitlab_agent.sdk.tool` (see `global/tools/example_tools.py`). They run inside the agent process, so only put trusted code here |
| `config.yaml` | Per-layer overrides, listed below |

### `config.yaml` keys

```yaml
model: coding-agent-large   # gateway model alias for tasks matching this layer
temperature: 0.2
max_iterations: 80
disabled_tools: [delete_file, run_command]
env: {NODE_ENV: test}       # extra env for commands/scripts (merged across layers)
setup: ["npm ci"]           # run in the repo before the agent starts (concatenated across layers)
verify: ["npm test"]        # must pass when the agent calls finish (concatenated across layers)
max_verify_attempts: 2      # how many times the agent may fix and retry after verify fails
split: false                # splitting big issues (decisions.split): false / true / a mapping of its settings,
                            # e.g. {deliver: commits, threshold: 0.6}
```

Scalars: the most specific layer wins. `env` merges. `setup`/`verify` concatenate.
Scripts and tools with the same name are replaced by the more specific layer.

## Label directory names

Label names are matched case-insensitively, with characters other than `a-z 0-9 . _ -`
turned into `-`. So the label `type::docs` matches `labels/type-docs/`.

## Repository-provided guidance

If the target repo contains `AGENTS.md` or `.gitlab-agent/instructions.md`, it's included
as "Repository guidance", ranked below operator instructions. Scripts in the repository are
**not** auto-registered as tools, because anyone with push access could change them.

## Preview what applies

```bash
gitlab-agent show-tasking --project example-group/example-project --iid 1 --labels documentation --prompt
```

## `models.yaml`

Rules for choosing a model per step when `model_selection.enabled` is on: see `models.example.yaml` and the
README section "Choosing models automatically". A `model:` or `planner_model:` in a `config.yaml` here still wins
for the projects, labels or items it covers.
