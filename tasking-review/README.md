# Reviewer tasking directory

Mounted at `/tasking` for the reviewer deployment. It has the same layout as `../tasking`;
only the per-item directory is different:

```
tasking-review/
  global/                                            every review
  projects/<group>__<project>/                       one project
  labels/<label>/                                    MRs with that label
  projects/<group>__<project>/merge_requests/<iid>/  one specific merge request
```

Use `prompt.md` and `instructions/*.md` for review checklists and team conventions. Use
`tools/*.py` / `scripts/*` for read-only helpers, for example a tool that looks up an
architecture decision record. `config.yaml` supports `model`, `temperature`,
`max_iterations`, `max_comments`, `disabled_tools` and `env`.

Preview what a merge request would get:

```bash
gitlab-agent -c config/reviewer.yaml show-tasking --tasking-dir tasking-review \
  --project group/project --iid 42 --labels backend --prompt
```
