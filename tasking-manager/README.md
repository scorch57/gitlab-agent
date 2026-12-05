# Project manager tasking directory

Mounted at `/tasking` for the project manager deployment (`config/manager.yaml`). Same layout as
`../tasking`, plus one file per managed project:

```
global/prompt.md                              # instructions for every project (optional)
projects/<group__project>/goal.md             # the project's end goal (or keep goal.md in the repository)
projects/<group__project>/prompt.md           # project-specific instructions (optional)
projects/<group__project>/config.yaml         # e.g. `model: pm-large` (optional)
projects/<group__project>/goals/<iid>/        # per-goal layer: 0 = project goal, otherwise a milestone iid
```

A milestone with a description is a *stage goal*: while active milestones with descriptions exist,
those are planned one by one (issues go into the milestone) and `goal.md` is context only.

Write the goal as the outcome plus acceptance criteria. The manager checks the code against those
criteria before it calls a goal reached.
