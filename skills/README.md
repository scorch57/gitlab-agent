# Skills

Put a skill here as a folder with a `SKILL.md`. Both agents read this folder (mounted at `/skills`); a
`skills/` folder inside any tasking layer adds or overrides skills for that project or label.

```
skills/
  markitdown/
    SKILL.md          # front matter (name, description, applies_to, keywords, roles) + instructions
    reference.md      # optional extra files the agent can read with use_skill(name, file=...)
```

`SKILL.md` front matter:

| Key | Meaning |
|---|---|
| `name` | Lowercase name (defaults to the folder name) |
| `description` | One line saying what the skill is for. **Required**: the model uses it to decide when to use the skill |
| `applies_to` | Optional file patterns (`*.pdf`, `docs/*.docx`). A matching file in the task applies the skill automatically |
| `keywords` | Optional words; if the task text mentions one, the skill is applied automatically |
| `roles` | Optional `[developer]`, `[reviewer]` or both (default both) |

The body is the instructions, in Markdown. Skills carry the operator's authority, like tasking files, so only
add skills you trust.
