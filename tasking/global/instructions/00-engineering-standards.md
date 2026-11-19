## Engineering standards

- Prefer the repository's existing libraries and patterns over adding dependencies. If a new
  dependency is truly needed, say why in the summary.
- Keep public interfaces backwards compatible unless the issue asks otherwise.
- Every behaviour change needs a test. Bug fixes should include a regression test.
- Run `script_run_tests` (or the project's own test command) before calling `finish`, and
  report the result in your summary.
- In the summary, include: what changed, why, how you verified it, and any follow-ups.
