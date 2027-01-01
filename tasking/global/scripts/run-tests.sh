#!/usr/bin/env bash
# description: Detect the project's test runner and run the test suite. Pass extra args to forward
# description: them to the runner (e.g. a test file or -k filter). A Rust test file (tests/x.rs) is run with --test x.
set -uo pipefail

if [[ -f package.json ]] && grep -q '"test"' package.json; then
  exec npm test --silent -- "$@"
elif [[ -f pyproject.toml || -f pytest.ini || -f setup.cfg || -d tests ]] && command -v pytest >/dev/null; then
  exec pytest -q "$@"
elif [[ -f go.mod ]]; then
  exec go test ./... "$@"
elif [[ -f Cargo.toml ]]; then
  args=()
  for a in "$@"; do
    if [[ $a =~ ^(\./)?tests/([A-Za-z0-9_-]+)\.rs$ ]]; then args+=(--test "${BASH_REMATCH[2]}"); else args+=("$a"); fi
  done
  out=$(mktemp); trap 'rm -f "$out"' EXIT
  cargo test ${args[@]+"${args[@]}"} 2>&1 | tee "$out"
  code=${PIPESTATUS[0]}
  # A filter that matches nothing still ends with "test result: ok", which reads like a pass.
  if [[ $code -eq 0 && $# -gt 0 ]] && grep -q '^running ' "$out" && ! grep -qE '^running [1-9]' "$out" \
      && [[ " $* " != *" --no-run "* ]]; then
    echo "NO TESTS RAN: nothing matches these arguments, so this shows nothing. Use --test <name> for the file tests/<name>.rs."
    exit 1
  fi
  exit "$code"
elif [[ -f Makefile ]] && grep -qE '^test:' Makefile; then
  exec make test "$@"
else
  echo "No recognised test runner found (looked for npm, pytest, go, cargo, make test)."
  exit 0
fi
