#!/usr/bin/env bash
# description: Detect the project's test runner and run the test suite. Pass extra args to forward
# description: them to the runner (e.g. a test file or -k filter).
set -uo pipefail

if [[ -f package.json ]] && grep -q '"test"' package.json; then
  exec npm test --silent -- "$@"
elif [[ -f pyproject.toml || -f pytest.ini || -f setup.cfg || -d tests ]] && command -v pytest >/dev/null; then
  exec pytest -q "$@"
elif [[ -f go.mod ]]; then
  exec go test ./... "$@"
elif [[ -f Cargo.toml ]]; then
  exec cargo test "$@"
elif [[ -f Makefile ]] && grep -qE '^test:' Makefile; then
  exec make test "$@"
else
  echo "No recognised test runner found (looked for npm, pytest, go, cargo, make test)."
  exit 0
fi
