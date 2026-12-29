"""Published values that must be exact: recognised, never typed from memory, fetched safely or asked for."""

from __future__ import annotations

import hashlib
from types import SimpleNamespace

import pytest

from gitlab_agent.agent import references
from gitlab_agent.agent.references import ReferenceBook, check_url, clean_document, literals
from gitlab_agent.agent.repetition import find_repetition
from gitlab_agent.agent.tools import ToolError
from gitlab_agent.config import ReferencesSection

from .fakes import git
from .test_followup import agent_mr
from .test_robustness import HANDOFF, cut, steers, tool_outputs


def digits(seed: str, n: int = 256) -> str:
    out = ""
    while len(out) < n:
        out += hashlib.sha256(f"{seed}{len(out)}".encode()).hexdigest().upper()
    return out[:n]


PRIME, INVENTED = digits("prime"), digits("invented")


def grouped(value: str) -> list[str]:
    words = [value[i:i + 8] for i in range(0, len(value), 8)]
    return ["    " + " ".join(words[i:i + 6]) for i in range(0, len(words), 6)]


ROWS = grouped(PRIME)
RFC = "\n".join(["RFC 9999   Groups   May 2030", "", "A.1.  group2048", "", "   The hexadecimal representation of p is:", "",
                 *ROWS[:2], "", "", "Someone            Standards Track            [Page 19]", "\f",
                 "RFC 9999           Groups for Tests             May 2030", "", "", *ROWS[2:], "",
                 "   The generator is: 2.", ""])
FETCH = ("fetch_reference", {"url": "https://www.rfc-editor.org/rfc/rfc9999.txt"})
DONE = [("finish", {"summary": "done", "commit_message": "feat: prime"})]


def write(value: str, path: str = "primes.py"):
    return [("write_file", {"path": path, "content": f'PRIME = "{value}"\n'})]


@pytest.fixture
def rfc(monkeypatch):
    urls = []
    monkeypatch.setattr(references, "fetch_text", lambda url, cfg: urls.append(check_url(url, cfg.allowed_hosts))
                        or clean_document(RFC))
    return urls


def book(tmp_path, *sources, **cfg) -> ReferenceBook:
    git("init", "-q", ".", cwd=tmp_path)
    return ReferenceBook(ReferencesSection(**cfg), tmp_path, list(sources))


# ----------------------------------------------------------------------------- repetition
def test_repetition_is_found_only_when_the_end_repeats():
    lines = [f'    "{digits(str(i), 48)}",' for i in range(29)]
    assert find_repetition("\n".join(["use x;"] + lines * 8)[:-17])             # exact cycle, cut in the middle
    assert find_repetition("Actually, I'll just do it.\n" * 60)
    assert find_repetition("0" * 5000) == "0"
    varied = [f"Wait, {w}" for w in ("do it now.", "check it.", "start.")]
    assert find_repetition("\n".join(varied[(i * i) % 3] for i in range(200)))  # few lines, changing order
    assert not find_repetition("\n".join(f"let x{i} = {i * 37};" for i in range(500)))
    assert not find_repetition("\n".join(lines * 8) + "\n" + "\n".join(f"line {i}" for i in range(900)))
    assert not find_repetition("") and not find_repetition("short\nshort\nshort\nshort\n")


def test_looping_calls_are_named_as_loops_and_stop_the_run(build, gitlab, tmp_path):
    gitlab.add_issue(1, 1, "Add notes")
    loop = cut(("write_file", {"content": "# notes\n" + "Do the thing.\n" * 900}))
    service, *_, llm = build([loop, loop, loop, HANDOFF])
    (outcome,) = service.run_once()
    out = tool_outputs(llm.requests[1])[-1]
    assert "repeating the same text (`Do the thing.`)" in out and "too long" not in out
    assert outcome.status == "failed" and "repeating the same text" in outcome.detail
    assert len(llm.requests) == 4


def test_looping_text_is_steered_trimmed_and_stopped(build, gitlab, tmp_path):
    gitlab.add_issue(1, 1, "Add notes")
    loop = {"content": "Wait, I'll just do it.\n" * 900, "finish_reason": "length"}
    service, *_, llm = build([loop, loop, loop, HANDOFF])
    (outcome,) = service.run_once()
    assert outcome.status == "failed" and "repeating the same text" in outcome.detail
    assert steers(llm, "got stuck repeating") == 3
    assert all(len(m["content"]) <= 1000 for m in llm.requests[-1]["messages"] if m["role"] == "assistant")


# ----------------------------------------------------------------------------- recognising values
def test_literals_join_split_values_and_skip_ordinary_text():
    rust = "const P: &str = concat!(\n" + ",\n".join(f'    "{PRIME[i:i + 48]}"' for i in range(0, 256, 48)) + "\n);"
    assert [v.digits for v in literals(rust, 160)] == [PRIME]
    assert [v.digits for v in literals(clean_document(RFC), 160)] == [PRIME]            # across a page break
    table = "[" + ", ".join(f"0x{PRIME[i:i + 2]}" for i in range(0, 256, 2)) + "]"
    assert [v.digits for v in literals(table, 160)] == [PRIME]
    assert not literals("A decade of added facade cafes, bedded. " * 50, 160)
    assert not literals(", ".join(str(20260000 + i * i) for i in range(90)), 160)       # plain decimal numbers


def test_guard_accepts_sourced_values_and_filler(tmp_path):
    (tmp_path / "old.txt").write_text("\n".join(ROWS))
    b = book(tmp_path)
    def problem(text, tool="write_file", key="content"):
        return b.prepare(tool, {"path": "x", key: text})[0]
    assert problem(f'P = "{PRIME}"') is None                                            # in the repository
    assert "`P` (256 digits" in problem(f'P = "{INVENTED}"')
    assert problem(f"echo {INVENTED} > p", "run_command", "command")
    assert problem("0" * 400) is None and problem(", ".join(f"0x{i:02x}" for i in range(200))) is None
    hashes = [digits(str(i), 64) for i in range(4)]
    assert problem("\n".join(f'"{h}",' for h in hashes))
    b.observe("run_command", "\n".join(f"{h}  file{i}" for i, h in enumerate(reversed(hashes))))
    assert problem("\n".join(f'"{h}",' for h in hashes)) is None                        # same hashes, other order
    b.observe("read_file", INVENTED)                                                    # not a source by itself
    assert problem(f'P = "{INVENTED}"')


def test_guard_sees_values_built_up_in_small_edits(tmp_path):
    b = book(tmp_path)
    (tmp_path / "p.py").write_text(f'P = ("{INVENTED[:120]}"\n)\n')
    problem, _ = b.prepare("edit_file", {"path": "p.py", "old_string": "\n)", "new_string": f'\n"{INVENTED[120:240]}"\n)'})
    assert problem and "240 digits" in problem


def test_guard_points_at_the_wrong_digit(tmp_path):
    b = book(tmp_path, f"The prime is {PRIME}")
    wrong = PRIME[:99] + ("0" if PRIME[99] != "0" else "1") + PRIME[100:]
    assert "differs from `{{ref:issue-1}}` from digit 100 on" in b.prepare("write_file", {"content": wrong})[0]


# ----------------------------------------------------------------------------- whole runs
def test_task_points_at_the_source_and_fetched_value_is_written_exactly(build, gitlab, tmp_path, rfc):
    gitlab.add_issue(1, 1, "Add the FFDHE group from RFC 9999", "Use the published prime.")
    service, *_, llm = build([[FETCH], write("{{ref:rfc9999-1}}"), DONE])
    (outcome,) = service.run_once()
    assert outcome.status == "mr_opened" and rfc == [FETCH[1]["url"]]
    task = llm.requests[0]["messages"][1]["content"]
    assert "never type them from memory" in task and "https://www.rfc-editor.org/rfc/rfc9999.txt" in task
    fetched = tool_outputs(llm.requests[1])[-1]
    assert "{{ref:rfc9999-1}}" in fetched and "1024 bits" in fetched and "A.1. group2048" in fetched
    assert PRIME in git("show", f"{gitlab.mrs[-1]['source_branch']}:primes.py",
                        cwd=gitlab.projects[1]["http_url_to_repo"])


def test_unrelated_task_gets_no_reference_section(build, gitlab, tmp_path):
    gitlab.add_issue(1, 1, "Fix the typo in the primer")
    service, *_, llm = build([DONE])
    service.run_once()
    assert "This task mentions data" not in llm.requests[0]["messages"][1]["content"]


def test_made_up_value_is_refused_and_after_three_tries_people_are_asked(build, gitlab, tmp_path):
    gitlab.add_issue(1, 1, "Add the prime")
    service, *_, llm = build([write(INVENTED), write(digits("b")), write(digits("c"))])
    (outcome,) = service.run_once()
    assert outcome.status == "needs_info" and len(llm.requests) == 3
    assert "typed from memory" in tool_outputs(llm.requests[1])[-1]
    comment = gitlab.comments(1, 1)[-1]
    assert "Reference data needed" in comment and "Please provide: PRIME" in comment
    assert "agent::needs-info" in gitlab.issues[(1, 1)]["labels"] and not gitlab.mrs


def test_looping_on_a_value_asks_people_for_it(build, gitlab, tmp_path):
    gitlab.add_issue(1, 1, "Add the prime")
    rows = "\n".join(f'    "{digits(str(i), 48)}",' for i in range(29))
    loop = cut(("write_file", {"content": "pub const MODP_15: &str = concat!(\n" + "\n".join([rows] * 8)}))
    service, *_, llm = build([loop] * 3)
    (outcome,) = service.run_once()
    assert outcome.status == "needs_info" and "Please provide: MODP_15" in gitlab.comments(1, 1)[-1]
    assert "from memory" in tool_outputs(llm.requests[1])[-1]


def test_request_reference_tries_the_source_first_then_asks_and_uses_the_answer(build, gitlab, tmp_path, rfc):
    gitlab.add_issue(1, 1, "Add the prime")
    ask = [("request_reference", {"what": "the group2048 prime of RFC 9999", "format": "hex"})]
    service, *_, llm = build([ask, ask, write("{{ref:issue-1}}"), DONE])
    (outcome,) = service.run_once()
    assert outcome.status == "needs_info" and "Not sent yet" in tool_outputs(llm.requests[1])[-1]
    assert "the group2048 prime of RFC 9999 (format: hex)" in gitlab.comments(1, 1)[-1]
    issue = gitlab.issues[(1, 1)]                          # a person answers in a comment and removes the label
    issue["labels"].remove("agent::needs-info")
    gitlab.notes[(1, 1)].append(gitlab.note(gitlab.alice, "Here it is:\n\n" + "\n".join(ROWS)))
    (outcome,) = service.run_once()
    assert outcome.status == "mr_opened"
    assert PRIME in git("show", f"{gitlab.mrs[-1]['source_branch']}:primes.py",
                        cwd=gitlab.projects[1]["http_url_to_repo"])


def test_follow_up_asks_on_the_merge_request(build, gitlab, tmp_path):
    mr = agent_mr(gitlab, tmp_path)
    service, *_ = build([[("request_reference", {"what": "the expected prime"})]])   # not challenged like give_up
    (outcome,) = service.run_once()
    assert outcome.status == "gave_up" and "Please provide: the expected prime" in mr["notes"][-1]["body"]


def test_reference_handling_can_be_disabled(build, gitlab, tmp_path):
    gitlab.add_issue(1, 1, "Add the prime")
    service, *_, llm = build([write(INVENTED), DONE], references__enabled=False)
    (outcome,) = service.run_once()
    assert outcome.status == "mr_opened"
    assert not {"fetch_reference", "request_reference"} & {t["function"]["name"] for t in llm.requests[0]["tools"]}


# ----------------------------------------------------------------------------- safe fetching
HOSTS = ["www.rfc-editor.org"]


@pytest.mark.parametrize("url", [
    "http://www.rfc-editor.org/rfc/rfc1.txt", "https://evil.example/rfc1.txt", "https://www.rfc-editor.org.evil.example/",
    "https://user:pw@www.rfc-editor.org/", "https://www.rfc-editor.org:8443/", "https://www.rfc-editor.org/?d=secret",
    "https://www.rfc-editor.org/" + "a" * 300, "file:///etc/passwd", "https://169.254.169.254/latest", "",
])
def test_only_plain_https_to_allowed_hosts(url):
    with pytest.raises(ToolError):
        check_url(url, HOSTS)


def test_private_addresses_and_foreign_redirects_are_refused(monkeypatch):
    def resolve(address):
        monkeypatch.setattr(references.socket, "getaddrinfo", lambda *a, **k: [(2, 1, 6, "", (address, 443))])
    resolve("10.0.0.5")
    with pytest.raises(ToolError, match="public address"):
        references.fetch_text("https://www.rfc-editor.org/rfc/rfc1.txt", ReferencesSection())
    resolve("8.8.8.8")
    with pytest.raises(ToolError, match="allowlist"):
        references._Redirects(HOSTS).redirect_request(None, None, 302, "", {}, "https://evil.example/x")


def test_fetches_are_limited(tmp_path, rfc):
    b = book(tmp_path, max_fetches=1)
    b.fetch(SimpleNamespace(), FETCH[1]["url"])
    with pytest.raises(ToolError, match="limit of 1"):
        b.fetch(SimpleNamespace(), FETCH[1]["url"])
