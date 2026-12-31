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


REAL_FETCH = references.fetch_text      # conftest.py switches it off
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


def commit(path) -> None:
    git("add", "-A", cwd=path)
    git("-c", "user.name=t", "-c", "user.email=t@example.com", "commit", "-qm", "x", cwd=path)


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
    assert "repeating the same text (`" in out and "the thing." in out and "too long" not in out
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
    b = book(tmp_path)
    (tmp_path / "old.txt").write_text("\n".join(ROWS))
    assert b.prepare("write_file", {"path": "x", "content": f'P = "{PRIME}"'})[0]     # uncommitted: could be made up
    commit(tmp_path)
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
    service, *_, llm = build([[FETCH], write("{{ref:group2048}}"), DONE])
    (outcome,) = service.run_once()
    assert outcome.status == "mr_opened"
    assert sorted(rfc) == ["https://www.rfc-editor.org/rfc/rfc7919.txt", FETCH[1]["url"]]     # each once, ahead of the run
    task = llm.requests[0]["messages"][1]["content"]
    assert "never type them from memory" in task and "https://www.rfc-editor.org/rfc/rfc9999.txt" in task
    fetched = tool_outputs(llm.requests[1])[-1]
    assert "{{ref:rfc7919-1}}" in fetched and "1024 bits" in fetched and "A.1. group2048" in fetched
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
        REAL_FETCH("https://www.rfc-editor.org/rfc/rfc1.txt", ReferencesSection())
    resolve("8.8.8.8")
    with pytest.raises(ToolError, match="allowlist"):
        references._Redirects(HOSTS).redirect_request(None, None, 302, "", {}, "https://evil.example/x")


def test_fetches_are_limited(tmp_path, rfc):
    b = book(tmp_path, max_fetches=1)
    for _ in range(3):                                    # the same document again costs nothing
        assert "group2048" in b.fetch(SimpleNamespace(), FETCH[1]["url"])
    assert len(rfc) == 1
    with pytest.raises(ToolError, match="limit of 1"):
        b.fetch(SimpleNamespace(), "https://www.rfc-editor.org/rfc/rfc1.txt")


# ----------------------------------------------------------------------------- values by name
def pasted(bits: int, group: int, value: str) -> str:
    """A comment as people paste it from an RFC."""
    return "\n".join([f"{bits}-bit MODP Group", "", f"   This group is assigned id {group}.", "",
                      f"   This prime is: 2^{bits} - 2^{bits - 64} - 1 + 2^64 * {{ [2^{bits - 130} pi] + 240904 }}", "",
                      "   Its hexadecimal value is:", "", *grouped(value), "", "   The generator is: 2."])


A, B = digits("a", 768), digits("b", 1024)
FFDHE = "\n".join(["ffdhe2048", "", "   The hexadecimal representation of p is:", "", *grouped(PRIME), "",
                   "The generator is: g = 2", "", "   The hexadecimal representation of q is:", "", *grouped(INVENTED)])


def concat(name: str, value: str) -> str:
    rows = ",\n".join(f'    "{value[i:i + 48]}"' for i in range(0, len(value), 48))
    return f"pub const {name}: &str = concat!(\n{rows},\n);\n"


def test_pasted_values_are_found_by_name(tmp_path):
    b = book(tmp_path, pasted(3072, 15, A), pasted(4096, 16, B), FFDHE)
    found = {n: getattr(b.find(n), "digits", None) for n in (
        "MODP_15", "modp-16", "MODP_4096_PRIME", "GROUP_16", "FFDHE2048", "Ffdhe2048", "FFDHE_2048_Q",
        "MODP_14", "MODP_64", "MODP_3", "PRIME_4096", "is 2", "p-1", "MODP_16_GENERATOR", "MODP", "")}
    assert [n for n, d in found.items() if d is None] == [
        "MODP_14", "MODP_64", "MODP_3", "PRIME_4096", "is 2", "p-1", "MODP_16_GENERATOR", "MODP", ""]
    assert (found["MODP_15"], found["GROUP_16"], found["FFDHE2048"], found["FFDHE_2048_Q"]) == (A, B, PRIME, INVENTED)
    section = b.task_section("Add the primes MODP_15 and MODP_16")
    assert "`MODP_16`: write `{{ref:issue-2}}`" in section
    assert b.prepare("write_file", {"content": "{{ref:MODP_16}}"})[1]["content"] == B


def test_conflicting_values_are_not_guessed_and_the_official_one_wins(tmp_path):
    b = book(tmp_path, pasted(3072, 15, A), pasted(3072, 15, digits("typo", 768)))
    assert b.find("MODP_15") is None
    b.add_source("rfc", pasted(3072, 15, A), rank=2)
    assert b.find("MODP_15").digits == A
    b.observe("run_command", pasted(4096, 16, B))          # output can echo made-up digits, so it has no say
    assert b.find("MODP_16") is None


def test_wrong_digits_under_a_known_name_are_replaced(tmp_path):
    b = book(tmp_path, pasted(3072, 15, A))
    path = tmp_path / "p.rs"
    path.write_bytes(b"// head\r\n")
    commit(tmp_path)
    text = "// head\r\n" + concat("OTHER", PRIME[:96]) + concat("MODP_15", A[:500] + "FF") + "// tail\n"
    assert b.prepare("write_file", {"path": "p.rs", "content": text})[0] is None and not b.missing
    path.write_bytes(text.encode())
    assert "`MODP_15` in p.rs had wrong digits (502)" in b.correct_files()
    assert path.read_bytes().decode() == text.replace(concat("MODP_15", A[:500] + "FF"), concat("MODP_15", A))
    assert b.correct_files() == ""                          # nothing left to do
    array = "MODP_15 = [" + ", ".join(f"0x{INVENTED[i:i + 2]}" for i in range(0, 256, 2)) + "]"
    assert b.prepare("write_file", {"path": "x", "content": array})[0]      # a layout we don't rewrite: refused


def test_another_groups_committed_digits_are_still_wrong(tmp_path):
    b = book(tmp_path, pasted(3072, 15, A))
    (tmp_path / "p.rs").write_text(concat("MODP_2", INVENTED))
    commit(tmp_path)
    (tmp_path / "p.rs").write_text(concat("MODP_2", INVENTED) + concat("MODP_15", INVENTED))
    assert "Corrected automatically: `MODP_15`" in b.correct_files()
    assert (tmp_path / "p.rs").read_text() == concat("MODP_2", INVENTED) + concat("MODP_15", A)


def test_committed_values_are_reported_not_changed(tmp_path):
    b = book(tmp_path, pasted(3072, 15, A))
    old = concat("MODP_15", INVENTED)
    (tmp_path / "p.rs").write_text(old)
    commit(tmp_path)
    (tmp_path / "p.rs").write_text(old + "// more\n")
    assert "committed with digits that differ" in b.correct_files() and b.correct_files() == ""
    assert (tmp_path / "p.rs").read_text() == old + "// more\n"


def test_committed_values_lost_in_a_rewrite_are_pointed_out(tmp_path):
    b = book(tmp_path, pasted(3072, 15, A))
    (tmp_path / "p.rs").write_text(concat("MODP_15", A) + concat("MODP_16", B))
    commit(tmp_path)
    (tmp_path / "p.rs").write_text(concat("MODP_15", A))
    note = b.correct_files()
    assert "p.rs in the last commit has `MODP_16`" in note and "git restore p.rs" in note
    assert b.correct_files() == ""


def test_nobody_is_asked_for_values_at_hand(build, gitlab, tmp_path):
    gitlab.add_issue(1, 1, "Add the prime MODP_16")
    gitlab.notes[(1, 1)] = [gitlab.note(gitlab.alice, pasted(4096, 16, B))]
    ask = [("request_reference", {"what": "MODP_16 (4096-bit)", "format": "hexadecimal"})]
    give_up = [("give_up", {"reason": "no data", "questions": ["Please provide MODP_16"]})]
    made_up = [("write_file", {"path": "p.rs", "content": concat("MODP_16", B[:700])})]
    service, *_, llm = build([ask, ask, made_up, DONE])
    (outcome,) = service.run_once()
    assert outcome.status == "mr_opened"
    assert "you already have this. `MODP_16`: write `{{ref:issue-1}}`" in tool_outputs(llm.requests[1])[-1]
    assert "Corrected automatically: `MODP_16`" in tool_outputs(llm.requests[3])[-1]
    assert git("show", f"{gitlab.mrs[-1]['source_branch']}:p.rs",
               cwd=gitlab.projects[1]["http_url_to_repo"]).strip() == concat("MODP_16", B).strip()


def test_give_up_and_endless_asking_for_values_at_hand(build, gitlab, tmp_path):
    gitlab.add_issue(1, 1, "Add the prime MODP_16")
    gitlab.notes[(1, 1)] = [gitlab.note(gitlab.alice, pasted(4096, 16, B))]
    ask = [("request_reference", {"what": "MODP_16"})]
    give_up = [("give_up", {"reason": "no data", "questions": ["Please provide MODP_16"]})]
    service, *_, llm = build([give_up, ask, ask, ask, ask, HANDOFF])
    (outcome,) = service.run_once()
    assert "you already have this" in tool_outputs(llm.requests[1])[-1]
    assert outcome.status == "failed" and "already has" in outcome.detail
    assert "Reference data needed" not in gitlab.comments(1, 1)[-1]
