"""Two models for the developer: a planning model writes the plan, the execution model does the work."""

from __future__ import annotations

from .test_followup import agent_mr, fix_and_finish

PLAN = "1. Create `greet.py` with `greet(name)` returning `Hello, <name>!`.\n2. Add a test in tests/test_greet.py."
PLANNER = [[("list_files", {"path": "."})], [("submit_plan", {"plan": PLAN})]]
EXECUTE = [[("write_file", {"path": "greet.py", "content": "def greet(n):\n    return f'Hello, {n}!'\n"})],
           [("finish", {"summary": "Added greet().", "commit_message": "feat: greet"})]]


def tool_names(request) -> list[str]:
    return [t["function"]["name"] for t in request["tools"]]


def test_planning_model_plans_and_execution_model_follows(build, gitlab):
    gitlab.add_issue(1, 1, "Add greet()", "greet(name) should return a greeting.")
    service, _, _, cfg, llm = build(PLANNER + EXECUTE, planning__model="planner-xl")
    (o,) = service.run_once()
    assert o.status == "mr_opened"
    planner, _, executor, _ = llm.requests
    assert planner["model"] == "planner-xl" and executor["model"] == cfg.llm.model
    assert "planning model" in planner["messages"][0]["content"]
    assert set(tool_names(planner)) >= {"read_file", "list_files", "submit_plan"}
    assert not {"write_file", "edit_file", "run_command", "finish"} & set(tool_names(planner))   # read-only
    task = executor["messages"][1]["content"]
    assert "## Plan from the planning model" in task and "greet(name)" in task
    footer = gitlab.comments(1, 1)[-1]
    assert "planned by model `planner-xl` (2 iterations)" in footer and f"executed by model `{cfg.llm.model}`" in footer


def test_failed_planning_does_not_fail_the_issue(build, gitlab):
    gitlab.add_issue(1, 1, "Add greet()")
    no_plan = ["I would start by looking around."] * 3                  # the planner never submits a plan
    service, _, _, _, llm = build(no_plan + EXECUTE, planning__model="planner-xl")
    (o,) = service.run_once()
    assert o.status == "mr_opened"
    assert "## Plan from the planning model" not in llm.requests[-1]["messages"][1]["content"]
    assert "planned by" not in gitlab.comments(1, 1)[-1]


def test_planner_model_can_be_set_per_project(build, gitlab, tmp_path):
    layer = tmp_path / "tasking" / "projects" / "group__demo"
    layer.mkdir(parents=True)
    (layer / "config.yaml").write_text("planner_model: project-planner\n")
    gitlab.add_issue(1, 1, "Add greet()")
    service, _, _, _, llm = build(PLANNER + EXECUTE)                      # no global planning.model
    service.run_once()
    assert llm.requests[0]["model"] == "project-planner"


def test_follow_up_rounds_are_planned_too(build, gitlab, tmp_path):
    mr = agent_mr(gitlab, tmp_path)
    gitlab.add_thread(mr, gitlab.alice, "add() subtracts.")
    service, _, _, cfg, llm = build([[("submit_plan", {"plan": "Change `a - b` to `a + b` in calc.py; run tests."})]]
                                    + fix_and_finish(), planning__model="planner-xl")
    (o,) = service.run_once()
    assert o.status == "fixed"
    assert llm.requests[0]["model"] == "planner-xl"
    assert "## Plan from the planning model" in llm.requests[1]["messages"][1]["content"]
    assert "planned by model `planner-xl`" in mr["notes"][-1]["body"]


def test_follow_up_planning_can_be_turned_off(build, gitlab, tmp_path):
    mr = agent_mr(gitlab, tmp_path)
    gitlab.add_thread(mr, gitlab.alice, "add() subtracts.")
    service, _, _, cfg, llm = build(fix_and_finish(), planning__model="planner-xl", planning__for_followups=False)
    assert service.run_once()[0].status == "fixed"
    assert all(r["model"] != "planner-xl" for r in llm.requests)
