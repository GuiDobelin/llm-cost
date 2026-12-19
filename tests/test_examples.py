import json
import runpy
from pathlib import Path

import pytest

EXAMPLES = Path(__file__).parent.parent / "examples"


@pytest.fixture
def budget_script():
    return runpy.run_path(str(EXAMPLES / "budget_batch_job.py"))


def test_budget_example_runs_on_sample_prompts(budget_script, capsys):
    budget_script["main"]([str(EXAMPLES / "prompts.jsonl")])
    out = capsys.readouterr().out
    assert out.startswith("4 requests, ~173 input / 720 output tokens")
    # The README shows this exact output; keep the two in sync.
    readme = (EXAMPLES.parent / "README.md").read_text(encoding="utf-8")
    assert f"$ python examples/budget_batch_job.py examples/prompts.jsonl\n{out}```" in readme


def test_budget_batch_is_half_of_on_demand(budget_script):
    requests = [(1000, 200), (5000, 0)]
    on_demand = budget_script["budget"](requests, "claude-sonnet-5-5", False)
    assert budget_script["budget"](requests, "claude-sonnet-5-5", True) == on_demand / 2


@pytest.mark.parametrize(
    "line",
    [
        json.dumps({"text": "hi"}),
        json.dumps({"prompt": "hi", "max_output_tokens": "10"}),
        '{"prompt": "hi",}',
    ],
)
def test_budget_example_reports_bad_lines(budget_script, tmp_path, line):
    path = tmp_path / "p.jsonl"
    path.write_text(json.dumps({"prompt": "ok"}) + "\n\n" + line + "\n")
    with pytest.raises(ValueError, match=r"p\.jsonl:3:"):
        budget_script["load_requests"](path, 100)


def test_budget_example_keeps_unicode_line_separators_inside_prompts(budget_script, tmp_path):
    path = tmp_path / "p.jsonl"
    record = {"prompt": "first\u2028second\u0085third"}
    path.write_text(json.dumps(record, ensure_ascii=False) + "\r\n", encoding="utf-8")
    assert budget_script["load_requests"](path, 7) == [(5, 7)]


@pytest.mark.parametrize(
    ("argv", "message"),
    [
        (["-m", "claude-opus-55"], "did you mean: claude-opus-5-5"),
        (["-o", "-5"], "must not be negative"),
    ],
)
def test_budget_example_cli_errors(budget_script, capsys, argv, message):
    with pytest.raises(SystemExit) as exc:
        budget_script["main"]([str(EXAMPLES / "prompts.jsonl"), *argv])
    assert exc.value.code != 0
    assert message in capsys.readouterr().err
