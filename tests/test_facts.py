from pathlib import Path

from docket.agent_eval import AgentRunFile
from docket.facts import agent_facts, extractor_facts, golden_facts, share
from docket.golden import parse_golden
from docket.metrics import score, wilson
from docket.runs import RunRecord, results_of

ROOT = Path(__file__).parent.parent
CASES = parse_golden((ROOT / "golden" / "cases.jsonl").read_text(encoding="utf-8"))


def test_a_share_says_the_count_the_rate_and_its_interval() -> None:
    assert share(wilson(15, 19)) == "15/19 (79%, 57%-91%)"


def test_the_facts_are_what_the_versioned_run_says() -> None:
    run = RunRecord.model_validate_json((ROOT / "evals" / "baseline.json").read_text())

    facts = {fact.name: fact for fact in extractor_facts(run, CASES, "evals/baseline.json")}

    exact = score(results_of(run, CASES)).exact
    assert facts["read exactly (text)"].value == share(exact)
    assert facts["read exactly (text)"].model == run.config.text_model
    assert facts["read exactly (text)"].measured == run.started_at.date()


def test_a_run_that_metered_its_calls_also_gives_its_tokens() -> None:
    full = RunRecord.model_validate_json((ROOT / "evals" / "baseline-full.json").read_text())
    text = RunRecord.model_validate_json((ROOT / "evals" / "baseline.json").read_text())

    assert any("tokens" in fact.name for fact in extractor_facts(full, CASES, "full"))
    assert not any("tokens" in fact.name for fact in extractor_facts(text, CASES, "text"))


def test_the_golden_dataset_and_the_agent_have_their_facts() -> None:
    agent = AgentRunFile.model_validate_json((ROOT / "evals" / "agent-baseline.json").read_text())

    assert golden_facts(CASES, "golden")[0].value.startswith(f"{len(CASES)} cases")
    assert agent_facts(agent, "agent")[0].value.endswith(f"of {len(agent.results)}")
