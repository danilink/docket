"""The eval runner: run the golden dataset, keep the run, compare it with a baseline (lesson 5.3).

Usage: uv run python scripts/eval.py run --kinds text --name repairs-1
       uv run python scripts/eval.py baseline evals/runs/<run>.json
       uv run python scripts/eval.py compare evals/baseline.json evals/runs/<run>.json
       uv run python scripts/eval.py noise evals/runs/<run>.json evals/runs/<run>.json ...
       uv run python scripts/eval.py gate evals/baseline.json evals/runs/<run>.json
       uv run python scripts/eval.py replay models/<adapter>/golden-readings.jsonl --model <label>
       uv run python scripts/eval.py check     # the quick subset and the gate: the git hook
       uv run python scripts/eval.py costs evals/runs/<run>.json

Runs go to evals/runs/ (ignored by git); the baseline, evals/baseline.json, and the noise
measured for it, evals/noise.json, are versioned. `gate` exits with 1 if the change must stop.
"""

import argparse
import asyncio
import shutil
import subprocess
import sys
import time
from contextlib import AsyncExitStack
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path

import httpx2
import psycopg
from scorecard import report

import docket.llm as llm
from docket.adoption import adoption_problems
from docket.catalog import parse_catalog
from docket.catalog_store import CatalogStore
from docket.cost import PRICES, cost
from docket.evals import run_case
from docket.extraction import Extractor
from docket.golden import GoldenCase, digest, parse_golden
from docket.intake import AS_ADOPTED, ImageOptions
from docket.llm import FinetunedExtractor, LlmToolExtractor, create_client
from docket.matching import CatalogMatcher
from docket.metering import Meter
from docket.metrics import CaseResult, most_expensive, score, spend_by_decision, spend_of
from docket.ollama import OllamaEmbedder, reachable
from docket.regressions import (
    NoiseRecord,
    SeenRecord,
    gate,
    noise_problems,
    quick_subset,
    restrict,
    seen_right,
    unstable_cases,
)
from docket.replay import ReplayedExtractor, parse_recorded
from docket.runs import (
    RunConfig,
    RunRecord,
    compare,
    incompatibilities,
    results_of,
    text_digest,
    to_records,
    warnings,
)
from docket.settings import Settings
from docket.training_data import FINETUNED_PROMPT

ROOT = Path(__file__).parent.parent
GOLDEN = ROOT / "golden"
RUNS = ROOT / "evals" / "runs"
BASELINE = ROOT / "evals" / "baseline.json"
NOISE = ROOT / "evals" / "noise.json"
SEEN = ROOT / "evals" / "seen.json"


def git(*arguments: str) -> str:
    return subprocess.run(
        ["git", *arguments], cwd=ROOT, capture_output=True, text=True, check=True
    ).stdout.strip()


def load_cases() -> tuple[GoldenCase, ...]:
    return parse_golden((GOLDEN / "cases.jsonl").read_text(encoding="utf-8"))


def load_run(path: Path) -> RunRecord:
    return RunRecord.model_validate_json(path.read_text(encoding="utf-8"))


async def run(
    kinds: list[str],
    repairs: int,
    name: str,
    quick: bool = False,
    images: ImageOptions = AS_ADOPTED,
    match: bool = False,
    finetuned: bool = False,
) -> Path:
    async with AsyncExitStack() as stack:
        matcher = await open_matcher(stack) if match else None
        return await run_with(kinds, repairs, name, quick, images, matcher, finetuned)


async def open_matcher(stack: AsyncExitStack) -> CatalogMatcher:
    """The catalog matcher of lesson 7.6, with its own Ollama client and Postgres connection,
    both open until the run ends. Its embedding calls are not metered: they are not calls to
    the Messages API, and the budget of calls does not cover them."""
    settings = Settings()
    client = await stack.enter_async_context(
        httpx2.AsyncClient(base_url=settings.model_url, timeout=300)
    )
    connection = await stack.enter_async_context(
        await psycopg.AsyncConnection.connect(settings.database_url, autocommit=True)
    )
    items = parse_catalog((ROOT / "catalog" / "items.jsonl").read_text(encoding="utf-8"))
    return CatalogMatcher(
        OllamaEmbedder(client, settings.embedding_model),
        CatalogStore(connection),
        frozenset(item.sku for item in items),
        settings.embedding_model,
    )


async def run_with(
    kinds: list[str],
    repairs: int,
    name: str,
    quick: bool,
    images: ImageOptions,
    matcher: CatalogMatcher | None,
    finetuned: bool = False,
) -> Path:
    """A run of the golden dataset. With `finetuned`, the text model is the fine-tuned one
    (lesson 10.6), asked with its own short prompt and never asked to repair."""
    settings = Settings()
    meter = Meter()
    client = create_client(
        settings.model_url,
        settings.model_key.get_secret_value(),
        timeout=300,
        retries=0,
        http_client=meter.client(),
    )
    tool_reader = LlmToolExtractor(client, settings.model)
    reader: Extractor = FinetunedExtractor(client, settings.model) if finetuned else tool_reader
    repairer = None if finetuned else tool_reader
    viewer = LlmToolExtractor(client, settings.vision_model)
    prompts = (
        {"finetuned": text_digest(FINETUNED_PROMPT)}
        if finetuned
        else {
            "extraction": text_digest(llm.EXTRACTION_PROMPT),
            "tool": text_digest(llm.TOOL_EXTRACTION_PROMPT),
        }
    )
    config = RunConfig(
        text_model=settings.model,
        vision_model=settings.vision_model,
        prompts=prompts,
        commit=git("rev-parse", "--short", "HEAD"),
        dirty=bool(git("status", "--porcelain", "--untracked-files=no")),
        dataset=digest(GOLDEN / "MANIFEST")[:12],
        kinds=tuple(kinds),
        repairs=repairs,
        subset="quick" if quick else "all",
        enlarge=images.enlarge,
        second_reading=images.second_reading,
        max_width=images.max_width,
        escalate=images.escalate,
        max_calls=settings.max_calls,
        match=matcher is not None,
    )
    started = datetime.now(UTC)
    results: list[CaseResult] = []
    cases = [case for case in load_cases() if case.kind in kinds]
    for case in quick_subset(cases) if quick else cases:
        meter.take()
        result = await run_case(
            case,
            GOLDEN,
            reader,
            viewer,
            timeout=300,
            repairer=repairer,
            repairs=repairs,
            images=images,
            max_calls=settings.max_calls,
            matcher=matcher,
        )
        result = replace(result, spend=meter.take())
        results.append(result)
        print(f"{case.id:>36}: {result.decision}", flush=True)
    record = RunRecord(
        run_id=f"{started:%Y%m%d-%H%M%S}-{name}",
        started_at=started,
        config=config,
        cases=to_records(results),
    )
    RUNS.mkdir(parents=True, exist_ok=True)
    path = RUNS / f"{record.run_id}.json"
    path.write_text(record.model_dump_json(indent=1), encoding="utf-8")
    print(f"\nsaved {path.relative_to(ROOT)}\n")
    report(score(results))
    return path


def show_comparison(baseline_path: Path, candidate_path: Path) -> None:
    cases = load_cases()
    baseline, candidate = load_run(baseline_path), load_run(candidate_path)
    print(f"baseline  {baseline.run_id}\ncandidate {candidate.run_id}\n")
    problems = incompatibilities(baseline.config, candidate.config)
    if problems:
        raise SystemExit("cannot compare: " + "; ".join(problems))
    for warning in warnings(baseline.config, candidate.config):
        print(f"warning: {warning}")
    before, after = baseline.config.model_dump(), candidate.config.model_dump()
    changed = [key for key in before if before[key] != after[key]]
    for key in changed:
        print(f"config {key}: {before[key]} -> {after[key]}")
    if not changed:
        print("config: the same")
    old = results_of(baseline, cases)
    new = results_of(candidate, cases)
    old_card, new_card = score(old), score(new)
    print()
    for name in ("silent_errors", "exact", "reference", "line_recall", "reviewed", "refused"):
        a, b = getattr(old_card, name), getattr(new_card, name)
        print(f"{name:>14}: {a.hits}/{a.total} -> {b.hits}/{b.total}")
    print(
        f"{'seconds':>14}: {old_card.seconds_per_document:.1f} -> "
        f"{new_card.seconds_per_document:.1f}"
    )
    comparison = compare(old, new)
    print()
    print("fixed: ", ", ".join(comparison.fixed) or "-")
    print("broken:", ", ".join(comparison.broken) or "-")
    for case_id, was, now in comparison.decisions:
        print(f"decision {case_id}: {was} -> {now}")
    if comparison.missing:
        print("not run by the candidate:", ", ".join(comparison.missing))


def measure_noise(paths: list[Path]) -> None:
    runs = [load_run(path) for path in paths]
    configs = {run.config.model_dump_json() for run in runs}
    if len(configs) > 1:
        raise SystemExit("noise is measured with runs of the same configuration")
    cases = load_cases()
    unstable = unstable_cases([results_of(run, cases) for run in runs])
    record = NoiseRecord(
        dataset=runs[0].config.dataset,
        runs=tuple(run.run_id for run in runs),
        unstable=unstable,
    )
    NOISE.write_text(record.model_dump_json(indent=1), encoding="utf-8")
    print(f"{len(runs)} runs of the same configuration; unstable: {', '.join(unstable) or '-'}")
    print(f"saved {NOISE.relative_to(ROOT)}")


def check_gate(baseline_path: Path, candidate_path: Path) -> None:
    cases = load_cases()
    baseline, candidate = load_run(baseline_path), load_run(candidate_path)
    problems = incompatibilities(baseline.config, candidate.config)
    if problems:
        raise SystemExit("cannot compare: " + "; ".join(problems))
    noise = NoiseRecord.model_validate_json(NOISE.read_text(encoding="utf-8"))
    problems = noise_problems(noise, baseline.config.dataset)
    if problems:
        raise SystemExit("cannot decide: " + "; ".join(problems))
    for warning in warnings(baseline.config, candidate.config):
        print(f"warning: {warning}")
    before = results_of(baseline, cases)
    if candidate.config.subset == "quick" or set(candidate.config.kinds) < set(
        baseline.config.kinds
    ):
        before = restrict(before, {record.case_id for record in candidate.cases})
    after = results_of(candidate, cases)
    verdict = gate(before, after, set(noise.unstable))
    for stop in verdict.stops:
        print(f"stop: {stop}")
    for note in verdict.notes:
        print(f"note: {note}")
    if SEEN.exists():
        seen = SeenRecord.model_validate_json(SEEN.read_text(encoding="utf-8"))
        right = seen_right(after, set(seen.cases))
        if right:
            print(f"note: right, but looked at to decide the training: {', '.join(right)}")
    print("PASS" if verdict.passes else "STOP")
    if not verdict.passes:
        sys.exit(1)


async def model_answers(url: str) -> bool:
    async with httpx2.AsyncClient(base_url=url, timeout=5) as client:
        return await reachable(client)


def show_costs(path: Path) -> None:
    """What a delivery note costs on each path: calls, tokens and seconds, and what those tokens
    would cost at the prices of the table, as a rough idea: they are counted by the local model."""
    cases = load_cases()
    kinds = {case.id: case.kind for case in cases}
    results = results_of(load_run(path), cases)
    groups: dict[str, list[CaseResult]] = {}
    for result in results:
        groups.setdefault(kinds[result.case_id], []).append(result)
    priced = {name: pricing for name, pricing in PRICES.items() if pricing.input > 0}
    print(
        f"{'kind':>12} {'docs':>5} {'calls':>6} {'in':>7} {'out':>5} {'seconds':>8}  "
        + "  ".join(f"{name.removeprefix('claude-'):>10}" for name in priced)
    )
    for kind, group in [*groups.items(), ("all", results)]:
        count = len(group)
        spent = spend_of(group)
        seconds = sum(result.seconds for result in group) / count
        dollars = [cost(spent.usage, pricing) / count * 1000 for pricing in priced.values()]
        print(
            f"{kind:>12} {count:>5} {spent.calls / count:>6.1f} {spent.usage.input / count:>7.0f} "
            f"{spent.usage.output / count:>5.0f} {seconds:>8.1f}  "
            + "  ".join(f"{amount:>10.2f}" for amount in dollars)
        )
    print("\nper document; the last columns, dollars per 1000 documents at the table's prices\n")
    for kind, group in groups.items():
        heaviest = most_expensive(group)
        if heaviest is not None:
            spent = heaviest.spend
            print(
                f"{kind:>12}: most expensive {heaviest.case_id}, {spent.calls} calls, "
                f"{spent.usage.input + spent.usage.output} tokens"
            )
    print()
    whole = spend_of(results)
    tokens = whole.usage.input + whole.usage.output
    for decision, spent in spend_by_decision(results).items():
        share = (spent.usage.input + spent.usage.output) / tokens if tokens else 0.0
        print(f"{decision:>12}: {share:4.0%} of the tokens, {spent.calls} calls")


def check() -> None:
    """The git hook: the quick subset of the baseline's kinds, then the gate against it."""
    url = Settings().model_url
    if not asyncio.run(model_answers(url)):
        raise SystemExit(
            f"cannot reach the model at {url}: start it, or skip the evals once with "
            "SKIP=evals git commit ..."
        )
    baseline = load_run(BASELINE)
    started = time.monotonic()
    path = asyncio.run(
        run(list(baseline.config.kinds), baseline.config.repairs, "check", quick=True)
    )
    print(f"{time.monotonic() - started:.0f} s\n")
    check_gate(BASELINE, path)


async def replay(readings_path: Path, model: str, name: str) -> Path:
    """A run of the text cases with readings recorded elsewhere (lesson 10.4): the fine-tuned
    model's, from its container. Everything after the reading runs as in a normal run, without
    repairs: a recorded reading cannot be asked again."""
    settings = Settings()
    recorded = parse_recorded(readings_path.read_text(encoding="utf-8"))
    reader = ReplayedExtractor({item.text: item.reading for item in recorded})
    client = create_client(settings.model_url, "unused", timeout=1, retries=0)
    viewer = LlmToolExtractor(client, settings.vision_model)
    config = RunConfig(
        text_model=model,
        vision_model=settings.vision_model,
        prompts={"finetuned": text_digest(FINETUNED_PROMPT)},
        commit=git("rev-parse", "--short", "HEAD"),
        dirty=bool(git("status", "--porcelain", "--untracked-files=no")),
        dataset=digest(GOLDEN / "MANIFEST")[:12],
        kinds=("text",),
        repairs=0,
        subset="all",
        enlarge=AS_ADOPTED.enlarge,
        second_reading=AS_ADOPTED.second_reading,
        max_width=AS_ADOPTED.max_width,
        escalate=AS_ADOPTED.escalate,
        max_calls=None,
        match=False,
    )
    started = datetime.now(UTC)
    results: list[CaseResult] = []
    for case in [case for case in load_cases() if case.kind == "text"]:
        result = await run_case(case, GOLDEN, reader, viewer, timeout=300, repairs=0)
        results.append(result)
        print(f"{case.id:>36}: {result.decision}", flush=True)
    record = RunRecord(
        run_id=f"{started:%Y%m%d-%H%M%S}-{name}",
        started_at=started,
        config=config,
        cases=to_records(results),
    )
    RUNS.mkdir(parents=True, exist_ok=True)
    path = RUNS / f"{record.run_id}.json"
    path.write_text(record.model_dump_json(indent=1), encoding="utf-8")
    print(f"\nsaved {path.relative_to(ROOT)}\n")
    report(score(results))
    return path


def check_adoption(reference_path: Path, candidate_path: Path) -> None:
    """The bar of lesson 10.1 for a candidate model against the reference run (lesson 10.6
    exercise). It does not replace the gate: a model is adopted when it passes both."""
    cases = load_cases()
    reference = score(results_of(load_run(reference_path), cases))
    candidate = score(results_of(load_run(candidate_path), cases))
    print(
        f"reference {reference.seconds_per_document:.1f} s and "
        f"{reference.input_tokens_per_document:.0f} tokens in per note; candidate "
        f"{candidate.seconds_per_document:.1f} s and "
        f"{candidate.input_tokens_per_document:.0f} tokens in"
    )
    problems = adoption_problems(candidate, reference)
    for problem in problems:
        print(f"short: {problem}")
    print("CLEARS THE BAR" if not problems else "DOES NOT CLEAR THE BAR")
    if problems:
        raise SystemExit(1)


def main() -> None:
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    run_parser = commands.add_parser("run", help="run the golden dataset and keep the run")
    run_parser.add_argument("--kinds", default="text", help="comma-separated kinds")
    run_parser.add_argument("--repairs", type=int, default=1)
    run_parser.add_argument("--name", default="run", help="a word to recognise the run")
    run_parser.add_argument("--quick", action="store_true", help="only the quick subset")
    run_parser.add_argument("--no-enlarge", action="store_true", help="images as they are")
    run_parser.add_argument("--single-reading", action="store_true", help="read images once")
    run_parser.add_argument(
        "--no-escalate", action="store_true", help="read every image twice, as before 6.4"
    )
    run_parser.add_argument(
        "--match", action="store_true", help="resolve the SKUs against the catalog"
    )
    run_parser.add_argument(
        "--max-width", type=int, default=AS_ADOPTED.max_width, help="no image wider than this"
    )
    run_parser.add_argument(
        "--finetuned",
        action="store_true",
        help="DOCKET_MODEL is the fine-tuned model: its own prompt, text only, no repairs",
    )
    baseline_parser = commands.add_parser("baseline", help="make a run the baseline")
    baseline_parser.add_argument("run", type=Path)
    baseline_parser.add_argument("target", type=Path, nargs="?", default=BASELINE)
    compare_parser = commands.add_parser("compare", help="compare two runs case by case")
    compare_parser.add_argument("baseline", type=Path)
    compare_parser.add_argument("candidate", type=Path)
    noise_parser = commands.add_parser("noise", help="record the cases that vary between runs")
    noise_parser.add_argument("runs", type=Path, nargs="+")
    gate_parser = commands.add_parser("gate", help="whether a candidate may replace the baseline")
    gate_parser.add_argument("baseline", type=Path)
    gate_parser.add_argument("candidate", type=Path)
    commands.add_parser("check", help="the quick subset and the gate, for a git hook")
    costs_parser = commands.add_parser("costs", help="what a delivery note costs, by kind")
    costs_parser.add_argument("run", type=Path)
    adopt_parser = commands.add_parser("adopt", help="a candidate model against the bar of 10.1")
    adopt_parser.add_argument("reference", type=Path)
    adopt_parser.add_argument("candidate", type=Path)
    replay_parser = commands.add_parser("replay", help="a run with readings recorded elsewhere")
    replay_parser.add_argument("readings", type=Path)
    replay_parser.add_argument("--model", required=True, help="what made the readings")
    replay_parser.add_argument("--name", default="replay")
    args = parser.parse_args()

    match args.command:
        case "run":
            images = ImageOptions(
                enlarge=not args.no_enlarge,
                second_reading=not args.single_reading,
                max_width=args.max_width,
                escalate=not args.no_escalate,
            )
            kinds = args.kinds.split(",")
            if args.finetuned and kinds != ["text"]:
                raise SystemExit("the fine-tuned model only reads text: use --kinds text")
            repairs = 0 if args.finetuned else args.repairs
            asyncio.run(
                run(kinds, repairs, args.name, args.quick, images, args.match, args.finetuned)
            )
        case "baseline":
            shutil.copyfile(args.run, args.target)
            print(f"{args.target} is now {load_run(args.target).run_id}")
        case "compare":
            show_comparison(args.baseline, args.candidate)
        case "noise":
            measure_noise(args.runs)
        case "gate":
            check_gate(args.baseline, args.candidate)
        case "check":
            check()
        case "costs":
            show_costs(args.run)
        case "replay":
            asyncio.run(replay(args.readings, args.model, args.name))
        case "adopt":
            check_adoption(args.reference, args.candidate)
        case _:
            parser.error(f"unknown command {args.command!r}")


if __name__ == "__main__":
    main()
