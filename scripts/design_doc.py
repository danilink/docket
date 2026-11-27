"""Writes docs/design.md, Docket on one page, from its template and the versioned numbers
(lesson 12.2).

    uv run python scripts/design_doc.py [--check]

With --check, it writes nothing and fails if docs/design.md is not what it would write now: a
number changed and nobody regenerated the document (lesson 12.2 exercise). The git hook runs it.
"""

import argparse
from decimal import Decimal
from pathlib import Path

from fact_sheet import facts

from docket.cost import PRICES
from docket.estimate import Load, Profile, monthly_cost
from docket.facts import render
from docket.support import Spike, render_support, summarize_spike

ROOT = Path(__file__).parent.parent
TEMPLATE = ROOT / "docs" / "design.template.md"
TARGET = ROOT / "docs" / "design.md"
SUPPORT_TEMPLATE = ROOT / "docs" / "support-assistant.template.md"
SUPPORT_TARGET = ROOT / "docs" / "support-assistant.md"
SUPPORT_LOAD = Load(100_000)
"""The volume the support assistant's design assumes."""
MODEL_MODULES = ("llm.py", "ollama.py")
"""The modules that talk to a model: every call goes through them."""


def lines_of(path: Path) -> int:
    return len(path.read_text(encoding="utf-8").splitlines())


def document() -> str:
    sources = sorted((ROOT / "src" / "docket").rglob("*.py"))
    total = sum(lines_of(path) for path in sources)
    model = sum(lines_of(path) for path in sources if path.name in MODEL_MODULES)
    return render(TEMPLATE.read_text(encoding="utf-8"), facts(), model, total)


def support_document() -> str:
    """The support assistant's design (lesson 12.6), with the costs of the prototype's mean
    tokens at the table's prices."""
    spike = Spike.model_validate_json((ROOT / "support" / "spike.json").read_text(encoding="utf-8"))
    summary = summarize_spike(spike)
    profile = Profile(
        Decimal(1), Decimal(str(summary.mean_input)), Decimal(str(summary.mean_output))
    )
    paid = {name: pricing for name, pricing in PRICES.items() if pricing.input > 0}
    costs = ", ".join(
        f"{name.removeprefix('claude-')} unos {monthly_cost(profile, SUPPORT_LOAD, pricing):,.0f} $"
        for name, pricing in paid.items()
    )
    return render_support(SUPPORT_TEMPLATE.read_text(encoding="utf-8"), spike, costs)


def documents() -> dict[Path, str]:
    return {TARGET: document(), SUPPORT_TARGET: support_document()}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true", help="fail if the document is stale")
    args = parser.parse_args()
    for target, content in documents().items():
        name = target.relative_to(ROOT)
        if not args.check:
            target.write_text(content, encoding="utf-8")
            print(f"wrote {name}")
            continue
        current = target.read_text(encoding="utf-8") if target.exists() else ""
        if current != content:
            raise SystemExit(f"{name} is stale: run uv run python scripts/design_doc.py")
        print(f"{name} is up to date")


if __name__ == "__main__":
    main()
