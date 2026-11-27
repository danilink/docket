"""Writes docs/design.md, Docket on one page, from its template and the versioned numbers
(lesson 12.2).

    uv run python scripts/design_doc.py [--check]

With --check, it writes nothing and fails if docs/design.md is not what it would write now: a
number changed and nobody regenerated the document (lesson 12.2 exercise). The git hook runs it.
"""

import argparse
from pathlib import Path

from fact_sheet import facts

from docket.facts import render

ROOT = Path(__file__).parent.parent
TEMPLATE = ROOT / "docs" / "design.template.md"
TARGET = ROOT / "docs" / "design.md"
MODEL_MODULES = ("llm.py", "ollama.py")
"""The modules that talk to a model: every call goes through them."""


def lines_of(path: Path) -> int:
    return len(path.read_text(encoding="utf-8").splitlines())


def document() -> str:
    sources = sorted((ROOT / "src" / "docket").rglob("*.py"))
    total = sum(lines_of(path) for path in sources)
    model = sum(lines_of(path) for path in sources if path.name in MODEL_MODULES)
    return render(TEMPLATE.read_text(encoding="utf-8"), facts(), model, total)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true", help="fail if the document is stale")
    args = parser.parse_args()
    if not args.check:
        TARGET.write_text(document(), encoding="utf-8")
        print(f"wrote {TARGET.relative_to(ROOT)}")
        return
    current = TARGET.read_text(encoding="utf-8") if TARGET.exists() else ""
    if current != document():
        raise SystemExit(
            f"{TARGET.relative_to(ROOT)} is stale: run uv run python scripts/design_doc.py"
        )
    print(f"{TARGET.relative_to(ROOT)} is up to date")


if __name__ == "__main__":
    main()
