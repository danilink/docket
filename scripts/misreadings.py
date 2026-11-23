"""The SKUs the models really read wrong, from the runs kept in evals/runs/ (lesson 7.5).

Usage: uv run python scripts/misreadings.py

Every SKU read that is not in its expected delivery note, with how many times it was read and
a hint: the expected SKU with the same quantity, if there is exactly one. The hint is not the
label: a reading can get the quantity wrong too, or be an invented line. A person labels each
text with the article it names, or none, and texts already used to tune the matcher are left
out. That is how catalog/heldout.jsonl was made.
"""

import json
from collections import Counter
from pathlib import Path

from docket.catalog import parse_queries
from docket.golden import parse_golden
from docket.runs import RunRecord

ROOT = Path(__file__).parent.parent


def main() -> None:
    cases = {case.id: case for case in parse_golden((ROOT / "golden" / "cases.jsonl").read_text())}
    tuning = {
        query.text for query in parse_queries((ROOT / "catalog" / "queries.jsonl").read_text())
    }
    seen: Counter[tuple[str, str]] = Counter()
    for path in sorted((ROOT / "evals" / "runs").glob("*.json")):
        run = RunRecord.model_validate_json(path.read_text(encoding="utf-8"))
        for record in run.cases:
            if record.reading is None:
                continue
            expected = cases[record.case_id].expected
            skus = {line.sku for line in expected.lines}
            for line in record.reading.lines:
                if line.sku in skus or line.quantity == 0 or line.sku in tuning:
                    continue
                same = [e.sku for e in expected.lines if e.quantity == line.quantity]
                seen[(line.sku, same[0] if len(same) == 1 else "-")] += 1
    print(json.dumps({"runs": len(list((ROOT / "evals" / "runs").glob("*.json")))}))
    for (text, hint), count in seen.most_common():
        print(f"{count:>3}  {text:>16}  hint: {hint}")


if __name__ == "__main__":
    main()
