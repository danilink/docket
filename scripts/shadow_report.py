"""What the candidate would have decided, compared with the live extractor (lesson 11.3).

uv run python scripts/shadow_report.py runs/shadow.jsonl
"""

import argparse
from pathlib import Path

from docket.shadow import ShadowRecord, shadow_report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("log", type=Path)
    args = parser.parse_args()
    lines = args.log.read_text(encoding="utf-8").splitlines()
    records = [ShadowRecord.model_validate_json(line) for line in lines if line.strip()]
    report = shadow_report(records)
    live = ", ".join(sorted({record.live for record in records}))
    shadow = ", ".join(sorted({record.shadow for record in records}))
    print(f"live version {live}, shadow version {shadow}")
    print(f"{report.notes} notes read by both")
    print(f"  same decision: {report.same_decision.hits}/{report.notes}")
    print(f"  same reading:  {report.same_reading.hits}/{report.notes}")
    for (was, would), count in report.flips.items():
        print(f"  {was} -> {would}: {count}")
    print(f"  both accepted, different readings: {report.accepted_apart}")
    print(f"  the shadow accepts what the live one did not: {report.would_accept}")
    seconds = sorted(record.shadow_seconds for record in records)
    print(f"  shadow median: {seconds[len(seconds) // 2]:.1f} s per note")


if __name__ == "__main__":
    main()
