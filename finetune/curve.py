"""The training runs side by side: how many examples each saw, and where its validation loss
ended (lesson 10.3 exercise). It reads models/*/log.json, written by train.py.

Run: docker run --rm -v "$PWD":/work docket-finetune python finetune/curve.py
"""

import json

from common import ROOT

if __name__ == "__main__":
    for log_file in sorted((ROOT / "models").glob("*/log.json")):
        run = json.loads(log_file.read_text())
        examples = run["args"]["limit"] or 600
        log = run["log"]
        losses = " → ".join(f"{entry['validation']:.3f}" for entry in log)
        print(
            f"{log_file.parent.name:>14}: {examples:>3} examples, {log[-1]['step']:>3} steps, "
            f"validation loss {losses}"
        )
