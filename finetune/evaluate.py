"""A fine-tuned adapter on the validation set, and with --golden on the golden text cases too,
whose readings it saves in the adapter's folder for Docket to replay (lessons 10.3 and 10.4).

Run: docker run --rm -v "$PWD":/work -v docket-hf:/hf docket-finetune \
         python finetune/evaluate.py models/lora-r16 [--golden]
"""

import argparse
from pathlib import Path

from common import ROOT, golden_cases, load, score, training_cases

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("adapter")
    parser.add_argument("--golden", action="store_true")
    args = parser.parse_args()
    tokenizer, model = load(ROOT / Path(args.adapter))
    if not args.golden:
        score(tokenizer, model, training_cases("validation"), "validation")
    else:
        saved = ROOT / Path(args.adapter) / "golden-readings.jsonl"
        score(tokenizer, model, golden_cases(), "golden text", saved)
