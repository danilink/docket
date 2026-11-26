"""An adapter folded into the base model's weights, saved as one model Ollama can import
(lesson 10.6).

LoRA keeps the base weights frozen and learns two small matrices per layer; merging adds their
product to each weight, so the result is an ordinary model of the same size and architecture,
with no adapter left to load. It is saved in bfloat16 with the tokenizer, whose chat template
is the one the model was trained with.

Run: docker run --rm -v "$PWD":/work -v docket-hf:/hf docket-finetune \
         python finetune/merge.py models/lora-r16-v2 models/merged-v2
"""

import argparse
from pathlib import Path

import torch
from common import ROOT, load

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("adapter")
    parser.add_argument("target")
    args = parser.parse_args()
    tokenizer, model = load(ROOT / Path(args.adapter))
    merged = model.merge_and_unload().to(torch.bfloat16)
    target = ROOT / Path(args.target)
    merged.save_pretrained(target, safe_serialization=True)
    tokenizer.save_pretrained(target)
    print(f"merged model saved in {args.target}")
