"""The base model, before any training, on the validation set and the golden text cases
(lesson 10.3). A model is measured before it is adopted.

Run: docker run --rm -v "$PWD":/work -v docket-hf:/hf docket-finetune python finetune/probe.py
"""

from common import golden_cases, load, score, training_cases

if __name__ == "__main__":
    tokenizer, model = load()
    score(tokenizer, model, training_cases("validation"), "validation")
    score(tokenizer, model, golden_cases(), "golden text")
