"""What the scripts that run in the fine-tuning container share (lessons 10.3 and 10.4).

They run in finetune/Dockerfile, not in Docket's environment: they read the training data and the
golden dataset as files, and import nothing from docket. A reading is right when its reference
and its lines (SKU and quantity, in any order) are the expected ones.
"""

import json
import re
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

BASE = "HuggingFaceTB/SmolLM2-360M-Instruct"
ROOT = Path("/work")
PROMPT = "Lee el albarán y responde solo con su JSON: referencia y líneas."
"""The prompt of the training data (docket.training_data.FINETUNED_PROMPT)."""


@dataclass(frozen=True, slots=True)
class Case:
    id: str
    text: str
    expected: dict[str, Any]


def training_cases(name: str) -> list[Case]:
    rows = [json.loads(line) for line in (ROOT / "training" / f"{name}.jsonl").open()]
    return [
        Case(row["id"], row["messages"][1]["content"], json.loads(row["messages"][2]["content"]))
        for row in rows
    ]


def golden_cases() -> list[Case]:
    rows = [json.loads(line) for line in (ROOT / "golden" / "cases.jsonl").open()]
    return [
        Case(
            row["id"], (ROOT / "golden" / row["file"]).read_text(encoding="utf-8"), row["expected"]
        )
        for row in rows
        if row["kind"] == "text"
    ]


def load(adapter: Path | None = None) -> tuple[Any, Any]:
    tokenizer = AutoTokenizer.from_pretrained(BASE)
    model = AutoModelForCausalLM.from_pretrained(BASE, dtype=torch.float32)
    if adapter is not None:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, str(adapter))
    model.eval()
    return tokenizer, model


def conversation(text: str) -> list[dict[str, str]]:
    return [{"role": "system", "content": PROMPT}, {"role": "user", "content": text}]


def read(tokenizer: Any, model: Any, text: str, max_new_tokens: int = 160) -> str:
    """The model's reading of a delivery note, greedy, as text."""
    inputs = tokenizer.apply_chat_template(
        conversation(text), add_generation_prompt=True, return_tensors="pt", return_dict=True
    )
    with torch.no_grad():
        output = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
    return tokenizer.decode(output[0][inputs["input_ids"].shape[1] :], skip_special_tokens=True)


def parse(reading: str) -> dict[str, Any] | None:
    found = re.search(r"\{.*\}", reading, re.DOTALL)
    if found is None:
        return None
    try:
        value = json.loads(found.group(0))
    except json.JSONDecodeError:
        return None
    return value if isinstance(value, dict) else None


def normal(note: dict[str, Any]) -> tuple[object, tuple[tuple[str, int], ...]] | None:
    try:
        lines = tuple(sorted((str(line["sku"]), int(line["quantity"])) for line in note["lines"]))
        return note["reference"], lines
    except (KeyError, TypeError, ValueError):
        return None


def exact(reading: str, expected: dict[str, Any]) -> bool:
    note = parse(reading)
    return note is not None and normal(note) is not None and normal(note) == normal(expected)


def score(
    tokenizer: Any, model: Any, cases: Sequence[Case], label: str, save: Path | None = None
) -> int:
    """Exact readings of `cases`; with `save`, every reading is written there as JSON Lines, for
    Docket to replay through its own checks and gate (lesson 10.4)."""
    right = 0
    started = time.monotonic()
    saved: list[str] = []
    for case in cases:
        reading = read(tokenizer, model, case.text)
        ok = exact(reading, case.expected)
        right += ok
        saved.append(json.dumps({"id": case.id, "text": case.text, "reading": reading}) + "\n")
        print(f"{'ok' if ok else 'NO':<3} {case.id}: {reading.strip()[:90]!r}", flush=True)
    seconds = (time.monotonic() - started) / max(len(cases), 1)
    print(f"{label}: {right}/{len(cases)} exact, {seconds:.1f} s per note\n", flush=True)
    if save is not None:
        save.write_text("".join(saved), encoding="utf-8")
        print(f"readings saved in {save.relative_to(ROOT)}", flush=True)
    return right
