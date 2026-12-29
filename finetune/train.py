"""Fine-tunes the base model with LoRA on the training data, on the CPU (lesson 10.3).

Run: docker run --rm -v "$PWD":/work -v docket-hf:/hf docket-finetune \
         python finetune/train.py --name lora-r16 [--epochs 2] [--rank 16] [--limit N]

LoRA leaves the model's weights frozen and learns, for every linear layer, two thin matrices
whose product is added to the frozen one: a few million numbers instead of 360 million. The loss
counts only the tokens of the answer, the JSON: the model is not taught to write delivery notes,
only to read them. Batches of 2 are accumulated 4 at a time (an effective batch of 8), with
gradient checkpointing: a batch of 8 at once does not fit in the 8 GB of Docker's virtual
machine. Every `--every` steps it measures the loss on the validation set, which it never trains
on: if the training loss keeps falling and the validation loss rises, the model is reciting the
600 examples instead of learning to read. The adapter is saved in models/<name>/.
"""

import argparse
import json
import math
import random
import time
from typing import Any

import torch
from common import BASE, PROMPT, ROOT
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

IGNORE = -100
"""Label of the tokens the loss does not count: the prompt, the delivery note and the padding."""


def encode(tokenizer: Any, row: dict[str, Any]) -> tuple[list[int], list[int]]:
    """The tokens of a conversation and their labels: the answer's tokens, the rest ignored."""
    messages = row["messages"]
    assert messages[0]["content"] == PROMPT
    full = tokenizer.apply_chat_template(messages, tokenize=True, return_dict=True)["input_ids"]
    prompt = tokenizer.apply_chat_template(
        messages[:2], tokenize=True, add_generation_prompt=True, return_dict=True
    )["input_ids"]
    assert full[: len(prompt)] == prompt, "the answer must follow the prompt token by token"
    return full, [IGNORE] * len(prompt) + full[len(prompt) :]


def batches(
    examples: list[tuple[list[int], list[int]]], size: int, pad: int, rng: random.Random | None
) -> list[dict[str, torch.Tensor]]:
    order = list(range(len(examples)))
    if rng is not None:
        rng.shuffle(order)
    result: list[dict[str, torch.Tensor]] = []
    for start in range(0, len(order), size):
        chunk = [examples[i] for i in order[start : start + size]]
        longest = max(len(ids) for ids, _ in chunk)
        ids = [ids + [pad] * (longest - len(ids)) for ids, _ in chunk]
        labels = [labels + [IGNORE] * (longest - len(labels)) for _, labels in chunk]
        mask = [[1] * len(i) + [0] * (longest - len(i)) for i, _ in chunk]
        result.append(
            {
                "input_ids": torch.tensor(ids),
                "labels": torch.tensor(labels),
                "attention_mask": torch.tensor(mask),
            }
        )
    return result


def validation_loss(model: Any, batch_list: list[dict[str, torch.Tensor]]) -> float:
    model.eval()
    total = count = 0.0
    with torch.no_grad():
        for batch in batch_list:
            tokens = int((batch["labels"] != IGNORE).sum())
            total += float(model(**batch).loss) * tokens
            count += tokens
    model.train()
    return total / count


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", required=True)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--rank", type=int, default=16)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--accumulate", type=int, default=4, help="batches per optimizer step")
    parser.add_argument("--every", type=int, default=25)
    parser.add_argument("--limit", type=int, default=0, help="train on the first N examples")
    parser.add_argument(
        "--data", default="train", help="comma-separated files of training/ (lesson 10.5)"
    )
    args = parser.parse_args()
    torch.manual_seed(0)
    rng = random.Random(0)

    tokenizer = AutoTokenizer.from_pretrained(BASE)
    model = AutoModelForCausalLM.from_pretrained(BASE, dtype=torch.float32)
    config = LoraConfig(
        task_type="CAUSAL_LM",
        r=args.rank,
        lora_alpha=2 * args.rank,
        lora_dropout=0.05,
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
    )
    model.activation_checkpointing_enable()
    model.enable_input_require_grads()
    model = get_peft_model(model, config)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"trainable: {trainable:,} of {total:,} parameters ({trainable / total:.2%})", flush=True)

    def load_set(name: str) -> list[tuple[list[int], list[int]]]:
        rows = [json.loads(line) for line in (ROOT / "training" / f"{name}.jsonl").open()]
        return [encode(tokenizer, row) for row in rows]

    train: list[tuple[list[int], list[int]]] = []
    for name in args.data.split(","):
        train.extend(load_set(name))
    if args.limit:
        train = train[: args.limit]
    validation = batches(load_set("validation"), args.batch, tokenizer.pad_token_id, None)
    per_epoch = math.ceil(math.ceil(len(train) / args.batch) / args.accumulate)
    steps = args.epochs * per_epoch
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr)
    warmup = max(1, steps // 20)
    schedule = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda step: min(1.0, (step + 1) / warmup) * max(0.0, 1 - step / steps)
    )

    log: list[dict[str, float]] = []
    first = validation_loss(model, validation)
    log.append({"step": 0, "validation": first})
    print(f"step 0: validation loss {first:.3f}", flush=True)
    model.train()
    step, started, running = 0, time.monotonic(), []
    for _ in range(args.epochs):
        epoch = batches(train, args.batch, tokenizer.pad_token_id, rng)
        for index, batch in enumerate(epoch, start=1):
            loss = model(**batch).loss
            (loss / args.accumulate).backward()
            running.append(float(loss.detach()))
            # a step every `accumulate` batches, and one more with what is left at the end of
            # the epoch: otherwise its gradients would leak into the next epoch's first step
            if index % args.accumulate and index < len(epoch):
                continue
            optimizer.step()
            schedule.step()
            optimizer.zero_grad()
            step += 1
            if step % args.every == 0 or step == steps:
                checked = validation_loss(model, validation)
                trained = sum(running) / len(running)
                running = []
                elapsed = time.monotonic() - started
                log.append({"step": step, "train": trained, "validation": checked, "s": elapsed})
                print(
                    f"step {step}/{steps}: train loss {trained:.3f}, validation loss "
                    f"{checked:.3f}, {elapsed / step:.1f} s per step",
                    flush=True,
                )
    out = ROOT / "models" / args.name
    model.save_pretrained(str(out))
    (out / "log.json").write_text(json.dumps({"args": vars(args), "log": log}, indent=2))
    print(f"adapter saved in {out.relative_to(ROOT)} ({time.monotonic() - started:.0f} s)")


if __name__ == "__main__":
    main()
