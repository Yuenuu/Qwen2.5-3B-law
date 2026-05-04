from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any, Iterable

from .prompts import build_generation_prompt, build_sft_text, normalize_text


DEFAULT_BUCKETS = (256, 512, 768, 1024)


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            value = json.loads(line)
            if not isinstance(value, dict):
                raise ValueError(f"{path}:{line_no} must be a JSON object.")
            records.append(value)
    return records


def write_jsonl(records: Iterable[dict[str, Any]], path: str | Path) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def estimate_token_length(text: str, tokenizer: Any | None = None) -> int:
    if tokenizer is not None:
        return len(tokenizer(text, add_special_tokens=False).input_ids)
    # Conservative fallback for mixed Chinese/English text.
    return max(1, int(len(text) / 1.5))


def length_bucket(token_length: int, buckets: tuple[int, ...] = DEFAULT_BUCKETS) -> str:
    lower = 0
    for upper in buckets:
        if token_length <= upper:
            return f"{lower}-{upper}"
        lower = upper
    return f">{buckets[-1]}"


def weighted_resample(records: list[dict[str, Any]], target_size: int | None, seed: int = 42) -> list[dict[str, Any]]:
    if target_size is None or target_size <= 0 or target_size == len(records):
        return records
    if not records:
        return []
    rng = random.Random(seed)
    weights = [max(float(record.get("weight", 1.0)), 0.0) for record in records]
    if sum(weights) <= 0:
        weights = [1.0] * len(records)
    return rng.choices(records, weights=weights, k=target_size)


def prepare_sft_records(
    records: list[dict[str, Any]],
    tokenizer: Any | None = None,
    max_length: int = 1024,
    drop_overlength: bool = True,
    target_size: int | None = None,
    seed: int = 42,
) -> list[dict[str, Any]]:
    prepared: list[dict[str, Any]] = []
    for record in records:
        text = build_sft_text(record, tokenizer=tokenizer)
        token_length = estimate_token_length(text, tokenizer=tokenizer)
        if drop_overlength and token_length > max_length:
            continue
        prepared.append(
            {
                "text": text,
                "question": normalize_text(record.get("question") or record.get("prompt") or record.get("instruction")),
                "reference": normalize_text(record.get("reference")),
                "answer": normalize_text(record.get("answer") or record.get("response") or record.get("output")),
                "source": normalize_text(record.get("source")),
                "weight": float(record.get("weight", 1.0)),
                "token_length": token_length,
                "length_bucket": length_bucket(token_length),
            }
        )
    return weighted_resample(prepared, target_size=target_size, seed=seed)


def build_dpo_record(chosen_record: dict[str, Any], rejected_record: dict[str, Any], tokenizer: Any | None = None) -> dict[str, Any]:
    question = chosen_record.get("question") or chosen_record.get("prompt") or chosen_record.get("instruction")
    if not question:
        raise ValueError("Chosen record requires question/prompt/instruction.")
    reference = chosen_record.get("reference") or rejected_record.get("reference")
    chosen = chosen_record.get("answer") or chosen_record.get("chosen") or chosen_record.get("response")
    rejected = rejected_record.get("rejected") or rejected_record.get("answer") or rejected_record.get("response")
    if not chosen or not rejected:
        raise ValueError("DPO pair requires chosen and rejected answers.")
    prompt = build_generation_prompt(
        {"question": question, "reference": reference},
        tokenizer=tokenizer,
        require_format=False,
    )
    return {
        "prompt": prompt,
        "chosen": normalize_text(chosen),
        "rejected": normalize_text(rejected),
        "question": normalize_text(question),
        "reference": normalize_text(reference),
    }


def build_grpo_record(record: dict[str, Any], tokenizer: Any | None = None) -> dict[str, Any]:
    question = record.get("question") or record.get("prompt") or record.get("instruction")
    if not question:
        raise ValueError("GRPO record requires question/prompt/instruction.")
    prompt = build_generation_prompt(record, tokenizer=tokenizer, require_format=True)
    return {
        "prompt": prompt,
        "question": normalize_text(question),
        "reference": normalize_text(record.get("reference")),
        "answer": normalize_text(record.get("answer") or record.get("output")),
    }
