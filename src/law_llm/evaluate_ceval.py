from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import torch

from .config import ensure_dir, load_yaml, str_to_torch_dtype
from .data import read_jsonl, write_jsonl
from .train_utils import load_tokenizer


CHOICE_RE = re.compile(r"[ABCD]")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/eval_ceval.yaml")
    return parser.parse_args()


def build_choice_prompt(record: dict, question_field: str) -> str:
    question = str(record[question_field]).strip()
    options = []
    for key in ("A", "B", "C", "D"):
        if key in record:
            options.append(f"{key}. {record[key]}")
    option_text = "\n".join(options)
    return f"请回答以下法律选择题，只输出 A、B、C、D 中的一个选项。\n\n{question}\n{option_text}\n答案："


def extract_choice(text: str) -> str:
    match = CHOICE_RE.search(text.upper())
    return match.group(0) if match else ""


def main() -> None:
    from transformers import AutoModelForCausalLM

    args = parse_args()
    cfg = load_yaml(args.config)
    model_cfg = cfg["model"]
    data_cfg = cfg["data"]
    output_cfg = cfg["output"]

    tokenizer = load_tokenizer(model_cfg["name_or_path"], trust_remote_code=model_cfg.get("trust_remote_code", True))
    model = AutoModelForCausalLM.from_pretrained(
        model_cfg["name_or_path"],
        torch_dtype=str_to_torch_dtype(model_cfg.get("torch_dtype", "auto")),
        device_map=model_cfg.get("device_map", "auto"),
        trust_remote_code=model_cfg.get("trust_remote_code", True),
    )
    model.eval()

    records = read_jsonl(data_cfg["eval_file"])
    predictions = []
    correct = 0
    for record in records:
        prompt = build_choice_prompt(record, data_cfg.get("question_field", "question"))
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
        with torch.no_grad():
            output_ids = model.generate(
                **inputs,
                max_new_tokens=int(data_cfg.get("max_new_tokens", 8)),
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )
        new_tokens = output_ids[0, inputs.input_ids.shape[1] :]
        decoded = tokenizer.decode(new_tokens, skip_special_tokens=True)
        pred = extract_choice(decoded)
        gold = str(record[data_cfg.get("answer_field", "answer")]).strip().upper()
        is_correct = pred == gold
        correct += int(is_correct)
        predictions.append({**record, "prediction": pred, "raw_generation": decoded, "correct": is_correct})

    prediction_file = Path(output_cfg["prediction_file"])
    ensure_dir(prediction_file.parent)
    write_jsonl(predictions, prediction_file)
    metrics = {
        "accuracy": correct / max(len(records), 1),
        "correct": correct,
        "total": len(records),
    }
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
