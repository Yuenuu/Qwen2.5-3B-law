from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from law_llm.data import build_dpo_record, read_jsonl, write_jsonl


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--chosen", required=True)
    parser.add_argument("--rejected", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--model-name", default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    tokenizer = None
    if args.model_name:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(args.model_name, trust_remote_code=True)

    chosen_records = read_jsonl(args.chosen)
    rejected_records = read_jsonl(args.rejected)
    if len(chosen_records) != len(rejected_records):
        raise ValueError("chosen and rejected files must have the same number of rows.")

    pairs = [
        build_dpo_record(chosen, rejected, tokenizer=tokenizer)
        for chosen, rejected in zip(chosen_records, rejected_records, strict=True)
    ]
    write_jsonl(pairs, args.output)
    print(f"wrote {len(pairs)} DPO pairs to {args.output}")


if __name__ == "__main__":
    main()
