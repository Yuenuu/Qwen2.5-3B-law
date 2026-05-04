from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from law_llm.data import build_grpo_record, read_jsonl, write_jsonl


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--model-name", default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    tokenizer = None
    if args.model_name:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(args.model_name, trust_remote_code=True)

    records = [build_grpo_record(record, tokenizer=tokenizer) for record in read_jsonl(args.input)]
    write_jsonl(records, args.output)
    print(f"wrote {len(records)} GRPO prompts to {args.output}")


if __name__ == "__main__":
    main()
