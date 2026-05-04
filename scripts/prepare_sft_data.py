from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from law_llm.data import prepare_sft_records, read_jsonl, write_jsonl


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", nargs="+", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--max-length", type=int, default=1024)
    parser.add_argument("--target-size", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--keep-overlength", action="store_true")
    parser.add_argument("--model-name", default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    tokenizer = None
    if args.model_name:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(args.model_name, trust_remote_code=True)

    raw_records = []
    for path in args.input:
        raw_records.extend(read_jsonl(path))

    records = prepare_sft_records(
        raw_records,
        tokenizer=tokenizer,
        max_length=args.max_length,
        drop_overlength=not args.keep_overlength,
        target_size=args.target_size,
        seed=args.seed,
    )
    write_jsonl(records, args.output)
    print(f"wrote {len(records)} records to {args.output}")


if __name__ == "__main__":
    main()
