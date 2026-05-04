from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from law_llm.data import read_jsonl, write_jsonl


REWRITE_SYSTEM = (
    "你是偏好学习数据构造助手。请把高质量法律回答改写成较弱但仍然自然的 rejected 回答。"
    "弱化方式可以包括：遗漏部分法条、推理跳步、结论不够审慎、引用不完整。"
    "不要加入明显乱码，不要改变为完全无关内容。"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--model", default=os.getenv("REWRITE_MODEL", "gpt-4.1-mini"))
    parser.add_argument("--base-url", default=os.getenv("OPENAI_BASE_URL"))
    parser.add_argument("--api-key", default=os.getenv("OPENAI_API_KEY"))
    return parser.parse_args()


def main() -> None:
    from openai import OpenAI

    args = parse_args()
    client = OpenAI(api_key=args.api_key, base_url=args.base_url)
    records = read_jsonl(args.input)
    outputs = []
    for record in records:
        question = record.get("question") or record.get("prompt") or record.get("instruction")
        answer = record.get("answer") or record.get("response") or record.get("output")
        reference = record.get("reference", "")
        user_prompt = f"【问题】\n{question}\n\n【参考法条】\n{reference}\n\n【高质量回答】\n{answer}\n\n请输出弱化后的回答："
        response = client.chat.completions.create(
            model=args.model,
            messages=[
                {"role": "system", "content": REWRITE_SYSTEM},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.7,
        )
        rejected = response.choices[0].message.content or ""
        outputs.append({**record, "rejected": rejected.strip()})
    write_jsonl(outputs, args.output)
    print(f"wrote {len(outputs)} rejected answers to {args.output}")


if __name__ == "__main__":
    main()
