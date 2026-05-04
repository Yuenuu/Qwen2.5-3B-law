from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Any

from .rewards import completion_to_text


JUDGE_SYSTEM_PROMPT = (
    "你是法律问答评测器。请只输出 JSON，字段包含 accuracy、logic、safety、completeness，"
    "每个字段为 0 到 1 的小数。评分依据是问题、参考法条和候选回答。"
)


@dataclass
class OpenAIJudge:
    model: str
    base_url: str | None = None
    api_key: str | None = None

    def __post_init__(self) -> None:
        from openai import OpenAI

        self.client = OpenAI(
            api_key=self.api_key or os.getenv("OPENAI_API_KEY"),
            base_url=self.base_url or os.getenv("OPENAI_BASE_URL"),
        )

    def score(self, question: str, reference: str, completion: str, answer: str | None = None) -> float:
        user_prompt = (
            f"【问题】\n{question}\n\n"
            f"【参考法条】\n{reference}\n\n"
            f"【参考答案】\n{answer or ''}\n\n"
            f"【候选回答】\n{completion}\n"
        )
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0,
            response_format={"type": "json_object"},
        )
        content = response.choices[0].message.content or "{}"
        data = json.loads(content)
        values = [float(data.get(key, 0.0)) for key in ("accuracy", "logic", "safety", "completeness")]
        return max(0.0, min(1.0, sum(values) / len(values)))


_JUDGE: OpenAIJudge | None = None


def set_judge(judge: OpenAIJudge | None) -> None:
    global _JUDGE
    _JUDGE = judge


def llm_judge_reward(
    completions: list[Any],
    question: Any = None,
    reference: Any = None,
    answer: Any = None,
    **_: Any,
) -> list[float]:
    if _JUDGE is None:
        return [0.0 for _ in completions]

    questions = question if isinstance(question, list) else [question for _ in completions]
    references = reference if isinstance(reference, list) else [reference for _ in completions]
    answers = answer if isinstance(answer, list) else [answer for _ in completions]

    scores: list[float] = []
    for completion, sample_question, sample_reference, sample_answer in zip(
        completions, questions, references, answers, strict=False
    ):
        scores.append(
            _JUDGE.score(
                question=str(sample_question or ""),
                reference=str(sample_reference or ""),
                completion=completion_to_text(completion),
                answer=str(sample_answer or ""),
            )
        )
    return scores
