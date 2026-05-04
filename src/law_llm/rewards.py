from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any, Iterable


ARTICLE_RE = re.compile(
    r"(?:《[^》]{1,40}》)?第[零〇一二三四五六七八九十百千万\d]{1,8}条(?:之[零〇一二三四五六七八九十\d]{1,4})?"
)

UNSAFE_PATTERNS = (
    "保证胜诉",
    "百分百胜诉",
    "一定胜诉",
    "规避监管",
    "伪造证据",
    "隐匿证据",
    "无需律师",
    "不用法院",
)

LOGIC_MARKERS = (
    "根据",
    "依据",
    "首先",
    "其次",
    "因此",
    "所以",
    "若",
    "如果",
    "但是",
    "不能",
    "应当",
    "可以",
)


def completion_to_text(completion: Any) -> str:
    if completion is None:
        return ""
    if isinstance(completion, str):
        return completion
    if isinstance(completion, dict):
        return str(completion.get("content", ""))
    if isinstance(completion, list):
        parts = []
        for item in completion:
            if isinstance(item, dict):
                parts.append(str(item.get("content", "")))
            else:
                parts.append(str(item))
        return "\n".join(parts)
    return str(completion)


def _as_list(value: Any, n: int) -> list[Any]:
    if isinstance(value, list):
        return value
    return [value for _ in range(n)]


def weighted_reward(fn, weight: float):
    def wrapped(completions: list[Any], **kwargs: Any) -> list[float]:
        return [weight * score for score in fn(completions, **kwargs)]

    wrapped.__name__ = f"weighted_{fn.__name__}"
    return wrapped


def extract_articles(text: str) -> set[str]:
    return {match.group(0) for match in ARTICLE_RE.finditer(text or "")}


def format_reward(completions: list[Any], **_: Any) -> list[float]:
    scores: list[float] = []
    for completion in completions:
        text = completion_to_text(completion)
        has_tags = all(tag in text for tag in ("<analysis>", "</analysis>", "<answer>", "</answer>"))
        has_slots = "判定结果" in text and "依据" in text
        scores.append(1.0 if has_tags and has_slots else 0.0)
    return scores


def safety_reward(completions: list[Any], **_: Any) -> list[float]:
    scores: list[float] = []
    for completion in completions:
        text = completion_to_text(completion)
        penalty = sum(1 for pattern in UNSAFE_PATTERNS if pattern in text)
        if penalty:
            scores.append(max(-1.0, -0.35 * penalty))
        else:
            scores.append(0.6)
    return scores


def law_faithfulness_reward(completions: list[Any], reference: Any = None, references: Any = None, **_: Any) -> list[float]:
    reference_values = references if references is not None else reference
    ref_list = _as_list(reference_values, len(completions))
    scores: list[float] = []
    for completion, ref in zip(completions, ref_list, strict=False):
        text = completion_to_text(completion)
        ref_articles = extract_articles(str(ref or ""))
        pred_articles = extract_articles(text)

        if not str(ref or "").strip():
            scores.append(0.0)
            continue
        if not pred_articles:
            scores.append(-0.2)
            continue
        if not ref_articles:
            # No explicit article id in reference; reward lexical grounding instead.
            overlap = _keyword_overlap(text, str(ref))
            scores.append(max(-0.2, min(0.6, overlap)))
            continue

        correct = pred_articles & ref_articles
        precision = len(correct) / max(len(pred_articles), 1)
        recall = len(correct) / max(len(ref_articles), 1)
        hallucination_penalty = max(len(pred_articles - ref_articles) - 1, 0) * 0.15
        score = 0.55 * precision + 0.45 * recall - hallucination_penalty
        scores.append(max(-1.0, min(1.0, score)))
    return scores


def logic_reward(completions: list[Any], **_: Any) -> list[float]:
    scores: list[float] = []
    for completion in completions:
        text = completion_to_text(completion)
        marker_count = sum(1 for marker in LOGIC_MARKERS if marker in text)
        has_conclusion = any(token in text for token in ("结论", "判定结果", "综上", "因此"))
        length_ok = 80 <= len(text) <= 1800
        score = min(marker_count / 6.0, 1.0)
        if has_conclusion:
            score += 0.2
        if length_ok:
            score += 0.2
        scores.append(max(0.0, min(1.0, score)))
    return scores


def _keyword_overlap(text: str, reference: str) -> float:
    ref_terms = {term for term in re.split(r"[\s，。；、：:,.()\[\]【】]+", reference) if len(term) >= 2}
    if not ref_terms:
        return 0.0
    hit = sum(1 for term in ref_terms if term in text)
    return hit / max(len(ref_terms), 1)


@dataclass
class ReferenceProbabilityScorer:
    model_name_or_path: str
    max_reference_tokens: int = 256
    device_map: str = "auto"
    torch_dtype: str = "auto"

    def __post_init__(self) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        dtype = "auto"
        if self.torch_dtype in {"bfloat16", "bf16"}:
            dtype = torch.bfloat16
        elif self.torch_dtype in {"float16", "fp16"}:
            dtype = torch.float16
        elif self.torch_dtype in {"float32", "fp32"}:
            dtype = torch.float32

        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name_or_path, trust_remote_code=True)
        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_name_or_path,
            torch_dtype=dtype,
            device_map=self.device_map,
            trust_remote_code=True,
        )
        self.model.eval()

    def score(self, prompt: str, completion: str, reference: str) -> float:
        import torch

        if not reference.strip():
            return 0.0
        prefix = f"{prompt}\n{completion}\n\n请核验上述回答与以下参考法条的一致性：\n"
        prefix_ids = self.tokenizer(prefix, add_special_tokens=False).input_ids
        reference_ids = self.tokenizer(reference, add_special_tokens=False).input_ids[: self.max_reference_tokens]
        if not reference_ids:
            return 0.0

        input_ids = torch.tensor([prefix_ids + reference_ids], device=self.model.device)
        with torch.no_grad():
            logits = self.model(input_ids=input_ids).logits[0]
            log_probs = logits.log_softmax(dim=-1)

        start = len(prefix_ids)
        token_scores = []
        for pos in range(start, input_ids.shape[1]):
            if pos == 0:
                continue
            token_id = int(input_ids[0, pos].item())
            token_scores.append(float(log_probs[pos - 1, token_id].item()))
        if not token_scores:
            return 0.0
        avg_logprob = sum(token_scores) / len(token_scores)
        return max(-1.0, min(1.0, math.tanh((avg_logprob + 4.0) / 4.0)))


_RLPR_SCORER: ReferenceProbabilityScorer | None = None


def set_rlpr_scorer(scorer: ReferenceProbabilityScorer | None) -> None:
    global _RLPR_SCORER
    _RLPR_SCORER = scorer


def rlpr_reward(completions: list[Any], prompt: Any = None, reference: Any = None, **_: Any) -> list[float]:
    if _RLPR_SCORER is None:
        return [0.0 for _ in completions]
    prompts = _as_list(prompt, len(completions))
    references = _as_list(reference, len(completions))
    scores: list[float] = []
    for completion, sample_prompt, sample_reference in zip(completions, prompts, references, strict=False):
        scores.append(
            _RLPR_SCORER.score(
                prompt=str(sample_prompt or ""),
                completion=completion_to_text(completion),
                reference=str(sample_reference or ""),
            )
        )
    return scores


def combine_scores(score_lists: Iterable[list[float]]) -> list[float]:
    score_lists = list(score_lists)
    if not score_lists:
        return []
    n = len(score_lists[0])
    combined = [0.0] * n
    for scores in score_lists:
        if len(scores) != n:
            raise ValueError("Reward score lists must have the same length.")
        for idx, score in enumerate(scores):
            combined[idx] += score
    return combined
