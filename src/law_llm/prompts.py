from __future__ import annotations

from typing import Any


SYSTEM_PROMPT = (
    "你是一名严谨的中国法律领域大模型。回答必须以输入案情和参考法条为主要依据，"
    "先识别核心法律关系与关键条款，再给出审慎、可核验的结论。"
)

LEGAL_RESPONSE_FORMAT = (
    "请严格使用以下格式：\n"
    "<analysis>\n"
    "关联法条: ...\n"
    "事实归纳: ...\n"
    "法律推理: ...\n"
    "</analysis>\n"
    "<answer>\n"
    "判定结果: ...\n"
    "依据: ...\n"
    "</answer>"
)


def normalize_text(value: Any) -> str:
    if value is None:
        return ""
    return str(value).strip()


def build_user_prompt(question: str, reference: str | None = None, require_format: bool = True) -> str:
    question = normalize_text(question)
    reference = normalize_text(reference)
    parts = []
    if reference:
        parts.append(f"【参考法条】\n{reference}")
    parts.append(f"【问题】\n{question}")
    if require_format:
        parts.append(LEGAL_RESPONSE_FORMAT)
    return "\n\n".join(parts)


def build_messages(
    question: str,
    reference: str | None = None,
    answer: str | None = None,
    require_format: bool = True,
) -> list[dict[str, str]]:
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": build_user_prompt(question, reference, require_format=require_format)},
    ]
    if answer is not None:
        messages.append({"role": "assistant", "content": normalize_text(answer)})
    return messages


def render_messages(messages: list[dict[str, str]], tokenizer: Any | None = None, add_generation_prompt: bool = False) -> str:
    if tokenizer is not None and hasattr(tokenizer, "apply_chat_template"):
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=add_generation_prompt,
        )

    rendered = []
    for message in messages:
        role = message["role"]
        content = message["content"]
        rendered.append(f"<|{role}|>\n{content}")
    if add_generation_prompt:
        rendered.append("<|assistant|>\n")
    return "\n".join(rendered)


def build_sft_text(record: dict[str, Any], tokenizer: Any | None = None) -> str:
    question = record.get("question") or record.get("prompt") or record.get("instruction")
    answer = record.get("answer") or record.get("response") or record.get("output")
    if not question or not answer:
        raise ValueError("SFT record requires question/prompt/instruction and answer/response/output.")

    messages = build_messages(
        question=normalize_text(question),
        reference=record.get("reference"),
        answer=normalize_text(answer),
        require_format=False,
    )
    return render_messages(messages, tokenizer=tokenizer, add_generation_prompt=False)


def build_generation_prompt(record: dict[str, Any], tokenizer: Any | None = None, require_format: bool = True) -> str:
    question = record.get("question") or record.get("prompt") or record.get("instruction")
    if not question:
        raise ValueError("Record requires question/prompt/instruction.")
    messages = build_messages(
        question=normalize_text(question),
        reference=record.get("reference"),
        answer=None,
        require_format=require_format,
    )
    return render_messages(messages, tokenizer=tokenizer, add_generation_prompt=True)
