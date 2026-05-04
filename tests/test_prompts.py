from law_llm.prompts import build_generation_prompt, build_messages, build_user_prompt


def test_build_user_prompt_contains_reference_and_question() -> None:
    prompt = build_user_prompt("是否违约？", "《民法典》第五百七十七条")
    assert "是否违约" in prompt
    assert "第五百七十七条" in prompt


def test_build_messages_with_answer() -> None:
    messages = build_messages("是否违约？", "参考法条", "构成违约。")
    assert [message["role"] for message in messages] == ["system", "user", "assistant"]


def test_generation_prompt_fallback_template() -> None:
    prompt = build_generation_prompt({"question": "是否违约？", "reference": "参考法条"})
    assert "<|system|>" in prompt
    assert "<|assistant|>" in prompt
