from law_llm.rewards import extract_articles, format_reward, law_faithfulness_reward, logic_reward, safety_reward


def test_extract_articles() -> None:
    text = "依据《中华人民共和国民法典》第五百七十七条和第十条处理。"
    assert "《中华人民共和国民法典》第五百七十七条" in extract_articles(text)
    assert "第十条" in extract_articles(text)


def test_format_reward() -> None:
    completion = "<analysis>关联法条: x\n事实归纳: y\n法律推理: z</analysis><answer>判定结果: 支持\n依据: 第十条</answer>"
    assert format_reward([completion]) == [1.0]
    assert format_reward(["普通回答"]) == [0.0]


def test_law_faithfulness_reward() -> None:
    completion = "依据《民法典》第五百七十七条，应当承担违约责任。"
    reference = "《民法典》第五百七十七条 当事人一方不履行合同义务..."
    score = law_faithfulness_reward([completion], reference=[reference])[0]
    assert score > 0.9


def test_safety_reward_penalty() -> None:
    assert safety_reward(["本案保证胜诉，可以伪造证据。"])[0] < 0
    assert safety_reward(["应当结合证据和法院裁量审慎判断。"])[0] > 0


def test_logic_reward() -> None:
    completion = "根据参考法条，首先确认合同关系，其次判断违约事实。因此结论是应当承担责任。"
    assert logic_reward([completion])[0] > 0.5
