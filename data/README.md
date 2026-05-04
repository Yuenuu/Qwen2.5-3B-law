# 数据格式

所有数据默认使用 JSONL，每行一个样本。

## SFT 原始数据

```json
{
  "question": "案情或法律问题",
  "reference": "可选，参考法条文本",
  "answer": "高质量法律回答",
  "source": "数据来源",
  "weight": 1.0
}
```

`prepare_sft_data.py` 会输出：

```json
{
  "text": "已经套入 chat template 的训练文本",
  "question": "...",
  "reference": "...",
  "answer": "...",
  "source": "...",
  "weight": 1.0,
  "token_length": 913,
  "length_bucket": "768-1024"
}
```

## DPO 数据

```json
{
  "prompt": "法律问题 prompt",
  "chosen": "原始高质量回答",
  "rejected": "弱化改写回答",
  "question": "原始问题",
  "reference": "参考法条"
}
```

## GRPO 数据

```json
{
  "prompt": "包含 question 与 reference 的法律推理 prompt",
  "question": "原始问题",
  "reference": "参考法条",
  "answer": "可选，参考答案或判定要点"
}
```

GRPO 奖励函数会读取 `reference`、`answer`、`question` 等列。
