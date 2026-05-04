# Law LLM Training Pipeline

面向中文法律问题推理的大模型训练项目骨架，默认基座为 `Qwen/Qwen2.5-3B-Instruct`，覆盖 SFT、DPO、GRPO 三阶段训练、法条约束奖励和评测脚本。

## 开源项目判断

目前更接近的是通用训练框架，而不是完整匹配“中文法律 + Qwen2.5-3B + SFT/DPO/GRPO + 多奖励”的现成项目：

- `OpenRLHF`: 适合作为 RLHF/RLVR 训练底座，覆盖 SFT、DPO、GRPO/PPO 等训练能力。
- `LLaMA-Factory`: 适合快速做 SFT/DPO 和多模型微调，工程成熟，但项目目标不是法律推理奖励闭环。
- `TRL`: Hugging Face 训练库，提供 `SFTTrainer`、`DPOTrainer`、`GRPOTrainer`，本项目直接基于它封装。

因此当前仓库采用“专用项目骨架 + 通用训练库”的方式：保留法律数据处理、prompt、奖励函数和评测代码，避免直接 fork 一个大而泛的仓库。

## 目录

```text
configs/
  sft.yaml           # SFT 配置
  dpo.yaml           # DPO 配置
  grpo.yaml          # GRPO 配置
  eval_ceval.yaml    # C-Eval 风格评测配置
data/
  README.md          # 数据格式说明
scripts/
  prepare_sft_data.py
  build_dpo_pairs.py
  generate_rejected.py
  make_grpo_prompts.py
src/law_llm/
  data.py
  prompts.py
  rewards.py
  judge.py
  train_sft.py
  train_dpo.py
  train_grpo.py
  evaluate_ceval.py
tests/
```

## 快速开始

安装依赖：

```bash
pip install -r requirements.txt
```

准备 SFT 数据：

```bash
python scripts/prepare_sft_data.py \
  --input data/raw_sft.jsonl \
  --output data/sft_train.jsonl \
  --max-length 1024 \
  --model-name Qwen/Qwen2.5-3B-Instruct
```

训练 SFT：

```bash
python -m law_llm.train_sft --config configs/sft.yaml
```

构造 DPO 偏好对：

```bash
python scripts/generate_rejected.py \
  --input data/sft_unused_qa.jsonl \
  --output data/rejected.jsonl

python scripts/build_dpo_pairs.py \
  --chosen data/sft_unused_qa.jsonl \
  --rejected data/rejected.jsonl \
  --output data/dpo_train.jsonl
```

训练 DPO：

```bash
python -m law_llm.train_dpo --config configs/dpo.yaml
```

准备 GRPO prompt 并训练：

```bash
python scripts/make_grpo_prompts.py \
  --input data/law_qa_with_reference.jsonl \
  --output data/grpo_train.jsonl

python -m law_llm.train_grpo --config configs/grpo.yaml
```

评测 C-Eval 风格选择题：

```bash
python -m law_llm.evaluate_ceval --config configs/eval_ceval.yaml
```

## 数据约定

详见 [data/README.md](data/README.md)。

## 简历口径

该项目代码对应以下可说明模块：

- 数据治理：多源 JSONL 汇聚、token 长度治理、1024 上下文裁剪/过滤、长度分桶、权重采样。
- SFT：基于 Qwen2.5-3B-Instruct 的法律问答监督微调。
- DPO：使用原始高质量回答作为 chosen，使用弱化改写回答作为 rejected。
- GRPO：结合法条忠实度、格式、安全、逻辑性 LLM Judge、RLPR 等奖励。
- 评测：C-Eval 法律子集准确率与法律 QA 多维评分。
