from __future__ import annotations

import argparse
from typing import Callable

from datasets import load_dataset
from trl import GRPOConfig, GRPOTrainer

from .config import load_yaml
from .judge import OpenAIJudge, llm_judge_reward, set_judge
from .rewards import (
    ReferenceProbabilityScorer,
    format_reward,
    law_faithfulness_reward,
    logic_reward,
    rlpr_reward,
    safety_reward,
    set_rlpr_scorer,
    weighted_reward,
)
from .train_utils import build_lora_config, load_causal_lm, load_tokenizer, save_final_model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/grpo.yaml")
    return parser.parse_args()


def build_reward_functions(cfg: dict) -> list[Callable]:
    reward_cfg = cfg.get("rewards", {})
    functions: list[Callable] = []
    registry = {
        "format": format_reward,
        "safety": safety_reward,
        "law_faithfulness": law_faithfulness_reward,
        "logic": logic_reward,
        "rlpr": rlpr_reward,
        "llm_judge": llm_judge_reward,
    }

    rlpr_cfg = reward_cfg.get("rlpr", {})
    if rlpr_cfg.get("enabled", False):
        set_rlpr_scorer(
            ReferenceProbabilityScorer(
                model_name_or_path=rlpr_cfg["reference_model_name_or_path"],
                torch_dtype=cfg.get("model", {}).get("torch_dtype", "auto"),
            )
        )

    judge_cfg = reward_cfg.get("llm_judge", {})
    if judge_cfg.get("enabled", False):
        set_judge(OpenAIJudge(model=judge_cfg.get("model", "gpt-4.1-mini")))

    for name, fn in registry.items():
        item = reward_cfg.get(name, {})
        if item.get("enabled", False):
            functions.append(weighted_reward(fn, float(item.get("weight", 1.0))))
    if not functions:
        raise ValueError("At least one GRPO reward must be enabled.")
    return functions


def main() -> None:
    args = parse_args()
    cfg = load_yaml(args.config)
    model_cfg = cfg["model"]
    data_cfg = cfg["data"]
    train_cfg = cfg["training"]
    generation_cfg = cfg.get("generation", {})

    tokenizer = load_tokenizer(model_cfg["name_or_path"], trust_remote_code=model_cfg.get("trust_remote_code", True))
    model = load_causal_lm(model_cfg)
    dataset = load_dataset("json", data_files=data_cfg["train_file"], split="train")

    grpo_args = GRPOConfig(
        output_dir=train_cfg["output_dir"],
        max_prompt_length=int(data_cfg.get("max_prompt_length", 768)),
        max_completion_length=int(data_cfg.get("max_completion_length", 512)),
        num_generations=int(generation_cfg.get("num_generations", 4)),
        temperature=float(generation_cfg.get("temperature", 0.8)),
        top_p=float(generation_cfg.get("top_p", 0.95)),
        num_train_epochs=float(train_cfg.get("num_train_epochs", 1)),
        per_device_train_batch_size=int(train_cfg.get("per_device_train_batch_size", 1)),
        gradient_accumulation_steps=int(train_cfg.get("gradient_accumulation_steps", 8)),
        learning_rate=float(train_cfg.get("learning_rate", 1e-6)),
        warmup_ratio=float(train_cfg.get("warmup_ratio", 0.03)),
        lr_scheduler_type=train_cfg.get("lr_scheduler_type", "cosine"),
        logging_steps=int(train_cfg.get("logging_steps", 5)),
        save_steps=int(train_cfg.get("save_steps", 200)),
        save_total_limit=int(train_cfg.get("save_total_limit", 2)),
        bf16=bool(train_cfg.get("bf16", True)),
        gradient_checkpointing=bool(train_cfg.get("gradient_checkpointing", True)),
        report_to=train_cfg.get("report_to", ["tensorboard"]),
        seed=int(train_cfg.get("seed", 42)),
    )

    trainer = GRPOTrainer(
        model=model,
        reward_funcs=build_reward_functions(cfg),
        args=grpo_args,
        train_dataset=dataset,
        processing_class=tokenizer,
        peft_config=build_lora_config(model_cfg),
    )
    trainer.train()
    save_final_model(trainer, train_cfg["output_dir"])


if __name__ == "__main__":
    main()
