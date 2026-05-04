from __future__ import annotations

import argparse

from datasets import load_dataset
from trl import SFTConfig, SFTTrainer

from .config import load_yaml
from .train_utils import build_lora_config, load_causal_lm, load_tokenizer, save_final_model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/sft.yaml")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_yaml(args.config)
    model_cfg = cfg["model"]
    data_cfg = cfg["data"]
    train_cfg = cfg["training"]

    tokenizer = load_tokenizer(model_cfg["name_or_path"], trust_remote_code=model_cfg.get("trust_remote_code", True))
    model = load_causal_lm(model_cfg)
    dataset = load_dataset("json", data_files=data_cfg["train_file"], split="train")

    sft_args = SFTConfig(
        output_dir=train_cfg["output_dir"],
        dataset_text_field=data_cfg.get("text_field", "text"),
        max_length=int(data_cfg.get("max_length", 1024)),
        packing=bool(data_cfg.get("packing", False)),
        num_train_epochs=float(train_cfg.get("num_train_epochs", 3)),
        per_device_train_batch_size=int(train_cfg.get("per_device_train_batch_size", 2)),
        gradient_accumulation_steps=int(train_cfg.get("gradient_accumulation_steps", 16)),
        learning_rate=float(train_cfg.get("learning_rate", 2e-5)),
        warmup_ratio=float(train_cfg.get("warmup_ratio", 0.03)),
        lr_scheduler_type=train_cfg.get("lr_scheduler_type", "cosine"),
        logging_steps=int(train_cfg.get("logging_steps", 10)),
        save_steps=int(train_cfg.get("save_steps", 500)),
        save_total_limit=int(train_cfg.get("save_total_limit", 3)),
        bf16=bool(train_cfg.get("bf16", True)),
        gradient_checkpointing=bool(train_cfg.get("gradient_checkpointing", True)),
        report_to=train_cfg.get("report_to", ["tensorboard"]),
        seed=int(train_cfg.get("seed", 42)),
    )

    trainer = SFTTrainer(
        model=model,
        args=sft_args,
        train_dataset=dataset,
        processing_class=tokenizer,
        peft_config=build_lora_config(model_cfg),
    )
    trainer.train()
    save_final_model(trainer, train_cfg["output_dir"])


if __name__ == "__main__":
    main()
