from __future__ import annotations

from typing import Any

from .config import str_to_torch_dtype


def load_tokenizer(model_name_or_path: str, trust_remote_code: bool = True):
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_name_or_path, trust_remote_code=trust_remote_code)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def load_causal_lm(model_cfg: dict[str, Any]):
    from transformers import AutoModelForCausalLM

    kwargs = {
        "trust_remote_code": model_cfg.get("trust_remote_code", True),
        "torch_dtype": str_to_torch_dtype(model_cfg.get("torch_dtype", "auto")),
        "device_map": model_cfg.get("device_map", "auto"),
    }
    attn = model_cfg.get("attn_implementation")
    if attn:
        kwargs["attn_implementation"] = attn

    return AutoModelForCausalLM.from_pretrained(model_cfg["name_or_path"], **kwargs)


def build_lora_config(model_cfg: dict[str, Any]):
    if not model_cfg.get("use_lora", False):
        return None
    from peft import LoraConfig

    lora = model_cfg.get("lora", {})
    return LoraConfig(
        r=int(lora.get("r", 64)),
        lora_alpha=int(lora.get("alpha", 128)),
        lora_dropout=float(lora.get("dropout", 0.05)),
        target_modules=lora.get("target_modules", "all-linear"),
        bias="none",
        task_type="CAUSAL_LM",
    )


def save_final_model(trainer: Any, output_dir: str) -> None:
    final_dir = f"{output_dir.rstrip('/')}/final"
    trainer.save_model(final_dir)
    if getattr(trainer, "processing_class", None) is not None:
        trainer.processing_class.save_pretrained(final_dir)
    elif getattr(trainer, "tokenizer", None) is not None:
        trainer.tokenizer.save_pretrained(final_dir)
