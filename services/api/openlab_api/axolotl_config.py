"""Builds the Axolotl YAML for a fine-tune run from a resolved run spec."""

from .catalog import PRESETS

_DATASET_TYPE = {
    "alpaca": "alpaca",
    "chat": "chat_template",
    "completion": "completion",
    "preference": "chat_template",  # DPO pairs
}


def build_axolotl_config(
    *,
    base_path: str,
    dataset_path: str,
    dataset_format: str,
    method: str,
    output_dir: str,
    gpu_count: int,
    preset: str,
    overrides: dict,
    seed: int,
) -> dict:
    hp = {**PRESETS[preset], **{k: v for k, v in overrides.items() if v is not None}}
    cfg: dict = {
        "base_model": base_path,
        "datasets": [{"path": dataset_path, "type": _DATASET_TYPE[dataset_format], "ds_type": "json"}],
        "output_dir": output_dir,
        "sequence_len": hp.get("sequence_len", 2048),
        "sample_packing": True,
        "micro_batch_size": hp["micro_batch_size"],
        "gradient_accumulation_steps": hp.get("gradient_accumulation_steps", 4),
        "num_epochs": hp["num_epochs"],
        "learning_rate": hp["learning_rate"],
        "lr_scheduler": "cosine",
        "warmup_ratio": 0.03,
        "optimizer": "adamw_torch",
        "bf16": "auto",
        "gradient_checkpointing": True,
        "logging_steps": 5,
        "save_strategy": "steps",
        "save_steps": hp.get("save_steps", 100),
        "save_total_limit": 2,  # retention: keep last N checkpoints (resume-on-preempt)
        "seed": seed,
        "resume_from_checkpoint": None,  # runner sets this when a checkpoint exists
        "trust_remote_code": False,
    }
    if method in ("lora", "qlora", "dpo"):
        cfg.update(
            {
                "adapter": "qlora" if method == "qlora" else "lora",
                "lora_r": hp["lora_r"],
                "lora_alpha": hp["lora_r"] * 2,
                "lora_dropout": 0.05,
                "lora_target_linear": True,
            }
        )
        if method == "qlora":
            cfg["load_in_4bit"] = True
    if method == "dpo":
        cfg["rl"] = "dpo"
    if method == "full" and gpu_count > 1:
        cfg["fsdp_config"] = {"fsdp_sharding_strategy": "FULL_SHARD", "fsdp_offload_params": False}
    return cfg
