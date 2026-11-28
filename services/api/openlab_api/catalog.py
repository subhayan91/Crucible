"""Static catalogs: GPUs, eval suites, fine-tune methods/presets, gated licenses."""

# name -> (VRAM GB, bf16 dense TFLOPs (approx), USD/hour (indicative, for cost estimates only))
GPUS: dict[str, dict] = {
    "H100-80GB": {"vram": 80, "tflops": 990, "usd_hr": 3.50},
    "A100-80GB": {"vram": 80, "tflops": 312, "usd_hr": 2.00},
    "A100-40GB": {"vram": 40, "tflops": 312, "usd_hr": 1.40},
    "L40S": {"vram": 48, "tflops": 362, "usd_hr": 1.10},
    "RTX4090": {"vram": 24, "tflops": 165, "usd_hr": 0.45},
    "T4": {"vram": 16, "tflops": 65, "usd_hr": 0.35},
}

# suite -> list of lm-evaluation-harness tasks
SUITES: dict[str, dict] = {
    "quick-v1": {"tasks": ["gsm8k", "hellaswag"], "num_fewshot": 0},
    "core-v1": {
        "tasks": ["mmlu", "gsm8k", "hellaswag", "arc_challenge", "ifeval", "truthfulqa_mc2"],
        "num_fewshot": 0,
    },
    "reasoning-v1": {"tasks": ["gsm8k", "arc_challenge", "bbh"], "num_fewshot": 0},
}

# Primary metric reported on the leaderboard for each task.
PRIMARY_METRIC = {
    "mmlu": "acc",
    "gsm8k": "exact_match",
    "hellaswag": "acc_norm",
    "arc_challenge": "acc_norm",
    "ifeval": "prompt_level_strict_acc",
    "truthfulqa_mc2": "acc",
    "bbh": "exact_match",
}

METHODS = ["lora", "qlora", "full", "dpo"]

PRESETS = {
    "quick": {"num_epochs": 1, "learning_rate": 2e-4, "micro_batch_size": 2, "lora_r": 8},
    "balanced": {"num_epochs": 3, "learning_rate": 2e-4, "micro_batch_size": 2, "lora_r": 16},
    "thorough": {"num_epochs": 5, "learning_rate": 1e-4, "micro_batch_size": 1, "lora_r": 64},
}

# Licenses that require explicit per-user acceptance before a model can be imported.
GATED_LICENSES = {"llama", "gemma"}

DATASET_FORMATS = ["alpaca", "chat", "preference", "completion"]


def infer_license(hf_repo: str) -> str:
    r = hf_repo.lower()
    if r.startswith("meta-llama/") or "llama" in r.split("/")[-1]:
        return "llama"
    if r.startswith("google/gemma") or "gemma" in r:
        return "gemma"
    if r.startswith(("qwen/", "mistralai/", "microsoft/phi", "allenai/", "eleutherai/")):
        return "apache-2.0"
    return "unknown"
