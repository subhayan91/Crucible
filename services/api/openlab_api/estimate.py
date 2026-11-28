"""VRAM fit check and time/cost estimate for a fine-tune.

These are first-order heuristics (weights + gradients + optimizer state + a crude activation
term), meant to catch obviously-impossible jobs before they take a GPU slot and to give a
ballpark cost. They are not a substitute for a profiled run.
"""

from dataclasses import asdict, dataclass

from .catalog import GPUS


@dataclass
class Estimate:
    vram_per_gpu_gb: float
    gpu_vram_gb: float
    fits: bool
    est_hours: float
    est_cost_usd: float
    suggestion: str | None


def vram_per_gpu_gb(
    params_b: float, method: str, gpu_count: int, seq_len: int, micro_batch: int, lora_r: int
) -> float:
    # Gradient checkpointing assumed on: activation memory scales mildly with model size.
    act = 0.4 * micro_batch * (seq_len / 1024) * (params_b**0.6)
    lora_trainable_b = params_b * 0.004 * (lora_r / 16)  # ~0.4% of params at r=16

    if method == "full":
        # bf16 weights (2) + bf16 grads (2) + fp32 Adam m,v (8) + fp32 master copy (4) = 16 B/param,
        # sharded across GPUs (FSDP / ZeRO-3).
        state = params_b * 16 / max(gpu_count, 1)
    elif method == "lora":
        state = params_b * 2 + lora_trainable_b * 16
    elif method == "qlora":
        state = params_b * 0.55 + lora_trainable_b * 16
    elif method == "dpo":
        # LoRA-style DPO: reference model shares the frozen base, but logits are computed twice.
        state = params_b * 2 + lora_trainable_b * 16
        act *= 2
    else:
        raise ValueError(f"unknown method {method}")
    return round(state + act + 1.5, 1)  # +1.5 GB CUDA context / fragmentation


def estimate_finetune(
    *,
    params_b: float,
    method: str,
    gpu_type: str,
    gpu_count: int,
    dataset_rows: int,
    avg_tokens: float,
    epochs: int,
    seq_len: int,
    micro_batch: int,
    lora_r: int,
) -> Estimate:
    gpu = GPUS[gpu_type]
    need = vram_per_gpu_gb(params_b, method, gpu_count, seq_len, micro_batch, lora_r)
    fits = need <= gpu["vram"] * 0.92  # leave headroom

    tokens = max(dataset_rows, 1) * max(avg_tokens, 64) * epochs
    # ~6 FLOPs per param per token (fwd+bwd); LoRA skips most weight-grad compute (~4).
    flops_per_token = (6 if method == "full" else 4) * params_b * 1e9
    mfu = 0.35 if method != "qlora" else 0.22  # dequant overhead for 4-bit
    secs = tokens * flops_per_token / (gpu["tflops"] * 1e12 * mfu * max(gpu_count, 1))
    hours = round(secs / 3600, 2)
    cost = round(hours * gpu["usd_hr"] * gpu_count, 2)

    suggestion = None
    if not fits:
        if method in ("full", "lora", "dpo"):
            suggestion = "Does not fit: try QLoRA, a larger GPU, or more GPUs."
        else:
            suggestion = "Does not fit even with QLoRA: use a larger GPU or a smaller model."
    return Estimate(need, gpu["vram"], fits, hours, cost, suggestion)


def as_dict(e: Estimate) -> dict:
    return asdict(e)
