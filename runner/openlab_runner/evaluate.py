import hashlib
import json
import subprocess
from pathlib import Path

# Mock accuracy ranges per task (so the leaderboard looks plausible without a GPU).
_RANGE = {
    "mmlu": (0.45, 0.70), "gsm8k": (0.30, 0.75), "hellaswag": (0.60, 0.82),
    "arc_challenge": (0.45, 0.70), "ifeval": (0.35, 0.75), "truthfulqa_mc2": (0.40, 0.60), "bbh": (0.40, 0.65),
}
_METRIC = {
    "mmlu": "acc", "gsm8k": "exact_match", "hellaswag": "acc_norm", "arc_challenge": "acc_norm",
    "ifeval": "prompt_level_strict_acc", "truthfulqa_mc2": "acc", "bbh": "exact_match",
}


def run(spec: dict, out_dir: Path, real: bool) -> dict:
    return _real(spec, out_dir) if real else _mock(spec, out_dir)


def _u(key: str) -> float:
    return int(hashlib.sha256(key.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF


def _mock(spec: dict, out_dir: Path) -> dict:
    ev = spec["eval"]
    results = []
    for model in ev["models"]:
        # Score is a stable function of the *base* model identity; fine-tuned adapters get a bump,
        # so base-vs-fine-tuned comparisons are meaningful in demos.
        base_key = model.get("base_name") or model["name"]
        for task in model.get("tasks", ev["tasks"]):
            lo, hi = _RANGE.get(task, (0.3, 0.7))
            v = lo + (hi - lo) * _u(f"{base_key}:{task}")
            if model.get("is_adapter"):
                v = min(0.99, v + 0.04 + 0.05 * _u(f"{model['name']}:{task}"))
            results.append(
                {
                    "model_id": model["id"], "task": task, "metric": _METRIC.get(task, "acc"),
                    "value": round(v, 4), "stderr": round(0.004 + 0.01 * _u(f"se:{task}"), 4),
                }
            )
            print(f"[mock] {model['name']} {task} = {v:.4f}", flush=True)
    return {"results": results}


def _real(spec: dict, out_dir: Path) -> dict:
    ev = spec["eval"]
    results = []
    for model in ev["models"]:
        args = f"pretrained={model['base_path'] if model.get('is_adapter') else model['path']}"
        if model.get("is_adapter"):
            args += f",enable_lora=True,lora_local_path={model['path']}"
        dest = out_dir / f"lm_eval_{model['id']}"
        cmd = [
            "lm_eval", "--model", "vllm", "--model_args", args,
            "--tasks", ",".join(model.get("tasks", ev["tasks"])), "--num_fewshot", str(ev["num_fewshot"]),
            "--seed", str(spec.get("seed", 42)), "--output_path", str(dest),
        ]
        print("[lm-eval]", " ".join(cmd), flush=True)
        subprocess.run(cmd, check=True)
        # lm-eval writes results_<timestamp>.json under the output path.
        files = sorted(dest.rglob("results_*.json"))
        if not files:
            raise SystemExit(f"lm-eval produced no results for {model['name']}")
        raw = json.loads(files[-1].read_text())["results"]
        for task, metrics in raw.items():
            for key, val in metrics.items():
                name, _, flt = key.partition(",")
                if name.endswith("_stderr") or not isinstance(val, (int, float)):
                    continue
                results.append(
                    {
                        "model_id": model["id"], "task": task, "metric": name, "value": float(val),
                        "stderr": metrics.get(f"{name}_stderr,{flt}") if isinstance(metrics.get(f"{name}_stderr,{flt}"), (int, float)) else None,
                    }
                )
    return {"results": results}
