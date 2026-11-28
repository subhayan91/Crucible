import ast
import json
import math
import os
import random
import re
import subprocess
import time
from pathlib import Path

import yaml


def _emit(out_dir: Path, **row):
    with open(out_dir / "metrics.jsonl", "a") as f:
        f.write(json.dumps(row) + "\n")


def run(spec: dict, out_dir: Path, real: bool) -> dict:
    return _real(spec, out_dir) if real else _mock(spec, out_dir)


# ---------------------------------------------------------------- mock (no GPU)
def _mock(spec: dict, out_dir: Path) -> dict:
    """Simulates a training run: deterministic loss curve, periodic checkpoints, resume support."""
    ft = spec["finetune"]
    seed = spec.get("seed", 42)
    rnd = random.Random(seed)
    total = int(os.environ.get("OPENLAB_MOCK_STEPS", "40"))
    delay = float(os.environ.get("OPENLAB_MOCK_STEP_DELAY", "0.05"))
    ckpt = out_dir / "checkpoint.json"

    start = 0
    if ckpt.exists():  # resume after preemption
        start = json.loads(ckpt.read_text())["step"]
        print(f"[mock] resuming from checkpoint at step {start}", flush=True)

    loss = 0.0
    for step in range(start + 1, total + 1):
        loss = 0.4 + 2.0 * math.exp(-step / (total / 4)) + rnd.uniform(-0.03, 0.03)
        _emit(
            out_dir,
            step=step,
            loss=round(loss, 4),
            lr=round(ft["hyperparams"]["learning_rate"] * (0.5 * (1 + math.cos(math.pi * step / total))), 8),
            gpu_util=round(rnd.uniform(0.82, 0.97), 3),
            ts=time.time(),
        )
        print(f"[mock] step {step}/{total} loss={loss:.4f}", flush=True)
        if step % 10 == 0:
            ckpt.write_text(json.dumps({"step": step}))
        time.sleep(delay)

    adapter = out_dir / "output"
    adapter.mkdir(exist_ok=True)
    (adapter / "adapter_config.json").write_text(
        json.dumps({"mock": True, "base_model": ft["base_name"], "method": ft["method"]})
    )
    return {"output_path": str(adapter), "final_loss": round(loss, 4), "steps": total}


# ---------------------------------------------------------------- real (Axolotl)
_LOSS_LINE = re.compile(r"^\{.*'loss'.*\}$")


def _real(spec: dict, out_dir: Path) -> dict:
    ft = spec["finetune"]
    cfg = dict(ft["axolotl_config"])
    model_out = out_dir / "output"
    cfg["output_dir"] = str(model_out)

    # Resume from the newest checkpoint if the pod was preempted and retried.
    ckpts = sorted(model_out.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[1])) if model_out.exists() else []
    if ckpts:
        cfg["resume_from_checkpoint"] = str(ckpts[-1])
        print(f"[axolotl] resuming from {ckpts[-1]}", flush=True)

    cfg_path = out_dir / "axolotl.yml"
    cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False))

    proc = subprocess.Popen(
        ["axolotl", "train", str(cfg_path)] if ft["gpu_count"] <= 1
        else ["accelerate", "launch", "--num_processes", str(ft["gpu_count"]), "-m", "axolotl.cli.train", str(cfg_path)],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    step = 0
    assert proc.stdout
    for line in proc.stdout:
        print(line, end="", flush=True)
        line = line.strip()
        if _LOSS_LINE.match(line):
            try:
                d = ast.literal_eval(line)
            except (ValueError, SyntaxError):
                continue
            step += int(cfg.get("logging_steps", 1))
            _emit(
                out_dir,
                step=step,
                loss=float(d["loss"]),
                lr=float(d.get("learning_rate", 0)),
                epoch=float(d.get("epoch", 0)),
                ts=time.time(),
            )
    rc = proc.wait()
    if rc != 0:
        raise SystemExit(f"axolotl exited with {rc}")
    return {"output_path": str(model_out), "steps": step}
