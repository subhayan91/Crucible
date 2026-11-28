"""Runner entrypoint: `python -m openlab_runner.main /path/to/spec.json`.

Contract with the control plane (identical for local subprocess and Kubernetes Job):
  - reads the resolved run spec (JSON)
  - appends one JSON object per line to <out_dir>/metrics.jsonl while running
  - writes <out_dir>/result.json on success, then exits 0; any failure exits non-zero
  - logs to stdout/stderr (captured by the executor)
"""

import json
import sys
from pathlib import Path


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print("usage: python -m openlab_runner.main SPEC.json", file=sys.stderr)
        return 2
    spec = json.loads(Path(argv[1]).read_text())
    out_dir = Path(spec["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    mode = spec.get("mode", "mock")
    print(f"[openlab-runner] run={spec['run_id']} type={spec['type']} mode={mode}", flush=True)

    if spec["type"] == "finetune":
        from . import finetune

        result = finetune.run(spec, out_dir, real=(mode == "real"))
    elif spec["type"] == "eval":
        from . import evaluate

        result = evaluate.run(spec, out_dir, real=(mode == "real"))
    else:
        print(f"unknown run type {spec['type']}", file=sys.stderr)
        return 2

    (out_dir / "result.json").write_text(json.dumps(result))
    print("[openlab-runner] done", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
