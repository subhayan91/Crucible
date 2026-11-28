# Crucible

A self-serve platform for researchers to **benchmark, fine-tune and serve open-source models on GPUs**: from a web UI or from their own Python IDE through an SDK/CLI. Open-source tools only. Design: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

> **Naming note.** The product is called Crucible, but the code still uses its original working name internally: the Python package and CLI are `openlab`, the API package is `openlab_api`, and settings are `OPENLAB_*` environment variables. The commands below use those names as-is.

## Quick start (no GPU needed)

```bash
make setup          # venv + python packages + npm install
make api            # terminal 1: API + worker  -> http://localhost:8000/docs
make web            # terminal 2: web UI        -> http://localhost:3000
```

Open http://localhost:3000, create an account, create a project, then: **Models → import** `Qwen/Qwen2.5-7B-Instruct` · **Datasets → upload** a JSONL · **Runs → New benchmark**, then **New fine-tune** · **Leaderboard** · **Deployments → Playground**.

> **Demo mode.** By default `OPENLAB_RUNNER_MODE=mock`: training, benchmarks and model "downloads" are *simulated* (deterministic fake scores, loss curves) so the whole product runs on a laptop. The UI shows a banner. Everything around the simulation is real: auth/RBAC, quotas and queueing, dataset validation and versioning, eval-result caching, manifests, resume-on-restart, audit log, API keys and rate limits. The real code paths (Axolotl, lm-evaluation-harness, vLLM, Kubernetes/Kueue/KServe) exist but need a GPU cluster; see below.

### From your IDE

```python
import openlab as ol
ol.login("you@lab.edu", "password")            # or: openlab login you@lab.edu
proj = ol.project("legal-qa", create=True)

base = proj.models.import_hf("Qwen/Qwen2.5-7B-Instruct")
data = proj.datasets.upload("legal_qa.jsonl", format="alpaca")
print(proj.estimate(base, data, method="qlora", gpu="A100-80GB"))   # VRAM fit + cost

proj.eval(models=[base], suite="core-v1").wait()                     # baseline
run = proj.finetune(base=base, dataset=data, method="qlora", auto_eval=True).wait()
print(proj.leaderboard("core-v1"))
dep = proj.deploy(run.output_model(), name="legal-ft")
print(dep.chat("Summarise clause 4.2"))
```

CLI: `openlab login`, `openlab model-import -p NAME REPO`, `openlab finetune -p NAME --base … --dataset …`, `openlab leaderboard -p NAME`, `openlab logs RUN -f`.

## Running on real GPUs (Kubernetes)

1. Cluster with the [NVIDIA GPU Operator](https://github.com/NVIDIA/gpu-operator), [Kueue](https://kueue.sigs.k8s.io/), [KServe](https://kserve.github.io/website/) (+ Knative for scale-to-zero) and an RWX storage class. Label GPU nodes `openlab/gpu-type=<name>` (e.g. `A100-80GB`).
2. `kubectl apply -f deploy/k8s/00-platform.yaml`; adapt `10-kueue-example.yaml` into one ClusterQueue + LocalQueue per org.
3. Build and push the images (pin base images by digest): `images/train` (Axolotl), `images/eval` (lm-eval + vLLM), `services/api`, `apps/web`.
4. Run the API with `OPENLAB_EXECUTOR=kubernetes OPENLAB_RUNNER_MODE=real OPENLAB_DATABASE_URL=postgresql+psycopg://… OPENLAB_SECRET_KEY=…`, the data PVC mounted at `OPENLAB_DATA_DIR`, and the image names in `OPENLAB_TRAIN_IMAGE` / `OPENLAB_EVAL_IMAGE`.

## Layout

| Path | What |
|---|---|
| `services/api` | FastAPI control plane + reconciler worker (`worker.py`), executors (`executors/local.py`, `executors/kubernetes.py`), tests |
| `runner` | Entrypoints that run inside train/eval containers (mock + real Axolotl / lm-eval) |
| `sdk/python` | `openlab` SDK and CLI |
| `apps/web` | Next.js UI |
| `images/` | Dockerfiles for train / eval images |
| `deploy/k8s` | Namespace, RBAC, volume, example Kueue quotas |

## Status: what is and isn't verified

| | State |
|---|---|
| API (auth, RBAC, tenancy, datasets, runs, quotas, cache, leaderboard, deployments, gateway) | 15 automated tests pass; SDK flow exercised against a live server |
| Web UI | Type-checks and builds; **not yet exercised in a browser**, so expect rough edges |
| Kubernetes executor | Job / InferenceService manifests are unit-tested; **never run against a cluster** |
| Real runner (Axolotl, lm-eval, vLLM) | Written to the tools' documented CLIs; **never run on a GPU** |
| Dockerfiles / compose | **Not built** (no Docker on the dev machine) |

## Known gaps (deliberate MVP cuts)

- Auth is email/password + JWT. Keycloak OIDC/SAML SSO (the plan in the architecture doc) is not wired up yet.
- No Team level between Org and Project, no multi-node training, pipelines UI, workspaces (Jupyter), custom model upload, or streaming chat.
- Job and dataset storage is a shared filesystem, not S3 with per-run scoped credentials, so it is single-tenant-grade isolation only.
- Rate limiting is in-process (single API replica); GPU-hour usage is recorded but not yet billed.
- Real-mode training metrics come from parsing Trainer log lines, which is brittle across Axolotl versions.
