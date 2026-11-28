# OpenLab: Architecture

> A self-serve platform where researchers **benchmark, fine-tune and serve open-source AI models on GPUs** without hand-running scripts.
> Status: Draft v0.1 · 2026-11-24 · "OpenLab" is a working name.

---

## Contents
1. [Problem & Personas](#1-problem--personas)
2. [Product Surface (MVP)](#2-product-surface-mvp)
3. [System Architecture](#3-system-architecture)
4. [Open-Source Stack](#4-open-source-stack)
5. [Core Data Model](#5-core-data-model)
6. [Key Flows](#6-key-flows)
7. [Multi-Tenancy & Security](#7-multi-tenancy--security)
8. [GPU Resource Management](#8-gpu-resource-management)
9. [Reproducibility](#9-reproducibility)
10. [API & SDK Design](#10-api--sdk-design)
11. [Deployment Topology](#11-deployment-topology)
12. [Phased Roadmap](#12-phased-roadmap)
13. [Monorepo Layout](#13-monorepo-layout)
14. [Risks & Open Questions](#14-risks--open-questions)

---

## 1. Problem & Personas

### The problem
Most LLM research is still done by hand in a Python IDE or notebook:

| Today | Pain |
|---|---|
| `pip install` + copy-pasted training scripts | Environments break, CUDA/driver mismatches, hours lost per project |
| SSH into a shared GPU box, `nvidia-smi`, hope it's free | GPU contention, no fairness, idle GPUs held by forgotten notebooks |
| Running `lm_eval` locally, pasting numbers into a spreadsheet | Results can't be compared or reproduced, and models get compared on different settings |
| Wrapping a model in a Flask app to share it | No auth, no scaling, no usage tracking |
| Checkpoints scattered across home directories | No lineage linking dataset → run → checkpoint → eval → deployment |

**OpenLab turns that loop into one managed workflow:**

```
Model Hub ──► Benchmark ──► Fine-tune ──► Benchmark again ──► Serve
     ▲                                                          │
     └────────────── compare, iterate, reproduce ◄──────────────┘
```

Researchers can drive every step from the **web UI** or from their **IDE** through a Python SDK/CLI.

### Personas

| | **Enterprise ML Researcher** | **College Researcher / Lab** |
|---|---|---|
| Who | Applied scientist or ML engineer in a company's research or platform team | PhD/MS student, postdoc, professor running a lab or course |
| GPUs | Dedicated pools, sometimes large (8×H100 nodes) | Few, shared, often older (A100/L40S/RTX), strict fairness needed |
| Must-haves | SSO, project isolation, private models and data, audit logs, quotas, air-gap option, reproducibility for compliance | Low friction, notebook-first, free/credit-based access, fair share, classroom mode |
| Top jobs-to-be-done | 1. Evaluate candidate base models on internal benchmarks<br>2. Fine-tune on proprietary data<br>3. Ship an internal endpoint for product teams<br>4. Prove which run produced which model | 1. Run standard benchmarks for a paper<br>2. LoRA-tune a 7–8B model on a single GPU<br>3. Share a demo endpoint with an advisor<br>4. Not lose work when a job gets preempted |

### Jobs-to-be-done → components

| Job | Component(s) |
|---|---|
| Compare base models | Model Hub, Benchmark, Leaderboard |
| Fine-tune on my data | Datasets, Fine-tune wizard, Kueue, Axolotl |
| Know it actually got better | Auto-eval after fine-tune, run comparison |
| Share/ship the model | Serve (vLLM + KServe), LiteLLM keys, Playground |
| Keep my IDE workflow | Python SDK/CLI, Workspaces (Jupyter / code-server) |
| Fair GPU access | Kueue quotas, cohorts, preemption, MIG |
| Reproduce / audit | Run manifests, MLflow lineage, audit log |

---

## 2. Product Surface (MVP)

### 2.1 Model Hub
- **Import from Hugging Face** by repo ID and revision. Weights are **mirrored into internal object storage** once and then cached on GPU node NVMe, so jobs never re-download.
- **Upload custom weights** (safetensors) or register an existing S3 path.
- Model card: parameters, architecture, context length, quantization, **license** (with gating, see §7), VRAM estimate per precision.
- Each fine-tuned output (merged model or LoRA adapter) is registered as a **ModelVersion** with lineage back to its base model, dataset and run.

### 2.2 Datasets
- Upload (JSONL / Parquet / CSV) or import from HF Datasets.
- **Immutable versions** addressed by content hash. Editing creates a new version.
- **Schema validation** for common formats: `alpaca`, `sharegpt`/chat messages, preference pairs (`prompt/chosen/rejected`), plain completion.
- Preview of the first N rows, token-length histogram (per tokenizer), and train/validation split.

### 2.3 Benchmark
- **Quality evals**: pick models × task suites (MMLU-Pro, GSM8K, HellaSwag, ARC, TruthfulQA, IFEval, HumanEval, ...) or **custom eval tasks** (a YAML task plus a dataset).
- **Performance evals**: throughput (tokens/s), TTFT, inter-token latency, max concurrency, and **cost per 1M tokens** at a given GPU price, measured against a live vLLM endpoint.
- **Leaderboard per project**: side-by-side table and charts, pinned eval settings (few-shot count, prompt template, seed), so every model is compared on the same settings.

### 2.4 Fine-tune
- **Wizard**: base model → dataset version → method (**LoRA / QLoRA / full / DPO**) → GPU type and count → preset (`quick`, `balanced`, `thorough`) → advanced hyperparameters.
- Before submitting, the wizard shows a **VRAM fit check and cost/time estimate**. It warns if the setup will not fit and suggests QLoRA or more GPUs.
- The wizard generates an **Axolotl YAML**. Power users can switch to the YAML editor.
- While the run is going: loss/learning-rate curves, GPU utilisation, streaming logs, checkpoints every N steps. **Resume from checkpoint** on preemption.
- **Auto-eval on completion** against the project's pinned benchmark suite, compared with the base model.

### 2.5 Serve
- One-click **deploy** of any ModelVersion (base, merged, or **LoRA adapter on a shared base**) to an **OpenAI-compatible endpoint**.
- **API keys** per project, rate limits, and usage metering.
- **Playground**: chat UI, side-by-side comparison of 2–3 deployments, sampling params.
- **Scale-to-zero** for idle endpoints, which matters for colleges.

### 2.6 Workspaces
- **JupyterLab** or **VS Code (code-server)** on a GPU or CPU pod, with the project's datasets and models mounted and the SDK pre-authenticated.
- Lets researchers keep working the way they do today while their outputs land in the platform.
- Idle culling after a configurable timeout.

### 2.7 Python SDK + CLI (`openlab`)
- Everything in the UI is a REST call, so the SDK covers 100% of the UI.
- Captures the **local git commit and diff hash** when a run is submitted from an IDE (see §9).

### 2.8 Pipelines (thin in MVP, richer in Phase 2)
- A template DAG: `fine-tune → eval → deploy if score improved by > X`.
- Runs as one Argo Workflow, so retries and lineage come built in.

---

## 3. System Architecture

```mermaid
flowchart LR
  subgraph Clients
    UI[Next.js Web UI]
    SDK[Python SDK / CLI]
    WS[Workspaces<br/>Jupyter / code-server]
  end

  subgraph ControlPlane[Control Plane - CPU nodes]
    IGW[Ingress / Gateway<br/>NGINX or Envoy Gateway]
    KC[Keycloak<br/>OIDC / SAML]
    API[FastAPI<br/>Control-plane API]
    WK[Worker<br/>reconcilers + async tasks]
    PG[(PostgreSQL)]
    VK[(Valkey<br/>cache / task queue)]
    ARGO[Argo Workflows]
    MLF[MLflow<br/>tracking + registry]
    LLM[LiteLLM Proxy<br/>keys / rate limits / metering]
    BAO[OpenBao<br/>secrets]
  end

  subgraph GPUPlane[GPU Plane - GPU node pools]
    KUEUE[Kueue<br/>quotas / fair share]
    EVAL[Eval pods<br/>lm-eval-harness / GuideLLM]
    TRAIN[Train pods<br/>Axolotl + TRL/PEFT<br/>DeepSpeed / FSDP]
    SERVE[KServe InferenceServices<br/>vLLM]
    NVME[(Local NVMe<br/>model cache)]
  end

  subgraph Storage
    S3[(S3-compatible<br/>MinIO / SeaweedFS / Ceph)]
    HARBOR[(Harbor<br/>container images)]
  end

  subgraph Observability
    PROM[Prometheus + DCGM exporter]
    LOKI[Loki]
    GRAF[Grafana]
  end

  UI --> IGW
  SDK --> IGW
  WS --> IGW
  IGW --> KC
  IGW --> API
  IGW --> LLM
  API --> PG
  API --> VK
  API --> BAO
  WK --> VK
  WK --> ARGO
  WK --> PG
  ARGO --> KUEUE
  KUEUE --> EVAL
  KUEUE --> TRAIN
  WK --> SERVE
  LLM --> SERVE
  EVAL --> MLF
  TRAIN --> MLF
  MLF --> S3
  TRAIN --> S3
  EVAL --> S3
  SERVE --> NVME
  NVME -.populated from.-> S3
  GPUPlane -.images.-> HARBOR
  GPUPlane --> PROM
  GPUPlane --> LOKI
  PROM --> GRAF
  LOKI --> GRAF
  API -.reads metrics.-> PROM
```

### Components and responsibilities

| Component | Responsibility |
|---|---|
| **Next.js UI** | All user-facing screens. Talks only to the public REST API. Server-side session via Keycloak OIDC. |
| **FastAPI control plane** | Source of truth for orgs/projects/models/datasets/runs/deployments. Validates requests, enforces RBAC and quota pre-checks, writes the desired state to Postgres, enqueues work. **Never talks to GPUs directly.** |
| **Worker (reconcilers)** | Turns desired state into Kubernetes objects (Argo Workflows, KServe InferenceServices). Watches their status and writes it back to Postgres. Handles HF mirroring, dataset validation and hashing, and usage roll-ups. Idempotent and level-triggered, like the Kubernetes controller pattern. |
| **Argo Workflows** | Runs each eval, fine-tune or pipeline as a DAG with retries, artifact passing and exit handlers (for example, register the checkpoint on success). |
| **Kueue** | Admits GPU workloads according to per-org/lab quotas, borrowing and preemption. Argo pods and Training Operator jobs carry Kueue queue labels. |
| **Runtime images** | `openlab-eval`, `openlab-train`, `openlab-serve`: pinned CUDA, PyTorch and library versions, built in CI and stored in Harbor by digest. |
| **MLflow** | Experiment tracking (metrics, params, artifacts) and model registry. OpenLab links to MLflow runs instead of rebuilding charts for everything. The UI renders the key charts from the MLflow REST API. |
| **LiteLLM proxy** | Single OpenAI-compatible entry point for all deployments: virtual API keys, per-key rate limits, token usage logging. |
| **Object storage** | Model weights, dataset versions, checkpoints, eval outputs, run bundles. Per-project prefixes. |

**Key design rule:** the control plane holds the **desired state** and Kubernetes holds the **actual state**. Reconcilers move actual toward desired. The API stays fast, a lost pod doesn't lose a run record, and the backend can later be swapped (Slurm, SkyPilot) behind the same API.

---

## 4. Open-Source Stack

All components are open source. **BSL/SSPL tools are deliberately avoided**: Valkey replaces Redis, OpenBao replaces Vault, and OpenTofu replaces Terraform.

| Layer | Choice | License | Why |
|---|---|---|---|
| Frontend | Next.js, React, TypeScript, Tailwind CSS, shadcn/ui, TanStack Query, Recharts | MIT | Polished SaaS UI, large ecosystem |
| API | FastAPI, Pydantic v2, SQLAlchemy 2, Alembic | MIT | Python, so it can import HF/Axolotl config models directly; typed OpenAPI generates the SDK |
| Database | PostgreSQL | PostgreSQL License | Relational core, JSONB for configs |
| Cache / queue | **Valkey** + `arq` (or Celery) | BSD-3 | Redis-compatible, truly open source |
| AuthN | **Keycloak** | Apache-2.0 | OIDC/SAML, enterprise IdP brokering (Okta, Entra ID), university federation (Shibboleth/eduGAIN) |
| AuthZ | App-level RBAC → **OpenFGA** later | Apache-2.0 | Start simple, move to ReBAC if sharing rules grow |
| Workflow engine | **Argo Workflows** | Apache-2.0 | K8s-native DAGs, retries, artifacts |
| GPU scheduling | **Kueue** | Apache-2.0 | Quotas, fair sharing, cohorts, preemption, gang admission |
| GPU enablement | **NVIDIA GPU Operator**, **DCGM exporter** | Apache-2.0 | Drivers, MIG, time-slicing, GPU metrics |
| Multi-node training | **Kubeflow Training Operator** (PyTorchJob) | Apache-2.0 | torchrun across nodes (Phase 2) |
| Quality benchmarks | **lm-evaluation-harness** (EleutherAI), **lighteval** | MIT | De-facto standard tasks; vLLM backend for speed |
| Perf benchmarks | **GuideLLM** | Apache-2.0 | Load tests against OpenAI-compatible endpoints |
| Fine-tuning | **Axolotl** on **TRL + PEFT** + **Accelerate**, **DeepSpeed / FSDP**, **bitsandbytes** | Apache-2.0 / MIT | YAML-driven, covers SFT/LoRA/QLoRA/DPO, broad model support |
| Single-GPU fast path | **Unsloth** | Apache-2.0 | Lower VRAM and faster LoRA on one GPU, a good fit for students |
| Serving runtime | **vLLM** (SGLang as alternative) | Apache-2.0 | High throughput, multi-LoRA, OpenAI API |
| Serving platform | **KServe** (+ Knative for scale-to-zero) | Apache-2.0 | InferenceService CRD, autoscaling |
| API gateway for models | **LiteLLM** proxy (OSS core only) | MIT | Virtual keys, rate limits, usage logs |
| Tracking / registry | **MLflow** | Apache-2.0 | Experiments, metrics, model registry |
| Object storage | **SeaweedFS** or **Ceph (RGW)**; **MinIO** if AGPL is acceptable | Apache-2.0 / LGPL / AGPL-3.0 | S3 API; choose by ops preference |
| Data versioning | Content-hash prefixes (MVP) → **lakeFS** | Apache-2.0 | Git-like branches on S3 (Phase 2) |
| Workspaces | **JupyterHub** (KubeSpawner) + **code-server** | BSD-3 / MIT | Notebook and IDE in the browser |
| Secrets | **OpenBao** + **External Secrets Operator** | MPL-2.0 / Apache-2.0 | HF tokens, S3 creds, signing keys |
| Container registry | **Harbor** | Apache-2.0 | Image scanning, replication, air-gap mirror |
| Observability | **Prometheus**, **Grafana**, **Loki**, **OpenTelemetry** | Apache-2.0 / AGPL-3.0 | Metrics, logs, traces; Grafana/Loki unmodified for self-host |
| Usage metering | **OpenMeter** (or Postgres usage table in MVP) | Apache-2.0 | GPU-hours and tokens → credits |
| GitOps / IaC | **Helm**, **Argo CD**, **OpenTofu** | Apache-2.0 / MPL-2.0 | Repeatable installs, cluster provisioning |
| CI | **GitHub Actions** or **Woodpecker CI / Gitea Actions** (fully self-hosted) | Apache-2.0 | Build images, run tests |

> **Licence note:** AGPL components (MinIO, Grafana, Loki) are fine when self-hosted unmodified. If OpenLab is ever sold as a hosted multi-tenant SaaS with modifications to them, review obligations or use the Apache-licensed alternatives listed above.
> **Model licences are separate:** many "open-weight" models (e.g. Llama, Gemma) use custom licences. See §7 for licence gating.

---

## 5. Core Data Model

```mermaid
erDiagram
  ORG ||--o{ TEAM : has
  ORG ||--o{ QUOTA : "is limited by"
  TEAM ||--o{ PROJECT : owns
  USER ||--o{ MEMBERSHIP : has
  MEMBERSHIP }o--|| ORG : "in"
  MEMBERSHIP }o--o| TEAM : "in"
  PROJECT ||--o{ MODEL : contains
  PROJECT ||--o{ DATASET : contains
  PROJECT ||--o{ RUN : contains
  PROJECT ||--o{ DEPLOYMENT : contains
  PROJECT ||--o{ API_KEY : issues
  MODEL ||--o{ MODEL_VERSION : versions
  DATASET ||--o{ DATASET_VERSION : versions
  RUN }o--o| MODEL_VERSION : "uses base"
  RUN }o--o| DATASET_VERSION : "trains/evals on"
  RUN ||--o{ RUN_ARTIFACT : produces
  RUN ||--o{ EVAL_RESULT : records
  RUN ||--o| MODEL_VERSION : "outputs"
  DEPLOYMENT }o--|| MODEL_VERSION : serves
  RUN ||--o{ USAGE_RECORD : bills
  DEPLOYMENT ||--o{ USAGE_RECORD : bills
  USER ||--o{ AUDIT_LOG : performs
```

| Entity | Key fields |
|---|---|
| **Org** | `id, name, plan (enterprise / academic / free), sso_config, region` |
| **Team** (aka Lab / Course) | `id, org_id, name, kueue_local_queue` |
| **Project** | `id, team_id, name, visibility, pinned_eval_suite_id, s3_prefix` |
| **User / Membership** | `user_id (Keycloak sub), org_id, team_id?, role (owner/admin/member/viewer)` |
| **Model / ModelVersion** | `source (hf/upload/run), hf_repo, revision, s3_uri, sha256, arch, params, dtype, is_adapter, base_version_id, license_id, parent_run_id` |
| **Dataset / DatasetVersion** | `format, s3_uri, content_hash, row_count, token_stats, schema_status` |
| **Run** | `type (eval/finetune/perf/pipeline), status, spec (JSONB: full resolved config), manifest (image digest, versions, seed, git sha), gpu_type, gpu_count, queue, argo_workflow, mlflow_run_id, started/finished_at` |
| **RunArtifact** | `run_id, kind (checkpoint/adapter/merged/log/eval_output/bundle), s3_uri, step` |
| **EvalResult** | `run_id, model_version_id, task, metric, value, stderr, n_shot, settings_hash` |
| **Deployment** | `model_version_id, runtime (vllm), gpu_type, min/max_replicas, status, endpoint_url, kserve_name, adapters[]` |
| **ApiKey** | `project_id, litellm_key_id, scopes, rate_limit, expires_at` (hash stored only) |
| **Quota** | `org_id/team_id, gpu_type, nominal_gpus, borrow_limit, monthly_gpu_hours, credits` |
| **UsageRecord** | `subject (run/deployment/workspace), gpu_type, gpu_seconds, tokens_in/out, cost` |
| **AuditLog** | `actor, action, resource, before/after, ip, ts` (append-only) |

---

## 6. Key Flows

### 6.1 Fine-tune → auto-eval

```mermaid
sequenceDiagram
  autonumber
  actor R as Researcher (UI / SDK)
  participant API as FastAPI
  participant DB as Postgres
  participant W as Worker
  participant A as Argo Workflows
  participant K as Kueue
  participant P as Train Pod (Axolotl)
  participant M as MLflow
  participant S as S3

  R->>API: POST /runs {type: finetune, base, dataset, method, gpus}
  API->>API: RBAC + VRAM fit check + quota pre-check
  API->>DB: insert Run(status=QUEUED, spec, manifest)
  API-->>R: 202 {run_id}
  W->>DB: pick up QUEUED run
  W->>A: create Workflow (train → register → eval) w/ Kueue queue label
  A->>K: workload pending
  K-->>A: admitted (quota available)
  A->>P: start pod (image@digest, Axolotl YAML)
  P->>S: pull model + dataset (via NVMe cache)
  loop each N steps
    P->>M: log loss / lr / gpu util
    P->>S: save checkpoint
  end
  P->>S: save adapter / merged weights
  A->>W: exit handler: success
  W->>DB: create ModelVersion (lineage → base, dataset, run)
  A->>A: eval step on new ModelVersion (lm-eval, vLLM backend)
  A->>M: log eval metrics
  W->>DB: insert EvalResults, Run(status=SUCCEEDED)
  W-->>R: notify (UI websocket / email)
```

**Preemption:** if Kueue evicts the workload, Argo retries it. The train entrypoint resumes from the latest checkpoint in S3. The Run status shows `PREEMPTED → QUEUED → RUNNING`.

### 6.2 Benchmark matrix (N models × M tasks)

```mermaid
flowchart LR
  REQ[POST /runs type=eval<br/>models: A,B,C<br/>suite: mmlu_pro, gsm8k, ifeval] --> PLAN[Worker expands matrix<br/>and dedupes against cache<br/>key = model_sha + task + settings_hash]
  PLAN --> DAG{{Argo DAG}}
  DAG --> A1[Model A<br/>vLLM + lm-eval<br/>all tasks]
  DAG --> B1[Model B<br/>vLLM + lm-eval<br/>all tasks]
  DAG --> C1[Model C<br/>vLLM + lm-eval<br/>all tasks]
  A1 --> AGG[Aggregate → EvalResults<br/>→ Leaderboard]
  B1 --> AGG
  C1 --> AGG
```

- One pod **per model** (not per task), so the model loads once into vLLM and all tasks run against it.
- **Result caching:** an identical `(model sha, task, settings_hash)` is never recomputed, which saves GPU hours across a lab.

### 6.3 Deploy & serve

```mermaid
sequenceDiagram
  autonumber
  actor R as Researcher
  participant API as FastAPI
  participant W as Worker
  participant KS as KServe
  participant V as vLLM Pod
  participant L as LiteLLM
  R->>API: POST /deployments {model_version, gpu, min=0, max=2}
  API->>W: enqueue
  W->>KS: apply InferenceService (vLLM runtime, adapters)
  KS->>V: schedule pod, load weights from NVMe cache
  V-->>KS: ready
  W->>L: register model route + project key scope
  W-->>R: endpoint ready: https://api.openlab/v1 (model=proj/my-ft)
  R->>L: POST /v1/chat/completions (API key)
  L->>V: forward (rate limit + log usage)
  V-->>R: tokens (streamed)
```

- **LoRA adapters** on a common base share one vLLM deployment (`--enable-lora`), so ten student adapters can share one GPU.
- **Scale-to-zero** with Knative. Cold start is shortened by the NVMe weight cache.

---

## 7. Multi-Tenancy & Security

| Concern | Approach |
|---|---|
| **Identity** | Keycloak realm per deployment. Each org brokers its own IdP (SAML/OIDC). Academic orgs can use eduGAIN/Shibboleth or email-domain sign-up. |
| **Authorization** | RBAC on Org → Team → Project. Every API handler checks `(user, action, resource)`. Viewers can read results; members can run; admins manage quotas and keys. |
| **Workload isolation** | **Kubernetes namespace per org** (per team for large orgs), with NetworkPolicies denying cross-namespace traffic. Pods run as non-root with Pod Security Standards set to `restricted`. GPU pods get no cluster API credentials. |
| **Data isolation** | Per-project S3 prefix. Pods get **short-lived scoped S3 credentials** (STS-style, issued per run) instead of a shared key. |
| **Secrets** | HF tokens and user secrets are stored in OpenBao and injected at runtime via External Secrets. They are never stored in Run specs. |
| **Model licence gating** | Each ModelVersion carries a licence. Gated licences (e.g. Llama, Gemma) require a per-user click-through acceptance, which is recorded in AuditLog before use. Org admins can allow-list licences. |
| **Supply chain** | Curated images only in MVP (no arbitrary user images). Harbor vulnerability scanning. Imported weights must be safetensors only (no pickle) to block code execution from model files. |
| **Custom code** | `trust_remote_code` is disabled by default. Admins can enable it per org. |
| **Audit** | Append-only AuditLog for auth events, data access, runs, deployments, key creation, and quota changes. Exportable (enterprise compliance). |
| **Data residency** | `org.region` pins storage buckets and GPU node pools (enterprise). Air-gapped mode: HF mirror + Harbor mirror, no egress. |

---

## 8. GPU Resource Management

```mermaid
flowchart TB
  subgraph Cohort[Kueue Cohort: shared-gpus]
    CQ1[ClusterQueue: enterprise-acme<br/>nominal: 16×H100<br/>borrow: up to 8]
    CQ2[ClusterQueue: univ-cs-dept<br/>nominal: 8×A100<br/>borrow: up to 4]
    CQ3[ClusterQueue: free-tier<br/>nominal: 4×L40S MIG slices]
  end
  CQ2 --> LQ1[LocalQueue: nlp-lab]
  CQ2 --> LQ2[LocalQueue: cs-course-ml101]
  CQ1 --> LQ3[LocalQueue: acme-research]
```

- **Quotas:** each org or team maps to a Kueue **ClusterQueue** with nominal GPU quota per GPU flavor (H100, A100, L40S, MIG slice).
- **Borrowing:** idle quota inside a cohort can be borrowed. Borrowed workloads are **preemptible** when the owner needs the quota back.
- **Priority classes:** `interactive` (workspaces, small evals) > `standard` > `batch/student` (preemptible, checkpoint-resumable).
- **Classroom mode:** MIG (e.g. `1g.10gb` on A100/H100) or time-slicing so a course of 40 students shares a few GPUs. A per-student GPU-hour budget is enforced via Quota + UsageRecord.
- **Waste control:** idle workspaces are culled; endpoints scale to zero; a GPU utilisation badge on each run flags jobs below 30% util; max wall-clock per run per tier.
- **Before submitting:** the cost and wait estimate uses the current queue depth plus the VRAM fit calculator, so users choose QLoRA or a smaller GPU before they waste a slot.
- **Credits (academic/free):** GPU-hours are converted to credits. Professors and lab admins allocate credits to students.

---

## 9. Reproducibility

Every Run stores an immutable **manifest**:

```yaml
run_id: run_01JF...
type: finetune
image: harbor.openlab/openlab-train@sha256:9f2c...
base_model: {repo: meta-llama/Llama-3.1-8B-Instruct, revision: 0e9e39f, sha256: ab12...}
dataset: {id: ds_7, version: 3, content_hash: 5d41...}
config: { ... full resolved Axolotl YAML ... }
seed: 42
hardware: {gpu: A100-80GB, count: 2}
libs: {torch: 2.x, transformers: 4.x, peft: 0.x, axolotl: 0.x, vllm: 0.x}
client: {sdk: 0.1.0, git_commit: 3e1f..., git_dirty: false}
eval_settings_hash: 77aa...
```

- **"Re-run"** creates a new run from the same manifest. **"Clone & edit"** starts the wizard pre-filled.
- **Run bundle export** (`.tar`): manifest, config, metrics, eval outputs, plus a link to the weights. It can be attached to a paper or a compliance review.
- **Lineage graph** in the UI: Dataset v3 → Run → ModelVersion → EvalResults → Deployment.

---

## 10. API & SDK Design

REST, versioned under `/api/v1`, OpenAPI-generated SDK. Long operations return `202` + a resource whose `status` can be polled or streamed (SSE/WebSocket).

| Resource | Endpoints |
|---|---|
| Orgs / Teams / Projects | `GET/POST /orgs`, `/orgs/{id}/teams`, `/projects`, `/projects/{id}/members` |
| Models | `POST /models:import` (HF), `POST /models:upload` (presigned), `GET /models/{id}/versions` |
| Datasets | `POST /datasets` (presigned upload), `POST /datasets/{id}/versions`, `GET /datasets/{id}/versions/{v}/preview` |
| Runs | `POST /runs` (eval / finetune / perf / pipeline), `GET /runs/{id}`, `GET /runs/{id}/logs` (stream), `GET /runs/{id}/metrics`, `POST /runs/{id}:cancel`, `POST /runs/{id}:rerun` |
| Evals | `GET /projects/{id}/leaderboard`, `GET /eval-suites`, `POST /eval-suites` (custom) |
| Deployments | `POST /deployments`, `PATCH /deployments/{id}` (scale), `DELETE`, `POST /deployments/{id}/keys` |
| Workspaces | `POST /workspaces`, `DELETE /workspaces/{id}` |
| Usage / Quotas | `GET /usage`, `GET/PUT /quotas` (admin) |
| Estimates | `POST /estimate` (VRAM fit, cost, queue wait) |

### SDK example: the whole loop from an IDE

```python
import openlab as ol

ol.login()                                   # browser OIDC device flow
proj = ol.project("nlp-lab/legal-qa")

base = proj.models.import_hf("Qwen/Qwen2.5-7B-Instruct")
data = proj.datasets.upload("data/legal_qa.jsonl", format="chat")

# 1. Baseline benchmark
baseline = proj.eval(models=[base], suite="core-v1", gpu="A100-80GB")
baseline.wait()

# 2. Fine-tune (QLoRA on one GPU)
run = proj.finetune(
    base=base, dataset=data, method="qlora",
    gpu="A100-80GB", gpus=1, preset="balanced",
    overrides={"num_epochs": 3, "lora_r": 16},
    auto_eval=True,
)
run.stream_logs()
ft = run.output_model()

# 3. Compare
print(proj.leaderboard(suite="core-v1").to_pandas())

# 4. Serve
dep = proj.deploy(ft, gpu="L40S", min_replicas=0, max_replicas=2)
client = dep.openai_client()                 # pre-configured openai.OpenAI
print(client.chat.completions.create(model=dep.model_name,
      messages=[{"role": "user", "content": "Summarise clause 4.2"}]).choices[0].message.content)
```

CLI mirrors the SDK: `openlab finetune --base ... --dataset ... --method qlora`, `openlab runs logs <id> -f`, `openlab deploy <model-version>`.

---

## 11. Deployment Topology

| Mode | Target | Shape |
|---|---|---|
| **Single-cluster** | University dept / small lab | One K8s cluster (k3s/RKE2/kubeadm). Control plane on 3 CPU nodes, GPU workers on the same cluster. One Helm umbrella chart. |
| **Split planes** | Enterprise | Control-plane cluster (HA Postgres, Keycloak, API) + one or more **GPU clusters** registered as execution targets (MultiKueue in later phases). |
| **Air-gapped** | Regulated enterprise | Harbor + HF model mirror + PyPI mirror inside the perimeter, no egress, offline licence acceptance. |
| **Hosted SaaS** | OpenLab-operated | Split planes, one namespace per org, stricter isolation (consider gVisor/Kata for untrusted code in Phase 3). |

**Install path:** OpenTofu (cluster + node pools) → Argo CD → `openlab-platform` umbrella Helm chart (GPU Operator, Kueue, Argo Workflows, KServe, Keycloak, MLflow, storage, observability) → `openlab-app` chart (API, worker, web).

---

## 12. Phased Roadmap

| Phase | Scope | Exit criteria |
|---|---|---|
| **0 · Foundation** | K8s + GPU Operator + Kueue + Argo + KServe via Helm/Argo CD; Keycloak; Postgres; S3; FastAPI skeleton (orgs/projects/RBAC); Next.js shell with login; CI building runtime images | A researcher logs in, creates a project, and a "hello-GPU" Argo job runs through Kueue |
| **1 · MVP: thin full loop** | Model Hub (HF import + mirror); Datasets (upload, version, validate); Eval (lm-eval-harness, pinned suites, leaderboard); Fine-tune (LoRA/QLoRA/full, single node, Axolotl, checkpoints/resume, auto-eval); Serve (vLLM on KServe, LiteLLM keys, playground); Python SDK + CLI; basic quotas and usage table; audit log | The full SDK example in §10 runs end-to-end on a single A100 |
| **2 · Research depth** | Multi-node training (PyTorchJob/DeepSpeed); DPO/ORPO presets; pipelines UI; perf benchmarks (GuideLLM) + cost/1M tokens; Workspaces (JupyterHub/code-server); lakeFS; credits & OpenMeter; eval result caching; custom eval tasks; MIG classroom mode | A lab of 20 users shares 8 GPUs fairly; an enterprise team runs 2-node fine-tunes |
| **3 · Scale & ecosystem** | RL fine-tuning (GRPO/PPO via TRL/verl); multimodal (VLM) models; MultiKueue / Slurm / SkyPilot execution backends; course management for professors; community eval-suite catalog; model merging; sandboxed custom images | Multiple GPU clusters behind one control plane; courses run on the platform |

---

## 13. Monorepo Layout

Layout for later implementation:

```
openlab/
├── apps/
│   └── web/                  # Next.js + TS + Tailwind + shadcn/ui
├── services/
│   ├── api/                  # FastAPI control plane (routers, models, RBAC, alembic/)
│   └── worker/               # reconcilers (Argo, KServe, LiteLLM), HF mirror, dataset validator, usage roll-up
├── sdk/
│   └── python/               # `openlab` SDK + CLI (generated client + ergonomic layer)
├── images/
│   ├── eval/                 # lm-eval-harness, lighteval, GuideLLM, vLLM
│   ├── train/                # Axolotl, TRL, PEFT, DeepSpeed, Unsloth, entrypoint w/ resume
│   └── serve/                # vLLM runtime config for KServe
├── workflows/                # Argo WorkflowTemplates (finetune, eval-matrix, pipeline)
├── deploy/
│   ├── helm/openlab-platform # umbrella: GPU Operator, Kueue, Argo, KServe, Keycloak, MLflow, storage, o11y
│   ├── helm/openlab-app      # api, worker, web
│   ├── argocd/               # app-of-apps
│   └── tofu/                 # cluster + node pools
├── docs/
│   └── ARCHITECTURE.md
└── docker-compose.dev.yml    # local dev: postgres, valkey, keycloak, minio/seaweedfs, mlflow, api, web (+ kind for k8s bits)
```

---

## 14. Risks & Open Questions

| Risk | Mitigation |
|---|---|
| **GPU scarcity and fairness disputes** | Transparent Kueue quotas, queue-position UI, preemption only for borrowed capacity, utilisation badges |
| **Model licence violations** | Licence registry + click-through gating + admin allow-lists + audit trail |
| **Checkpoint storage cost explodes** | Retention policies (keep best + last N), adapters-only by default, merge on demand, lifecycle rules on S3 |
| **Eval contamination / misleading leaderboards** | Pinned settings hash shown with every score, contamination notes per task, custom private held-out suites |
| **Upstream tool churn** (Axolotl/vLLM/TRL move fast) | Versioned runtime images by digest, compatibility matrix in CI, old images kept for re-runs |
| **Untrusted code execution** | Curated images, safetensors-only, `trust_remote_code` off by default, sandboxed runtimes in Phase 3 |
| **Operational complexity of many OSS components** | Single umbrella chart, opinionated defaults, single-cluster mode for universities |

### Open questions
1. **Hosted SaaS vs self-hosted product first?** This affects AGPL choices and the isolation depth needed in Phase 1.
2. **Which GPU flavors will the first cluster have?** This sets the presets, MIG profiles and VRAM calculator defaults.
3. **Billing for enterprise:** internal chargeback reports only, or real payments? Payments would need a payment provider, which is outside the OSS scope.
4. **Custom user containers in MVP?** The current plan is no, with curated images only.
5. **Embedding / classic ML models** in scope, or LLMs only for v1?
