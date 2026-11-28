from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="OPENLAB_", env_file=".env", extra="ignore")

    database_url: str = "sqlite:///./data/openlab.db"
    data_dir: str = "./data"
    secret_key: str = "dev-secret-change-me-0123456789abcdef-padding"
    token_ttl_minutes: int = 60 * 24 * 7
    cors_origins: str = "http://localhost:3000"
    admin_emails: str = ""  # comma-separated platform operators allowed to change org quotas

    # Where jobs run: "local" (subprocess) or "kubernetes" (Kueue-admitted Jobs + KServe).
    executor: str = "local"
    # "mock" simulates training/eval so the platform runs without a GPU; "real" invokes
    # Axolotl / lm-evaluation-harness / vLLM.
    runner_mode: str = "mock"
    run_worker: bool = True
    worker_interval_s: float = 1.0

    # Default per-org GPU quota (the local stand-in for a Kueue ClusterQueue).
    default_gpu_quota: int = 8

    # Container images used by the kubernetes executor (pinned by digest in production).
    train_image: str = "openlab-train:latest"
    eval_image: str = "openlab-eval:latest"
    serve_image: str = "vllm/vllm-openai:latest"
    k8s_namespace: str = "openlab"
    k8s_data_pvc: str = "openlab-data"

    @property
    def data_path(self) -> Path:
        p = Path(self.data_dir).resolve()
        p.mkdir(parents=True, exist_ok=True)
        return p


settings = Settings()
