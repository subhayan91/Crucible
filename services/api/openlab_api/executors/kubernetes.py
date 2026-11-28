"""Kubernetes backend: Kueue-admitted batch Jobs for train/eval, KServe InferenceServices for serving.

Manifest builders are pure functions so they can be unit-tested without a cluster. The API pod and
the job pods must mount the same RWX volume (`settings.k8s_data_pvc`) at `settings.data_dir`; swap
that for S3 + scoped credentials in a multi-tenant deployment (see docs/ARCHITECTURE.md §7).
"""

from pathlib import Path

from .. import models as m
from ..config import settings


def _k8s_name(prefix: str, id_: str) -> str:
    return f"{prefix}-{id_.replace('_', '-')}"[:63]


def build_job(run: m.Run, spec_path: str, queue: str) -> dict:
    image = settings.train_image if run.type == "finetune" else settings.eval_image
    gpus = int(run.gpu_count)
    return {
        "apiVersion": "batch/v1",
        "kind": "Job",
        "metadata": {
            "name": _k8s_name("run", run.id),
            "namespace": settings.k8s_namespace,
            "labels": {
                # Kueue admits (un-suspends) the Job when the org's quota has room, and may preempt it.
                "kueue.x-k8s.io/queue-name": queue,
                "openlab/run-id": run.id,
                "openlab/project-id": run.project_id,
            },
        },
        "spec": {
            "suspend": True,  # required for Kueue to manage admission
            "backoffLimit": 3,  # retry after preemption; runner resumes from the last checkpoint
            "ttlSecondsAfterFinished": 86400,
            "template": {
                "metadata": {"labels": {"openlab/run-id": run.id}},
                "spec": {
                    "restartPolicy": "Never",
                    "securityContext": {"runAsNonRoot": True, "runAsUser": 1000, "fsGroup": 1000},
                    "containers": [
                        {
                            "name": "runner",
                            "image": image,
                            "command": ["python", "-m", "openlab_runner.main", spec_path],
                            "resources": {
                                "limits": {"nvidia.com/gpu": gpus},
                                "requests": {"nvidia.com/gpu": gpus},
                            },
                            "securityContext": {"allowPrivilegeEscalation": False, "capabilities": {"drop": ["ALL"]}},
                            "volumeMounts": [{"name": "data", "mountPath": settings.data_dir}],
                        }
                    ],
                    "nodeSelector": {"openlab/gpu-type": run.gpu_type},
                    "volumes": [{"name": "data", "persistentVolumeClaim": {"claimName": settings.k8s_data_pvc}}],
                },
            },
        },
    }


def build_inference_service(dep: m.Deployment, model: m.ModelVersion, base: m.ModelVersion | None) -> dict:
    args = ["--served-model-name", dep.name, "--port", "8080"]
    model_uri = (base or model).uri
    if model.is_adapter:
        args += ["--enable-lora", "--lora-modules", f"{dep.name}={model.uri}"]
    return {
        "apiVersion": "serving.kserve.io/v1beta1",
        "kind": "InferenceService",
        "metadata": {
            "name": _k8s_name("dep", dep.id),
            "namespace": settings.k8s_namespace,
            "labels": {"openlab/deployment-id": dep.id},
        },
        "spec": {
            "predictor": {
                "minReplicas": dep.min_replicas,  # 0 => scale-to-zero (Knative)
                "maxReplicas": dep.max_replicas,
                "containers": [
                    {
                        "name": "vllm",
                        "image": settings.serve_image,
                        "args": ["--model", model_uri, *args],
                        "resources": {"limits": {"nvidia.com/gpu": 1}},
                        "volumeMounts": [{"name": "data", "mountPath": settings.data_dir, "readOnly": True}],
                    }
                ],
                "nodeSelector": {"openlab/gpu-type": dep.gpu_type},
                "volumes": [{"name": "data", "persistentVolumeClaim": {"claimName": settings.k8s_data_pvc}}],
            }
        },
    }


class KubernetesExecutor:
    def __init__(self):
        from kubernetes import client, config  # optional dependency: pip install openlab-api[k8s]

        try:
            config.load_incluster_config()
        except config.ConfigException:
            config.load_kube_config()
        self._batch = client.BatchV1Api()
        self._custom = client.CustomObjectsApi()
        self._client = client

    def submit(self, run: m.Run, run_dir: Path, queue: str) -> None:
        run_dir.mkdir(parents=True, exist_ok=True)
        import json

        (run_dir / "spec.json").write_text(json.dumps(run.spec))
        self._batch.create_namespaced_job(settings.k8s_namespace, build_job(run, str(run_dir / "spec.json"), queue))

    def poll(self, run: m.Run, run_dir: Path) -> tuple[str, str | None]:
        job = self._batch.read_namespaced_job_status(_k8s_name("run", run.id), settings.k8s_namespace)
        st = job.status
        if st.succeeded:
            return "SUCCEEDED", None
        if st.failed and st.failed > (job.spec.backoff_limit or 0):
            return "FAILED", "Job failed after retries"
        return "RUNNING", None

    def cancel(self, run: m.Run) -> None:
        self._batch.delete_namespaced_job(
            _k8s_name("run", run.id), settings.k8s_namespace, propagation_policy="Background"
        )

    def deploy(self, dep: m.Deployment, model: m.ModelVersion, base: m.ModelVersion | None) -> str:
        self._custom.create_namespaced_custom_object(
            "serving.kserve.io", "v1beta1", settings.k8s_namespace, "inferenceservices",
            build_inference_service(dep, model, base),
        )
        return f"http://{_k8s_name('dep', dep.id)}.{settings.k8s_namespace}.svc.cluster.local"

    def undeploy(self, dep: m.Deployment) -> None:
        self._custom.delete_namespaced_custom_object(
            "serving.kserve.io", "v1beta1", settings.k8s_namespace, "inferenceservices", _k8s_name("dep", dep.id)
        )
