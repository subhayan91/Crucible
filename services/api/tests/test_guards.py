"""Authorization, validation, quota and manifest-shape tests."""

import json
import time

from conftest import wait_until

from openlab_api import models as m
from openlab_api.config import settings
from openlab_api.executors.kubernetes import build_inference_service, build_job


def _project_with_model(client, user, repo="Qwen/Qwen2.5-7B-Instruct"):
    h = user["headers"]
    pid = client.post("/api/v1/projects", json={"name": "p"}, headers=h).json()["id"]
    mid = client.post(f"/api/v1/projects/{pid}/models/import", json={"hf_repo": repo}, headers=h).json()["id"]
    wait_until(lambda: client.get(f"/api/v1/models/{mid}", headers=h).json()["status"] == "READY")
    return pid, mid


def _upload(client, user, pid, rows, fmt="alpaca", name="d"):
    return client.post(f"/api/v1/projects/{pid}/datasets", headers=user["headers"],
                       data={"name": name, "format": fmt}, files={"file": ("d.jsonl", "\n".join(rows))})


def test_auth_required(client):
    assert client.get("/api/v1/projects").status_code == 401
    assert client.get("/api/v1/projects", headers={"Authorization": "Bearer junk"}).status_code == 401


def test_cross_tenant_isolation(client, user):
    other = client.post("/api/v1/auth/register", json={"email": "intruder@example.com", "password": "password123"}).json()
    oh = {"Authorization": f"Bearer {other['token']}"}
    pid, mid = _project_with_model(client, user)
    for path in (f"/api/v1/projects/{pid}", f"/api/v1/projects/{pid}/models", f"/api/v1/models/{mid}",
                 f"/api/v1/projects/{pid}/runs", f"/api/v1/projects/{pid}/leaderboard"):
        assert client.get(path, headers=oh).status_code == 404, path
    assert client.post(f"/api/v1/projects/{pid}/models/import", headers=oh, json={"hf_repo": "a/b"}).status_code == 404


def test_viewer_cannot_write_but_can_read(client, user):
    pid, _ = _project_with_model(client, user)
    v = client.post("/api/v1/auth/register", json={"email": "viewer@example.com", "password": "password123"}).json()
    vh = {"Authorization": f"Bearer {v['token']}"}
    assert client.post(f"/api/v1/projects/{pid}/members", headers=user["headers"],
                       json={"email": "viewer@example.com", "role": "viewer"}).status_code == 201
    assert client.get(f"/api/v1/projects/{pid}/models", headers=vh).status_code == 200
    assert client.post(f"/api/v1/projects/{pid}/models/import", headers=vh, json={"hf_repo": "a/b"}).status_code == 403
    assert client.post(f"/api/v1/projects/{pid}/members", headers=vh,
                       json={"email": "viewer@example.com", "role": "owner"}).status_code == 403


def test_gated_license_requires_acceptance(client, user):
    pid = client.post("/api/v1/projects", json={"name": "p"}, headers=user["headers"]).json()["id"]
    url = f"/api/v1/projects/{pid}/models/import"
    r = client.post(url, headers=user["headers"], json={"hf_repo": "meta-llama/Llama-3.1-8B-Instruct"})
    assert r.status_code == 451
    ok = client.post(url, headers=user["headers"], json={"hf_repo": "meta-llama/Llama-3.1-8B-Instruct", "accept_license": True})
    assert ok.status_code == 202 and ok.json()["params_b"] == 8.0
    audit = client.get(f"/api/v1/orgs/{user['org']}/audit", headers=user["headers"]).json()
    assert any(a["action"] == "model.import" and a["detail"]["license_accepted"] for a in audit)


def test_dataset_validation_and_versioning(client, user):
    pid, _ = _project_with_model(client, user)
    good = json.dumps({"instruction": "i", "output": "o"})
    assert _upload(client, user, pid, ["{not json"]).status_code == 422
    r = _upload(client, user, pid, [good, json.dumps({"instruction": "only"})])
    assert r.status_code == 422 and "Line 2" in r.json()["detail"]
    assert _upload(client, user, pid, [json.dumps({"messages": [{"role": "user", "content": "x"}]})]).status_code == 422

    v1 = _upload(client, user, pid, [good]).json()
    assert v1["version"] == 1
    assert _upload(client, user, pid, [good]).json()["id"] == v1["id"]  # identical => same immutable version
    v2 = _upload(client, user, pid, [good, good]).json()
    assert v2["version"] == 2 and v2["content_hash"] != v1["content_hash"]


def test_vram_fit_check_rejects_impossible_job(client, user):
    pid, mid = _project_with_model(client, user, "meta-llama/Llama-3.1-70B-Instruct" if False else "org/model-70b")
    ds = _upload(client, user, pid, [json.dumps({"instruction": "i", "output": "o"})]).json()
    est = client.post(f"/api/v1/projects/{pid}/estimate", headers=user["headers"], json={
        "base_model_id": mid, "dataset_id": ds["id"], "method": "full", "gpu_type": "RTX4090"}).json()
    assert est["fits"] is False and est["suggestion"]
    r = client.post(f"/api/v1/projects/{pid}/runs", headers=user["headers"], json={
        "type": "finetune", "base_model_id": mid, "dataset_id": ds["id"], "method": "full", "gpu_type": "RTX4090"})
    assert r.status_code == 422 and r.json()["detail"]["estimate"]["fits"] is False
    ok = client.post(f"/api/v1/projects/{pid}/estimate", headers=user["headers"], json={
        "base_model_id": mid, "dataset_id": ds["id"], "method": "qlora", "gpu_type": "H100-80GB"}).json()
    assert ok["fits"] is True


def test_dpo_requires_preference_dataset(client, user):
    pid, mid = _project_with_model(client, user)
    ds = _upload(client, user, pid, [json.dumps({"instruction": "i", "output": "o"})]).json()
    r = client.post(f"/api/v1/projects/{pid}/runs", headers=user["headers"], json={
        "type": "finetune", "base_model_id": mid, "dataset_id": ds["id"], "method": "dpo", "gpu_type": "A100-80GB"})
    assert r.status_code == 422


def test_quota_queues_then_admits(client, user):
    h = user["headers"]
    pid, mid = _project_with_model(client, user)
    from openlab_api.db import SessionLocal
    with SessionLocal() as db:
        db.get(m.Org, user["org"]).gpu_quota = 1
        db.commit()
    body = {"type": "eval", "model_ids": [mid], "suite": "core-v1", "gpu_type": "L40S"}
    a = client.post(f"/api/v1/projects/{pid}/runs", headers=h, json=body).json()
    # a second, uncached-different run (different fewshot => different settings hash) must wait for the GPU
    b = client.post(f"/api/v1/projects/{pid}/runs", headers=h, json={**body, "num_fewshot": 5}).json()
    from openlab_api import worker
    worker.tick()
    got = {x: client.get(f"/api/v1/runs/{x}", headers=h).json() for x in (a["id"], b["id"])}
    assert got[a["id"]]["status"] in ("RUNNING", "SUCCEEDED")
    if got[a["id"]]["status"] == "RUNNING":
        assert got[b["id"]]["status"] == "QUEUED" and "quota" in got[b["id"]]["status_detail"]
    wait_until(lambda: client.get(f"/api/v1/runs/{b['id']}", headers=h).json()["status"] == "SUCCEEDED")


def test_quota_admin_only(client, user):
    assert client.put(f"/api/v1/orgs/{user['org']}/quota", headers=user["headers"], json={"gpu_quota": 999}).status_code == 403
    root = client.post("/api/v1/auth/register", json={"email": "root@example.com", "password": "password123"}).json()
    r = client.put(f"/api/v1/orgs/{user['org']}/quota", headers={"Authorization": f"Bearer {root['token']}"}, json={"gpu_quota": 16})
    assert r.status_code == 200 and r.json()["gpu_quota"] == 16


def test_api_key_rate_limit_and_revocation(client, user):
    h = user["headers"]
    pid, mid = _project_with_model(client, user)
    d = client.post(f"/api/v1/projects/{pid}/deployments", headers=h, json={"model_id": mid, "name": "rl-test"}).json()
    wait_until(lambda: client.get(f"/api/v1/projects/{pid}/deployments", headers=h).json()[0]["status"] == "RUNNING")
    key = client.post(f"/api/v1/deployments/{d['id']}/keys", headers=h).json()["key"]
    kh = {"Authorization": f"Bearer {key}"}
    codes = [client.post("/v1/chat/completions", headers=kh, json={"messages": [{"role": "user", "content": "x"}]}).status_code
             for _ in range(61)]
    assert codes[:60] == [200] * 60 and codes[60] == 429
    assert client.delete(f"/api/v1/deployments/{d['id']}", headers=h).status_code == 204
    assert client.get("/v1/models", headers=kh).status_code == 401  # key revoked with the endpoint


def test_kubernetes_manifests():
    run = m.Run(id="run_abc123", project_id="prj_1", user_id="u", type="finetune", gpu_type="A100-80GB", gpu_count=2, spec={}, manifest={})
    job = build_job(run, "/data/runs/run_abc123/spec.json", "lq-org_1")
    assert job["spec"]["suspend"] is True  # Kueue requires suspended Jobs
    assert job["metadata"]["labels"]["kueue.x-k8s.io/queue-name"] == "lq-org_1"
    c = job["spec"]["template"]["spec"]["containers"][0]
    assert c["resources"]["limits"]["nvidia.com/gpu"] == 2 and c["securityContext"]["allowPrivilegeEscalation"] is False
    assert job["spec"]["template"]["spec"]["securityContext"]["runAsNonRoot"] is True

    dep = m.Deployment(id="dep_x", project_id="p", model_id="mdl", name="svc", gpu_type="L40S", min_replicas=0, max_replicas=2)
    base = m.ModelVersion(id="b", uri="/data/models/b", name="b")
    adapter = m.ModelVersion(id="a", uri="/data/runs/r/output", name="a", is_adapter=True)
    isvc = build_inference_service(dep, adapter, base)
    pred = isvc["spec"]["predictor"]
    assert pred["minReplicas"] == 0 and "--enable-lora" in pred["containers"][0]["args"]
    assert "/data/models/b" in pred["containers"][0]["args"]
