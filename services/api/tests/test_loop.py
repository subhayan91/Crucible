"""End-to-end: import → dataset → fine-tune (+auto-eval) → leaderboard → deploy → chat."""

import json

from conftest import wait_until


def _setup(client, user, repo="Qwen/Qwen2.5-7B-Instruct"):
    h = user["headers"]
    pid = client.post("/api/v1/projects", json={"name": "p"}, headers=h).json()["id"]
    mid = client.post(f"/api/v1/projects/{pid}/models/import", json={"hf_repo": repo}, headers=h).json()["id"]
    wait_until(lambda: client.get(f"/api/v1/models/{mid}", headers=h).json()["status"] == "READY")
    rows = "\n".join(json.dumps({"instruction": f"q{i}", "output": f"a{i}"}) for i in range(50))
    ds = client.post(
        f"/api/v1/projects/{pid}/datasets", headers=h, data={"name": "qa", "format": "alpaca"},
        files={"file": ("qa.jsonl", rows)})
    assert ds.status_code == 201, ds.text
    return pid, mid, ds.json()["id"]


def test_full_loop(client, user):
    h = user["headers"]
    pid, mid, dsid = _setup(client, user)

    r = client.post(f"/api/v1/projects/{pid}/runs", headers=h, json={
        "type": "finetune", "base_model_id": mid, "dataset_id": dsid, "method": "qlora",
        "gpu_type": "A100-80GB", "preset": "quick", "auto_eval": True})
    assert r.status_code == 202, r.text
    run_id = r.json()["id"]
    wait_until(lambda: client.get(f"/api/v1/runs/{run_id}", headers=h).json()["status"] == "SUCCEEDED")

    run = client.get(f"/api/v1/runs/{run_id}", headers=h).json()
    ft_model = run["output_model_id"]
    assert ft_model
    metrics = client.get(f"/api/v1/runs/{run_id}/metrics", headers=h).json()
    assert len(metrics) == 40 and metrics[0]["loss"] > metrics[-1]["loss"]
    assert "step 40/40" in client.get(f"/api/v1/runs/{run_id}/logs", headers=h).json()["text"]

    # auto-eval child run is created and completes
    runs = client.get(f"/api/v1/projects/{pid}/runs", headers=h, params={"type": "eval"}).json()
    child = next(x for x in runs if x["parent_run_id"] == run_id)
    wait_until(lambda: client.get(f"/api/v1/runs/{child['id']}", headers=h).json()["status"] == "SUCCEEDED")

    lb = client.get(f"/api/v1/projects/{pid}/leaderboard", headers=h).json()
    by_id = {r["model_id"]: r for r in lb["rows"]}
    assert by_id[ft_model]["complete"] and by_id[mid]["complete"]
    assert by_id[ft_model]["avg"] > by_id[mid]["avg"]  # mock adapters get a bump
    assert by_id[ft_model]["comparable"]

    # lineage + manifest for reproducibility
    lin = client.get(f"/api/v1/models/{ft_model}/lineage", headers=h).json()
    assert lin["base"]["id"] == mid and lin["dataset"]["id"] == dsid
    assert lin["run"]["manifest"]["seed"] == 42

    # serve
    dep = client.post(f"/api/v1/projects/{pid}/deployments", headers=h,
                      json={"model_id": ft_model, "name": "my-ft"}).json()
    wait_until(lambda: client.get(f"/api/v1/projects/{pid}/deployments", headers=h).json()[0]["status"] == "RUNNING")
    key = client.post(f"/api/v1/deployments/{dep['id']}/keys", headers=h).json()["key"]
    chat = client.post("/v1/chat/completions", headers={"Authorization": f"Bearer {key}"},
                       json={"messages": [{"role": "user", "content": "hello"}]})
    assert chat.status_code == 200 and "hello" in chat.json()["choices"][0]["message"]["content"]
    assert client.post("/v1/chat/completions", headers={"Authorization": "Bearer olk_bad"},
                       json={"messages": []}).status_code == 401
    usage = client.get(f"/api/v1/orgs/{user['org']}/usage", headers=h).json()
    assert usage["tokens_in"] > 0 and usage["month_gpu_hours"] >= 0


def test_eval_cache_skips_gpu(client, user):
    h = user["headers"]
    pid, mid, _ = _setup(client, user)
    body = {"type": "eval", "model_ids": [mid], "suite": "quick-v1", "gpu_type": "L40S"}
    first = client.post(f"/api/v1/projects/{pid}/runs", headers=h, json=body).json()
    wait_until(lambda: client.get(f"/api/v1/runs/{first['id']}", headers=h).json()["status"] == "SUCCEEDED")
    second = client.post(f"/api/v1/projects/{pid}/runs", headers=h, json=body).json()
    assert second["status"] == "SUCCEEDED" and "cache" in second["status_detail"]
    assert len(client.get(f"/api/v1/runs/{second['id']}/results", headers=h).json()) == 2


def test_rerun_uses_same_spec(client, user):
    h = user["headers"]
    pid, mid, dsid = _setup(client, user)
    r = client.post(f"/api/v1/projects/{pid}/runs", headers=h, json={
        "type": "finetune", "base_model_id": mid, "dataset_id": dsid, "method": "lora",
        "gpu_type": "A100-80GB", "preset": "quick", "auto_eval": False, "seed": 7}).json()
    new = client.post(f"/api/v1/runs/{r['id']}/rerun", headers=h).json()
    a, b = (client.get(f"/api/v1/runs/{x}", headers=h).json() for x in (r["id"], new["id"]))
    assert a["spec"]["seed"] == b["spec"]["seed"] == 7
    assert a["manifest"]["dataset"] == b["manifest"]["dataset"]


def test_cancel_queued_run(client, user):
    h = user["headers"]
    pid, mid, dsid = _setup(client, user)
    r = client.post(f"/api/v1/projects/{pid}/runs", headers=h, json={
        "type": "finetune", "base_model_id": mid, "dataset_id": dsid, "method": "qlora",
        "gpu_type": "A100-80GB", "preset": "quick", "auto_eval": False}).json()
    assert client.post(f"/api/v1/runs/{r['id']}/cancel", headers=h).json()["status"] == "CANCELLED"
    assert client.post(f"/api/v1/runs/{r['id']}/cancel", headers=h).status_code == 409
