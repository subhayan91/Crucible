.PHONY: setup api web test dev build

PY := .venv/bin/python

setup:  ## install API, runner and SDK into .venv, and the web dependencies
	python3 -m venv .venv
	.venv/bin/pip install -e "services/api[dev]" -e runner -e sdk/python
	cd apps/web && npm install

api:  ## API + worker on :8000 (demo mode: simulated runs, SQLite in ./data)
	.venv/bin/uvicorn openlab_api.main:app --reload --port 8000 --app-dir services/api

web:  ## web UI on :3000
	cd apps/web && npm run dev

test:
	cd services/api && ../../$(PY) -m pytest -q
	cd apps/web && npx tsc --noEmit

build:
	cd apps/web && npm run build
