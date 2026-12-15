.PHONY: install web dev serve demo test test-all docker

install:            ## Python package with the video engine and dev tools
	pip install -e ".[vision,llm,dev]"

web:                ## build the dashboard into web/dist (served by `tactiq serve`)
	cd web && npm ci && npm run build

serve: web          ## dashboard + API on http://127.0.0.1:8000, SQLite in ./data
	tactiq serve

dev:                ## dashboard with hot reload on :5173 (run `tactiq serve` alongside)
	cd web && npm run dev

demo:               ## simulated match -> runs/demo/match.json + report.pdf
	tactiq demo --out runs/demo

test:               ## fast tests (no video)
	pytest -q -m "not slow"

test-all:           ## everything, including tracking a rendered synthetic video
	pytest -q

docker:             ## PostgreSQL + API + worker
	docker compose up --build
