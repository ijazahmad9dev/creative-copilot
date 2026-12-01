.PHONY: up down test eval reseed dev logs

up:            ## build and start everything (UI + API on http://localhost:8000)
	@test -f .env || (cp .env.example .env && echo "Created .env - add your GOOGLE_API_KEY to it, then run 'make up' again." && exit 1)
	docker compose up --build

down:
	docker compose down

test:          ## unit/integration tests (no API key or network needed)
	docker compose run --rm --no-deps -e GOOGLE_API_KEY=test app pytest -q

eval:          ## run the 10-question evaluation set against the running app (needs `make up` + a real key)
	docker compose exec app python -m evals.run

reseed:        ## regenerate the synthetic ads, re-anchored to today's date
	docker compose exec app python -m app.seed --reset

dev:           ## run without Docker (needs Python 3.11+)
	python -m venv .venv && . .venv/bin/activate && pip install -r requirements.txt -r requirements-dev.txt && \
	set -a && . ./.env && set +a && uvicorn app.api:app --reload
