.PHONY: install test test-all lint format ui api demo bench-retrieval bench-answers docker

install:
	pip install -e ".[dev]"

test:
	pytest -m "not slow" -q

test-all:
	pytest -q

lint:
	ruff check . && ruff format --check .

format:
	ruff check . --fix && ruff format .

demo:
	documind ingest examples/
	documind ask "How many vacation days do I get and can I carry them over?"

ui:
	streamlit run app/streamlit_app.py

api:
	documind serve

bench-retrieval:
	documind bench retrieval --dataset scifact

bench-answers:
	documind bench answers --dataset scifact --n 30

docker:
	docker compose up --build
