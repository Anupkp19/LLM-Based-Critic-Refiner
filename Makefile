.PHONY: install dev test mock run lint format clean

install:
	uv sync

dev:
	uv sync --dev

test:
	uv run pytest

mock:
	uv run python main.py run --mock

run:
	uv run python main.py run

lint:
	uv run ruff check src tests

format:
	uv run black src tests main.py

clean:
	rm -rf .pytest_cache .ruff_cache build dist src/*.egg-info
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
