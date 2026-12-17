.PHONY: setup test lint inventory split
setup:
	uv sync --extra dev
test:
	uv run pytest -q
lint:
	uv run ruff check . && uv run ruff format --check .
inventory:
	uv run python scripts/inventory.py
split:
	uv run python scripts/prepare.py
