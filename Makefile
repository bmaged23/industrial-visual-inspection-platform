.PHONY: setup setup-all test lint inventory split smoke train evaluate compose-up demo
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
setup-all:
	uv sync --extra dev --extra train --extra yolo --extra anomaly --extra export --extra serve
smoke:
	for m in resnet18 unet padim patchcore yolov8n efficientad; do \
		uv run python scripts/train.py --model $$m --smoke --out runs || exit 1; done
train:
	uv run python scripts/train.py --model $(MODEL) --data $(DATA)
evaluate:
	uv run python scripts/evaluate.py
compose-up:
	docker compose -f deploy/compose.yaml up -d --build
demo:
	uv run python scripts/video.py --model $(MODEL) --checkpoint runs/$(MODEL)/seed42/best.pt \
		--data $(DATA) --manifest data/manifest.parquet --sequence $(SEQ) --out reports/video/$(SEQ).mp4
