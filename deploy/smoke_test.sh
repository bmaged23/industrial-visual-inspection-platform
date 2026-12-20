#!/usr/bin/env bash
# Smoke test a deploy image: start it, wait for /ready, check /version, POST one frame to
# /inspect and check the answer, then check /metrics. Used by the ci and cd workflows.
#   deploy/smoke_test.sh <image> <frame.png> [port]
set -euo pipefail
IMG=$1 FRAME=$2 PORT=${3:-8000}
NAME=vi-smoke-$$
docker run -d --name "$NAME" -p "$PORT:8000" "$IMG" >/dev/null
trap 'docker logs "$NAME" 2>&1 | tail -20; docker rm -f "$NAME" >/dev/null' EXIT
for _ in $(seq 1 60); do curl -fsS "localhost:$PORT/ready" >/dev/null 2>&1 && break; sleep 2; done
curl -fsS "localhost:$PORT/ready"; echo
curl -fsS "localhost:$PORT/version"; echo
OUT=$(curl -fsS -F "file=@$FRAME;type=image/png" -F stream_id=smoke "localhost:$PORT/inspect")
echo "${OUT:0:400}"
echo "$OUT" | python3 -c 'import json,sys; r=json.load(sys.stdin); assert "flagged" in r and "screen_score" in r, r'
curl -fsS "localhost:$PORT/metrics" | grep -q '^vi_requests_total'
echo "smoke test passed: $IMG"
