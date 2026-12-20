"""Common validation evaluation for all models (spec M4.1-M4.3).

Reads runs/<model>/seed<k>/val_scores.parquet (written by train.py) and summary.json,
computes frame-level AUROC/AUPRC with whole-sequence bootstrap CIs, joins optional event and
speed metrics (event_metrics.json from video.py, benchmark.json from benchmark.py) and writes
reports/metrics/leaderboard.csv, metrics.json and confidence_intervals.csv.

The test split is never read here.
"""

import argparse
import json
from pathlib import Path

import pandas as pd
import yaml

from visioninspect.evaluation.bootstrap import group_bootstrap
from visioninspect.evaluation.leaderboard import rank, top_candidates
from visioninspect.metrics.ranking import auroc, average_precision

MODELS = ["resnet18", "yolov8n", "unet", "patchcore", "padim", "efficient_ad"]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--manifest", default="data/manifest.parquet")
    ap.add_argument("--gates", default="configs/gates.yaml")
    ap.add_argument("--out", default="reports/metrics")
    ap.add_argument("--bootstrap", type=int, default=2000)
    a = ap.parse_args(argv)
    gates = yaml.safe_load(Path(a.gates).read_text())
    # Labels come from the current (cleaned) manifest, not from the training-time copy.
    man = pd.read_parquet(a.manifest)[["image_path", "sequence_id", "split", "binary_label"]]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows, cis = [], []
    for m in MODELS:
        d = Path(a.runs) / m / f"seed{a.seed}"
        if not (d / "val_scores.parquet").exists():
            rows.append({"model": m, "status": "NOT RUN"})
            continue
        s = pd.read_parquet(d / "val_scores.parquet").merge(man, on="image_path")
        s["label"] = s.pop("binary_label")
        if (s["split"] != "val").any():
            raise AssertionError(f"{m}: non-validation frames in val_scores")
        summ = json.loads((d / "summary.json").read_text())
        row = {
            "model": m,
            "status": "ok",
            "frames": len(s),
            "frame_auroc": auroc(s["label"], s["image_score"]),
            "frame_auprc": average_precision(s["label"], s["image_score"]),
            "aupro_5": summ.get("val_aupro_5"),
            "aupro_30": summ.get("val_aupro_30"),
        }
        for f in ("event_metrics.json", "benchmark.json"):
            if (d / f).exists():
                row |= json.loads((d / f).read_text())
        rows.append(row)
        for name, fn in (("frame_auprc", average_precision), ("frame_auroc", auroc)):
            ci = group_bootstrap(
                s, lambda x, fn=fn: fn(x["label"], x["image_score"]), n=a.bootstrap
            )
            cis.append({"model": m, "metric": name, **ci})
    ran = [r for r in rows if r["status"] == "ok"]
    board = rank(ran, gates) if ran else pd.DataFrame(rows)
    board.to_csv(out / "leaderboard.csv", index=False)
    pd.DataFrame(cis).to_csv(out / "confidence_intervals.csv", index=False)
    (out / "metrics.json").write_text(json.dumps(rows, indent=2, default=str))
    if ran:
        top = top_candidates(board)
        top.to_csv(out / "candidates.csv", index=False)
        print(top[["model", "score", "status"]].to_string(index=False))
    print(board.to_string(index=False))


if __name__ == "__main__":
    main()
