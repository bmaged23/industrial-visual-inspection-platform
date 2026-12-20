"""Model regression gate: replay a fixed labelled validation clip and compare with a baseline.

CI runs this on every pull request and before every image push. The clip (release asset
``eval_clip.zip``: ``clip/<sequence>/<frame>.png``, ``masks/`` and ``labels.csv``) holds
validation frames only; the baseline (configs/regression_baseline.json) was recorded with the
models-v1.0.0 models. The pass bars are in configs/gates.yaml under ``regression``. Fails (exit 1)
when the deployed pipeline catches fewer defect events, raises more false alarms, ranks frames
worse, drifts from the reference ONNX scores, or exceeds the CPU latency budget.

    python scripts/evaluation/regression_gate.py --clip eval_clip.zip \
        --yolo artifacts/deploy/yolov8n.onnx --unet artifacts/deploy/unet.onnx
    # record a new baseline (only for a new, reviewed model release):
    python scripts/evaluation/regression_gate.py ... --write-baseline
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from visioninspect.data.frames import FrameStore
from visioninspect.data.labels import DEFECT_CODES, LABELS
from visioninspect.evaluation.deployment import replay_pipeline, score_replay
from visioninspect.evaluation.events import ground_truth_events
from visioninspect.inference.pipeline import DeployConfig, load_pipeline
from visioninspect.metrics.ranking import auroc, average_precision


def sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def clip_frames(store: FrameStore, root: Path) -> pd.DataFrame:
    """Manifest-like frame table of the clip, from each sequence's labels.csv."""
    if root.is_file():
        names = set(zipfile.ZipFile(root).namelist())
        csvs = sorted(n for n in names if n.startswith("clip/") and n.endswith("/labels.csv"))
    else:
        names = {p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()}
        csvs = sorted(n for n in names if n.endswith("/labels.csv"))
    rows = []
    for c in csvs:
        seq_dir = c.rsplit("/", 1)[0]
        lab = pd.read_csv(io.BytesIO(store.read_bytes(c)))
        for r in lab.itertuples():
            mask = f"{seq_dir}/masks/{r.frame:06d}.png"
            code = int(r.Label)
            rows.append(
                {
                    "sequence_id": seq_dir.split("/")[-1],
                    "frame_index": int(r.frame),
                    "binary_label": int(code in DEFECT_CODES),
                    "label_name": LABELS.get(code, "unknown"),
                    "image_path": f"{seq_dir}/{r.frame:06d}.png",
                    "defect_mask_path": mask if mask in names else None,
                }
            )
    if not rows:
        raise SystemExit(f"no clip/<sequence>/labels.csv found in {root}")
    return pd.DataFrame(rows)


def measure(a) -> dict:
    root = Path(a.clip)
    store = FrameStore(root)
    frames = clip_frames(store, root)
    cfg = DeployConfig.from_yaml(a.deploy)
    pipe = load_pipeline(a.yolo, a.unet, cfg, threads=a.threads)
    rep = replay_pipeline(pipe, frames, store, progress_every=250)
    m = score_replay(rep, ground_truth_events(frames, store), frames)
    keys = sorted(rep.per_frame)
    y = np.array([rep.per_frame[k]["y"] for k in keys])
    s = np.array([rep.per_frame[k]["score"] for k in keys])
    return {
        "clip": {"frames": int(len(frames)), "defect_frames": int(y.sum()),
                 "sequences": sorted(frames["sequence_id"].unique().tolist())},
        "models": {"yolov8n.onnx": sha256(a.yolo), "unet.onnx": sha256(a.unet)},
        "events_true": m["events_true"],
        "events_caught": m["events_caught"],
        "false_events": m["false_events"],
        "frame_auroc": auroc(y, s),
        "frame_ap": average_precision(y, s),
        "frames_flagged": m["frames_flagged"],
        "cpu_pipeline_ms_p50": m["pipeline_ms_p50"],
        "by_defect_type": m["by_defect_type"],
        "reference_scores": {f"{q}:{f}": round(float(v), 6)
                             for (q, f), v in zip(keys, s, strict=True)},
    }  # fmt: skip


def check(cur: dict, base: dict, bars: dict) -> list[tuple[str, str, str, bool]]:
    """Rows of (gate, pass bar, measured, passed)."""
    same_models = cur["models"] == base["models"]
    lat_bar = bars["cpu_p50_ms_max"]
    rows = [
        ("Defect events caught", f">= {base['events_caught'] - bars['events_caught_drop_max']}"
         f" of {base['events_true']}", f"{cur['events_caught']} of {cur['events_true']}",
         cur["events_caught"] >= base["events_caught"] - bars["events_caught_drop_max"]),
        ("False alarms", f"<= {base['false_events'] + bars['false_events_rise_max']}",
         str(cur["false_events"]),
         cur["false_events"] <= base["false_events"] + bars["false_events_rise_max"]),
        ("Frame AUROC", f">= {base['frame_auroc'] - bars['frame_auroc_drop_max']:.4f}",
         f"{cur['frame_auroc']:.4f}",
         cur["frame_auroc"] >= base["frame_auroc"] - bars["frame_auroc_drop_max"]),
        ("Frame AP", f">= {base['frame_ap'] - bars['frame_ap_drop_max']:.4f}",
         f"{cur['frame_ap']:.4f}", cur["frame_ap"] >= base["frame_ap"] - bars["frame_ap_drop_max"]),
        ("CPU pipeline p50", f"<= {lat_bar:.0f} ms", f"{cur['cpu_pipeline_ms_p50']:.0f} ms",
         cur["cpu_pipeline_ms_p50"] <= lat_bar),
    ]  # fmt: skip
    if same_models:
        ref = base["reference_scores"]
        drift = max(abs(v - ref.get(k, np.inf)) for k, v in cur["reference_scores"].items())
        bar = bars["onnx_score_drift_max"]
        rows.append(("ONNX score drift (same models)", f"<= {bar:g}", f"{drift:.2e}", drift <= bar))
    else:
        rows.append(("ONNX score drift", "same models only", "new models: skipped", True))
    return rows


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--clip", required=True, help="eval_clip.zip or the folder holding clip/")
    ap.add_argument("--yolo", default="artifacts/deploy/yolov8n.onnx")
    ap.add_argument("--unet", default="artifacts/deploy/unet.onnx")
    ap.add_argument("--deploy", default="configs/deploy.yaml")
    ap.add_argument("--gates", default="configs/gates.yaml")
    ap.add_argument("--baseline", default="configs/regression_baseline.json")
    ap.add_argument("--report", default="reports/regression/report.json")
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--write-baseline", action="store_true")
    a = ap.parse_args(argv)
    cur = measure(a)
    if a.write_baseline:
        Path(a.baseline).write_text(json.dumps(cur, indent=1) + "\n")
        print(f"baseline written to {a.baseline}")
        return 0
    base = json.loads(Path(a.baseline).read_text())
    bars = yaml.safe_load(Path(a.gates).read_text())["regression"]
    rows = check(cur, base, bars)
    ok = all(r[3] for r in rows)
    table = "| Gate | Pass bar | Measured | Result |\n|---|---|---|---|\n" + "".join(
        f"| {g} | {b} | {m} | {'pass' if p else 'FAIL'} |\n" for g, b, m, p in rows
    )
    head = f"### Model regression gate: {'PASSED' if ok else 'FAILED'}\n\n"
    print(head + table)
    if os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a") as fh:
            fh.write(head + table)
    out = Path(a.report)
    out.parent.mkdir(parents=True, exist_ok=True)
    cur = {k: v for k, v in cur.items() if k != "reference_scores"}
    out.write_text(json.dumps({"passed": ok, "gates": rows, "measured": cur}, indent=1))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
