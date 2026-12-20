"""Publish the deployed models and the live demo to the Hugging Face Hub (run by cd.yml).

Model repo <user>/visioninspect-fabric-defects: yolov8n.onnx, unet.onnx, deploy.yaml, the model
  card (docs/model_card.md) and the reports it cites.
Space <user>/visioninspect-demo: space/app.py (Gradio), the visioninspect package, example frames.

The token comes from the HF_TOKEN environment variable (a GitHub Actions secret); it is never
printed or written to disk. --dry-run lists what would be uploaded.

  HF_TOKEN=... python scripts/deployment/publish_huggingface.py --user NAME \
      --models artifacts/deploy --examples space/examples
"""

import argparse
import os
import shutil
import tempfile
from pathlib import Path

MODEL_REPO = "visioninspect-fabric-defects"
SPACE_REPO = "visioninspect-demo"
REPORTS = [
    "reports/deploy/deploy_report.json",
    "reports/deploy/test_replay.json",
    "reports/metrics/model_comparison.csv",
    "reports/thresholds/recommended_alarm.yaml",
]


def stage_model(models: Path, out: Path) -> Path:
    out.mkdir(parents=True)
    for f in ("yolov8n.onnx", "unet.onnx"):
        shutil.copy(models / f, out / f)
    shutil.copy("configs/deploy.yaml", out / "deploy.yaml")
    shutil.copy("docs/model_card.md", out / "README.md")
    for r in REPORTS:
        if Path(r).exists():
            (out / r).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(r, out / r)
    return out


def stage_space(model_id: str, examples: Path | None, out: Path) -> Path:
    shutil.copytree("space", out)
    shutil.copytree(
        "src/visioninspect",
        out / "visioninspect",
        ignore=shutil.ignore_patterns("__pycache__", "dags"),
    )
    app = out / "app.py"
    app.write_text(app.read_text().replace("SPACE_MODEL_REPO", model_id))
    if examples and examples.exists():
        shutil.copytree(examples, out / "examples", dirs_exist_ok=True)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--user", required=True)
    ap.add_argument("--models", default="artifacts/deploy")
    ap.add_argument("--examples", default="space/examples")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument(
        "--no-space", dest="space", action="store_false", help="upload the model repo only"
    )
    a = ap.parse_args(argv)
    model_id, space_id = f"{a.user}/{MODEL_REPO}", f"{a.user}/{SPACE_REPO}"
    tmp = Path(tempfile.mkdtemp())
    mdir = stage_model(Path(a.models), tmp / "model")
    sdir = stage_space(model_id, Path(a.examples), tmp / "space")
    for name, d in (("model", mdir), ("space", sdir)):
        files = sorted(p.relative_to(d) for p in d.rglob("*") if p.is_file())
        size = sum((d / f).stat().st_size for f in files) / 2**20
        print(f"{name}: {len(files)} files, {size:.1f} MB")
    if a.dry_run:
        return
    from huggingface_hub import HfApi

    token = os.environ["HF_TOKEN"]
    api = HfApi(token=token)
    api.create_repo(model_id, repo_type="model", exist_ok=True)
    api.upload_folder(
        repo_id=model_id, folder_path=str(mdir), commit_message="Deployed YOLOv8n + U-Net"
    )
    print(f"model: https://huggingface.co/{model_id}")
    if not a.space:
        return
    from huggingface_hub.errors import HfHubHTTPError

    try:
        api.create_repo(space_id, repo_type="space", space_sdk="gradio", exist_ok=True)
    except HfHubHTTPError as e:
        if e.response is not None and e.response.status_code == 402:
            # Hugging Face hosts Gradio Spaces on free hardware only for PRO accounts.
            print("::warning::Space not created: Gradio Spaces need a Hugging Face PRO account")
            return
        raise
    api.upload_folder(
        repo_id=space_id, repo_type="space", folder_path=str(sdir), commit_message="Demo"
    )
    print(f"space: https://huggingface.co/spaces/{space_id}")


if __name__ == "__main__":
    main()
