"""MLflow logging and the champion/rollback registry (spec M7.4).

MLflow is optional: without it (or without a tracking URI) runs are only written locally.
The champion alias is assigned only when every release gate passed, and the previous
champion is kept so rollback restores an exact model, image and config.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path


def log_run(summary: dict, artifacts: list[str | Path] = (), experiment: str = "visioninspect"):
    try:
        import mlflow
    except ImportError:
        return None
    mlflow.set_experiment(experiment)
    with mlflow.start_run(run_name=summary.get("model")) as run:
        flat = {
            k: v
            for k, v in summary.get("config", {}).items()
            if isinstance(v, int | float | str | bool)
        }
        mlflow.log_params(flat)
        env = summary.get("environment", {})
        mlflow.set_tags({"git_sha": env.get("git_sha"), "device": summary.get("device")})
        for i, h in enumerate(summary.get("history", [])):
            mlflow.log_metrics({k: v for k, v in h.items() if isinstance(v, int | float)}, step=i)
        mlflow.log_metrics(
            {
                k: v
                for k, v in summary.items()
                if k.startswith("val_") and isinstance(v, int | float)
            }
        )
        for a in artifacts:
            mlflow.log_artifact(str(a))
        return run.info.run_id


class Registry:
    """File-backed champion registry: {champion, previous, history}."""

    def __init__(self, path: str | Path = "artifacts/registry.json"):
        self.path = Path(path)
        self.data = (
            json.loads(self.path.read_text())
            if self.path.exists()
            else {"champion": None, "previous": None, "history": []}
        )

    def _save(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self.data, indent=2))

    def promote(self, release: dict, gates_passed: bool, approved_by: str | None) -> dict:
        """``release`` holds model_version, artifact_sha256, image_digest, config_sha."""
        if not gates_passed:
            raise PermissionError("release gates not passed; promotion refused")
        if not approved_by:
            raise PermissionError("manual approval is required for promotion")
        rec = {**release, "approved_by": approved_by, "promoted_utc": datetime.now(UTC).isoformat()}
        self.data["previous"] = self.data["champion"]
        self.data["champion"] = rec
        self.data["history"].append({"action": "promote", **rec})
        self._save()
        return rec

    def rollback(self, reason: str) -> dict:
        prev = self.data["previous"]
        if prev is None:
            raise LookupError("no previous champion to roll back to")
        self.data["history"].append(
            {
                "action": "rollback",
                "from": self.data["champion"],
                "to": prev,
                "reason": reason,
                "utc": datetime.now(UTC).isoformat(),
            }
        )
        self.data["champion"], self.data["previous"] = prev, None
        self._save()
        return prev
