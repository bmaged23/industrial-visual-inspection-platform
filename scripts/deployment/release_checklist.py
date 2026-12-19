"""Release checklist for external publication (spec M7.7). Dry run by default.

Publishing to Hugging Face Hub, Docker Hub or Roboflow needs the owner's explicit approval,
a license check and credentials supplied through the proper channel (CI secrets). This
script only verifies that the evidence exists and prints what would be published; it never
uploads anything unless --execute is given AND the gates file says the release passed.
"""

import argparse
import json
import sys
from pathlib import Path

REQUIRED = [
    "reports/metrics/leaderboard.csv",
    "reports/metrics/confidence_intervals.csv",
    "configs/thresholds.yaml",
    "docs/decision.md",
]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--execute", action="store_true")
    a = ap.parse_args(argv)
    missing = [p for p in REQUIRED if not Path(p).exists()]
    gate = Path("reports/metrics/gate_result.json")
    passed = gate.exists() and json.loads(gate.read_text()).get("gates_passed") is True
    print(
        json.dumps(
            {
                "missing_evidence": missing,
                "release_gates_passed": passed,
                "license_dataset": "CC-BY-4.0 (attribution required)",
                "would_publish": [
                    "Docker Hub image (via release.yml)",
                    "Hugging Face model cards and weights",
                    "Roboflow YOLOv8 weights (only if authorised)",
                ],
            },
            indent=2,
        )
    )
    if a.execute:
        if missing or not passed:
            print("refusing: evidence missing or gates not passed", file=sys.stderr)
            return 1
        print("publication steps are run by release.yml with owner approval", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
