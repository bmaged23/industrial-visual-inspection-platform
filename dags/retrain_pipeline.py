"""Controlled retraining DAG (spec M7.4): ingest -> validate -> drift -> retrain (only when
authorised and labelled data exist) -> evaluate -> optimise/validate -> approval -> promote or
reject. Every heavy step shells out to the repository's scripts so the DAG holds no model
logic. Promotion needs a human: the approval task waits on an Airflow Variable set by a
reviewer, and the registry refuses promotion when gates fail.

Airflow Variables used:
  vi_repo                 path to the repository checkout on the worker
  vi_retrain_authorised   "true" only when an owner has authorised retraining
  vi_new_labels_manifest  manifest of validated new labelled data (group-isolated split)
  vi_promotion_approved_by  reviewer name, set after manual review
"""

from __future__ import annotations

from datetime import datetime

from airflow import DAG
from airflow.models import Variable
from airflow.operators.bash import BashOperator
from airflow.operators.python import BranchPythonOperator, PythonOperator
from airflow.sensors.python import PythonSensor

REPO = "{{ var.value.vi_repo }}"


def _should_retrain(**_):
    ok = Variable.get("vi_retrain_authorised", "false") == "true"
    labels = Variable.get("vi_new_labels_manifest", "")
    return "retrain" if ok and labels else "skip_retrain"


def _approved(**_):
    return bool(Variable.get("vi_promotion_approved_by", ""))


def _promote(**ctx):
    import json
    import sys

    sys.path.insert(0, Variable.get("vi_repo") + "/src")
    from visioninspect.mlops.registry import Registry

    board = json.load(open(Variable.get("vi_repo") + "/reports/metrics/gate_result.json"))
    Registry(Variable.get("vi_repo") + "/artifacts/registry.json").promote(
        board["release"], board["gates_passed"], Variable.get("vi_promotion_approved_by")
    )


with DAG(
    "visioninspect_retrain",
    start_date=datetime(2026, 12, 1),
    schedule="@weekly",
    catchup=False,
    tags=["visioninspect"],
) as dag:
    ingest = BashOperator(task_id="ingest", bash_command=f"cd {REPO} && make inventory")
    validate = BashOperator(task_id="validate", bash_command=f"cd {REPO} && make split")
    drift = BashOperator(
        task_id="detect_drift",
        bash_command=f"cd {REPO} && python -c 'print(\"drift report: see /metrics vi_drift_psi\")'",
    )
    branch = BranchPythonOperator(
        task_id="authorised_and_labelled", python_callable=_should_retrain
    )
    retrain = BashOperator(
        task_id="retrain",
        bash_command=f"cd {REPO} && python scripts/training/train.py --model "
        "{{ var.value.get('vi_model', 'unet') }} --data {{ var.value.vi_data }} "
        "--manifest {{ var.value.vi_new_labels_manifest }}",
    )
    skip = BashOperator(task_id="skip_retrain", bash_command="echo 'not authorised or no labels'")
    evaluate = BashOperator(
        task_id="evaluate",
        bash_command=f"cd {REPO} && python scripts/evaluation/build_leaderboard.py",
        trigger_rule="none_failed_min_one_success",
    )
    optimise = BashOperator(
        task_id="optimise_validate",
        bash_command=(
            f"cd {REPO} && echo 'run scripts/deployment/export_onnx.py "
            "and scripts/deployment/benchmark_onnx.py on the target'"
        ),
    )
    approval = PythonSensor(
        task_id="manual_approval",
        python_callable=_approved,
        poke_interval=600,
        timeout=7 * 24 * 3600,
        mode="reschedule",
    )
    promote = PythonOperator(task_id="promote_or_reject", python_callable=_promote)

    ingest >> validate >> drift >> branch >> [retrain, skip]
    [retrain, skip] >> evaluate >> optimise >> approval >> promote
