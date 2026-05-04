"""
Task 2: Register the best training run as a Model Registry version.
"""
from __future__ import annotations

import json
from pathlib import Path

import mlflow

BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = BASE_DIR / "models"
RUN_ID_FILE = MODELS_DIR / "run_id.txt"
RESULTS_DIR = BASE_DIR / "results"
STEP2_JSON = RESULTS_DIR / "step2_s6.json"

REGISTERED_NAME = "optiscan-diagnosis-time-min-predictor"


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out: dict = {"status": "error", "error": None}

    try:
        mlflow.set_tracking_uri((BASE_DIR / "mlruns").resolve().as_uri())

        if not RUN_ID_FILE.is_file():
            raise FileNotFoundError(f"Missing run id file: {RUN_ID_FILE}")

        run_id = RUN_ID_FILE.read_text(encoding="utf-8").strip()
        model_uri = f"runs:/{run_id}/model"

        mv = mlflow.register_model(model_uri=model_uri, name=REGISTERED_NAME)

        out = {
            "status": "success",
            "registered_model_name": REGISTERED_NAME,
            "version": int(mv.version),
            "run_id": run_id,
            "model_uri": model_uri,
            "error": None,
        }
    except Exception as exc:  # noqa: BLE001
        out["error"] = str(exc)
        out["status"] = "error"

    STEP2_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
