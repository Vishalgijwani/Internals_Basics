"""
Task 3: Train comparison model (random_state=99 where applicable), register v2, alias live.
"""
from __future__ import annotations

import json
from pathlib import Path

import mlflow
import pandas as pd
from mlflow.tracking import MlflowClient
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "training_data.csv"
RESULTS_DIR = BASE_DIR / "results"
MODELS_DIR = BASE_DIR / "models"
BEST_TYPE_FILE = MODELS_DIR / "best_model_type.txt"
STEP3_JSON = RESULTS_DIR / "step3_s7.json"
TARGET = "diagnosis_time_min"
REGISTERED_NAME = "optiscan-diagnosis-time-min-predictor"


def _build_estimator(model_type: str):
    if model_type == "SVR":
        return Pipeline(
            [
                ("scaler", StandardScaler()),
                ("svr", SVR(kernel="rbf", C=1.0, epsilon=0.1)),
            ]
        )
    if model_type == "RandomForestRegressor":
        return RandomForestRegressor(
            n_estimators=120,
            max_depth=None,
            random_state=99,
            n_jobs=-1,
        )
    raise ValueError(f"Unknown model type: {model_type}")


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out: dict = {"status": "error", "error": None}

    try:
        mlflow.set_tracking_uri((BASE_DIR / "mlruns").resolve().as_uri())
        client = MlflowClient()

        if not BEST_TYPE_FILE.is_file():
            raise FileNotFoundError(f"Missing {BEST_TYPE_FILE}; run train.py first.")

        model_type = BEST_TYPE_FILE.read_text(encoding="utf-8").strip()

        df = pd.read_csv(DATA_PATH)
        feature_cols = [c for c in df.columns if c != TARGET]
        X = df[feature_cols]
        y = df[TARGET]

        # Same split rule; random_state=99 for this stage per assignment.
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=99
        )

        est_v2 = _build_estimator(model_type)
        est_v2.fit(X_train, y_train)
        pred_v2 = est_v2.predict(X_test)
        mae_v2 = float(mean_absolute_error(y_test, pred_v2))

        m_uri_v1 = f"models:/{REGISTERED_NAME}/1"
        model_v1 = mlflow.sklearn.load_model(m_uri_v1)
        pred_v1 = model_v1.predict(X_test)
        mae_v1 = float(mean_absolute_error(y_test, pred_v1))

        new_run_id: str | None = None
        with mlflow.start_run(description=f"Promote candidate v2 ({model_type})") as run:
            mlflow.set_tag("priority", "high")
            mlflow.log_param("model_name", model_type)
            mlflow.log_param("random_state", 99)
            mlflow.log_param("stage", "promote_v2")
            mlflow.log_metrics({"mae": mae_v2})
            mlflow.sklearn.log_model(est_v2, artifact_path="model")
            new_run_id = run.info.run_id

        assert new_run_id is not None
        mv2 = mlflow.register_model(
            model_uri=f"runs:/{new_run_id}/model",
            name=REGISTERED_NAME,
        )
        version_2 = int(mv2.version)

        live_version = version_2 if mae_v2 < mae_v1 else 1
        client.set_registered_model_alias(REGISTERED_NAME, "live", live_version)

        out = {
            "status": "success",
            "registered_model_name": REGISTERED_NAME,
            "model_type": model_type,
            "split_random_state": 99,
            "test_size": 0.2,
            "version_1_mae": mae_v1,
            "version_2_mae": mae_v2,
            "version_2_run_id": new_run_id,
            "version_2_registry_version": version_2,
            "winner_is_version_2": bool(mae_v2 < mae_v1),
            "alias": "live",
            "live_version": int(live_version),
            "error": None,
        }
    except Exception as exc:  # noqa: BLE001
        out["error"] = str(exc)
        out["status"] = "error"

    STEP3_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
