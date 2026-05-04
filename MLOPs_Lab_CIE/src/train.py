"""
Task 1: Train SVR (Scaled) and RandomForest; track with MLflow; save best by MAE.
"""
from __future__ import annotations

import json
import pickle
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "training_data.csv"
RESULTS_DIR = BASE_DIR / "results"
MODELS_DIR = BASE_DIR / "models"
RUN_ID_FILE = MODELS_DIR / "run_id.txt"
BEST_TYPE_FILE = MODELS_DIR / "best_model_type.txt"
STEP1_JSON = RESULTS_DIR / "step1_s1.json"
TARGET = "diagnosis_time_min"
EXPERIMENT_NAME = "optiscan-diagnosis-time-min"


def _rmse(y_true, y_pred) -> float:
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    out: dict = {"status": "error", "error": None}

    try:
        mlflow.set_tracking_uri((BASE_DIR / "mlruns").resolve().as_uri())
        mlflow.set_experiment(EXPERIMENT_NAME)

        df = pd.read_csv(DATA_PATH)
        feature_cols = [c for c in df.columns if c != TARGET]
        X = df[feature_cols]
        y = df[TARGET]

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )

        models_spec = {
            "SVR": Pipeline(
                [
                    ("scaler", StandardScaler()),
                    ("svr", SVR(kernel="rbf", C=1.0, epsilon=0.1)),
                ]
            ),
            "RandomForestRegressor": RandomForestRegressor(
                n_estimators=120,
                max_depth=None,
                random_state=42,
                n_jobs=-1,
            ),
        }

        metrics_by_name: dict[str, dict[str, float]] = {}
        run_ids: dict[str, str] = {}
        fitted: dict[str, object] = {}

        for name, est in models_spec.items():
            with mlflow.start_run(description=f"Train {name}") as run:
                est.fit(X_train, y_train)
                pred = est.predict(X_test)
                mae = float(mean_absolute_error(y_test, pred))
                rmse = _rmse(y_test, pred)
                r2 = float(r2_score(y_test, pred))

                mlflow.set_tag("priority", "high")
                mlflow.log_param("model_name", name)
                mlflow.log_param("test_size", 0.2)
                mlflow.log_param("random_state", 42)
                mlflow.log_metrics(
                    {"mae": mae, "rmse": rmse, "r2": r2},
                )
                mlflow.sklearn.log_model(est, artifact_path="model")

                metrics_by_name[name] = {"mae": mae, "rmse": rmse, "r2": r2}
                run_ids[name] = run.info.run_id
                fitted[name] = est

        best_name = min(metrics_by_name, key=lambda k: metrics_by_name[k]["mae"])
        best_run_id = run_ids[best_name]
        best_est = fitted[best_name]

        RUN_ID_FILE.write_text(best_run_id, encoding="utf-8")
        BEST_TYPE_FILE.write_text(best_name, encoding="utf-8")

        model_path = MODELS_DIR / "best_model.pkl"
        with open(model_path, "wb") as f:
            pickle.dump(best_est, f)

        out = {
            "status": "success",
            "experiment_name": EXPERIMENT_NAME,
            "mlflow_tag_priority": "high",
            "test_size": 0.2,
            "random_state": 42,
            "target_column": TARGET,
            "feature_columns": feature_cols,
            "models_evaluated": metrics_by_name,
            "best_model": best_name,
            "best_run_id": best_run_id,
            "best_metrics": metrics_by_name[best_name],
            "saved_model_path": str(model_path.relative_to(BASE_DIR)).replace("\\", "/"),
            "run_id_file": str(RUN_ID_FILE.relative_to(BASE_DIR)).replace("\\", "/"),
            "error": None,
        }
    except Exception as exc:  # noqa: BLE001
        out["error"] = str(exc)
        out["status"] = "error"

    STEP1_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
