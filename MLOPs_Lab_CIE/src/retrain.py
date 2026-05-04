"""
Task 4: Combine old + new data, retrain same model family, compare vs live champion.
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
TRAIN_PATH = BASE_DIR / "data" / "training_data.csv"
NEW_PATH = BASE_DIR / "data" / "new_data.csv"
RESULTS_DIR = BASE_DIR / "results"
MODELS_DIR = BASE_DIR / "models"
BEST_TYPE_FILE = MODELS_DIR / "best_model_type.txt"
STEP4_JSON = RESULTS_DIR / "step4_s8.json"
TARGET = "diagnosis_time_min"
REGISTERED_NAME = "optiscan-diagnosis-time-min-predictor"
EXPERIMENT_NAME = "optiscan-diagnosis-time-min"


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
            random_state=42,
            n_jobs=-1,
        )
    raise ValueError(f"Unknown model type: {model_type}")


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out: dict = {"status": "error", "error": None}

    try:
        mlflow.set_tracking_uri((BASE_DIR / "mlruns").resolve().as_uri())
        mlflow.set_experiment(EXPERIMENT_NAME)
        client = MlflowClient()

        if not BEST_TYPE_FILE.is_file():
            raise FileNotFoundError(f"Missing {BEST_TYPE_FILE}; run train.py first.")

        model_type = BEST_TYPE_FILE.read_text(encoding="utf-8").strip()

        df_old = pd.read_csv(TRAIN_PATH)
        df_new = pd.read_csv(NEW_PATH)
        df = pd.concat([df_old, df_new], axis=0, ignore_index=True)

        feature_cols = [c for c in df.columns if c != TARGET]
        X = df[feature_cols]
        y = df[TARGET]

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )

        champion_uri = f"models:/{REGISTERED_NAME}@live"
        champion = mlflow.sklearn.load_model(champion_uri)
        champ_pred = champion.predict(X_test)
        champion_mae = float(mean_absolute_error(y_test, champ_pred))

        retrained = _build_estimator(model_type)
        retrained.fit(X_train, y_train)
        retr_pred = retrained.predict(X_test)
        retrained_mae = float(mean_absolute_error(y_test, retr_pred))

        mae_improvement = float(champion_mae - retrained_mae)
        should_promote = mae_improvement >= 1.0

        new_run_id: str | None = None
        new_version: int | None = None

        if should_promote:
            with mlflow.start_run(description="Retrain promotion candidate") as run:
                mlflow.set_tag("priority", "high")
                mlflow.log_param("model_name", model_type)
                mlflow.log_param("retrain", True)
                mlflow.log_param("test_size", 0.2)
                mlflow.log_param("random_state", 42)
                mlflow.log_metrics(
                    {
                        "mae": retrained_mae,
                        "champion_mae": champion_mae,
                        "mae_improvement": mae_improvement,
                    }
                )
                mlflow.sklearn.log_model(retrained, artifact_path="model")
                new_run_id = run.info.run_id

            assert new_run_id is not None
            mv = mlflow.register_model(
                model_uri=f"runs:/{new_run_id}/model",
                name=REGISTERED_NAME,
            )
            new_version = int(mv.version)
            client.set_registered_model_alias(REGISTERED_NAME, "live", new_version)

        out = {
            "status": "success",
            "registered_model_name": REGISTERED_NAME,
            "model_type": model_type,
            "combined_rows": int(len(df)),
            "test_size": 0.2,
            "random_state": 42,
            "champion_uri": champion_uri,
            "champion_mae": champion_mae,
            "retrained_mae": retrained_mae,
            "mae_improvement": mae_improvement,
            "promotion_threshold_mae": 1.0,
            "promoted": bool(should_promote),
            "new_run_id": new_run_id,
            "new_registry_version": new_version,
            "error": None,
        }
    except Exception as exc:  # noqa: BLE001
        out["error"] = str(exc)
        out["status"] = "error"

    STEP4_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
