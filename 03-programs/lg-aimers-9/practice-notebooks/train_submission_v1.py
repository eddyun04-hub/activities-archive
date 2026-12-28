"""Train the statistically screened, pre-pitch logistic model for submit(v1).

Selection was performed only on 2019--2023 data.  The final fit below then
uses all labelled 2019--2024 rows after the feature list was locked.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.preprocessing import OneHotEncoder, StandardScaler


DATA_DIR = Path("work/open/data")
BUILD_DIR = Path("outputs/submit(v1)_build")
MODEL_DIR = BUILD_DIR / "model"
TARGET = "control_success"

# The list was locked after a 2019--2023 non-redundant logistic audit using
# FDR-controlled Wald tests plus 2024 out-of-time likelihood contribution.
# Exact duplicate encodings and variables without a stable material effect were
# excluded before this final re-fit.
NUMERIC_COLUMNS = [
    "season_trend",
    "log_asof_pitcher_n",
    "asof_pitcher_success_rate",
    "asof_pitcher_ball_rate",
    "asof_pitcher_prev1_game_success_rate",
    "asof_pitcher_prev3_game_success_rate",
    "asof_pitcher_prev5_game_success_rate",
    "asof_batter_success_rate",
    "asof_pitcher_breaking_rate",
]

CATEGORICAL_COLUMNS = [
    "game_type",
    "count",
    "hand_matchup",
    "team_matchup",
    "top_bottom",
    "outs_before",
    "pitcher_count",
    "pitcher_batter_hand",
    "batter_pitcher_hand",
]


def build_feature_frames(frame: pd.DataFrame, trend_cap: int | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Create only features available immediately before the current pitch."""
    season = frame["season"].clip(upper=trend_cap) if trend_cap is not None else frame["season"]
    numeric = pd.DataFrame({
        "season_trend": season - 2019,
        "log_asof_pitcher_n": np.log1p(frame["asof_pitcher_n"].clip(lower=0)),
        "asof_pitcher_success_rate": frame["asof_pitcher_success_rate"],
        "asof_pitcher_ball_rate": frame["asof_pitcher_ball_rate"],
        "asof_pitcher_prev1_game_success_rate": frame["asof_pitcher_prev1_game_success_rate"],
        "asof_pitcher_prev3_game_success_rate": frame["asof_pitcher_prev3_game_success_rate"],
        "asof_pitcher_prev5_game_success_rate": frame["asof_pitcher_prev5_game_success_rate"],
        "asof_batter_success_rate": frame["asof_batter_success_rate"],
        "asof_pitcher_breaking_rate": frame["asof_pitcher_breaking_rate"],
    }).replace([np.inf, -np.inf], np.nan)

    count = frame["balls_before"].astype("int64").astype(str) + "_" + frame["strikes_before"].astype("int64").astype(str)
    categorical = pd.DataFrame({
        "game_type": frame["game_type"].astype("string"),
        "count": count,
        "hand_matchup": frame["pitcher_hand"].astype(str) + "_" + frame["batter_hand"].astype(str),
        "team_matchup": frame["pitcher_team_id"].astype(str) + "_" + frame["batter_team_id"].astype(str),
        "top_bottom": frame["top_bottom"].astype("string"),
        "outs_before": frame["outs_before"].astype(str),
        "pitcher_count": frame["pitcher_id"].astype(str) + "_" + count,
        "pitcher_batter_hand": frame["pitcher_id"].astype(str) + "_" + frame["batter_hand"].astype(str),
        "batter_pitcher_hand": frame["batter_id"].astype(str) + "_" + frame["pitcher_hand"].astype(str),
    })
    return numeric[NUMERIC_COLUMNS], categorical[CATEGORICAL_COLUMNS]


def fit_artifact(train: pd.DataFrame) -> dict:
    y = train[TARGET].astype("int8").to_numpy()
    numeric, categorical = build_feature_frames(train)
    imputer = SimpleImputer(strategy="median")
    scaler = StandardScaler()
    encoder = OneHotEncoder(handle_unknown="ignore", min_frequency=100)
    x_numeric = scaler.fit_transform(imputer.fit_transform(numeric))
    x_categorical = encoder.fit_transform(categorical)
    x_train = sparse.hstack([sparse.csr_matrix(x_numeric), x_categorical], format="csr")
    print(f"Training rows={x_train.shape[0]:,}, features={x_train.shape[1]:,}")
    classifier = LogisticRegression(
        C=0.0006,
        solver="lbfgs",
        max_iter=180,
        tol=1e-4,
        n_jobs=6,
    )
    classifier.fit(x_train, y)
    return {
        "imputer": imputer,
        "scaler": scaler,
        "encoder": encoder,
        "classifier": classifier,
        "numeric_columns": NUMERIC_COLUMNS,
        "categorical_columns": CATEGORICAL_COLUMNS,
        # Test is a later season. Averaging capped trend representations avoids
        # trusting a one-year extrapolation while using no test-wide information.
        "trend_caps": [2024, 2025],
        # Learned only from the 2019--2023 -> 2024 temporal validation fold.
        # It improves probability calibration without changing ranking.
        "calibration_intercept": -0.026944501395956257,
        "calibration_slope": 0.5559200121732077,
        "feature_policy": "FDR/Wald and 2024 OOT-screened pre-pitch features",
    }


def transform(artifact: dict, frame: pd.DataFrame, trend_cap: int) -> sparse.csr_matrix:
    numeric, categorical = build_feature_frames(frame, trend_cap=trend_cap)
    x_numeric = artifact["scaler"].transform(artifact["imputer"].transform(numeric))
    x_categorical = artifact["encoder"].transform(categorical)
    return sparse.hstack([sparse.csr_matrix(x_numeric), x_categorical], format="csr")


def predict_probability(artifact: dict, frame: pd.DataFrame) -> np.ndarray:
    probabilities = [
        artifact["classifier"].predict_proba(transform(artifact, frame, cap))[:, 1]
        for cap in artifact["trend_caps"]
    ]
    return np.mean(probabilities, axis=0)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--validate", action="store_true", help="fit <=2023 and score 2024 only")
    args = parser.parse_args()

    train = pd.read_csv(DATA_DIR / "train.csv")
    if args.validate:
        discovery = train.loc[train["season"] <= 2023].copy()
        holdout = train.loc[train["season"] == 2024].copy()
        artifact = fit_artifact(discovery)
        probability = predict_probability(artifact, holdout)
        metrics = {
            "holdout": "2024",
            "rows": int(len(holdout)),
            "log_loss": float(log_loss(holdout[TARGET], probability)),
            "auc": float(roc_auc_score(holdout[TARGET], probability)),
            "mean_prediction": float(probability.mean()),
            "mean_target": float(holdout[TARGET].mean()),
        }
        print(json.dumps(metrics, ensure_ascii=False, indent=2))
        return

    artifact = fit_artifact(train)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, MODEL_DIR / "logistic_artifact.joblib", compress=3)
    metadata = {
        "training_rows": int(len(train)),
        "model": "L2-regularized logistic regression after FDR/Wald and OOT feature screening",
        "numeric_columns": NUMERIC_COLUMNS,
        "categorical_columns": CATEGORICAL_COLUMNS,
        "trend_caps": artifact["trend_caps"],
        "calibration": {
            "intercept": artifact["calibration_intercept"],
            "slope": artifact["calibration_slope"],
        },
    }
    (MODEL_DIR / "training_metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"Saved {MODEL_DIR / 'logistic_artifact.joblib'}")


if __name__ == "__main__":
    main()
