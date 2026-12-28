"""Train the Brier-optimized, pre-pitch-only submit(v4) model.

This is a conservative extension of submit(v1): it retains the original
pre-pitch statistics and adds only fixed interaction/context features that
improved Brier error in both chronological validation seasons.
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
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.preprocessing import OneHotEncoder, StandardScaler


DATA_DIR = Path("work/open/data")
BUILD_DIR = Path("outputs/submit(v4)_build")
MODEL_DIR = BUILD_DIR / "model"
TARGET = "control_success"
HAND_VALUES = ["1_1", "1_2", "2_1", "2_2"]


BASE_NUMERIC_COLUMNS = [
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
RELIABILITY_COLUMNS = [
    "p_success_x_log_n",
    "p_ball_x_log_n",
    "b_success_x_log_n",
    "breaking_x_log_n",
    "p_success_sq",
    "p_ball_sq",
    "b_success_sq",
    "prev1_x_log_n",
    "prev3_x_log_n",
    "prev5_x_log_n",
]
HAND_RATE_COLUMNS = [
    f"{rate}_x_hand_{hand}"
    for rate in ["p_success", "p_ball", "b_success", "breaking"]
    for hand in HAND_VALUES
]
COUNT_RATE_COLUMNS = [
    f"{rate}_x_{state}"
    for rate in ["p_success", "p_ball", "b_success", "breaking"]
    for state in ["balls", "strikes"]
]
TRIPLE_RATE_COLUMNS = [
    f"{rate}_x_{state}_x_hand_{hand}"
    for rate in ["p_success", "p_ball", "b_success", "breaking"]
    for hand in HAND_VALUES
    for state in ["balls", "strikes"]
]
NUMERIC_COLUMNS = (
    BASE_NUMERIC_COLUMNS
    + RELIABILITY_COLUMNS
    + HAND_RATE_COLUMNS
    + COUNT_RATE_COLUMNS
    + TRIPLE_RATE_COLUMNS
)

BASE_CATEGORICAL_COLUMNS = [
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
GAME_CONTEXT_COLUMNS = [
    "base_state",
    "count_base",
    "count_outs",
    "count_hand",
    "inning_bin",
    "score_diff_pitcher_bin",
    "li_bin",
]
CATEGORICAL_COLUMNS = BASE_CATEGORICAL_COLUMNS + GAME_CONTEXT_COLUMNS


def _number(frame: pd.DataFrame, column: str) -> pd.Series:
    return pd.to_numeric(frame[column], errors="coerce")


def _bin(series: pd.Series, edges: list[float], labels: list[str]) -> pd.Series:
    return pd.cut(
        pd.to_numeric(series, errors="coerce"), bins=edges, labels=labels, right=False
    ).astype("string").fillna("missing")


def _score_bin(series: pd.Series) -> pd.Series:
    value = _number(pd.DataFrame({"value": series}), "value").clip(-10, 10)
    return pd.cut(
        value,
        bins=[-np.inf, -5, -2, 0, 1, 3, 6, np.inf],
        labels=["le5", "m4_m2", "m1_0", "p1", "p2_p3", "p4_p6", "ge7"],
        right=False,
    ).astype("string").fillna("missing")


def build_feature_frames(
    frame: pd.DataFrame, trend_cap: int | None = None
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Construct features fully known immediately before the current pitch."""
    season = _number(frame, "season")
    if trend_cap is not None:
        season = season.clip(upper=trend_cap)
    pitcher_n = _number(frame, "asof_pitcher_n").clip(lower=0)
    batter_n = _number(frame, "asof_batter_n").clip(lower=0)
    log_pitcher_n = np.log1p(pitcher_n)
    log_batter_n = np.log1p(batter_n)
    p_success = _number(frame, "asof_pitcher_success_rate")
    p_ball = _number(frame, "asof_pitcher_ball_rate")
    b_success = _number(frame, "asof_batter_success_rate")
    breaking = _number(frame, "asof_pitcher_breaking_rate")
    prev1 = _number(frame, "asof_pitcher_prev1_game_success_rate")
    prev3 = _number(frame, "asof_pitcher_prev3_game_success_rate")
    prev5 = _number(frame, "asof_pitcher_prev5_game_success_rate")
    balls = _number(frame, "balls_before")
    strikes = _number(frame, "strikes_before")
    outs = _number(frame, "outs_before")

    numeric = pd.DataFrame({
        "season_trend": season - 2019,
        "log_asof_pitcher_n": log_pitcher_n,
        "asof_pitcher_success_rate": p_success,
        "asof_pitcher_ball_rate": p_ball,
        "asof_pitcher_prev1_game_success_rate": prev1,
        "asof_pitcher_prev3_game_success_rate": prev3,
        "asof_pitcher_prev5_game_success_rate": prev5,
        "asof_batter_success_rate": b_success,
        "asof_pitcher_breaking_rate": breaking,
        # Historical rate reliability: low-sample rates receive less influence.
        "p_success_x_log_n": p_success * log_pitcher_n,
        "p_ball_x_log_n": p_ball * log_pitcher_n,
        "b_success_x_log_n": b_success * log_batter_n,
        "breaking_x_log_n": breaking * log_pitcher_n,
        "p_success_sq": p_success**2,
        "p_ball_sq": p_ball**2,
        "b_success_sq": b_success**2,
        "prev1_x_log_n": prev1 * log_pitcher_n,
        "prev3_x_log_n": prev3 * log_pitcher_n,
        "prev5_x_log_n": prev5 * log_pitcher_n,
    }, index=frame.index)

    hand = frame["pitcher_hand"].astype(str) + "_" + frame["batter_hand"].astype(str)
    for rate_name, rate in {
        "p_success": p_success,
        "p_ball": p_ball,
        "b_success": b_success,
        "breaking": breaking,
    }.items():
        for hand_value in HAND_VALUES:
            active_hand = (hand == hand_value).astype(float)
            numeric[f"{rate_name}_x_hand_{hand_value}"] = rate * active_hand
            # Count slopes differ by handedness; this is a fixed interaction,
            # not a target encoding or a test-frame aggregation.
            numeric[f"{rate_name}_x_balls_x_hand_{hand_value}"] = rate * balls * active_hand
            numeric[f"{rate_name}_x_strikes_x_hand_{hand_value}"] = rate * strikes * active_hand
        numeric[f"{rate_name}_x_balls"] = rate * balls
        numeric[f"{rate_name}_x_strikes"] = rate * strikes

    count = (
        balls.fillna(-1).astype("int64").astype(str)
        + "_"
        + strikes.fillna(-1).astype("int64").astype(str)
    )
    categorical = pd.DataFrame({
        "game_type": frame["game_type"].astype("string"),
        "count": count.astype("string"),
        "hand_matchup": hand.astype("string"),
        "team_matchup": frame["pitcher_team_id"].astype(str) + "_" + frame["batter_team_id"].astype(str),
        "top_bottom": frame["top_bottom"].astype("string"),
        "outs_before": outs.fillna(-1).astype("int64").astype(str),
        "pitcher_count": frame["pitcher_id"].astype(str) + "_" + count,
        "pitcher_batter_hand": frame["pitcher_id"].astype(str) + "_" + frame["batter_hand"].astype(str),
        "batter_pitcher_hand": frame["batter_id"].astype(str) + "_" + frame["pitcher_hand"].astype(str),
        # Fixed, non-data-adaptive game-state representations.
        "base_state": frame["base_state"].astype("string"),
        "count_base": count + "_" + frame["base_state"].astype(str),
        "count_outs": count + "_" + outs.fillna(-1).astype("int64").astype(str),
        "count_hand": count + "_" + hand,
        "inning_bin": _bin(_number(frame, "inning"), [-np.inf, 3, 6, 8, np.inf], ["early", "middle", "late", "extra"]),
        "score_diff_pitcher_bin": _score_bin(frame["score_diff_pitcher_team"]),
        "li_bin": _bin(_number(frame, "li").clip(lower=0, upper=8), [-np.inf, 0.7, 1.0, 1.5, 2.5, np.inf], ["low", "normal_low", "normal_high", "high", "very_high"]),
    }, index=frame.index)
    numeric = numeric.replace([np.inf, -np.inf], np.nan)
    return numeric[NUMERIC_COLUMNS], categorical[CATEGORICAL_COLUMNS]


def fit_artifact(train: pd.DataFrame) -> dict:
    y = train[TARGET].astype("int8").to_numpy()
    numeric, categorical = build_feature_frames(train)
    imputer = SimpleImputer(strategy="median")
    scaler = StandardScaler()
    encoder = OneHotEncoder(handle_unknown="ignore", min_frequency=200)
    x_numeric = scaler.fit_transform(imputer.fit_transform(numeric))
    x_categorical = encoder.fit_transform(categorical)
    x_train = sparse.hstack([sparse.csr_matrix(x_numeric), x_categorical], format="csr")
    print(f"Training rows={x_train.shape[0]:,}, features={x_train.shape[1]:,}")
    classifier = LogisticRegression(C=5e-6, solver="lbfgs", max_iter=220, tol=1e-5)
    classifier.fit(x_train, y)
    return {
        "imputer": imputer,
        "scaler": scaler,
        "encoder": encoder,
        "classifier": classifier,
        "numeric_columns": NUMERIC_COLUMNS,
        "categorical_columns": CATEGORICAL_COLUMNS,
        # The supplied evaluation rows are season 2025.  OOT Brier validation
        # preferred one-season extrapolation over capping at the last season.
        "trend_caps": [2025],
        # Separate-year calibration improved 2024 but degraded 2023 when
        # carried forward.  Raw logistic probabilities were safer across both
        # chronological tests, so no fitted post-hoc transform is applied.
        "calibration_intercept": 0.0,
        "calibration_slope": 1.0,
        "calibration_method": "none; raw probability selected after temporal calibration audit",
        "feature_policy": "v1 pre-pitch features plus two-fold Brier-screened fixed interactions/context",
    }


def transform(artifact: dict, frame: pd.DataFrame, trend_cap: int) -> sparse.csr_matrix:
    numeric, categorical = build_feature_frames(frame, trend_cap=trend_cap)
    x_numeric = artifact["scaler"].transform(artifact["imputer"].transform(numeric))
    x_categorical = artifact["encoder"].transform(categorical)
    return sparse.hstack([sparse.csr_matrix(x_numeric), x_categorical], format="csr")


def predict_raw_probability(artifact: dict, frame: pd.DataFrame) -> np.ndarray:
    values = [
        artifact["classifier"].predict_proba(transform(artifact, frame, cap))[:, 1]
        for cap in artifact["trend_caps"]
    ]
    return np.mean(values, axis=0)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--validate", action="store_true", help="fit through 2023 and score raw 2024 probabilities")
    args = parser.parse_args()
    train = pd.read_csv(DATA_DIR / "train.csv")
    if args.validate:
        discovery = train.loc[train["season"] <= 2023].copy()
        holdout = train.loc[train["season"] == 2024].copy()
        artifact = fit_artifact(discovery)
        probability = predict_raw_probability(artifact, holdout)
        print(json.dumps({
            "holdout": "2024",
            "rows": int(len(holdout)),
            "brier": float(brier_score_loss(holdout[TARGET], probability)),
            "log_loss": float(log_loss(holdout[TARGET], probability)),
            "auc": float(roc_auc_score(holdout[TARGET], probability)),
            "mean_prediction": float(probability.mean()),
            "mean_target": float(holdout[TARGET].mean()),
        }, ensure_ascii=False, indent=2))
        return

    artifact = fit_artifact(train)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, MODEL_DIR / "logistic_artifact.joblib", compress=3)
    metadata = {
        "training_rows": int(len(train)),
        "model": "L2 logistic regression, Brier-optimized OOT feature selection",
        "numeric_columns": NUMERIC_COLUMNS,
        "categorical_columns": CATEGORICAL_COLUMNS,
        "trend_caps": artifact["trend_caps"],
        "calibration": {
            "method": artifact["calibration_method"],
            "intercept": artifact["calibration_intercept"],
            "slope": artifact["calibration_slope"],
        },
    }
    (MODEL_DIR / "training_metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved {MODEL_DIR / 'logistic_artifact.joblib'}")


if __name__ == "__main__":
    main()
