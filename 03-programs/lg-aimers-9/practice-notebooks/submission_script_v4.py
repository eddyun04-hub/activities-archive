"""Inference entry point for DACON submit(v4)."""

from __future__ import annotations

import os

import joblib
import numpy as np
import pandas as pd
from scipy import sparse


ID_COL = "row_id"
TARGET_COL = "control_success"
HAND_VALUES = ["1_1", "1_2", "2_1", "2_2"]


def _number(frame: pd.DataFrame, column: str) -> pd.Series:
    return pd.to_numeric(frame[column], errors="coerce")


def _bin(series: pd.Series, edges: list[float], labels: list[str]) -> pd.Series:
    return pd.cut(
        pd.to_numeric(series, errors="coerce"), bins=edges, labels=labels, right=False
    ).astype("string").fillna("missing")


def _score_bin(series: pd.Series) -> pd.Series:
    value = pd.to_numeric(series, errors="coerce").clip(-10, 10)
    return pd.cut(
        value,
        bins=[-np.inf, -5, -2, 0, 1, 3, 6, np.inf],
        labels=["le5", "m4_m2", "m1_0", "p1", "p2_p3", "p4_p6", "ge7"],
        right=False,
    ).astype("string").fillna("missing")


def build_feature_frames(
    frame: pd.DataFrame, trend_cap: int
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Recreate v4's fixed pre-pitch feature set exactly."""
    season = _number(frame, "season").clip(upper=trend_cap)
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
        "base_state": frame["base_state"].astype("string"),
        "count_base": count + "_" + frame["base_state"].astype(str),
        "count_outs": count + "_" + outs.fillna(-1).astype("int64").astype(str),
        "count_hand": count + "_" + hand,
        "inning_bin": _bin(_number(frame, "inning"), [-np.inf, 3, 6, 8, np.inf], ["early", "middle", "late", "extra"]),
        "score_diff_pitcher_bin": _score_bin(frame["score_diff_pitcher_team"]),
        "li_bin": _bin(_number(frame, "li").clip(lower=0, upper=8), [-np.inf, 0.7, 1.0, 1.5, 2.5, np.inf], ["low", "normal_low", "normal_high", "high", "very_high"]),
    }, index=frame.index)
    return numeric.replace([np.inf, -np.inf], np.nan), categorical


def predict(artifact: dict, test: pd.DataFrame, trend_cap: int) -> np.ndarray:
    numeric, categorical = build_feature_frames(test, trend_cap)
    numeric = numeric[artifact["numeric_columns"]]
    categorical = categorical[artifact["categorical_columns"]]
    x_numeric = artifact["scaler"].transform(artifact["imputer"].transform(numeric))
    x_categorical = artifact["encoder"].transform(categorical)
    x = sparse.hstack([sparse.csr_matrix(x_numeric), x_categorical], format="csr")
    return artifact["classifier"].predict_proba(x)[:, 1]


def main() -> None:
    root_dir = os.path.dirname(os.path.abspath(__file__))
    test_path = os.path.join(root_dir, "data", "test.csv")
    sample_path = os.path.join(root_dir, "data", "sample_submission.csv")
    model_path = os.path.join(root_dir, "model", "logistic_artifact.joblib")
    output_path = os.path.join(root_dir, "output", "submission.csv")

    test = pd.read_csv(test_path)
    sample = pd.read_csv(sample_path)
    if ID_COL not in test.columns:
        raise ValueError(f"Missing required ID column: {ID_COL}")
    if list(sample.columns[:2]) != [ID_COL, TARGET_COL]:
        raise ValueError("sample_submission.csv must begin with row_id, control_success")
    if test[ID_COL].duplicated().any() or sample[ID_COL].duplicated().any():
        raise ValueError("row_id must be unique in both input files")
    if not os.path.isfile(model_path):
        raise FileNotFoundError(f"Required local model file is missing: {model_path}")

    artifact = joblib.load(model_path)
    probability = np.mean([predict(artifact, test, cap) for cap in artifact["trend_caps"]], axis=0)
    probability = np.clip(probability, 1e-5, 1.0 - 1e-5)
    probability = np.clip(
        float(artifact.get("calibration_intercept", 0.0))
        + float(artifact.get("calibration_slope", 1.0)) * probability,
        1e-5,
        1.0 - 1e-5,
    )

    prediction = pd.DataFrame({ID_COL: test[ID_COL], TARGET_COL: probability})
    output = sample[[ID_COL]].merge(prediction, on=ID_COL, how="left", validate="one_to_one")
    if output[TARGET_COL].isna().any():
        raise ValueError("sample_submission contains IDs absent from test.csv")
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    output.to_csv(output_path, index=False, encoding="utf-8")
    print(f"Saved {output_path}; rows={len(output):,}; mean={output[TARGET_COL].mean():.6f}")


if __name__ == "__main__":
    main()
