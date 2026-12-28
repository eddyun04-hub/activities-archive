"""Out-of-time experiments for conservative submit(v1) improvements.

This utility is deliberately separate from the submission code.  It evaluates
only pre-pitch features against two chronological holdouts and never derives a
feature from test rows or from a future labelled row.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.preprocessing import OneHotEncoder, StandardScaler

import train_submission_v1 as v1


DATA_PATH = Path("work/open/data/train.csv")
TARGET = "control_success"


def _count_indicators(frame: pd.DataFrame) -> dict[str, np.ndarray]:
    """Fixed baseball count states known just before the pitch."""
    balls = frame["balls_before"].to_numpy(dtype=np.int8)
    strikes = frame["strikes_before"].to_numpy(dtype=np.int8)
    return {
        "count_three_balls": (balls == 3).astype(float),
        "count_two_strikes": (strikes == 2).astype(float),
        "count_ahead": (balls > strikes).astype(float),
        "count_behind": (strikes > balls).astype(float),
    }


def build_features(
    frame: pd.DataFrame, variant: str, trend_cap: int | None = None
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Start from the exact v1 frame and append a small pre-registered block."""
    numeric, categorical = v1.build_feature_frames(frame, trend_cap=trend_cap)
    if variant == "base":
        return numeric, categorical

    pitcher_n = frame["asof_pitcher_n"].clip(lower=0).to_numpy(dtype=float)
    batter_n = frame["asof_batter_n"].clip(lower=0).to_numpy(dtype=float)
    lp = np.log1p(pitcher_n)
    lb = np.log1p(batter_n)
    p_success = frame["asof_pitcher_success_rate"].to_numpy(dtype=float)
    p_ball = frame["asof_pitcher_ball_rate"].to_numpy(dtype=float)
    b_success = frame["asof_batter_success_rate"].to_numpy(dtype=float)
    breaking = frame["asof_pitcher_breaking_rate"].to_numpy(dtype=float)
    prev1 = frame["asof_pitcher_prev1_game_success_rate"].to_numpy(dtype=float)
    prev3 = frame["asof_pitcher_prev3_game_success_rate"].to_numpy(dtype=float)
    prev5 = frame["asof_pitcher_prev5_game_success_rate"].to_numpy(dtype=float)

    # This interaction block represents how trustworthy each historical rate is.
    # It is the primary v4 candidate; every input is observed before this pitch.
    reliability = {
        "p_success_x_log_n": p_success * lp,
        "p_ball_x_log_n": p_ball * lp,
        "b_success_x_log_n": b_success * lb,
        "breaking_x_log_n": breaking * lp,
        "p_success_sq": p_success**2,
        "p_ball_sq": p_ball**2,
        "b_success_sq": b_success**2,
        "prev1_x_log_n": prev1 * lp,
        "prev3_x_log_n": prev3 * lp,
        "prev5_x_log_n": prev5 * lp,
    }
    numeric = pd.concat([numeric, pd.DataFrame(reliability, index=frame.index)], axis=1)
    if variant == "reliability":
        return numeric.replace([np.inf, -np.inf], np.nan), categorical

    if variant == "reliability_count":
        count = _count_indicators(frame)
        interactions: dict[str, np.ndarray] = {}
        for count_name, count_value in count.items():
            for rate_name, rate_value in {
                "p_success": p_success,
                "p_ball": p_ball,
                "b_success": b_success,
            }.items():
                interactions[f"{rate_name}_x_{count_name}"] = rate_value * count_value
        numeric = pd.concat([numeric, pd.DataFrame(interactions, index=frame.index)], axis=1)
        return numeric.replace([np.inf, -np.inf], np.nan), categorical

    if variant == "reliability_count_full":
        count_key = (
            frame["balls_before"].astype("int64").astype(str)
            + "_"
            + frame["strikes_before"].astype("int64").astype(str)
        )
        interactions: dict[str, np.ndarray] = {}
        for state in ["0_0", "1_0", "2_0", "3_0", "0_1", "1_1", "2_1", "3_1", "0_2", "1_2", "2_2", "3_2"]:
            state_mask = (count_key == state).to_numpy(dtype=float)
            for rate_name, rate_value in {
                "p_success": p_success,
                "p_ball": p_ball,
                "b_success": b_success,
            }.items():
                interactions[f"{rate_name}_x_count_{state}"] = rate_value * state_mask
        numeric = pd.concat([numeric, pd.DataFrame(interactions, index=frame.index)], axis=1)
        return numeric.replace([np.inf, -np.inf], np.nan), categorical

    if variant == "reliability_recent":
        # Recent-minus-career rates encode a pitcher-specific short-term shift.
        recent = {
            "prev1_minus_pitcher_success": prev1 - p_success,
            "prev3_minus_pitcher_success": prev3 - p_success,
            "prev5_minus_pitcher_success": prev5 - p_success,
            "prev1_minus_prev5": prev1 - prev5,
            "recent_shift_x_log_n": (prev3 - p_success) * lp,
        }
        numeric = pd.concat([numeric, pd.DataFrame(recent, index=frame.index)], axis=1)
        return numeric.replace([np.inf, -np.inf], np.nan), categorical

    if variant == "reliability_exposure":
        exposure = {
            "log_asof_batter_n": lb,
            "pitcher_experience_sqroot": np.sqrt(pitcher_n),
            "pitcher_experience_recip": 1.0 / np.sqrt(1.0 + pitcher_n),
            "batter_experience_recip": 1.0 / np.sqrt(1.0 + batter_n),
            "p_success_x_batter_log_n": p_success * lb,
            "b_success_x_pitcher_log_n": b_success * lp,
        }
        numeric = pd.concat([numeric, pd.DataFrame(exposure, index=frame.index)], axis=1)
        return numeric.replace([np.inf, -np.inf], np.nan), categorical

    raise ValueError(f"Unknown variant: {variant}")


def evaluate_fold(train: pd.DataFrame, train_end: int, variant: str, c_values: list[float]) -> list[dict[str, float | int | str]]:
    discovery = train.loc[train["season"] <= train_end].copy()
    holdout = train.loc[train["season"] == train_end + 1].copy()
    n_train, c_train = build_features(discovery, variant)
    n_holdout, c_holdout = build_features(holdout, variant)
    imputer = SimpleImputer(strategy="median")
    scaler = StandardScaler()
    encoder = OneHotEncoder(handle_unknown="ignore", min_frequency=200)
    x_num_train = scaler.fit_transform(imputer.fit_transform(n_train))
    x_num_holdout = scaler.transform(imputer.transform(n_holdout))
    x_cat_train = encoder.fit_transform(c_train)
    x_cat_holdout = encoder.transform(c_holdout)
    x_train = sparse.hstack([sparse.csr_matrix(x_num_train), x_cat_train], format="csr")
    x_holdout = sparse.hstack([sparse.csr_matrix(x_num_holdout), x_cat_holdout], format="csr")
    y_train = discovery[TARGET].to_numpy(dtype=np.int8)
    y_holdout = holdout[TARGET].to_numpy(dtype=np.int8)
    results: list[dict[str, float | int | str]] = []
    for c_value in c_values:
        model = LogisticRegression(C=c_value, solver="lbfgs", max_iter=220, tol=1e-5, n_jobs=6)
        model.fit(x_train, y_train)
        prediction = model.predict_proba(x_holdout)[:, 1]
        result = {
            "variant": variant,
            "train_end": train_end,
            "holdout": train_end + 1,
            "C": c_value,
            "features": int(x_train.shape[1]),
            "log_loss": float(log_loss(y_holdout, prediction)),
            "brier": float(brier_score_loss(y_holdout, prediction)),
            "auc": float(roc_auc_score(y_holdout, prediction)),
        }
        print(json.dumps(result), flush=True)
        results.append(result)
    return results


def evaluate_trend_caps(train: pd.DataFrame, train_end: int, variant: str, c_value: float) -> list[dict[str, float | int | str]]:
    """Simulate next-season extrapolation versus a one-year trend cap."""
    discovery = train.loc[train["season"] <= train_end].copy()
    holdout = train.loc[train["season"] == train_end + 1].copy()
    n_train, c_train = build_features(discovery, variant)
    imputer = SimpleImputer(strategy="median")
    scaler = StandardScaler()
    encoder = OneHotEncoder(handle_unknown="ignore", min_frequency=200)
    x_num_train = scaler.fit_transform(imputer.fit_transform(n_train))
    x_cat_train = encoder.fit_transform(c_train)
    x_train = sparse.hstack([sparse.csr_matrix(x_num_train), x_cat_train], format="csr")
    model = LogisticRegression(C=c_value, solver="lbfgs", max_iter=220, tol=1e-5, n_jobs=6)
    model.fit(x_train, discovery[TARGET].to_numpy(dtype=np.int8))
    _, c_holdout = build_features(holdout, variant)
    x_cat_holdout = encoder.transform(c_holdout)
    predictions: dict[str, np.ndarray] = {}
    for label, caps in {
        "capped": [train_end],
        "half_step": [train_end, train_end + 1],
        "extrapolated": [train_end + 1],
    }.items():
        cap_predictions = []
        for cap in caps:
            n_holdout, _ = build_features(holdout, variant, trend_cap=cap)
            x_num_holdout = scaler.transform(imputer.transform(n_holdout))
            x_holdout = sparse.hstack([sparse.csr_matrix(x_num_holdout), x_cat_holdout], format="csr")
            cap_predictions.append(model.predict_proba(x_holdout)[:, 1])
        predictions[label] = np.mean(cap_predictions, axis=0)
    y_holdout = holdout[TARGET].to_numpy(dtype=np.int8)
    results: list[dict[str, float | int | str]] = []
    for label, prediction in predictions.items():
        result = {
            "variant": variant,
            "train_end": train_end,
            "holdout": train_end + 1,
            "C": c_value,
            "trend_mode": label,
            "log_loss": float(log_loss(y_holdout, prediction)),
            "brier": float(brier_score_loss(y_holdout, prediction)),
            "auc": float(roc_auc_score(y_holdout, prediction)),
        }
        print(json.dumps(result), flush=True)
        results.append(result)
    return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--variants", nargs="+", default=["reliability"])
    parser.add_argument("--cs", nargs="+", type=float, default=[5e-6, 8e-6, 1e-5, 1.5e-5])
    parser.add_argument("--folds", nargs="+", type=int, default=[2022, 2023])
    parser.add_argument("--trend-caps", action="store_true", help="compare next-season trend handling")
    args = parser.parse_args()
    train = pd.read_csv(DATA_PATH)
    output: list[dict[str, float | int | str]] = []
    for variant in args.variants:
        for train_end in args.folds:
            if args.trend_caps:
                for c_value in args.cs:
                    output.extend(evaluate_trend_caps(train, train_end, variant, c_value))
            else:
                output.extend(evaluate_fold(train, train_end, variant, args.cs))
    print(json.dumps(output, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
