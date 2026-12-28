from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from optimize_all_skus import feature_table, load_data


OUT = Path(__file__).resolve().parent / "work" / "replenishment_candidate_analysis"
CORE5 = ["SKU00022", "SKU00060", "SKU00280", "SKU00371", "SKU00464"]


def robust_daily(monthly: pd.DataFrame) -> pd.Series:
    if monthly.empty:
        return pd.Series(dtype=float)
    median = monthly.median(axis=1)
    q25 = monthly.quantile(0.25, axis=1)
    recent = monthly.iloc[:, -2:].mean(axis=1)
    earlier = monthly.iloc[:, : max(1, min(3, monthly.shape[1] - 2))].mean(axis=1).replace(0, np.nan)
    trend = (recent / earlier).fillna(1).clip(0.80, 1.30)
    return (0.45 * median + 0.25 * q25 + 0.30 * recent) * trend


def pct(series: pd.Series) -> pd.Series:
    return series.rank(pct=True, method="average").fillna(0)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    plan_path = Path(os.environ["TASK_PLAN_PATH"])
    plan = pd.read_csv(plan_path, encoding="utf-8-sig")
    master, orders, inventory, replenishment = load_data()
    sku = feature_table(master, orders, inventory, replenishment)

    valid = orders.loc[orders["cancel_flag"].eq(0)].copy()
    valid["month"] = valid["order_time"].dt.to_period("M").astype(str)
    valid["date"] = valid["order_time"].dt.normalize()
    valid["hour"] = valid["order_time"].dt.hour
    active_days = valid.groupby("month")["date"].nunique()
    peak = valid.loc[valid["hour"].between(14, 17)]
    peak_lines_month = peak.groupby(["sku_id", "month"]).size().unstack(fill_value=0).div(active_days, axis=1)
    peak_qty_month = peak.groupby(["sku_id", "month"])["qty"].sum().unstack(fill_value=0).div(active_days, axis=1)
    peak_lines = robust_daily(peak_lines_month)
    peak_qty = robust_daily(peak_qty_month)

    repl = replenishment.groupby("sku_id").agg(
        repl_jobs_raw=("sku_id", "size"),
        repl_qty_total=("replenishment_qty", "sum"),
        repl_interference_rate=("interference_risk_flag", "mean"),
    )
    repl["interference_jobs"] = repl["repl_jobs_raw"] * repl["repl_interference_rate"]

    cols = [
        "sku_id", "velocity_class", "temperature_type", "zone_id", "location_id",
        "pick_demand", "unit_demand", "daily_avg_demand", "demand_cv",
        "stockout_rate", "repl_jobs", "design_space",
    ]
    rank = sku[cols].copy().set_index("sku_id")
    rank["peak_14_17_lines"] = rank.index.map(peak_lines).fillna(0)
    rank["peak_14_17_qty"] = rank.index.map(peak_qty).fillna(0)
    for col in repl.columns:
        rank[col] = rank.index.map(repl[col]).fillna(0)
    rank["stockout_impact"] = rank["stockout_rate"] * rank["unit_demand"]
    rank["final_zone"] = rank["zone_id"]
    for row in plan.itertuples(index=False):
        rank.at[row.sku_id, "final_zone"] = str(row.new_location_id)[:2]
    rank["is_relocated"] = rank.index.isin(plan["sku_id"])
    rank["is_core5"] = rank.index.isin(CORE5)

    # Prioritize volume and 14-17 exposure, then actual stockout impact and
    # replenishment-interference workload. A small ZA/ZB bonus reflects the
    # only early-replenishment structure that has shown positive evidence.
    rank["pick_pct"] = pct(rank["pick_demand"])
    rank["peak_pct"] = pct(rank["peak_14_17_lines"])
    rank["stockout_impact_pct"] = pct(rank["stockout_impact"])
    rank["interference_jobs_pct"] = pct(rank["interference_jobs"])
    rank["zone_early_bonus"] = rank["final_zone"].isin(["ZA", "ZB"]).astype(float)
    rank["public_score"] = (
        0.35 * rank["pick_pct"]
        + 0.25 * rank["peak_pct"]
        + 0.20 * rank["stockout_impact_pct"]
        + 0.15 * rank["interference_jobs_pct"]
        + 0.05 * rank["zone_early_bonus"]
    )
    stability = 1 - rank["demand_cv"].clip(0, 2) / 2
    rank["private_score"] = 0.90 * rank["public_score"] + 0.10 * stability

    rank = rank.reset_index().sort_values("public_score", ascending=False)
    rank.to_csv(OUT / "all_sku_rank.csv", index=False, encoding="utf-8-sig")

    relocated = rank.loc[rank["is_relocated"]].sort_values("public_score", ascending=False)
    za_zb = rank.loc[
        rank["final_zone"].isin(["ZA", "ZB"])
        & rank["repl_jobs_raw"].gt(0)
    ].sort_values("public_score", ascending=False)
    global_eligible = rank.loc[rank["repl_jobs_raw"].gt(0)].sort_values("public_score", ascending=False)
    relocated.to_csv(OUT / "relocated_12_rank.csv", index=False, encoding="utf-8-sig")
    za_zb.head(100).to_csv(OUT / "za_zb_top100.csv", index=False, encoding="utf-8-sig")
    global_eligible.head(100).to_csv(OUT / "global_top100.csv", index=False, encoding="utf-8-sig")

    summary = {
        "core5": CORE5,
        "relocated_rank": relocated[
            ["sku_id", "public_score", "pick_demand", "peak_14_17_lines", "stockout_impact",
             "repl_jobs_raw", "repl_interference_rate", "interference_jobs", "final_zone"]
        ].to_dict("records"),
        "za_zb_top20": za_zb[
            ["sku_id", "public_score", "pick_demand", "peak_14_17_lines", "stockout_impact",
             "repl_jobs_raw", "repl_interference_rate", "interference_jobs", "final_zone", "is_relocated"]
        ].head(20).to_dict("records"),
        "global_top20": global_eligible[
            ["sku_id", "public_score", "pick_demand", "peak_14_17_lines", "stockout_impact",
             "repl_jobs_raw", "repl_interference_rate", "interference_jobs", "final_zone", "is_relocated"]
        ].head(20).to_dict("records"),
    }
    (OUT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    show = [
        "sku_id", "public_score", "pick_demand", "peak_14_17_lines", "stockout_impact",
        "repl_jobs_raw", "repl_interference_rate", "interference_jobs", "final_zone", "is_relocated",
    ]
    print("RELOCATED 12")
    print(relocated[show].to_string(index=False))
    print("\nZA/ZB TOP 25")
    print(za_zb[show].head(25).to_string(index=False))
    print("\nGLOBAL TOP 25")
    print(global_eligible[show].head(25).to_string(index=False))


if __name__ == "__main__":
    main()
