"""Generate period-invariant warehouse policies from all available history.

The submitted CSVs contain only allowed columns. A separate diagnostics CSV is
written for review and must not be submitted.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd


DAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]


def read_csv(path: Path, **kwargs) -> pd.DataFrame:
    for encoding in ("utf-8-sig", "cp949", "utf-8"):
        try:
            return pd.read_csv(path, encoding=encoding, **kwargs)
        except UnicodeDecodeError:
            continue
    raise UnicodeDecodeError("unknown", b"", 0, 1, f"Cannot decode {path}")


def demand_features(master: pd.DataFrame, orders: pd.DataFrame) -> pd.DataFrame:
    orders = orders.loc[orders["cancel_flag"].eq(0)].copy()
    orders["order_time"] = pd.to_datetime(orders["order_time"])
    orders["month"] = orders["order_time"].dt.to_period("M").astype(str)
    orders["date"] = orders["order_time"].dt.date

    active_days = orders.groupby("month")["date"].nunique()
    monthly_units = orders.groupby(["sku_id", "month"])["qty"].sum().unstack(fill_value=0)
    monthly_lines = orders.groupby(["sku_id", "month"]).size().unstack(fill_value=0)
    monthly_units = monthly_units.div(active_days, axis=1)
    monthly_lines = monthly_lines.div(active_days, axis=1)

    feat = pd.DataFrame(index=master["sku_id"])
    feat["demand_median"] = monthly_lines.median(axis=1).reindex(feat.index).fillna(0)
    feat["demand_q25"] = monthly_lines.quantile(0.25, axis=1).reindex(feat.index).fillna(0)
    feat["demand_recent"] = monthly_lines.iloc[:, -1].reindex(feat.index).fillna(0)
    feat["demand_cv"] = (
        monthly_lines.std(axis=1).div(monthly_lines.mean(axis=1).replace(0, np.nan))
        .reindex(feat.index).fillna(2).clip(0, 2)
    )

    # Median and lower quartile protect against promotion-only spikes. The most
    # recent month still receives weight so steadily growing SKUs are not missed.
    feat["robust_demand"] = (
        0.50 * feat["demand_median"]
        + 0.30 * feat["demand_q25"]
        + 0.20 * feat["demand_recent"]
    )
    fallback = master.set_index("sku_id")["daily_avg_demand"]
    feat["robust_demand"] = feat["robust_demand"].where(feat["robust_demand"] > 0, fallback)
    unit_median = monthly_units.median(axis=1).reindex(feat.index).fillna(0)
    unit_q25 = monthly_units.quantile(0.25, axis=1).reindex(feat.index).fillna(0)
    unit_recent = monthly_units.iloc[:, -1].reindex(feat.index).fillna(0)
    feat["robust_unit_demand"] = 0.50 * unit_median + 0.30 * unit_q25 + 0.20 * unit_recent
    feat["robust_unit_demand"] = feat["robust_unit_demand"].where(
        feat["robust_unit_demand"] > 0, fallback
    )
    return feat.reset_index()


def build_location_plan(
    master: pd.DataFrame,
    orders: pd.DataFrame,
    inventory: pd.DataFrame,
    replenishment: pd.DataFrame,
    max_moves: int = 12,
    far_distance: float = 60.0,
    max_projected_util: float = 0.90,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    demand = demand_features(master, orders)
    sku = master.merge(demand, on="sku_id", how="left")

    inventory["snapshot_time"] = pd.to_datetime(inventory["snapshot_time"])
    sku_p95_space = inventory.groupby("sku_id")["occupied_space_liters"].quantile(0.95)
    loc_p95_occ = inventory.groupby("location_id")["location_total_occupied_L"].quantile(0.95)
    loc_capacity = inventory.groupby("location_id")["location_capacity_liters"].max()

    sku["historical_p95_space"] = sku["sku_id"].map(sku_p95_space).fillna(0)
    sku["policy_space"] = (
        sku["robust_unit_demand"] * sku["safety_stock_days"] * sku["volume"] * 1.20
    )
    sku["design_space"] = sku[["historical_p95_space", "policy_space"]].max(axis=1)

    loc = master.groupby("location_id", as_index=False).agg(
        zone_id=("zone_id", "first"),
        target_distance=("distance_from_staging", "median"),
    )
    loc["capacity"] = loc["location_id"].map(loc_capacity)
    loc["p95_occupied"] = loc["location_id"].map(loc_p95_occ)
    loc["base_util"] = loc["p95_occupied"] / loc["capacity"]
    loc["zone_p95_util"] = loc.groupby("zone_id")["base_util"].transform("mean")

    temp_map = master.groupby("location_id")["temperature_type"].agg(lambda x: set(x))
    zone_risk = replenishment.groupby("zone_id").agg(
        repl_jobs=("sku_id", "size"),
        interference_rate=("interference_risk_flag", "mean"),
    )
    zone_risk["job_share"] = zone_risk["repl_jobs"] / zone_risk["repl_jobs"].sum()

    # Primary pool: the known exception, A-class SKUs at least 60 m away.
    primary = (sku["velocity_class"] == "A") & (sku["distance_from_staging"] >= far_distance)
    # Secondary pool: a B/C label can lag a sustained demand increase. It is
    # eligible only when stable demand reaches the lower quartile of A-class.
    a_floor = sku.loc[sku["velocity_class"].eq("A"), "robust_demand"].quantile(0.25)
    secondary = (
        sku["velocity_class"].ne("A")
        & sku["robust_demand"].ge(a_floor)
        & sku["distance_from_staging"].ge(50)
        & sku["demand_cv"].le(0.50)
    )
    candidates = sku[primary | secondary].copy()
    candidates["primary_a_far"] = primary[primary | secondary].to_numpy()
    # Stable high demand is preferred over a single-month spike.
    candidates["candidate_priority"] = (
        candidates["robust_demand"] * (1 - 0.20 * candidates["demand_cv"])
    )

    choices: list[dict] = []
    for s in candidates.itertuples(index=False):
        allowed = loc[
            loc["location_id"].map(lambda x: s.temperature_type in temp_map.get(x, set()))
            & loc["target_distance"].lt(s.distance_from_staging - 5)
            & loc["capacity"].notna()
            & loc["p95_occupied"].notna()
            & loc["zone_p95_util"].le(1.0)
        ].copy()
        allowed["projected_util"] = (allowed["p95_occupied"] + s.design_space) / allowed["capacity"]
        allowed = allowed[allowed["projected_util"] <= max_projected_util]
        if allowed.empty:
            continue

        allowed["distance_saved"] = s.distance_from_staging - allowed["target_distance"]
        allowed["zone_interference"] = allowed["zone_id"].map(zone_risk["interference_rate"]).fillna(0)
        allowed["zone_job_share"] = allowed["zone_id"].map(zone_risk["job_share"]).fillna(0)
        # Do not shift fast movers into a zone already carrying more than 20%
        # of all replenishment jobs; that can trade distance gains for SLA loss.
        allowed = allowed[allowed["zone_job_share"] <= 0.20]
        if allowed.empty:
            continue
        # Very-near racks can be congested, and ZB already carries excess space
        # and replenishment load. These are soft penalties, not hard-coded bans.
        allowed["near_congestion"] = np.maximum(0, 18 - allowed["target_distance"]) / 18
        allowed["benefit"] = s.candidate_priority * allowed["distance_saved"]
        allowed["penalty"] = 1 + 1.5 * allowed["zone_job_share"] + 0.5 * allowed["zone_interference"] + 0.4 * allowed["near_congestion"]
        allowed["score"] = allowed["benefit"] / allowed["penalty"]
        for t in allowed.sort_values(["score", "projected_util"], ascending=[False, True]).head(20).itertuples(index=False):
            choices.append({
                "sku_id": s.sku_id,
                "new_location_id": t.location_id,
                "old_location_id": s.location_id,
                "velocity_class": s.velocity_class,
                "primary_a_far": bool(s.primary_a_far),
                "temperature_type": s.temperature_type,
                "robust_demand": round(float(s.robust_demand), 2),
                "robust_unit_demand": round(float(s.robust_unit_demand), 2),
                "demand_cv": round(float(s.demand_cv), 3),
                "old_distance": float(s.distance_from_staging),
                "new_distance": round(float(t.target_distance), 2),
                "distance_saved": round(float(t.distance_saved), 2),
                "projected_util": round(float(t.projected_util), 4),
                "target_zone": t.zone_id,
                "score": round(float(t.score), 2),
            })

    diagnostics = pd.DataFrame(choices)
    if diagnostics.empty:
        return pd.DataFrame(columns=["sku_id", "new_location_id"]), diagnostics

    # One incoming SKU per rack adds a hidden-period capacity buffer.
    selected = []
    used_skus, used_locations = set(), set()
    for row in diagnostics.sort_values(["primary_a_far", "score"], ascending=[False, False]).to_dict("records"):
        if row["sku_id"] in used_skus or row["new_location_id"] in used_locations:
            continue
        selected.append(row)
        used_skus.add(row["sku_id"])
        used_locations.add(row["new_location_id"])
        if len(selected) >= max_moves:
            break
    diagnostics = pd.DataFrame(selected)
    submission = diagnostics[["sku_id", "new_location_id"]].copy()
    return submission, diagnostics


def build_replenishment_policy(replenishment: pd.DataFrame) -> pd.DataFrame:
    jobs = replenishment.groupby("zone_id").size().sort_values(ascending=False)
    slots = [9, 10, 11, 12, 13]
    loads = {h: 0 for h in slots}
    rows = []
    for zone, count in jobs.items():
        hour = min(loads, key=loads.get)
        rows.append((zone, hour))
        loads[hour] += int(count)
    return pd.DataFrame(rows, columns=["zone_id", "target_start_hour"]).sort_values("zone_id")


def build_worker_policy(orders: pd.DataFrame, baseline: int = 45) -> pd.DataFrame:
    x = orders.loc[orders["cancel_flag"].eq(0)].copy()
    x["order_time"] = pd.to_datetime(x["order_time"])
    x["date"] = x["order_time"].dt.date
    x["day_of_week"] = x["order_time"].dt.day_name().str[:3]
    daily = x.groupby(["date", "day_of_week"]).size().groupby("day_of_week").mean().reindex(DAYS)

    floor = math.ceil(0.90 * baseline)
    weekly_total = 7 * baseline
    remaining = weekly_total - 7 * floor
    weights = np.sqrt(daily.fillna(daily.mean()).to_numpy())
    raw = remaining * weights / weights.sum()
    extra = np.floor(raw).astype(int)
    for i in np.argsort(-(raw - extra))[: remaining - int(extra.sum())]:
        extra[i] += 1
    regular = floor + extra
    return pd.DataFrame({
        "day_of_week": DAYS,
        "regular_workers": regular,
        "temp_workers": 0,
    })


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-moves", type=int, default=12)
    parser.add_argument("--max-projected-util", type=float, default=0.90)
    args = parser.parse_args()

    master = read_csv(args.data_dir / "master_data.csv")
    orders = read_csv(args.data_dir / "order_line_history.csv")
    inventory = read_csv(args.data_dir / "inventory_snapshot.csv")
    replenishment = read_csv(args.data_dir / "replenishment_log.csv")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    location, diagnostics = build_location_plan(
        master, orders, inventory, replenishment,
        max_moves=min(args.max_moves, 12),
        max_projected_util=args.max_projected_util,
    )
    replenishment_policy = build_replenishment_policy(replenishment)
    worker = build_worker_policy(orders)

    location.to_csv(args.output_dir / "sku_location_plan.csv", index=False, encoding="utf-8-sig")
    replenishment_policy.to_csv(args.output_dir / "replenishment_schedule.csv", index=False, encoding="utf-8-sig")
    worker.to_csv(args.output_dir / "worker_schedule.csv", index=False, encoding="utf-8-sig")
    diagnostics.to_csv(args.output_dir / "sku_location_diagnostics_DO_NOT_SUBMIT.csv", index=False, encoding="utf-8-sig")

    assert list(location.columns) == ["sku_id", "new_location_id"]
    assert len(location) <= 12 and location["sku_id"].is_unique
    assert list(replenishment_policy.columns) == ["zone_id", "target_start_hour"]
    assert replenishment_policy["target_start_hour"].between(8, 19).all()
    assert list(worker.columns) == ["day_of_week", "regular_workers", "temp_workers"]
    assert worker["regular_workers"].sum() == 7 * 45
    assert worker["regular_workers"].min() >= math.ceil(0.90 * 45)

    print(f"Wrote policies to {args.output_dir}")
    print(f"Relocations: {len(location)}")
    print(worker.to_string(index=False))


if __name__ == "__main__":
    main()
