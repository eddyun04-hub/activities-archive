from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


DATA = Path(__file__).resolve().parent / "data" / "학술교류제 자료.xlsx"
WORK = Path(__file__).resolve().parent / "work"
CACHE = WORK / "relayout_cache"
INTERMEDIATE = WORK / "relayout_intermediate"
SEED = 20260810
ZONES = ["ZA", "ZB", "ZC", "ZD", "ZE", "ZF"]

# Pick-load targets deliberately reduce the current ZB concentration while
# keeping most high-frequency lines in near/mid-distance zones.
TARGET_PICK_SHARE = {
    "ZA": 0.32, "ZB": 0.20, "ZC": 0.25,
    "ZD": 0.17, "ZE": 0.04, "ZF": 0.02,
}
TARGET_REPL_SHARE = {
    "ZA": 0.24, "ZB": 0.19, "ZC": 0.22,
    "ZD": 0.16, "ZE": 0.10, "ZF": 0.09,
}
MAX_SKUS_PER_LOCATION = 6
TARGET_UTIL = 0.90
# Some single SKUs historically occupy more than one rack's nominal capacity;
# splitting a SKU is not allowed by the submission schema. Such overflow is
# therefore unavoidable, but is capped far below the observed 549% hot rack.
MAX_UTIL = 2.50


def load_data() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    CACHE.mkdir(parents=True, exist_ok=True)
    names = ["master", "orders", "inventory", "replenishment"]
    cached = [CACHE / f"{name}.pkl" for name in names]
    if all(p.exists() for p in cached):
        return tuple(pd.read_pickle(p) for p in cached)  # type: ignore[return-value]

    master = pd.read_excel(DATA, sheet_name="master_data")
    orders = pd.read_excel(
        DATA, sheet_name="order_line_history",
        usecols=["order_id", "order_line_id", "order_time", "sku_id", "qty", "cancel_flag"],
        parse_dates=["order_time"],
    )
    inventory = pd.read_excel(
        DATA, sheet_name="inventory_snapshot",
        usecols=[
            "snapshot_time", "sku_id", "zone_id", "location_id", "available_qty",
            "occupied_space_liters", "location_capacity_liters",
        ],
        parse_dates=["snapshot_time"],
    )
    replenishment = pd.read_excel(
        DATA, sheet_name="replenishment_log",
        usecols=["sku_id", "zone_id", "replenishment_qty", "interference_risk_flag"],
    )
    for frame, path in zip([master, orders, inventory, replenishment], cached):
        frame.to_pickle(path)
    return master, orders, inventory, replenishment


def feature_table(
    master: pd.DataFrame,
    orders: pd.DataFrame,
    inventory: pd.DataFrame,
    replenishment: pd.DataFrame,
) -> pd.DataFrame:
    valid = orders.loc[orders["cancel_flag"].eq(0)].copy()
    valid["month"] = valid["order_time"].dt.to_period("M").astype(str)
    valid["date"] = valid["order_time"].dt.normalize()
    active_days = valid.groupby("month")["date"].nunique()

    line_month = valid.groupby(["sku_id", "month"]).size().unstack(fill_value=0).div(active_days, axis=1)
    unit_month = valid.groupby(["sku_id", "month"])["qty"].sum().unstack(fill_value=0).div(active_days, axis=1)

    def robust_forecast(monthly: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
        median = monthly.median(axis=1)
        q25 = monthly.quantile(0.25, axis=1)
        recent = monthly.iloc[:, -2:].mean(axis=1)
        earlier = monthly.iloc[:, :3].mean(axis=1).replace(0, np.nan)
        trend = (recent / earlier).fillna(1).clip(0.80, 1.30)
        robust = (0.45 * median + 0.25 * q25 + 0.30 * recent) * trend
        cv = monthly.std(axis=1).div(monthly.mean(axis=1).replace(0, np.nan)).fillna(2).clip(0, 2)
        return robust, cv

    pick_demand, demand_cv = robust_forecast(line_month)
    unit_demand, _ = robust_forecast(unit_month)

    recent_start = inventory["snapshot_time"].max() - pd.Timedelta(days=30)
    recent_inv = inventory.loc[inventory["snapshot_time"] >= recent_start]
    recent_space = recent_inv.groupby("sku_id")["occupied_space_liters"].mean()
    p90_space = recent_inv.groupby("sku_id")["occupied_space_liters"].quantile(0.90)
    stockout = recent_inv.groupby("sku_id")["available_qty"].apply(lambda s: (s <= 0).mean())
    repl_jobs = replenishment.groupby("sku_id").size()

    sku = master.copy()
    sku["pick_demand"] = sku["sku_id"].map(pick_demand).fillna(0)
    sku["unit_demand"] = sku["sku_id"].map(unit_demand).fillna(sku["daily_avg_demand"])
    sku["demand_cv"] = sku["sku_id"].map(demand_cv).fillna(2)
    sku["recent_mean_space"] = sku["sku_id"].map(recent_space).fillna(0)
    sku["recent_p90_space"] = sku["sku_id"].map(p90_space).fillna(0)
    sku["stockout_rate"] = sku["sku_id"].map(stockout).fillna(0)
    sku["repl_jobs"] = sku["sku_id"].map(repl_jobs).fillna(0)

    # The master safety-stock rule is a floor; recent actual storage is a second
    # anchor. P90 is damped because SKU peaks are not simultaneous.
    policy_space = sku["daily_avg_demand"] * sku["safety_stock_days"] * sku["volume"]
    sku["design_space"] = np.maximum.reduce([
        policy_space.to_numpy(float),
        (1.10 * sku["recent_mean_space"]).to_numpy(float),
        (0.80 * sku["recent_p90_space"]).to_numpy(float),
    ])
    # Stable demand gets a small preference; volatile promo-only demand does not
    # monopolize the closest racks.
    sku["pick_priority"] = sku["pick_demand"] * (1 - 0.12 * sku["demand_cv"])
    return sku


def location_table(master: pd.DataFrame, inventory: pd.DataFrame) -> pd.DataFrame:
    capacity = inventory.groupby("location_id")["location_capacity_liters"].max()
    loc = master.groupby("location_id", as_index=False).agg(
        zone_id=("zone_id", "first"),
        distance=("distance_from_staging", "median"),
    )
    loc["capacity"] = loc["location_id"].map(capacity)
    zone_capacity_median = loc.groupby("zone_id")["capacity"].transform("median")
    loc["capacity"] = loc["capacity"].fillna(zone_capacity_median).fillna(loc["capacity"].median())
    loc["temp_types"] = loc["location_id"].map(
        master.groupby("location_id")["temperature_type"].agg(lambda s: tuple(sorted(set(s))))
    )
    return loc.sort_values(["distance", "location_id"]).reset_index(drop=True)


def optimize(sku: pd.DataFrame, loc: pd.DataFrame) -> tuple[np.ndarray, dict]:
    n_sku, n_loc = len(sku), len(loc)
    pick = sku["pick_priority"].to_numpy(float)
    repl = sku["repl_jobs"].to_numpy(float) + 0.25
    space = sku["design_space"].to_numpy(float)
    temp = sku["temperature_type"].astype(str).to_numpy()
    distance = loc["distance"].to_numpy(float)
    capacity = loc["capacity"].to_numpy(float)
    loc_zone = loc["zone_id"].astype(str).to_numpy()
    loc_temp = loc["temp_types"].tolist()
    zone_index = {z: i for i, z in enumerate(ZONES)}
    loc_zone_idx = np.array([zone_index[z] for z in loc_zone])
    target_pick = np.array([TARGET_PICK_SHARE[z] for z in ZONES])
    target_repl = np.array([TARGET_REPL_SHARE[z] for z in ZONES])
    total_pick = max(pick.sum(), 1)
    total_repl = max(repl.sum(), 1)

    # Feasibility checks before optimization.
    for t in sorted(set(temp)):
        compatible_cap = max(capacity[l] for l in range(n_loc) if t in loc_temp[l])
        bad_mask = (temp == t) & (space > compatible_cap * MAX_UTIL)
        if bad_mask.any():
            bad = sku.loc[bad_mask, ["sku_id", "design_space"]]
            raise RuntimeError(f"SKU larger than every compatible rack:\n{bad}")
    if space.sum() > capacity.sum() * MAX_UTIL:
        raise RuntimeError("Total design inventory exceeds hard rack limit")

    assignment = np.full(n_sku, -1, dtype=int)
    loc_space = np.zeros(n_loc)
    loc_count = np.zeros(n_loc, dtype=int)
    zone_pick = np.zeros(len(ZONES))
    zone_repl = np.zeros(len(ZONES))

    # Important or bulky SKUs go first; this prevents late packing failures.
    p_rank = pd.Series(pick).rank(pct=True).to_numpy()
    s_rank = pd.Series(space).rank(pct=True).to_numpy()
    order = np.argsort(-(0.62 * p_rank + 0.38 * s_rank))

    def incremental_cost(i: int, l: int) -> float:
        z = loc_zone_idx[l]
        pick_share = pick[i] / total_pick
        repl_share = repl[i] / total_repl
        old_pick_gap = (zone_pick[z] / total_pick - target_pick[z]) ** 2 / target_pick[z]
        new_pick_gap = ((zone_pick[z] + pick[i]) / total_pick - target_pick[z]) ** 2 / target_pick[z]
        old_repl_gap = (zone_repl[z] / total_repl - target_repl[z]) ** 2 / target_repl[z]
        new_repl_gap = ((zone_repl[z] + repl[i]) / total_repl - target_repl[z]) ** 2 / target_repl[z]
        old_util = loc_space[l] / capacity[l]
        new_util = (loc_space[l] + space[i]) / capacity[l]
        distance_cost = pick_share * distance[l] / 100
        zone_cost = 6.0 * (new_pick_gap - old_pick_gap) + 1.8 * (new_repl_gap - old_repl_gap)
        util_cost = 0.09 * (new_util**5 - old_util**5)
        util_cost += 1.20 * (max(0, new_util - 1) ** 2 - max(0, old_util - 1) ** 2)
        count_cost = 0.0025 * loc_count[l] ** 2
        return distance_cost + zone_cost + util_cost + count_cost

    for i in order:
        feasible = [
            l for l in range(n_loc)
            if temp[i] in loc_temp[l]
            and loc_count[l] < MAX_SKUS_PER_LOCATION
            and loc_space[l] + space[i] <= capacity[l] * MAX_UTIL
        ]
        if not feasible:
            raise RuntimeError(f"No feasible rack for {sku.iloc[i]['sku_id']}")
        l = min(feasible, key=lambda candidate: incremental_cost(i, candidate))
        assignment[i] = l
        loc_space[l] += space[i]
        loc_count[l] += 1
        z = loc_zone_idx[l]
        zone_pick[z] += pick[i]
        zone_repl[z] += repl[i]

    def objective(a: np.ndarray) -> float:
        z_pick = np.zeros(len(ZONES))
        z_repl = np.zeros(len(ZONES))
        l_space = np.zeros(n_loc)
        l_count = np.zeros(n_loc)
        for i, l in enumerate(a):
            z = loc_zone_idx[l]
            z_pick[z] += pick[i]
            z_repl[z] += repl[i]
            l_space[l] += space[i]
            l_count[l] += 1
        dist_cost = np.sum((pick / total_pick) * distance[a] / 100)
        zone_cost = 6.0 * np.sum(((z_pick / total_pick - target_pick) ** 2) / target_pick)
        repl_cost = 1.8 * np.sum(((z_repl / total_repl - target_repl) ** 2) / target_repl)
        util = l_space / capacity
        util_cost = 0.09 * np.sum(util**5) + 1.20 * np.sum(np.maximum(util - 1, 0) ** 2)
        count_cost = 0.0025 * np.sum(np.maximum(l_count - 3, 0) ** 2)
        return float(dist_cost + zone_cost + repl_cost + util_cost + count_cost)

    # Local search: same-temperature swaps improve distance without changing
    # total location space much; single moves improve packing and zone balance.
    rng = np.random.default_rng(SEED)
    current = objective(assignment)
    for _ in range(80_000):
        if rng.random() < 0.65:
            i, j = rng.integers(0, n_sku, 2)
            if i == j or temp[i] != temp[j]:
                continue
            li, lj = assignment[i], assignment[j]
            if li == lj:
                continue
            if loc_space[li] - space[i] + space[j] > capacity[li] * MAX_UTIL:
                continue
            if loc_space[lj] - space[j] + space[i] > capacity[lj] * MAX_UTIL:
                continue
            assignment[i], assignment[j] = lj, li
            candidate = objective(assignment)
            if candidate + 1e-12 < current:
                loc_space[li] += space[j] - space[i]
                loc_space[lj] += space[i] - space[j]
                current = candidate
            else:
                assignment[i], assignment[j] = li, lj
        else:
            i = int(rng.integers(0, n_sku))
            old = assignment[i]
            candidates = np.where(
                (loc_count < MAX_SKUS_PER_LOCATION)
                & (loc_space + space[i] <= capacity * MAX_UTIL)
            )[0]
            candidates = [l for l in candidates if l != old and temp[i] in loc_temp[l]]
            if not candidates:
                continue
            new = int(rng.choice(candidates))
            assignment[i] = new
            candidate = objective(assignment)
            if candidate + 1e-12 < current:
                loc_space[old] -= space[i]
                loc_count[old] -= 1
                loc_space[new] += space[i]
                loc_count[new] += 1
                current = candidate
            else:
                assignment[i] = old

    # Recompute exact diagnostics.
    loc_space[:] = 0
    loc_count[:] = 0
    zone_pick[:] = 0
    zone_repl[:] = 0
    for i, l in enumerate(assignment):
        loc_space[l] += space[i]
        loc_count[l] += 1
        zone_pick[loc_zone_idx[l]] += pick[i]
        zone_repl[loc_zone_idx[l]] += repl[i]

    current_index = {location_id: i for i, location_id in enumerate(loc["location_id"])}
    current_assignment = np.array([current_index[x] for x in sku["location_id"]])
    current_space = np.zeros(n_loc)
    current_count = np.zeros(n_loc, dtype=int)
    for i, l in enumerate(current_assignment):
        current_space[l] += space[i]
        current_count[l] += 1

    diagnostics = {
        "objective": current,
        "total_design_space": float(space.sum()),
        "total_capacity": float(capacity.sum()),
        "max_location_util": float(np.max(loc_space / capacity)),
        "baseline_max_location_util": float(np.max(current_space / capacity)),
        "projected_overflow_liters": float(np.maximum(loc_space - capacity, 0).sum()),
        "baseline_overflow_liters": float(np.maximum(current_space - capacity, 0).sum()),
        "projected_overflow_locations": int((loc_space > capacity).sum()),
        "baseline_overflow_locations": int((current_space > capacity).sum()),
        "max_skus_per_location": int(loc_count.max()),
        "weighted_distance_before": float(np.average(sku["distance_from_staging"], weights=np.maximum(pick, 1e-9))),
        "weighted_distance_after": float(np.average(distance[assignment], weights=np.maximum(pick, 1e-9))),
        "zone_pick_share": {z: float(zone_pick[i] / total_pick) for i, z in enumerate(ZONES)},
        "zone_repl_share": {z: float(zone_repl[i] / total_repl) for i, z in enumerate(ZONES)},
        "location_space": loc_space.tolist(),
        "location_count": loc_count.tolist(),
    }
    return assignment, diagnostics


def main() -> None:
    master, orders, inventory, replenishment = load_data()
    sku = feature_table(master, orders, inventory, replenishment)
    loc = location_table(master, inventory)
    assignment, summary = optimize(sku, loc)

    result = sku.copy()
    result["new_location_id"] = loc.iloc[assignment]["location_id"].to_numpy()
    result["new_zone_id"] = loc.iloc[assignment]["zone_id"].to_numpy()
    result["new_distance"] = loc.iloc[assignment]["distance"].to_numpy()
    result["distance_change"] = result["new_distance"] - result["distance_from_staging"]
    result["moved"] = result["new_location_id"] != result["location_id"]

    # Per-location projected state for audit.
    loc_audit = loc.copy()
    loc_audit["projected_space"] = summary.pop("location_space")
    loc_audit["projected_util"] = loc_audit["projected_space"] / loc_audit["capacity"]
    loc_audit["sku_count"] = summary.pop("location_count")

    submission = result[["sku_id", "new_location_id"]].sort_values("sku_id")
    diagnostics_cols = [
        "sku_id", "velocity_class", "temperature_type", "location_id", "zone_id",
        "distance_from_staging", "new_location_id", "new_zone_id", "new_distance",
        "distance_change", "pick_demand", "unit_demand", "demand_cv", "design_space",
        "stockout_rate", "repl_jobs", "moved",
    ]
    diagnostics = result[diagnostics_cols].sort_values("sku_id")

    INTERMEDIATE.mkdir(parents=True, exist_ok=True)
    submission.to_csv(INTERMEDIATE / "sku_location_plan.csv", index=False, encoding="utf-8-sig")
    diagnostics.to_csv(INTERMEDIATE / "sku_location_diagnostics.csv", index=False, encoding="utf-8-sig")
    loc_audit.to_csv(INTERMEDIATE / "location_audit.csv", index=False, encoding="utf-8-sig")
    (INTERMEDIATE / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    assert len(submission) == 500
    assert submission["sku_id"].nunique() == 500
    assert submission["new_location_id"].isin(loc["location_id"]).all()
    assert loc_audit["projected_util"].max() <= MAX_UTIL + 1e-9
    assert loc_audit["sku_count"].max() <= MAX_SKUS_PER_LOCATION
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"moved={int(result['moved'].sum())}, rows={len(submission)}")


if __name__ == "__main__":
    main()
