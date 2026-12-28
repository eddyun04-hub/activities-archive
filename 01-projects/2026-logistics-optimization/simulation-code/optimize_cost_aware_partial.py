from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from optimize_all_skus import feature_table, load_data, location_table


ROOT = Path(__file__).resolve().parent
FULL_DIAG = ROOT / "work" / "relayout_intermediate" / "sku_location_diagnostics.csv"
OUT = ROOT / "work" / "cost_aware_partial"
MOVE_COUNTS = [200, 225, 250, 275, 300]
MAX_UTIL = 2.50


def solve_count(n_moves: int, sku: pd.DataFrame, loc: pd.DataFrame, full: pd.DataFrame) -> dict:
    merged = sku.merge(
        full[["sku_id", "new_location_id"]], on="sku_id", how="left", validate="one_to_one"
    )
    merged = merged[merged["new_location_id"].ne(merged["location_id"])].reset_index(drop=True)
    m = len(merged)
    loc_ids = loc["location_id"].astype(str).tolist()
    loc_index = {x: i for i, x in enumerate(loc_ids)}
    L = len(loc)

    old_idx = merged["location_id"].map(loc_index).to_numpy(int)
    new_idx = merged["new_location_id"].map(loc_index).to_numpy(int)
    space = merged["design_space"].to_numpy(float)
    pick = np.maximum(merged["pick_priority"].to_numpy(float), 0)
    old_dist = merged["distance_from_staging"].to_numpy(float)
    new_dist = merged["new_location_id"].map(loc.set_index("location_id")["distance"]).to_numpy(float)
    capacity = loc["capacity"].to_numpy(float)

    baseline_space = np.zeros(L)
    baseline_count = np.zeros(L)
    for row in sku.itertuples(index=False):
        j = loc_index[str(row.location_id)]
        baseline_space[j] += float(row.design_space)
        baseline_count[j] += 1
    baseline_overflow = float(np.maximum(baseline_space - capacity, 0).sum())
    total_weighted_distance = float((np.maximum(sku["pick_priority"], 0) * sku["distance_from_staging"]).sum())

    move_cost_arr = 300_000 + np.minimum(30 * space, 1_200_000)
    dist_component = 0.20 * pick * (old_dist - new_dist) / max(total_weighted_distance, 1e-9)

    def overflow_at(value: float, cap: float) -> float:
        return max(value - cap, 0.0)

    def move_delta(i: int, state: np.ndarray) -> tuple[float, bool]:
        oi, ni = old_idx[i], new_idx[i]
        if oi == ni:
            return -np.inf, False
        new_origin = state[oi] - space[i]
        new_dest = state[ni] + space[i]
        if new_dest > MAX_UTIL * capacity[ni] + 1e-9:
            return -np.inf, False
        before = overflow_at(state[oi], capacity[oi]) + overflow_at(state[ni], capacity[ni])
        after = overflow_at(new_origin, capacity[oi]) + overflow_at(new_dest, capacity[ni])
        overflow_component = 0.10 * (before - after) / max(baseline_overflow, 1e-9)
        return dist_component[i] + overflow_component, True

    # Greedy benefit-per-cost selection, recalculating overflow after every move.
    chosen = np.zeros(m, dtype=bool)
    state = baseline_space.copy()
    for _ in range(n_moves):
        best_i, best_eff = -1, -np.inf
        for i in np.flatnonzero(~chosen):
            delta, feasible = move_delta(i, state)
            if not feasible:
                continue
            eff = delta / (move_cost_arr[i] / 10_000_000)
            if eff > best_eff:
                best_i, best_eff = int(i), float(eff)
        if best_i < 0:
            raise RuntimeError(f"No feasible move at {chosen.sum()} of {n_moves}")
        chosen[best_i] = True
        state[old_idx[best_i]] -= space[best_i]
        state[new_idx[best_i]] += space[best_i]

    def gross_proxy(mask: np.ndarray, state_now: np.ndarray) -> float:
        dist = float(dist_component[mask].sum())
        overflow = float(np.maximum(state_now - capacity, 0).sum())
        return dist + 0.10 * (baseline_overflow - overflow) / max(baseline_overflow, 1e-9)

    # Deterministic exchange search improves the portfolio-level ratio while
    # retaining exactly n_moves and respecting the same capacity constraint.
    rng = np.random.default_rng(20260810 + n_moves)
    current_proxy = gross_proxy(chosen, state)
    current_cost = float(move_cost_arr[chosen].sum())
    current_ratio = current_proxy / current_cost
    for _ in range(40_000):
        i = int(rng.choice(np.flatnonzero(chosen)))
        j = int(rng.choice(np.flatnonzero(~chosen)))
        trial_state = state.copy()
        trial_state[old_idx[i]] += space[i]
        trial_state[new_idx[i]] -= space[i]
        delta_j, feasible = move_delta(j, trial_state)
        if not feasible:
            continue
        trial_state[old_idx[j]] -= space[j]
        trial_state[new_idx[j]] += space[j]
        trial = chosen.copy()
        trial[i], trial[j] = False, True
        trial_proxy = gross_proxy(trial, trial_state)
        trial_cost = current_cost - move_cost_arr[i] + move_cost_arr[j]
        trial_ratio = trial_proxy / trial_cost
        if trial_ratio > current_ratio + 1e-15:
            chosen, state = trial, trial_state
            current_proxy, current_cost, current_ratio = trial_proxy, trial_cost, trial_ratio

    selected = merged.loc[chosen].copy()
    selected["old_distance"] = old_dist[chosen]
    selected["new_distance"] = new_dist[chosen]
    selected["distance_saved"] = selected["old_distance"] - selected["new_distance"]
    selected["move_cost"] = 300_000 + np.minimum(30 * selected["design_space"], 1_200_000)
    selected["distance_benefit"] = (
        selected["pick_priority"] * selected["distance_saved"]
    )
    selected["benefit_per_million"] = selected["distance_benefit"] / (selected["move_cost"] / 1_000_000)

    final_space = baseline_space.copy()
    final_count = baseline_count.copy()
    for row in selected.itertuples(index=False):
        oi, ni = loc_index[str(row.location_id)], loc_index[str(row.new_location_id)]
        final_space[oi] -= float(row.design_space)
        final_space[ni] += float(row.design_space)
        final_count[oi] -= 1
        final_count[ni] += 1

    distance_before = float(
        np.average(sku["distance_from_staging"], weights=np.maximum(sku["pick_priority"], 1e-9))
    )
    weighted_saving = float(selected["distance_benefit"].sum())
    distance_after = distance_before - weighted_saving / max(float(sku["pick_priority"].sum()), 1e-9)
    overflow_after = float(np.maximum(final_space - capacity, 0).sum())
    move_cost = float(selected["move_cost"].sum())
    distance_gain_pct = (distance_before - distance_after) / distance_before
    overflow_gain_pct = (baseline_overflow - overflow_after) / baseline_overflow
    gross_kpi_proxy = 0.20 * distance_gain_pct + 0.10 * overflow_gain_pct

    selected_cols = [
        "sku_id", "location_id", "new_location_id", "velocity_class", "temperature_type",
        "old_distance", "new_distance", "distance_saved", "pick_demand", "demand_cv",
        "design_space", "stockout_rate", "repl_jobs", "move_cost", "distance_benefit",
        "benefit_per_million",
    ]
    selected[selected_cols].sort_values("benefit_per_million", ascending=False).to_csv(
        OUT / f"diagnostics_{n_moves}.csv", index=False, encoding="utf-8-sig"
    )
    selected[["sku_id", "new_location_id"]].sort_values("sku_id").to_csv(
        OUT / f"sku_location_plan_{n_moves}.csv", index=False, encoding="utf-8-sig"
    )
    return {
        "moves": n_moves,
        "solver_status": "greedy benefit/cost + 40,000 constrained exchanges",
        "move_cost": move_cost,
        "move_budget_util": move_cost / 150_000_000,
        "distance_before": distance_before,
        "distance_after": distance_after,
        "distance_gain_pct": distance_gain_pct,
        "overflow_before": baseline_overflow,
        "overflow_after": overflow_after,
        "overflow_gain_pct": overflow_gain_pct,
        "overflow_locations_after": int((final_space > capacity).sum()),
        "max_util_after": float(np.max(final_space / capacity)),
        "gross_kpi_proxy": gross_kpi_proxy,
        "proxy_per_10m": gross_kpi_proxy / (move_cost / 10_000_000),
        "a_skus": int(selected["velocity_class"].eq("A").sum()),
        "b_skus": int(selected["velocity_class"].eq("B").sum()),
        "c_skus": int(selected["velocity_class"].eq("C").sum()),
    }


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    master, orders, inventory, replenishment = load_data()
    sku = feature_table(master, orders, inventory, replenishment)
    loc = location_table(master, inventory)
    full = pd.read_csv(FULL_DIAG, encoding="utf-8-sig")
    scenarios = [solve_count(n, sku, loc, full) for n in MOVE_COUNTS]
    frame = pd.DataFrame(scenarios)
    frame["incremental_cost"] = frame["move_cost"].diff()
    frame["incremental_proxy"] = frame["gross_kpi_proxy"].diff()
    frame["incremental_proxy_per_10m"] = frame["incremental_proxy"] / (frame["incremental_cost"] / 10_000_000)
    frame.to_csv(OUT / "scenario_comparison.csv", index=False, encoding="utf-8-sig")
    (OUT / "scenario_comparison.json").write_text(
        json.dumps(scenarios, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(frame.to_string(index=False))


if __name__ == "__main__":
    main()
