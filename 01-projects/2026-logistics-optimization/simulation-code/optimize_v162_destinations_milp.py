from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


CACHE = Path(__file__).resolve().parent / "work" / "relayout_cache"
SOURCE_ROOT = Path(__file__).resolve().parent / "data"
OUT = Path(__file__).resolve().parent / "work" / "v162_destination_optimization.json"


def main() -> None:
    source_dir = next(p for p in SOURCE_ROOT.iterdir() if p.is_dir() and p.name.startswith("v162_"))
    plan = pd.read_csv(source_dir / "sku_location_plan.csv")
    master = pd.read_pickle(CACHE / "master.pkl")
    orders = pd.read_pickle(CACHE / "orders.pkl")
    inventory = pd.read_pickle(CACHE / "inventory.pkl")

    master_i = master.set_index("sku_id")
    valid = orders.loc[orders["cancel_flag"].eq(0)]
    days = int((valid["order_time"].dt.normalize().max() - valid["order_time"].dt.normalize().min()).days + 1)
    raw_lines = valid.groupby("sku_id").size() / days
    max_space = inventory.groupby("sku_id")["occupied_space_liters"].max()
    capacity = inventory.groupby("location_id")["location_capacity_liters"].max()
    locations = master.groupby("location_id").agg(
        distance=("distance_from_staging", "median"),
        zone=("zone_id", "first"),
    )
    locations["capacity"] = locations.index.map(capacity)

    # Base load with all 12 movable SKUs removed from their original master positions.
    loads = master[["sku_id", "location_id"]].copy()
    loads["space"] = loads["sku_id"].map(max_space).fillna(0)
    base_load = loads.groupby("location_id")["space"].sum().reindex(locations.index, fill_value=0).copy()
    for sku_id in plan["sku_id"]:
        base_load[master_i.at[sku_id, "location_id"]] -= float(max_space.get(sku_id, 0))

    candidate_locs = locations[
        locations["capacity"].notna()
        & locations["zone"].isin(["ZA", "ZB"])
        & locations["distance"].le(20)
    ].copy()
    sku_ids = plan["sku_id"].tolist()

    current_value = 0.0
    for row in plan.itertuples(index=False):
        saved = float(master_i.at[row.sku_id, "distance_from_staging"]) - float(locations.at[row.new_location_id, "distance"])
        current_value += float(raw_lines.get(row.sku_id, 0)) * saved

    experiments = []
    for util_cap in [1.00, 0.97, 0.94, 0.90]:
        choices: list[list[str]] = []
        for i, sku_id in enumerate(sku_ids):
            origin = str(master_i.at[sku_id, "location_id"])
            old_distance = float(master_i.at[sku_id, "distance_from_staging"])
            item_choices = []
            for loc_id, loc in candidate_locs.iterrows():
                if loc_id == origin or float(loc["distance"]) >= old_distance:
                    continue
                available = util_cap * float(loc["capacity"]) - float(base_load[loc_id])
                if float(max_space.get(sku_id, 0)) <= available + 1e-9:
                    item_choices.append(str(loc_id))
            choices.append(sorted(item_choices, key=lambda loc_id: (locations.at[loc_id, "distance"], loc_id)))

        if any(not item_choices for item_choices in choices):
            experiments.append({"util_cap": util_cap, "success": False, "message": "No choices for one or more SKUs"})
            continue

        spaces = np.array([float(max_space.get(sku_id, 0)) for sku_id in sku_ids])
        weights = np.array([float(raw_lines.get(sku_id, 0)) for sku_id in sku_ids])
        available = {
            str(loc_id): util_cap * float(candidate_locs.at[loc_id, "capacity"]) - float(base_load[loc_id])
            for loc_id in candidate_locs.index
        }

        def objective(assignment: list[str]) -> float:
            return float(sum(weights[i] * float(locations.at[loc_id, "distance"]) for i, loc_id in enumerate(assignment)))

        rng = np.random.default_rng(20260811 + int(util_cap * 100))
        best_assignment: list[str] | None = None
        best_objective = float("inf")
        # Randomized greedy packing supplies feasible starts across different rack balances.
        for _ in range(10_000):
            remaining = dict(available)
            order = list(range(len(sku_ids)))
            rng.shuffle(order)
            order.sort(key=lambda i: spaces[i] + rng.random() * 8_000, reverse=True)
            assignment: list[str | None] = [None] * len(sku_ids)
            feasible = True
            for i in order:
                possible = [loc_id for loc_id in choices[i] if remaining[loc_id] + 1e-9 >= spaces[i]]
                if not possible:
                    feasible = False
                    break
                top = possible[: min(4, len(possible))]
                loc_id = top[int(rng.integers(0, len(top)))]
                assignment[i] = loc_id
                remaining[loc_id] -= spaces[i]
            if feasible:
                candidate = [str(loc_id) for loc_id in assignment]
                value = objective(candidate)
                if value < best_objective:
                    best_assignment, best_objective = candidate, value

        if best_assignment is None:
            experiments.append({"util_cap": util_cap, "success": False, "message": "Randomized packing found no feasible assignment"})
            continue

        # Local single moves and pair swaps polish the best packing.
        assignment = best_assignment
        load = {loc_id: 0.0 for loc_id in candidate_locs.index.astype(str)}
        for i, loc_id in enumerate(assignment):
            load[loc_id] += spaces[i]
        improved = True
        while improved:
            improved = False
            current_obj = objective(assignment)
            for i in range(len(sku_ids)):
                old_loc = assignment[i]
                for new_loc in choices[i]:
                    if new_loc == old_loc or load[new_loc] + spaces[i] > available[new_loc] + 1e-9:
                        continue
                    candidate = assignment.copy()
                    candidate[i] = new_loc
                    value = objective(candidate)
                    if value + 1e-9 < current_obj:
                        load[old_loc] -= spaces[i]
                        load[new_loc] += spaces[i]
                        assignment = candidate
                        improved = True
                        break
                if improved:
                    break
            if improved:
                continue
            for i in range(len(sku_ids)):
                for j in range(i + 1, len(sku_ids)):
                    li, lj = assignment[i], assignment[j]
                    if li == lj or lj not in choices[i] or li not in choices[j]:
                        continue
                    if load[li] - spaces[i] + spaces[j] > available[li] + 1e-9:
                        continue
                    if load[lj] - spaces[j] + spaces[i] > available[lj] + 1e-9:
                        continue
                    candidate = assignment.copy()
                    candidate[i], candidate[j] = lj, li
                    value = objective(candidate)
                    if value + 1e-9 < current_obj:
                        load[li] += spaces[j] - spaces[i]
                        load[lj] += spaces[i] - spaces[j]
                        assignment = candidate
                        improved = True
                        break
                if improved:
                    break

        optimized = []
        optimized_value = 0.0
        assigned_load = base_load.copy()
        for i, loc_id in enumerate(assignment):
            sku_id = sku_ids[i]
            optimized.append({"sku_id": sku_id, "new_location_id": loc_id})
            saved = float(master_i.at[sku_id, "distance_from_staging"]) - float(locations.at[loc_id, "distance"])
            optimized_value += float(raw_lines.get(sku_id, 0)) * saved
            assigned_load[loc_id] += float(max_space.get(sku_id, 0))

        changed = []
        current_dest = plan.set_index("sku_id")["new_location_id"]
        for row in optimized:
            if current_dest.at[row["sku_id"]] != row["new_location_id"]:
                changed.append({
                    "sku_id": row["sku_id"],
                    "from": current_dest.at[row["sku_id"]],
                    "to": row["new_location_id"],
                })
        experiments.append({
            "util_cap": util_cap,
            "success": True,
            "plan": optimized,
            "current_raw_value": current_value,
            "optimized_raw_value": optimized_value,
            "raw_value_gain": optimized_value - current_value,
            "changed": changed,
            "max_destination_util": float((assigned_load.loc[candidate_locs.index] / candidate_locs["capacity"]).max()),
        })

    OUT.write_text(json.dumps({
        "source_dir": str(source_dir),
        "experiments": experiments,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    for exp in experiments:
        print(json.dumps({k: v for k, v in exp.items() if k != "plan"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
