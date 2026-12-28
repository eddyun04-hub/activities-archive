import csv
import math
import os
import shutil
import statistics
from collections import Counter, defaultdict
from datetime import datetime

import openpyxl


BASE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
DATA_PATH = os.path.join(BASE_DIR, "학술교류제 자료.xlsx")
SOURCE_DIR = os.path.join(BASE_DIR, "v96_현재고득점_13-12-19-19-19-19")
OUTPUT_DIR = os.path.join(BASE_DIR, "v102_SKU특징별_보충시간최적화")
ZONES = ["ZA", "ZB", "ZC", "ZD", "ZE", "ZF"]
ANCHOR_HOUR = {"ZA": 13, "ZB": 12, "ZC": 19, "ZD": 19, "ZE": 19, "ZF": 19}


def read_csv(path: str) -> list[dict[str, str]]:
    with open(path, newline="", encoding="utf-8-sig") as file:
        return list(csv.DictReader(file))


def as_float(value, default=0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def as_datetime(value):
    if isinstance(value, datetime):
        return value
    return None


def percentile_ranks(values: dict[str, float]) -> dict[str, float]:
    ordered = sorted(values, key=lambda sku: (values[sku], sku))
    denominator = max(1, len(ordered) - 1)
    return {sku: index / denominator for index, sku in enumerate(ordered)}


def main() -> None:
    workbook = openpyxl.load_workbook(DATA_PATH, read_only=True, data_only=True)

    master_sheet = workbook["master_data"]
    master_rows = master_sheet.iter_rows(values_only=True)
    master_headers = next(master_rows)
    master = {
        str(row[0]): dict(zip(master_headers, row))
        for row in master_rows
    }

    relocated_zone = {
        row["sku_id"]: row["new_location_id"].split("-", 1)[0]
        for row in read_csv(os.path.join(SOURCE_DIR, "sku_location_plan.csv"))
    }

    metrics = {}
    for sku_id, item in master.items():
        metrics[sku_id] = {
            "sku_id": sku_id,
            "original_zone": str(item["zone_id"]),
            "effective_zone": relocated_zone.get(sku_id, str(item["zone_id"])),
            "velocity_class": str(item["velocity_class"]),
            "daily_avg_demand": as_float(item["daily_avg_demand"]),
            "safety_stock_days": as_float(item["safety_stock_days"]),
            "order_qty": 0.0,
            "order_lines": 0,
            "peak_qty": 0.0,
            "cancel_qty": 0.0,
            "late_qty": 0.0,
            "monthly_qty": defaultdict(float),
            "inventory_count": 0,
            "stockout_count": 0,
            "low_inventory_count": 0,
            "available_sum": 0.0,
            "overflow_count": 0,
            "repl_count": 0,
            "repl_interference_count": 0,
            "repl_peak_count": 0,
            "repl_stockout_count": 0,
            "repl_durations_min": [],
        }

    order_sheet = workbook["order_line_history"]
    rows = order_sheet.iter_rows(values_only=True)
    headers = next(rows)
    col = {name: index for index, name in enumerate(headers)}
    for row in rows:
        sku_id = str(row[col["sku_id"]])
        if sku_id not in metrics:
            continue
        item = metrics[sku_id]
        qty = as_float(row[col["qty"]])
        order_time = as_datetime(row[col["order_time"]])
        promise_time = as_datetime(row[col["promise_time"]])
        ship_time = as_datetime(row[col["ship_time"]])
        item["order_qty"] += qty
        item["order_lines"] += 1
        if order_time:
            item["monthly_qty"][order_time.month] += qty
            if 14 <= order_time.hour <= 17:
                item["peak_qty"] += qty
        if bool(row[col["cancel_flag"]]):
            item["cancel_qty"] += qty
        if promise_time and (ship_time is None or ship_time > promise_time):
            item["late_qty"] += qty

    inventory_sheet = workbook["inventory_snapshot"]
    rows = inventory_sheet.iter_rows(values_only=True)
    headers = next(rows)
    col = {name: index for index, name in enumerate(headers)}
    for row in rows:
        sku_id = str(row[col["sku_id"]])
        if sku_id not in metrics:
            continue
        item = metrics[sku_id]
        available = as_float(row[col["available_qty"]])
        item["inventory_count"] += 1
        item["available_sum"] += available
        item["stockout_count"] += int(available <= 0)
        item["low_inventory_count"] += int(available <= item["daily_avg_demand"])
        item["overflow_count"] += int(bool(row[col["overflow_flag"]]))

    repl_sheet = workbook["replenishment_log"]
    rows = repl_sheet.iter_rows(values_only=True)
    headers = next(rows)
    col = {name: index for index, name in enumerate(headers)}
    for row in rows:
        sku_id = str(row[col["sku_id"]])
        if sku_id not in metrics:
            continue
        item = metrics[sku_id]
        start = as_datetime(row[col["start_time"]])
        complete = as_datetime(row[col["complete_time"]])
        reason = str(row[col["repl_reason"]] or "").lower()
        pre_available = as_float(row[col["pre_available_qty"]])
        item["repl_count"] += 1
        item["repl_interference_count"] += int(bool(row[col["interference_risk_flag"]]))
        if start and 14 <= start.hour <= 17:
            item["repl_peak_count"] += 1
        if pre_available <= 0 or "stockout" in reason or "결품" in reason:
            item["repl_stockout_count"] += 1
        if start and complete and complete >= start:
            item["repl_durations_min"].append((complete - start).total_seconds() / 60)

    workbook.close()

    for item in metrics.values():
        inv_n = item["inventory_count"]
        repl_n = item["repl_count"]
        months = [item["monthly_qty"].get(month, 0.0) for month in range(1, 7)]
        monthly_mean = statistics.mean(months)
        monthly_std = statistics.pstdev(months)
        monthly_cv = monthly_std / monthly_mean if monthly_mean else 9.0
        recent_mean = statistics.mean(months[-2:])
        early_mean = statistics.mean(months[:4])
        trend_ratio = recent_mean / early_mean if early_mean else (2.0 if recent_mean else 1.0)
        stability = 1.0 / (1.0 + monthly_cv)
        active_months = sum(value > 0 for value in months)

        item["stockout_rate"] = item["stockout_count"] / inv_n if inv_n else 0.0
        item["low_inventory_rate"] = item["low_inventory_count"] / inv_n if inv_n else 0.0
        item["mean_available_qty"] = item["available_sum"] / inv_n if inv_n else 0.0
        item["overflow_rate"] = item["overflow_count"] / inv_n if inv_n else 0.0
        item["peak_demand_share"] = item["peak_qty"] / item["order_qty"] if item["order_qty"] else 0.0
        item["late_cancel_impact"] = item["late_qty"] + item["cancel_qty"]
        item["stockout_impact"] = item["stockout_rate"] * item["order_qty"]
        item["inventory_cover_risk"] = item["daily_avg_demand"] / max(1.0, item["mean_available_qty"])
        item["repl_stockout_pressure"] = item["repl_stockout_count"] / repl_n if repl_n else 0.0
        item["interference_rate"] = item["repl_interference_count"] / repl_n if repl_n else 0.0
        item["repl_peak_share"] = item["repl_peak_count"] / repl_n if repl_n else 0.0
        item["median_duration_min"] = (
            statistics.median(item["repl_durations_min"])
            if item["repl_durations_min"]
            else 0.0
        )
        item["monthly_cv"] = monthly_cv
        item["trend_ratio"] = min(3.0, trend_ratio)
        item["stability"] = stability
        item["active_months"] = active_months
        item["robust_demand"] = monthly_mean * stability

    by_zone = defaultdict(list)
    for sku_id, item in metrics.items():
        by_zone[item["effective_zone"]].append(sku_id)

    score_fields = {
        "order_qty": 0.18,
        "peak_qty": 0.15,
        "stockout_impact": 0.22,
        "low_inventory_rate": 0.10,
        "repl_stockout_pressure": 0.10,
        "late_cancel_impact": 0.08,
        "trend_ratio": 0.07,
        "robust_demand": 0.10,
    }
    interference_fields = {
        "interference_rate": 0.45,
        "repl_count": 0.20,
        "median_duration_min": 0.20,
        "repl_peak_share": 0.15,
    }

    policies = []
    for zone in ZONES:
        sku_ids = by_zone[zone]
        ranks = {
            field: percentile_ranks({sku: metrics[sku][field] for sku in sku_ids})
            for field in score_fields
        }
        interference_ranks = {
            field: percentile_ranks({sku: metrics[sku][field] for sku in sku_ids})
            for field in interference_fields
        }
        for sku_id in sku_ids:
            urgency = sum(weight * ranks[field][sku_id] for field, weight in score_fields.items())
            interference = sum(
                weight * interference_ranks[field][sku_id]
                for field, weight in interference_fields.items()
            )
            stable_factor = 0.85 + 0.15 * metrics[sku_id]["stability"]
            metrics[sku_id]["urgency_score"] = urgency * stable_factor
            metrics[sku_id]["interference_score"] = interference
            metrics[sku_id]["net_early_score"] = urgency * stable_factor - 0.20 * interference
            metrics[sku_id]["demand_rank"] = ranks["order_qty"][sku_id]
            metrics[sku_id]["stockout_impact_rank"] = ranks["stockout_impact"][sku_id]
            metrics[sku_id]["eligible_to_advance"] = (
                ranks["order_qty"][sku_id] >= 0.40
                or ranks["stockout_impact"][sku_id] >= 0.50
            )

        ordered = sorted(
            sku_ids,
            key=lambda sku: (-metrics[sku]["net_early_score"], sku),
        )
        high_count = max(1, math.ceil(len(ordered) * (0.10 if zone in {"ZA", "ZB"} else 0.08)))
        medium_count = 0 if zone in {"ZA", "ZB"} else max(1, math.ceil(len(ordered) * 0.12))
        high_set = set(ordered[:high_count])
        medium_set = set(ordered[high_count:high_count + medium_count])

        for sku_id in sorted(sku_ids):
            item = metrics[sku_id]
            anchor = ANCHOR_HOUR[zone]
            if (
                sku_id in high_set
                and item["active_months"] >= 5
                and item["eligible_to_advance"]
            ):
                if zone in {"ZA", "ZB"}:
                    hour = anchor - 1
                else:
                    duration_hours = max(1, math.ceil(item["median_duration_min"] / 60))
                    hour = max(11, 14 - duration_hours)
                bucket = "high_stable_pre_peak"
            elif (
                (sku_id in high_set or sku_id in medium_set)
                and item["eligible_to_advance"]
            ):
                hour = anchor if zone in {"ZA", "ZB"} else 18
                bucket = "medium_safety_margin"
            else:
                hour = anchor
                bucket = "zone_anchor"
            item["bucket"] = bucket
            item["target_start_hour"] = hour
            policies.append((sku_id, hour))

    policies.sort()
    if len(policies) != 500 or len({sku for sku, _ in policies}) != 500:
        raise ValueError("500개 고유 SKU 정책이 생성되지 않았습니다.")
    if any(hour not in {11, 12, 13, 18, 19} for _, hour in policies):
        raise ValueError("허용하지 않은 실험 시간이 생성되었습니다.")

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    for filename in ["worker_schedule.csv", "sku_location_plan.csv"]:
        shutil.copy2(os.path.join(SOURCE_DIR, filename), os.path.join(OUTPUT_DIR, filename))

    with open(os.path.join(OUTPUT_DIR, "replenishment_schedule.csv"), "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(["sku_id", "target_start_hour", "replenishment_qty"])
        for sku_id, hour in policies:
            writer.writerow([sku_id, hour, ""])

    audit_fields = [
        "sku_id", "effective_zone", "velocity_class", "daily_avg_demand", "order_qty",
        "peak_qty", "peak_demand_share", "stockout_rate", "stockout_impact",
        "low_inventory_rate", "mean_available_qty", "inventory_cover_risk",
        "repl_count", "repl_stockout_pressure", "interference_rate", "repl_peak_share",
        "median_duration_min", "late_cancel_impact", "monthly_cv", "trend_ratio",
        "stability", "active_months", "robust_demand", "urgency_score",
        "interference_score", "net_early_score", "demand_rank",
        "stockout_impact_rank", "eligible_to_advance", "bucket", "target_start_hour",
    ]
    with open(os.path.join(OUTPUT_DIR, "SKU별_보충시간_선정근거.csv"), "w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=audit_fields, lineterminator="\n")
        writer.writeheader()
        for sku_id, _ in policies:
            writer.writerow({field: metrics[sku_id][field] for field in audit_fields})

    hour_counts = Counter(hour for _, hour in policies)
    bucket_counts = Counter(metrics[sku]["bucket"] for sku, _ in policies)
    with open(os.path.join(OUTPUT_DIR, "설명.md"), "w", encoding="utf-8") as file:
        file.write("# v102 SKU 특징별 보충시간 최적화\n\n")
        file.write("- 검증된 Zone 기준값: ZA=13, ZB=12, ZC~ZF=19\n")
        file.write("- 14~17시는 보충·피킹 간섭 구간이라 배정하지 않음\n")
        file.write("- 수요·피크수요·결품영향량·저재고·보충압력·지연/취소·추세·월별 안정성을 결합\n")
        file.write("- 보충 간섭률·빈도·소요시간·피크 실행비중은 조기보충 이득에서 차감\n")
        file.write("- 5개월 이상 반복 수요가 확인되고 수요/결품영향 자격조건을 통과한 고위험 SKU만 피크 전 선제보충\n")
        file.write("- ZA·ZB는 검증된 기준을 보호하기 위해 저위험 SKU도 13/12를 유지\n")
        file.write("- ZC~ZF 중간위험 SKU는 18시, 나머지는 19시 이연\n")
        file.write("- 작업자·재배치 정책은 v96과 동일, 재배치 후 유효 Zone 적용\n")
        file.write("- replenishment_qty는 모두 빈칸\n\n")
        file.write("## 시간별 SKU 수\n")
        for hour in sorted(hour_counts):
            file.write(f"- {hour}시: {hour_counts[hour]}개\n")
        file.write("\n## 분류별 SKU 수\n")
        for bucket, count in sorted(bucket_counts.items()):
            file.write(f"- {bucket}: {count}개\n")

    print(OUTPUT_DIR)
    print("hours", dict(sorted(hour_counts.items())))
    print("buckets", dict(sorted(bucket_counts.items())))
    for zone in ZONES:
        zone_hours = Counter(metrics[sku]["target_start_hour"] for sku in by_zone[zone])
        print(zone, len(by_zone[zone]), dict(sorted(zone_hours.items())))


if __name__ == "__main__":
    main()
