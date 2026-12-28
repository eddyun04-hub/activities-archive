import csv
import os
import shutil


BASE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
SOURCE_DIR = os.path.join(BASE_DIR, "v102_SKU특징별_보충시간최적화")
AUDIT_PATH = os.path.join(SOURCE_DIR, "SKU별_보충시간_선정근거.csv")

VARIANTS = [
    ("v103_전체500SKU19_74.92기준", 0),
    ("v104_위험상위5개만18_나머지19", 5),
    ("v105_위험상위10개만18_나머지19", 10),
    ("v106_위험상위20개만18_나머지19", 20),
]


def read_csv(path: str) -> list[dict[str, str]]:
    with open(path, newline="", encoding="utf-8-sig") as file:
        return list(csv.DictReader(file))


def value(row: dict[str, str], field: str) -> float:
    try:
        return float(row[field])
    except (KeyError, TypeError, ValueError):
        return 0.0


def ranks(rows: list[dict[str, str]], field: str) -> dict[str, float]:
    ordered = sorted(rows, key=lambda row: (value(row, field), row["sku_id"]))
    denominator = max(1, len(ordered) - 1)
    return {row["sku_id"]: index / denominator for index, row in enumerate(ordered)}


def main() -> None:
    audit = read_csv(AUDIT_PATH)
    if len(audit) != 500 or len({row["sku_id"] for row in audit}) != 500:
        raise ValueError("선정근거 파일에 500개 고유 SKU가 없습니다.")

    weights = {
        "order_qty": 0.25,
        "peak_qty": 0.20,
        "stockout_impact": 0.20,
        "inventory_cover_risk": 0.15,
        "robust_demand": 0.10,
        "late_cancel_impact": 0.10,
    }
    field_ranks = {field: ranks(audit, field) for field in weights}
    interference_rank = ranks(audit, "interference_rate")

    scored = []
    for row in audit:
        sku_id = row["sku_id"]
        base_score = sum(
            weight * field_ranks[field][sku_id]
            for field, weight in weights.items()
        )
        score = base_score - 0.15 * interference_rank[sku_id]
        stable = value(row, "active_months") >= 5 and value(row, "monthly_cv") <= 0.50
        eligible = (
            field_ranks["order_qty"][sku_id] >= 0.40
            or field_ranks["stockout_impact"][sku_id] >= 0.50
        )
        if stable and eligible:
            scored.append((sku_id, score, row))

    scored.sort(key=lambda item: (-item[1], item[0]))
    all_skus = sorted(row["sku_id"] for row in audit)

    for folder_name, exception_count in VARIANTS:
        output_dir = os.path.join(BASE_DIR, folder_name)
        if os.path.exists(output_dir):
            raise FileExistsError(f"기존 폴더 보호를 위해 중단합니다: {output_dir}")
        os.makedirs(output_dir)

        for filename in ["worker_schedule.csv", "sku_location_plan.csv"]:
            shutil.copy2(
                os.path.join(SOURCE_DIR, filename),
                os.path.join(output_dir, filename),
            )

        exceptions = {sku_id for sku_id, _, _ in scored[:exception_count]}
        with open(
            os.path.join(output_dir, "replenishment_schedule.csv"),
            "w",
            newline="",
            encoding="utf-8",
        ) as file:
            writer = csv.writer(file, lineterminator="\n")
            writer.writerow(["sku_id", "target_start_hour", "replenishment_qty"])
            for sku_id in all_skus:
                writer.writerow([sku_id, 18 if sku_id in exceptions else 19, ""])

        with open(os.path.join(output_dir, "설명.md"), "w", encoding="utf-8") as file:
            file.write(f"# {folder_name}\n\n")
            file.write("- 비교 기준: 500개 SKU 모두 19시\n")
            file.write(f"- 위험도 상위 {exception_count}개만 18시, 나머지는 19시\n")
            file.write("- 작업자·12개 재배치는 v102와 동일\n")
            file.write("- 위험도: 수요·피크수요·결품영향·재고커버·안정수요·지연취소 - 간섭패널티\n")
            file.write("- 5개월 이상 반복수요, 월별 CV≤0.5, 수요/결품영향 자격조건 적용\n")
            if exception_count:
                file.write("\n## 18시 예외 SKU\n")
                for rank, (sku_id, score, row) in enumerate(scored[:exception_count], 1):
                    file.write(
                        f"- {rank}. {sku_id} ({row['effective_zone']}), score={score:.4f}, "
                        f"demand={value(row, 'order_qty'):.0f}, "
                        f"stockout_impact={value(row, 'stockout_impact'):.1f}, "
                        f"interference={value(row, 'interference_rate'):.3f}\n"
                    )

        print(output_dir)
        print("exceptions", exception_count, sorted(exceptions))


if __name__ == "__main__":
    main()
