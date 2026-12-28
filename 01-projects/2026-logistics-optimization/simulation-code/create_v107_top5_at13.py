import csv
import os
import shutil


BASE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
SOURCE_DIR = os.path.join(BASE_DIR, "v104_위험상위5개만18_나머지19")
OUTPUT_DIR = os.path.join(BASE_DIR, "v107_위험상위5개만13_나머지19")


def main() -> None:
    if os.path.exists(OUTPUT_DIR):
        raise FileExistsError(f"기존 폴더 보호를 위해 중단합니다: {OUTPUT_DIR}")
    os.makedirs(OUTPUT_DIR)

    for filename in ["worker_schedule.csv", "sku_location_plan.csv"]:
        shutil.copy2(
            os.path.join(SOURCE_DIR, filename),
            os.path.join(OUTPUT_DIR, filename),
        )

    with open(
        os.path.join(SOURCE_DIR, "replenishment_schedule.csv"),
        newline="",
        encoding="utf-8-sig",
    ) as file:
        rows = list(csv.DictReader(file))

    exceptions = []
    for row in rows:
        if row["target_start_hour"] == "18":
            row["target_start_hour"] = "13"
            exceptions.append(row["sku_id"])

    if len(exceptions) != 5:
        raise ValueError(f"18시 예외가 5개가 아닙니다: {len(exceptions)}")

    with open(
        os.path.join(OUTPUT_DIR, "replenishment_schedule.csv"),
        "w",
        newline="",
        encoding="utf-8",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=["sku_id", "target_start_hour", "replenishment_qty"],
            lineterminator="\n",
        )
        writer.writeheader()
        writer.writerows(rows)

    with open(os.path.join(OUTPUT_DIR, "설명.md"), "w", encoding="utf-8") as file:
        file.write("# v107 위험 상위 5개만 13시\n\n")
        file.write("- v104와 같은 위험 상위 5개 SKU만 사용\n")
        file.write("- v104는 18시, v107은 피크 전 13시로 설정해 시간효과를 분리\n")
        file.write("- 나머지 495개는 19시\n")
        file.write("- 작업자·재배치는 동일\n\n")
        file.write("## 13시 예외 SKU\n")
        for sku_id in exceptions:
            file.write(f"- {sku_id}\n")

    print(OUTPUT_DIR)
    print(exceptions)


if __name__ == "__main__":
    main()
