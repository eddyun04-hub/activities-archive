"""Synthetic regression test for the original v103–v107 experiment scripts."""
import csv
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import create_v103_v106_sparse_exceptions as variants
import create_v107_top5_at13 as early


class ReplenishmentTest(unittest.TestCase):
    def test_exception_count_and_timing(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source = root / "data" / Path(variants.SOURCE_DIR).name
            source.mkdir(parents=True)
            for name in ("worker_schedule.csv", "sku_location_plan.csv"):
                (source / name).touch()  # Only copied by these scripts.
            with (source / Path(variants.AUDIT_PATH).name).open("w", encoding="utf-8", newline="") as f:
                writer = csv.writer(f)
                writer.writerow("sku_id active_months monthly_cv effective_zone order_qty peak_qty stockout_impact inventory_cover_risk robust_demand late_cancel_impact interference_rate".split())
                for n in range(500):
                    writer.writerow([f"TEST{n:03}", 6, 0.2, "TEST", *([n] * 6), 499 - n])
            for module in (variants, early):
                script = shutil.copy(module.__file__, root)
                subprocess.run([sys.executable, "-X", "utf8", script], check=True, stdout=subprocess.DEVNULL)

            def schedule(name):
                with (root / "data" / name / "replenishment_schedule.csv").open(encoding="utf-8") as f:
                    rows = list(csv.DictReader(f))
                self.assertEqual(len(rows), 500)
                return {row["sku_id"]: int(row["target_start_hour"]) for row in rows}

            for name, count in variants.VARIANTS:
                self.assertEqual(schedule(name), {
                    f"TEST{i:03}": 18 if i >= 500 - count else 19 for i in range(500)
                })
            self.assertEqual(schedule(Path(early.OUTPUT_DIR).name), {
                f"TEST{i:03}": 13 if i >= 495 else 19 for i in range(500)
            })


if __name__ == "__main__":
    unittest.main()
