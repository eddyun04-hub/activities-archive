"""Create a DACON-compatible ZIP with an explicit Unix-style model directory.

The supplied baseline archive contains a separate `model/` directory entry.
This packer mirrors that convention rather than relying on implicit directory
creation from nested file names.
"""

from __future__ import annotations

import stat
import zipfile
from pathlib import Path


ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "outputs" / "submit(v5).zip"
ARTIFACT = ROOT / "outputs" / "submit(v4)_build" / "model" / "logistic_artifact.joblib"
SCRIPT = ROOT /  "submission_script_v4.py"
REQUIREMENTS = ROOT /  "submission_requirements_v4.txt"


def unix_info(name: str, is_directory: bool) -> zipfile.ZipInfo:
    info = zipfile.ZipInfo(name)
    info.create_system = 3  # Unix, as in the supplied baseline archive.
    if is_directory:
        info.external_attr = ((stat.S_IFDIR | 0o755) << 16) | 0x10
        info.compress_type = zipfile.ZIP_STORED
    else:
        info.external_attr = (stat.S_IFREG | 0o644) << 16
        info.compress_type = zipfile.ZIP_DEFLATED
    return info


def add_file(archive: zipfile.ZipFile, source: Path, archive_name: str) -> None:
    if not source.is_file():
        raise FileNotFoundError(f"Missing packaging input: {source}")
    archive.writestr(unix_info(archive_name, False), source.read_bytes())


def main() -> None:
    if OUTPUT.exists():
        raise FileExistsError(f"Refusing to overwrite existing output: {OUTPUT}")
    with zipfile.ZipFile(OUTPUT, mode="x", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr(unix_info("model/", True), b"")
        add_file(archive, ARTIFACT, "model/logistic_artifact.joblib")
        add_file(archive, SCRIPT, "script.py")
        add_file(archive, REQUIREMENTS, "requirements.txt")
    print(f"Created {OUTPUT}")


if __name__ == "__main__":
    main()
