"""PyInstaller --onedir build script for ComplaintCategorizer.exe on Windows."""

from __future__ import annotations

from pathlib import Path
import shutil
import subprocess
import sys


ROOT_DIR = Path(__file__).resolve().parent
DIST_APP_DIR = ROOT_DIR / "dist" / "ComplaintCategorizer"
BUILD_DIR = ROOT_DIR / "build"

REQUIRED_ASSETS = [
    ("app.py", "."),
    (".streamlit/config.toml", ".streamlit"),
    ("models/final_classifier.joblib", "models"),
    ("models/final_classifier_metadata.json", "models"),
    ("models/novelty_artifacts.joblib", "models"),
    ("models/novelty_metadata.json", "models"),
    ("src/paths.py", "src"),
    ("src/text_utils.py", "src"),
    ("src/features.py", "src"),
    ("src/novelty_clustering.py", "src"),
    ("src/inference.py", "src"),
    ("src/export_excel.py", "src"),
    ("src/export_pdf.py", "src"),
    ("src/export_html_report.py", "src"),
]

HIDDEN_IMPORTS = [
    "paths",
    "text_utils",
    "features",
    "novelty_clustering",
    "inference",
    "export_excel",
    "export_pdf",
    "export_html_report",
    "src.paths",
    "src.text_utils",
    "src.features",
    "src.novelty_clustering",
    "src.inference",
    "src.export_excel",
    "src.export_pdf",
    "src.export_html_report",
]


def verify_no_confidential_data(target_dir: Path) -> list[str]:
    """Ensure zero files from data/raw or data/processed exist inside target_dir."""
    forbidden_names: set[str] = set()
    for sub in ("data/raw", "data/processed"):
        d = ROOT_DIR / sub
        if d.exists():
            for f in d.rglob("*"):
                if f.is_file():
                    forbidden_names.add(f.name.lower())

    leaks: list[str] = []
    for f in target_dir.rglob("*"):
        if not f.is_file():
            continue
        rel_str = str(f.relative_to(target_dir)).replace("\\", "/").lower()
        if "data/raw" in rel_str or "data/processed" in rel_str:
            leaks.append(rel_str)
        elif f.name.lower() in forbidden_names:
            leaks.append(rel_str)
    return leaks


def build() -> int:
    """Run PyInstaller --onedir build and verify bundle contents."""
    if DIST_APP_DIR.exists():
        shutil.rmtree(DIST_APP_DIR)
    if BUILD_DIR.exists():
        shutil.rmtree(BUILD_DIR)

    cmd = [
        sys.executable,
        "-m",
        "PyInstaller",
        "--noconfirm",
        "--clean",
        "--onedir",
        "--name",
        "ComplaintCategorizer",
        "--paths",
        str(ROOT_DIR),
        "--paths",
        str(ROOT_DIR / "src"),
        "--copy-metadata",
        "streamlit",
        "--copy-metadata",
        "altair",
        "--copy-metadata",
        "packaging",
        "--collect-data",
        "streamlit",
        "--collect-data",
        "plotly",
        "--collect-submodules",
        "streamlit",
        "--collect-submodules",
        "sklearn",
        "--collect-submodules",
        "reportlab",
        "--collect-submodules",
        "openpyxl",
    ]

    for src_rel, dest_rel in REQUIRED_ASSETS:
        src_abs = ROOT_DIR / src_rel
        if not src_abs.exists():
            raise FileNotFoundError(f"Required bundle asset missing: {src_abs}")
        cmd.extend(["--add-data", f"{src_abs};{dest_rel}"])

    for mod in HIDDEN_IMPORTS:
        cmd.extend(["--hidden-import", mod])

    cmd.append(str(ROOT_DIR / "run_app.py"))

    print("Running PyInstaller --onedir build...")
    subprocess.run(cmd, cwd=str(ROOT_DIR), check=True)

    exe_path = DIST_APP_DIR / "ComplaintCategorizer.exe"
    if not exe_path.exists():
        raise RuntimeError(f"Expected executable not found: {exe_path}")

    leaks = verify_no_confidential_data(DIST_APP_DIR)
    if leaks:
        raise RuntimeError(f"Confidential files leaked into bundle: {leaks}")

    total_bytes = sum(f.stat().st_size for f in DIST_APP_DIR.rglob("*") if f.is_file())
    size_mb = total_bytes / (1024 * 1024)
    print(f"Build complete: {exe_path} ({size_mb:.2f} MB), confidential_leaks=0")
    return 0


if __name__ == "__main__":
    sys.exit(build())
