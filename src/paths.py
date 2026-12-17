"""Path resolution helpers supporting both source and PyInstaller bundle execution."""

from __future__ import annotations

from pathlib import Path
import sys


def get_base_dir() -> Path:
    """Return the application root directory for normal Python or PyInstaller."""
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        return Path(meipass)
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent.parent


def resource_path(relative_path: str) -> Path:
    """Resolve a resource path relative to the application root directory."""
    return get_base_dir() / relative_path
