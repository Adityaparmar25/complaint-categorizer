"""Windows standalone launcher for Intelligent Customer Complaint Categorizer."""

from __future__ import annotations

import argparse
import multiprocessing
from pathlib import Path
import socket
import sys


_ROOT_DIR = Path(__file__).resolve().parent
_SRC_DIR = _ROOT_DIR / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from paths import get_base_dir, resource_path  # noqa: E402


def find_available_port(host: str = "127.0.0.1", start: int = 8501, end: int = 8520) -> int:
    """Return the first available TCP port in [start, end] on localhost."""
    for port in range(start, end + 1):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.settimeout(0.5)
            if sock.connect_ex((host, port)) != 0:
                return port
    return start


def main() -> int:
    """Launch Streamlit locally on 127.0.0.1 with strict offline flags."""
    multiprocessing.freeze_support()

    parser = argparse.ArgumentParser(description="Launch Complaint Categorizer locally.")
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Run Streamlit in headless mode for automated launch verification.",
    )
    args, _ = parser.parse_known_args()

    base_dir = get_base_dir()
    for p in (str(base_dir), str(base_dir / "src")):
        if p not in sys.path:
            sys.path.insert(0, p)

    app_path = str(resource_path("app.py"))
    port = find_available_port("127.0.0.1", 8501, 8520)
    headless_val = "true" if args.smoke_test else "false"

    from streamlit.web import cli as stcli

    sys.argv = [
        "streamlit",
        "run",
        app_path,
        "--global.developmentMode=false",
        "--server.address=127.0.0.1",
        f"--server.port={port}",
        f"--server.headless={headless_val}",
        "--browser.gatherUsageStats=false",
        "--server.fileWatcherType=none",
        "--client.toolbarMode=minimal",
        "--theme.base=light",
        "--theme.primaryColor=#1F6F8B",
        "--theme.backgroundColor=#F4F6F9",
        "--theme.secondaryBackgroundColor=#FFFFFF",
        "--theme.textColor=#111827",
    ]
    return int(stcli.main() or 0)


if __name__ == "__main__":
    sys.exit(main())
