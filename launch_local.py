#!/usr/bin/env python3
"""
Local desktop launcher for mini-swe-rag.

Solves: Streamlit (browser) cannot open a real OS folder dialog.
This script uses the native dialog (tkinter), saves the path, then starts Streamlit.

Usage:
  python launch_local.py              # optional: pick folder first, then UI
  python launch_local.py --pick-only  # only pick folder, write path, exit
  python launch_local.py --no-pick    # just start Streamlit
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent
WORKSPACES = ROOT / ".workspaces"
WORKSPACES.mkdir(exist_ok=True)
SELECTED = WORKSPACES / "selected_path.json"
RECENTS = WORKSPACES / "recents.json"


def pick_folder(title: str = "Open Folder – mini-swe-rag") -> str | None:
    """Native OS folder dialog (Windows / macOS / Linux)."""
    try:
        import tkinter as tk
        from tkinter import filedialog
    except ImportError:
        print("tkinter is required for the native folder dialog.")
        print("On Linux: sudo apt install python3-tk")
        return None

    root = tk.Tk()
    root.withdraw()
    root.attributes("-topmost", True)
    try:
        path = filedialog.askdirectory(title=title, mustexist=True)
    finally:
        root.destroy()
    return path or None


def save_selected(path: str) -> None:
    p = Path(path).resolve()
    SELECTED.write_text(
        json.dumps({"path": str(p), "name": p.name, "opened_at": datetime.now().isoformat(timespec="seconds")}, indent=2),
        encoding="utf-8",
    )
    # update recents
    entry = {"name": p.name, "path": str(p), "opened_at": datetime.now().isoformat(timespec="seconds")}
    recents = []
    if RECENTS.exists():
        try:
            recents = json.loads(RECENTS.read_text(encoding="utf-8"))
        except Exception:
            recents = []
    recents = [r for r in recents if r.get("path") != entry["path"]]
    recents.insert(0, entry)
    RECENTS.write_text(json.dumps(recents[:12], indent=2), encoding="utf-8")
    print(f"Selected workspace:\n  {p}")


def start_streamlit() -> int:
    cmd = [
        sys.executable, "-m", "streamlit", "run",
        str(ROOT / "streamlit_app.py"),
        "--server.headless", "true",
    ]
    print("Starting Streamlit…")
    return subprocess.call(cmd, cwd=str(ROOT))


def main() -> int:
    parser = argparse.ArgumentParser(description="mini-swe-rag local launcher with native Open Folder")
    parser.add_argument("--pick-only", action="store_true", help="Only open folder dialog and save path")
    parser.add_argument("--no-pick", action="store_true", help="Start UI without folder dialog")
    parser.add_argument("--path", type=str, default=None, help="Use this folder path directly")
    args = parser.parse_args()

    if args.path:
        p = Path(args.path)
        if not p.is_dir():
            print(f"Not a folder: {p}")
            return 1
        save_selected(str(p))
        if args.pick_only:
            return 0
        return start_streamlit()

    if not args.no_pick:
        path = pick_folder()
        if path:
            save_selected(path)
        elif args.pick_only:
            print("No folder selected.")
            return 1

    if args.pick_only:
        return 0
    return start_streamlit()


if __name__ == "__main__":
    raise SystemExit(main())
