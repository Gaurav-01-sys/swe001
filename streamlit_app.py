"""Streamlit Cloud / local entry point."""
import runpy
from pathlib import Path
runpy.run_path(str(Path(__file__).parent / "ui" / "app.py"), run_name="__main__")
