"""Runtime directories shared by the launcher, Python bindings and developer tests."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HOME = Path(os.environ.get("QWENINFER_HOME", Path.home() / ".local/share/qweninfer")).expanduser()
LIB_DIR = HOME / "lib"
OPS_DIR = HOME / "ops"
