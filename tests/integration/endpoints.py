"""Live test clients follow start.sh. In-process fixtures use the Python defaults."""

import sys
from functools import partial
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from qweninfer.api.paths import api_path, launcher_prefix

endpoint = partial(api_path, launcher_prefix())
