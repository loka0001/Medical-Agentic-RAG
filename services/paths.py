"""Where runtime files are written. Vercel only allows writes under the temp dir."""

import os
import tempfile
from pathlib import Path


def data_dir() -> Path:
    if os.getenv("DATA_DIR"):
        return Path(os.environ["DATA_DIR"])
    if os.getenv("VERCEL"):
        return Path(tempfile.gettempdir()) / "postop-data"
    return Path(__file__).resolve().parents[1] / "data"
