"""Keep tests offline and away from the real data folder."""
import os
import sys
import tempfile
from pathlib import Path

os.environ["DATA_DIR"] = tempfile.mkdtemp()
os.environ["PYTHON_DOTENV_DISABLED"] = "1"
os.environ.pop("OPENAI_API_KEY", None)
os.environ.pop("GITHUB_TOKEN", None)
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
