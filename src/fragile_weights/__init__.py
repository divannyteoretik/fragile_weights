import os
from pathlib import Path
from typing import Final

import dotenv

PROJECT_DIR: Final = Path(__file__).resolve().parents[2]

dotenv.load_dotenv(PROJECT_DIR / ".env")

ASSETS_DIR: Final = PROJECT_DIR / "assets"
RESULTS_DIR: Final = PROJECT_DIR / "results"


def project_relative_path(path: str | Path) -> str:
    """Serialize a path relative to the project instead of as a host path."""
    resolved = Path(path).resolve()
    try:
        relative = resolved.relative_to(PROJECT_DIR)
    except ValueError:
        relative = Path(os.path.relpath(resolved, PROJECT_DIR))
    return relative.as_posix()
