from pathlib import Path
from typing import Final

import dotenv

PROJECT_DIR: Final = Path(__file__).resolve().parents[2]

dotenv.load_dotenv(PROJECT_DIR / ".env")

ASSETS_DIR: Final = PROJECT_DIR / "assets"
RESULTS_DIR: Final = PROJECT_DIR / "results"
