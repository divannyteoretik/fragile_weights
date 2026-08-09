import dotenv
from pathlib import Path
from typing import Final

dotenv.load_dotenv()

ASSETS_DIR: Final = Path("assets")
RESULTS_DIR: Final = Path("results")
