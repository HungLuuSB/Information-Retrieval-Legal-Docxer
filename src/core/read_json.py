import pandas as pd
import sys
import os
import logging
import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.append(str(PROJECT_ROOT))
try:
    from src.config import (RAW_DATA_FILE, MODE_DEBUG)
except ImportError:
    # Fallback for direct script execution if config import fails
    RAW_DATA_FILE = PROJECT_ROOT / "data" / "raw" / "eurlex_raw.json"
    MODE_DEBUG = True

# Configure Logging
logging.basicConfig(
    level=logging.INFO, 
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger("ReadJson")

def read_json() -> None:
    if not RAW_DATA_FILE.exists():
        logger.error(f"Raw data file not found at {RAW_DATA_FILE}. Run data_loader.py first.")
        return

    logger.info("Loading raw dataset...")
    df = pd.read_json(RAW_DATA_FILE)

    df.info()
    print(df.describe())
    print(df.head(5))
    print(df.tail(5))

if __name__ == "__main__":
    read_json()
