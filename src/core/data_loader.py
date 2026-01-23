import sys
import os
import logging
import json
from pathlib import Path
import pandas as pd
import kagglehub
from dotenv import load_dotenv

# Adjust path to import config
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
logger = logging.getLogger("KaggleHubLoader")

# Load environment variables
load_dotenv()

# Dataset Configuration
# Using the EurLex dataset from Kaggle
DATASET_HANDLE = "puskas78/eurlex-dataset"

def validate_environment() -> None:
    """
    Checks if necessary environment variables are set.
    Logs a warning if credentials are missing, as kagglehub may prompt interactively.
    """
    if not os.getenv("KAGGLE_USERNAME") or not os.getenv("KAGGLE_API_TOKEN"):
        logger.warning("No KAGGLE_USERNAME or KAGGLE_KEY found in environment variables.")
        logger.warning("Authentication may require manual input or fail.")

def load_data() -> None:
    """
    Downloads the dataset via kagglehub, extracts the CSV, and saves it as JSON.
    """
    validate_environment()

    logger.info(f"Initiating download for dataset: {DATASET_HANDLE}")
    
    try:
        # Download dataset (kagglehub handles caching automatically)
        path = kagglehub.dataset_download(DATASET_HANDLE)
        logger.info(f"Dataset downloaded to cache location: {path}")
        
        # Locate the CSV file within the downloaded folder
        dataset_dir = Path(path)
        csv_files = list(dataset_dir.glob("*.csv"))
        
        if not csv_files:
            logger.error("No CSV files found in the downloaded dataset directory.")
            sys.exit(1)

        # Select the largest CSV file, assuming it is the main dataset
        main_csv = max(csv_files, key=os.path.getsize)
        logger.info(f"Identified main data file: {main_csv.name}")

        # Process the CSV
        logger.info("Reading CSV file into DataFrame...")
        df = pd.read_csv(
            main_csv,
            dtype={
                'Date_publication': str,
                'Temporal_status': str,
                'Oeil_link': str
            },
            low_memory=False)
        
        # Validation: Check for minimum required columns
        if 'act_raw_text' not in df.columns:
            logger.error("Critical error: 'text' column missing from dataset.")
            sys.exit(1)

        # Naming convention
        df.columns = df.columns.str.lower()

        if MODE_DEBUG:
            df.info()
            df.describe()
            print(df.head(5))
        
        # Ensure directory exists
        if not RAW_DATA_FILE.parent.exists():
            RAW_DATA_FILE.parent.mkdir(parents=True, exist_ok=True)

        # ID Indexing
        df['doc_id'] = range(len(df))
        cols = ['doc_id'] + [c for c in df.columns if c != 'doc_id']
        df = df[cols]

        logger.info(f"Saving {len(df)} records to {RAW_DATA_FILE}...")
        df.to_json(RAW_DATA_FILE, orient="records", indent=2)
        logger.info("Data pipeline completed successfully.")

    except Exception as e:
        logger.critical(f"Fatal error during data loading: {e}")
        sys.exit(1)

if __name__ == "__main__":
    load_data()
