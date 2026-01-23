import sys
import json
import logging
import pandas as pd
from datasets import load_dataset  # type: ignore
from pathlib import Path
from typing import List, Dict, Any

# Adjust path to import config
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.append(str(PROJECT_ROOT))

try:
    from src.config import RAW_DATA_FILE, RAW_DATA_DIR, LABEL_MAP_FILE
except ImportError as e:
    logging.critical(f"Configuration import failed: {e}")
    sys.exit(1)

# Configure Logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger("DataLoader")

def fetch_and_save_data() -> None:
    """
    Downloads the LexGLUE (EurLex) dataset, extracts label mappings,
    and saves the raw training data to JSON.
    """
    logger.info("Initializing download from Hugging Face Hub (dataset: lex_glue/eurlex)...")
    
    try:
        # Load only the 'train' split to ensure consistent training data
        dataset = load_dataset("lex_glue", "eurlex", split="train")
    except Exception as e:
        logger.critical(f"Failed to download dataset: {e}")
        raise

    # 1. Extract Label Definitions
    # The dataset uses IDs (0, 1, 2) for labels. We need the actual names (e.g., 'Tax law').
    try:
        label_names: List[str] = dataset.features['labels'].feature.names
        logger.info(f"Extracted {len(label_names)} unique label categories.")
        
        with open(LABEL_MAP_FILE, "w", encoding="utf-8") as f:
            json.dump(label_names, f, indent=2)
        logger.info(f"Label map saved to {LABEL_MAP_FILE}")
    except AttributeError as e:
        logger.error(f"Could not extract label features: {e}")

    # 2. Convert to DataFrame
    df = pd.DataFrame(dataset)
    
    # 3. Enhance Metadata
    # Create a 'display title' for the UI (first 100 chars of text)
    df['display_title'] = df['text'].apply(lambda x: x[:100].strip() + "...")
    df['doc_id'] = df.index

    logger.info(f"Successfully loaded {len(df)} documents.")

    # 4. Serialize to Disk
    try:
        logger.info(f"Saving raw data to {RAW_DATA_FILE}...")
        df.to_json(RAW_DATA_FILE, orient="records", indent=2)
        logger.info("Data loader completed successfully.")
    except IOError as e:
        logger.critical(f"Disk write failed: {e}")
        raise

if __name__ == "__main__":
    fetch_and_save_data()
