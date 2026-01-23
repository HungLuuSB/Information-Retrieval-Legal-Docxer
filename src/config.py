import os
import sys
from pathlib import Path
from typing import List

# ==========================================
# 1. BASE PATH DEFINITIONS
# ==========================================
# Resolve the absolute path of the 'src' directory
SRC_DIR: Path = Path(__file__).parent.resolve()

# Resolve the project root (one level up from src)
PROJECT_ROOT: Path = SRC_DIR.parent

# ==========================================
# 2. DATA DIRECTORY STRUCTURE
# ==========================================
DATA_DIR: Path = PROJECT_ROOT / "data"
RAW_DATA_DIR: Path = DATA_DIR / "raw"
PROCESSED_DATA_DIR: Path = DATA_DIR / "processed"
MODELS_DIR: Path = DATA_DIR / "models"
INDEX_DIR: Path = DATA_DIR / "indexes"

# Automatically create directories if they do not exist
for directory in [RAW_DATA_DIR, PROCESSED_DATA_DIR, MODELS_DIR, INDEX_DIR]:
    try:
        directory.mkdir(parents=True, exist_ok=True)
    except PermissionError as e:
        print(f"CRITICAL ERROR: Permission denied creating {directory}. {e}")
        sys.exit(1)

# ==========================================
# 3. FILE ARTIFACT PATHS
# ==========================================
# Input/Output for Member A
RAW_DATA_FILE: Path = RAW_DATA_DIR / "eurlex_raw.json"
LABEL_MAP_FILE: Path = RAW_DATA_DIR / "label_map.json"
PROCESSED_DATA_FILE: Path = PROCESSED_DATA_DIR / "corpus_clean.json"

# Output for Vectorization
EMBEDDINGS_FILE: Path = MODELS_DIR / "embeddings.pkl"

# ==========================================
# 4. ALGORITHM PARAMETERS
# ==========================================
# NLP Model Settings
SPACY_MODEL_NAME: str = "en_core_web_sm"
SENTENCE_TRANSFORMER_MODEL: str = "all-MiniLM-L6-v2"

# Data Processing Settings
BATCH_SIZE: int = 32
MIN_TOKEN_LENGTH: int = 2  # Discard single character tokens like "a", "i"

# ==========================================
# 5. PROJECT SETTINGS
# ==========================================

MODE_DEBUG: bool = True
DEBUG_MAX_DOCS: int = 1000
