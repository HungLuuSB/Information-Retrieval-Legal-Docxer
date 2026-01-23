import os
from pathlib import Path

# ==========================================
# 1. BASE PATHS (Dynamic & Cross-Platform)
# ==========================================
# This gets the directory where THIS file is (src/)
SRC_DIR = Path(__file__).parent.resolve()

# This gets the project root (one level up from src/)
PROJECT_ROOT = SRC_DIR.parent

# ==========================================
# 2. DATA DIRECTORIES
# ==========================================
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
MODELS_DIR = DATA_DIR / "models"
INDEX_DIR = DATA_DIR / "indexes"

# Ensure these folders exist immediately when config is imported
for folder in [RAW_DATA_DIR, PROCESSED_DATA_DIR, MODELS_DIR, INDEX_DIR]:
    folder.mkdir(parents=True, exist_ok=True)

# ==========================================
# 3. FILE PATHS (The "Single Source of Truth")
# ==========================================
RAW_DATA_FILE = RAW_DATA_DIR / "eurlex_raw.json"
PROCESSED_DATA_FILE = PROCESSED_DATA_DIR / "corpus_clean.json"

INVERTED_INDEX_FILE = INDEX_DIR / "inverted_index.pkl"
BM25_MODEL_FILE = INDEX_DIR / "bm25_model.pkl"

EMBEDDINGS_FILE = MODELS_DIR / "embeddings.pkl"
CLASSIFIER_MODEL_FILE = MODELS_DIR / "classifier.joblib"
TFIDF_VECTORIZER_FILE = MODELS_DIR / "tfidf_vectorizer.joblib"

# ==========================================
# 4. CONFIGURATION CONSTANTS
# ==========================================
# NLP Settings
SPACY_MODEL_NAME = "en_core_web_sm"
SENTENCE_TRANSFORMER_MODEL = "all-MiniLM-L6-v2"

# Search Settings
TOP_K_RESULTS = 20  # How many results to return by default

API_HOST = "127.0.0.1"
API_PORT = 8000
DEBUG_MODE = True
