from multiprocessing import process
import sys
import re
import spacy
import logging
import pandas as pd
from tqdm import tqdm
from pathlib import Path
from typing import List, Optional

# Adjust path to import config
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.append(str(PROJECT_ROOT))

try:
    from src.config import (
        RAW_DATA_FILE, 
        PROCESSED_DATA_FILE, 
        SPACY_MODEL_NAME, 
        MIN_TOKEN_LENGTH,
        MODE_DEBUG,
        DEBUG_MAX_DOCS
    )
except ImportError as e:
    print(f"Configuration Error: {e}")
    sys.exit(1)

# Configure Logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger("Preprocessor")

# Initialize Spacy
try:
    # Disable 'ner' (Named Entity Recognition) and 'parser' for performance speedup
    nlp = spacy.load(SPACY_MODEL_NAME, disable=["ner", "parser"])
except OSError:
    logger.critical(f"Spacy model '{SPACY_MODEL_NAME}' not found.")
    logger.critical(f"Please run: python -m spacy download {SPACY_MODEL_NAME}")
    sys.exit(1)

def clean_and_tokenize(text: str) -> List[str]:
    """
    Performs NLP cleaning pipeline on a single text string.
    
    Pipeline:
    1. Lowercasing
    2. Regex cleaning (alphanumeric only)
    3. Spacy Tokenization
    4. Stopword removal & Lemmatization
    
    Args:
        text (str): The raw input text.
        
    Returns:
        List[str]: A list of clean, lemmatized tokens.
    """
    if not text:
        return []

    # 1. Fast Regex Cleaning
    # Remove all non-alphanumeric characters (keeps spaces)
    text = re.sub(r'[^a-zA-Z0-9\s]', '', text.lower())

    # 2. Spacy Processing
    # nlp.pipe is faster for batches, but nlp() is fine for apply() in pandas if carefully used
    doc = nlp(text)

    # 3. Filtering
    tokens: List[str] = [
        token.lemma_ 
        for token in doc 
        if not token.is_stop 
        and not token.is_punct 
        and not token.like_num
        and len(token.lemma_) > MIN_TOKEN_LENGTH
    ]
    
    return tokens

def run_preprocessing_pipeline() -> None:
    """
    Main execution function to load raw data, process it, and save the result.
    """
    if not RAW_DATA_FILE.exists():
        logger.error(f"Raw data file not found at {RAW_DATA_FILE}. Run data_loader.py first.")
        return

    logger.info("Loading raw dataset...")
    df = pd.read_json(RAW_DATA_FILE)
    
    # NOTE: For development testing, uncomment the next line to process only 1000 docs
    if MODE_DEBUG:
        logger.info(f"Running in DEBUG_MODE. Number of docs is maxed at {DEBUG_MAX_DOCS} docs.")
        df = df.head(DEBUG_MAX_DOCS)
    
    logger.info(f"Starting NLP pipeline for {len(df)} documents. This may take time.")

    # Enable progress bar for Pandas apply
    tqdm.pandas(desc="Tokenizing")

    # Create results using a list comprehension or explicit loop
    results = []
    for text in tqdm(df['act_raw_text'], total=df.shape[0], desc="Tokenizing"):
        results.append(clean_and_tokenize(text))
    df['tokens'] = results

    # Validate output
    empty_docs = df[df['tokens'].map(len) == 0]
    if not empty_docs.empty:
        logger.warning(f"{len(empty_docs)} documents resulted in 0 tokens after cleaning.")

    if MODE_DEBUG:
        df.info()
        print(df.describe())

    # Prepare final schema for Member B (Search) and Member C (AI)
    output_columns = ['doc_id', 'celex', 'eurovoc', 'act_name', 'authors', 'date_publication', 'act_raw_text', 'tokens']
    final_df = df[output_columns]

    logger.info(f"Saving processed corpus to {PROCESSED_DATA_FILE}...")
    final_df.to_json(PROCESSED_DATA_FILE, orient="records", indent=2)
    logger.info("Preprocessing complete.")

if __name__ == "__main__":
    run_preprocessing_pipeline()
