import sys
import pickle
import logging
import numpy as np
import pandas as pd
import torch
from pathlib import Path
from typing import List, Dict, Any
from tqdm import tqdm
from sentence_transformers import SentenceTransformer

# Adjust path to import config
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.append(str(PROJECT_ROOT))

try:
    from src.config import RAW_DATA_FILE, MODELS_DIR
except ImportError:
    RAW_DATA_FILE = PROJECT_ROOT / "data" / "raw" / "eurlex_raw.json"
    MODELS_DIR = PROJECT_ROOT / "data" / "models"

EMBEDDINGS_FILE = MODELS_DIR / "embeddings.pkl"

# Configure Logging
logging.basicConfig(
    level=logging.WARNING, # Reduced noise level to suppress non-critical lib warnings
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
# Explicitly set our logger to INFO so we still see our own messages
logger = logging.getLogger("Vectorizer")
logger.setLevel(logging.INFO)

MODEL_NAME = "all-MiniLM-L6-v2"
MAX_SEQ_LENGTH = 512 # Force model to use its full capacity
CHUNK_SIZE = 500     # Leave space for [CLS] and [SEP] tokens
CHUNK_OVERLAP = 50

def chunk_text_by_ids(text: str, tokenizer: Any) -> List[str]:
    """
    Splits text by converting to Token IDs first. This prevents the 
    tokenizer from truncating the input before we can split it.
    
    Args:
        text (str): Raw document text.
        tokenizer (Any): The HuggingFace tokenizer.

    Returns:
        List[str]: A list of text strings, each guaranteed to fit the model.
    """
    # 1. Encode to Integers (IDs) WITHOUT truncation
    # add_special_tokens=False because we want raw content IDs.
    # The model.encode() call later will add the CLS/SEP tokens automatically.
    try:
        token_ids = tokenizer.encode(
            text, 
            add_special_tokens=False, 
            truncation=False, 
            verbose=False
        )
    except Exception:
        # Fallback for extremely weird edge cases
        return [text[:2000]]

    # 2. Loop and Slice IDs
    chunks = []
    total_tokens = len(token_ids)
    
    if total_tokens <= CHUNK_SIZE:
        chunks.append(text)
    else:
        for i in range(0, total_tokens, CHUNK_SIZE - CHUNK_OVERLAP):
            # Extract window of IDs
            chunk_ids = token_ids[i : i + CHUNK_SIZE]
            
            # Decode back to string
            # skip_special_tokens=True cleans up any artifacts
            chunk_text = tokenizer.decode(chunk_ids, skip_special_tokens=True)
            
            if chunk_text.strip(): # Avoid empty chunks
                chunks.append(chunk_text)
                
    return chunks

def encode_long_document(text: str, model: SentenceTransformer) -> np.ndarray:
    """
    Orchestrates the chunking and pooling process for a single document.
    """
    # Use the new ID-based chunker
    chunks = chunk_text_by_ids(text, model.tokenizer)
    
    if not chunks:
        # Return zero vector if text was empty/invalid
        return np.zeros(384, dtype=np.float32)

    # Encode chunks
    # We rely on the model to handle batching internally for these chunks
    chunk_vectors = model.encode(chunks, batch_size=32, show_progress_bar=False)
    
    # Mean Pooling
    if len(chunk_vectors.shape) > 1:
        doc_vector = np.mean(chunk_vectors, axis=0)
    else:
        doc_vector = chunk_vectors
        
    return doc_vector

def generate_embeddings() -> None:
    """
    Main execution pipeline.
    """
    if not RAW_DATA_FILE.exists():
        logger.error(f"Data file not found at: {RAW_DATA_FILE}")
        return

    logger.info("Loading corpus...")
    df = pd.read_json(RAW_DATA_FILE)
    
    # Data Sanitization
    df['act_raw_text'] = df['act_raw_text'].fillna("").astype(str)
    df = df[df['act_raw_text'].str.strip().str.len() > 0]
    df = df.reset_index(drop=True)

    # Initialize Model with Strict Configuration
    device = "cuda" if torch.cuda.is_available() else "cpu"
    logger.info(f"Initializing Model: {MODEL_NAME} on {device.upper()}")
    
    model = SentenceTransformer(MODEL_NAME, device=device)
    
    # CRITICAL: Force the model to accept 512 tokens
    model.max_seq_length = MAX_SEQ_LENGTH
    
    logger.info(f"Model Max Sequence Length set to: {model.max_seq_length}")
    logger.info(f"Processing {len(df)} documents...")

    texts = df['act_raw_text'].tolist()
    final_embeddings = []

    # Process with Progress Bar
    for text in tqdm(texts, desc="Vectorizing", unit="doc"):
        vector = encode_long_document(text, model)
        final_embeddings.append(vector)

    # Stack and Save
    X = np.vstack(final_embeddings)

    output_data = {
        "doc_ids": df['doc_id'].tolist(),
        "X": X,
        "y": df['eurovoc'].tolist()
    }

    if not MODELS_DIR.exists():
        MODELS_DIR.mkdir(parents=True, exist_ok=True)

    logger.info(f"Saving embeddings (Shape: {X.shape}) to {EMBEDDINGS_FILE}...")
    try:
        with open(EMBEDDINGS_FILE, "wb") as f:
            pickle.dump(output_data, f)
        logger.info("Vectorization completed successfully.")
    except IOError as e:
        logger.error(f"Failed to save embeddings: {e}")
        sys.exit(1)

if __name__ == "__main__":
    generate_embeddings()
