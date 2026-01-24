import sys
import pickle
import logging
import numpy as np
from pathlib import Path
from typing import Dict, List, Any

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger("Inspector")

def inspect_pickle_file(file_path: str) -> None:
    """
    Loads a pickle file and logs the structure, shapes, and data types
    of its contents.
    
    Args:
        file_path (str): The relative or absolute path to the .pkl file.
    """
    path_obj = Path(file_path)
    
    if not path_obj.exists():
        logger.error(f"File not found: {path_obj}")
        return

    logger.info(f"Loading artifact: {path_obj}")
    
    try:
        with open(path_obj, "rb") as f:
            data: Dict[str, Any] = pickle.load(f)
            
        # 1. Inspect Keys
        keys = list(data.keys())
        logger.info(f"Keys found: {keys}")

        # 2. Inspect Embeddings (X)
        if "X" in data:
            X = data["X"]
            if isinstance(X, np.ndarray):
                logger.info(f"X (Embeddings) Shape: {X.shape}")
                logger.info(f"X Data Type: {X.dtype}")
                logger.info(f"X Data: {X[0]}")
            else:
                logger.warning(f"X is not a numpy array. Type: {type(X)}")

        # 3. Inspect Labels (y)
        if "y" in data:
            y = data["y"]
            logger.info(f"y (Labels) Count: {len(y)}")
            if len(y) > 0:
                logger.info(f"Sample Label (Index 0): {y[0]}")

        # 4. Inspect Document IDs
        if "doc_ids" in data:
            ids = data["doc_ids"]
            logger.info(f"Document IDs Count: {len(ids)}")
            logger.info(f"Sample IDs: {ids[:5]}")
    except Exception as e:
        logger.critical(f"Failed to inspect pickle file: {e}")
        sys.exit(1)

if __name__ == "__main__":
    # Default to the known model path
    inspect_pickle_file("data/models/embeddings.pkl")
