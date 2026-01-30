from __future__ import annotations

from collections import defaultdict
from typing import Dict, List, Set


def build_inverted_index(corpus: Dict[str, List[str]]) -> Dict[str, Set[str]]:
    """
    Build inverted index:
      term -> set(doc_id)
    """
    index = defaultdict(set)
    for doc_id, tokens in corpus.items():
        for t in tokens:
            index[t].add(doc_id)
    return dict(index)
