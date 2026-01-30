from __future__ import annotations

import os
from collections import Counter

from config import PreprocessConfig
from preprocess import load_corpus


def main() -> None:
    cfg = PreprocessConfig(
        # data_dir đã là đường dẫn tuyệt đối tới Project1/data nên không cần sửa
        use_nltk=False,
        keep_vietnamese=True,
    )

    print("Working directory:", os.getcwd())
    print("Data directory:", cfg.data_dir)

    corpus = load_corpus(cfg)

    print(f"\nLoaded documents: {len(corpus)}")
    total_tokens = sum(len(toks) for toks in corpus.values())
    print(f"Total tokens: {total_tokens}")

    counter = Counter()
    for toks in corpus.values():
        counter.update(toks)

    print("\nTop 20 tokens:")
    for tok, freq in counter.most_common(20):
        print(f"{tok:20s} {freq}")

    first_doc = next(iter(corpus.keys()))
    print(f"\nSample doc: {first_doc}")
    print("Tokens (first 50):", corpus[first_doc][:50])


if __name__ == "__main__":
    main()
