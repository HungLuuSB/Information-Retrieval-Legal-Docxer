from __future__ import annotations

import os
import re
from typing import Dict, List

from config import PreprocessConfig


def _build_clean_regex(keep_vietnamese: bool) -> re.Pattern:
    """
    Regex để loại bỏ dấu câu/ký tự đặc biệt.
    - keep_vietnamese=True: giữ chữ cái tiếng Việt (À-ỹ)
    """
    if keep_vietnamese:
        return re.compile(r"[^0-9a-zA-ZÀ-ỹ\s]+", flags=re.UNICODE)
    return re.compile(r"[^0-9a-zA-Z\s]+", flags=re.UNICODE)


def preprocess_text(text: str, cfg: PreprocessConfig) -> List[str]:
    """
    Tiền xử lý theo yêu cầu:
    1) lowercase
    2) loại bỏ dấu câu/ký tự đặc biệt
    3) tách từ theo khoảng trắng (hoặc NLTK nếu bật)
    """
    # (2) chữ thường
    text = text.lower()

    # (3) loại bỏ ký tự đặc biệt
    cleaner = _build_clean_regex(cfg.keep_vietnamese)
    text = cleaner.sub(" ", text)
    text = re.sub(r"\s+", " ", text).strip()

    # (4) tokenize
    if cfg.use_nltk:
        return nltk_tokenize_basic(text)

    return text.split()


def nltk_tokenize_basic(text: str) -> List[str]:
    """
    (5) Tuỳ chọn dùng NLTK cho tokenization cơ bản.
    Nếu NLTK không có sẵn thì fallback sang split().
    """
    try:
        import nltk  # type: ignore
        from nltk.tokenize import word_tokenize  # type: ignore

        try:
            nltk.data.find("tokenizers/punkt")
        except LookupError:
            nltk.download("punkt", quiet=True)

        tokens = word_tokenize(text)
        return [t for t in tokens if t.strip()]
    except Exception:
        return text.split()


def load_corpus(cfg: PreprocessConfig) -> Dict[str, List[str]]:
    """
    (1) Đọc toàn bộ file .txt trong thư mục data/
    Trả về dict: {doc_id(filename): [tokens]}
    """
    if not os.path.isdir(cfg.data_dir):
        raise FileNotFoundError(f"Không tìm thấy thư mục dữ liệu: {cfg.data_dir}")

    files = sorted([f for f in os.listdir(cfg.data_dir) if f.lower().endswith(".txt")])
    if not files:
        raise FileNotFoundError(f"Không có file .txt trong: {cfg.data_dir}")

    corpus: Dict[str, List[str]] = {}
    for filename in files:
        path = os.path.join(cfg.data_dir, filename)
        with open(path, "r", encoding=cfg.encoding, errors="ignore") as f:
            text = f.read()
        corpus[filename] = preprocess_text(text, cfg)

    return corpus

import json 

def load_corpus(cfg: PreprocessConfig) -> Dict[str, List[str]]:
    """
    Đọc dữ liệu từ file corpus_clean.json thay vì các file .txt
    """
    if not os.path.exists(cfg.json_path):
        raise FileNotFoundError(f"Không tìm thấy file JSON: {cfg.json_path}")

    with open(cfg.json_path, "r", encoding=cfg.encoding) as f:
        data = json.load(f)

    corpus = {}
    for item in data:
        # Lấy doc_id làm key và danh sách tokens có sẵn trong JSON làm value
        doc_id = str(item["doc_id"])
        tokens = item["tokens"]
        corpus[doc_id] = tokens
        
    return corpus