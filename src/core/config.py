from dataclasses import dataclass
import os

# Thư mục gốc của project (nơi chứa file config.py)
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

@dataclass(frozen=True)
class PreprocessConfig:
    # Luôn trỏ đúng tới Project1/data dù chạy ở đâu
    data_dir: str = os.path.join(BASE_DIR, "data")
    encoding: str = "utf-8"
    json_path: str = os.path.join(BASE_DIR, "corpus_clean.json")
    # Cho phép dùng NLTK chỉ cho tokenization cơ bản (tùy chọn)
    use_nltk: bool = False

    # Giữ tiếng Việt (À-ỹ). Nếu muốn chỉ giữ a-zA-Z0-9 thì để False.
    keep_vietnamese: bool = True
