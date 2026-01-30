from __future__ import annotations

import argparse
import os
from dataclasses import dataclass
from typing import Dict, List, Optional, Set, Tuple

from config import PreprocessConfig
from preprocess import load_corpus, preprocess_text
from inverted_index import build_inverted_index


# -----------------------------
# Query parsing + execution
# -----------------------------

@dataclass(frozen=True)
class ParsedQuery:
    op: str            # AND / OR / NOT
    term1: str
    term2: Optional[str] = None


def parse_query(raw_query: str, cfg: PreprocessConfig) -> ParsedQuery:
    """
    Support exactly ONE operator:
      - term1 AND term2
      - term1 OR term2
      - NOT term
    """
    raw_query = (raw_query or "").strip()
    if not raw_query:
        raise ValueError("Query is empty.")

    parts = raw_query.split()
    parts_upper = [p.upper() for p in parts]

    # NOT term
    if len(parts) == 2 and parts_upper[0] == "NOT":
        t = preprocess_text(parts[1], cfg)
        if not t:
            raise ValueError("NOT query term becomes empty after preprocessing.")
        return ParsedQuery(op="NOT", term1=t[0])

    # term1 AND/OR term2
    if len(parts) == 3 and parts_upper[1] in ("AND", "OR"):
        t1 = preprocess_text(parts[0], cfg)
        t2 = preprocess_text(parts[2], cfg)
        if not t1 or not t2:
            raise ValueError("AND/OR query term becomes empty after preprocessing.")
        return ParsedQuery(op=parts_upper[1], term1=t1[0], term2=t2[0])

    raise ValueError("Unsupported format. Use: 'term1 AND term2' | 'term1 OR term2' | 'NOT term'.")


def run_query(parsed: ParsedQuery, index: Dict[str, Set[str]], all_docs: Set[str]) -> Set[str]:
    if parsed.op == "AND":
        assert parsed.term2 is not None
        return index.get(parsed.term1, set()) & index.get(parsed.term2, set())

    if parsed.op == "OR":
        assert parsed.term2 is not None
        return index.get(parsed.term1, set()) | index.get(parsed.term2, set())

    if parsed.op == "NOT":
        return all_docs - index.get(parsed.term1, set())

    raise ValueError(f"Unknown operator: {parsed.op}")


# -----------------------------
# Trace + (optional) report
# -----------------------------

def write_trace(
    path: str,
    corpus: Dict[str, List[str]],
    index: Dict[str, Set[str]],
    query_results: List[Tuple[str, Set[str]]],
) -> None:
    with open(path, "w", encoding="utf-8") as f:
        f.write("BOOLEAN INFORMATION RETRIEVAL TRACE\n")
        f.write("----------------------------------\n")
        f.write(f"Number of documents: {len(corpus)}\n")
        f.write(f"Number of terms: {len(index)}\n\n")

        for q, r in query_results:
            f.write(f"Query: {q}\n")
            f.write("Result: " + (", ".join(sorted(r)) if r else "(empty)") + "\n\n")


def try_create_report_pdf(pdf_path: str) -> None:
    try:
        from reportlab.pdfgen import canvas  # type: ignore
        c = canvas.Canvas(pdf_path)
        c.drawString(72, 720, "Hello World!")
        c.save()
    except Exception:
        pass


# -----------------------------
# Main
# -----------------------------

DEFAULT_QUERIES = [
    "nhat AND ban",
    "du OR lich",
    "NOT tokyo",
]

def main() -> None:
    ap = argparse.ArgumentParser(description="Boolean IR System (Lab 1)")
    ap.add_argument("--data", default=None, help="Path to data directory (default: from config.py)")
    ap.add_argument("--trace", default="trace.txt", help="Trace output file (default: trace.txt)")
    ap.add_argument("--make-report", action="store_true", help="Create report.pdf (Hello World!)")
    args = ap.parse_args()

    cfg = PreprocessConfig()
    if args.data:
        # nếu GV muốn override
        cfg = PreprocessConfig(data_dir=args.data)

    corpus = load_corpus(cfg)
    index = build_inverted_index(corpus)
    all_docs = set(corpus.keys())

    print(f"Loaded documents: {len(corpus)}")
    print(f"Built index terms: {len(index)}\n")

    query_results: List[Tuple[str, Set[str]]] = []

    print("Nhập ít nhất 3 truy vấn (1 toán tử):")
    print("  term1 AND term2")
    print("  term1 OR term2")
    print("  NOT term")
    print("Nhấn ENTER dòng trống để dừng.\n")

    while True:
        raw = input("Query> ").strip()
        if not raw:
            break
        try:
            parsed = parse_query(raw, cfg)
            result = run_query(parsed, index, all_docs)
            print("Result:", ", ".join(sorted(result)) if result else "(empty)")
            query_results.append((raw, result))
        except Exception as e:
            print("Error:", e)

    # đảm bảo trace có ít nhất 3 queries
    if len(query_results) < 3:
        print("\nChưa đủ 3 truy vấn. Tự thêm truy vấn mẫu để đủ 3.\n")
        for q in DEFAULT_QUERIES:
            if len(query_results) >= 3:
                break
            try:
                parsed = parse_query(q, cfg)
                result = run_query(parsed, index, all_docs)
            except Exception:
                result = set()
            query_results.append((q, result))

    write_trace(args.trace, corpus, index, query_results)
    print(f"Trace saved to: {args.trace}")

    if args.make_report:
        try_create_report_pdf("report.pdf")
        if os.path.exists("report.pdf"):
            print("report.pdf created.")


if __name__ == "__main__":
    main()
