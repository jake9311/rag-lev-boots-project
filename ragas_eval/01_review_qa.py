"""
Stage 1 — print the curated Q&A dataset for manual review.

Usage:
    python 01_review_qa.py
"""

import sys

from qa_dataset import QA_PAIRS

sys.stdout.reconfigure(encoding="utf-8")


def main() -> None:
    print(f"Loaded {len(QA_PAIRS)} question/answer pairs.\n")

    for pair in QA_PAIRS:
        print(f"[{pair['id']}] Q: {pair['question']}")
        print(f"    A: {pair['answer']}")
        print(f"    Source: {pair['source']}")
        print(f"    Quote:  \"{pair['source_quote']}\"")
        print()


if __name__ == "__main__":
    main()
