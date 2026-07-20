"""
Stage 2 — embed the 10 reference answers with the same embedding technology
used by the RAG system itself (Gemini `gemini-embedding-001`, 768 dimensions,
matching server/services/embeddingService.ts) so they live in the same vector
space as the chunks/questions and can later be compared to the RAG's answers.

Usage:
    python 02_embed_answers.py

Requires GEMINI_API_KEY, loaded from ../server/.env.
"""

import json
import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from google import genai

from qa_dataset import QA_PAIRS

EMBEDDING_MODEL = "gemini-embedding-001"
EMBEDDING_DIMENSIONS = 768

SCRIPT_DIR = Path(__file__).parent
OUTPUT_PATH = SCRIPT_DIR / "data" / "reference_embeddings.json"

sys.stdout.reconfigure(encoding="utf-8")


def get_client() -> genai.Client:
    load_dotenv(SCRIPT_DIR.parent / "server" / ".env")
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY not found (expected in server/.env)")
    return genai.Client(api_key=api_key)


def embed_text(client: genai.Client, text: str) -> list[float]:
    result = client.models.embed_content(
        model=EMBEDDING_MODEL,
        contents=text,
        config={"output_dimensionality": EMBEDDING_DIMENSIONS},
    )
    values = result.embeddings[0].values
    if not values:
        raise RuntimeError("Gemini embedding response did not contain values")
    return values


def main() -> None:
    client = get_client()
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    records = []
    for pair in QA_PAIRS:
        embedding = embed_text(client, pair["answer"])
        assert len(embedding) == EMBEDDING_DIMENSIONS, (
            f"Expected {EMBEDDING_DIMENSIONS} dims, got {len(embedding)}"
        )
        records.append(
            {
                "id": pair["id"],
                "question": pair["question"],
                "answer": pair["answer"],
                "embedding": embedding,
            }
        )
        print(f"[{pair['id']}] embedded ({len(embedding)} dims): {pair['question']}")

    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(records, f)

    print(f"\nSaved {len(records)} reference embeddings to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
