"""
Stage 3 — ask the live RAG each of the 10 reference questions, embed its
answers (same embedding technology as stage 2), and score each answer by the
cosine distance between its vector and the reference-answer vector.

score = cosine_distance(reference_vector, rag_answer_vector) * 100
  <= 10  -> "Excellent"
  <= 20  -> "Good"
  >  20  -> "Needs accuracy"

Requires:
  - The server running locally (`npm run dev` in server/) with the knowledge
    base already loaded (`POST /api/load_data`).
  - GEMINI_API_KEY, loaded from ../server/.env.

Env vars (optional):
  - RAG_API_URL: defaults to http://localhost:3000/api/ask
  - REQUEST_DELAY_SECONDS: pause between Gemini-hitting steps (default 10s)

Usage:
    python 03_evaluate.py
"""

import json
import os
import sys
import time
from pathlib import Path

import requests
from dotenv import load_dotenv
from google import genai

EMBEDDING_MODEL = "gemini-embedding-001"
EMBEDDING_DIMENSIONS = 768

SCRIPT_DIR = Path(__file__).parent
REFERENCE_PATH = SCRIPT_DIR / "data" / "reference_embeddings.json"

RAG_API_URL = os.environ.get("RAG_API_URL", "http://localhost:3000/api/ask")

EXCELLENT_THRESHOLD = 10
GOOD_THRESHOLD = 20

# Each RAG call makes 3 Gemini calls server-side (embed query, judge, generate),
# plus this script makes 1 more to embed the RAG's answer -- back-to-back over
# 10 questions that's enough to trip Gemini's free-tier rate limit. This delay
# is inserted between Gemini-hitting steps to stay under it.
REQUEST_DELAY_SECONDS = float(os.environ.get("REQUEST_DELAY_SECONDS", "10"))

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


def cosine_distance(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = sum(x * x for x in a) ** 0.5
    norm_b = sum(y * y for y in b) ** 0.5
    return 1 - (dot / (norm_a * norm_b))


def rate(score: float) -> str:
    if score <= EXCELLENT_THRESHOLD:
        return "Excellent"
    if score <= GOOD_THRESHOLD:
        return "Good"
    return "Needs accuracy"


def ask_rag(question: str) -> str:
    response = requests.post(RAG_API_URL, json={"userQuestion": question}, timeout=60)
    response.raise_for_status()
    body = response.json()
    if body.get("error"):
        raise RuntimeError(f"RAG returned an error: {body['error']}")
    return body["answer"]


def main() -> None:
    if not REFERENCE_PATH.exists():
        raise RuntimeError(
            f"{REFERENCE_PATH} not found — run 02_embed_answers.py first"
        )

    with open(REFERENCE_PATH, "r", encoding="utf-8") as f:
        reference_records = json.load(f)

    client = get_client()
    results = []

    for index, record in enumerate(reference_records):
        question = record["question"]
        print(f"[{record['id']}] Q: {question}")

        try:
            rag_answer = ask_rag(question)
            time.sleep(REQUEST_DELAY_SECONDS)

            rag_embedding = embed_text(client, rag_answer)

            distance = cosine_distance(record["embedding"], rag_embedding)
            score = distance * 100
            rating = rate(score)

            results.append({"id": record["id"], "question": question, "score": score, "rating": rating})

            print(f"    Reference answer: {record['answer']}")
            print(f"    RAG answer:       {rag_answer}")
            print(f"    Score: {score:.2f} -> {rating}\n")
        except Exception as exc:
            print(f"    FAILED: {exc}\n")

        if index < len(reference_records) - 1:
            time.sleep(REQUEST_DELAY_SECONDS)

    if results:
        avg_score = sum(r["score"] for r in results) / len(results)
        print("=" * 60)
        print(f"Average score ({len(results)}/{len(reference_records)} scored): {avg_score:.2f} -> {rate(avg_score)}")
        for r in results:
            print(f"  [{r['id']}] {r['score']:>6.2f}  {r['rating']:<15}  {r['question']}")


if __name__ == "__main__":
    main()
