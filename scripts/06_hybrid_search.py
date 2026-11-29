# scripts/06_hybrid_search.py
# Запуск: python scripts/06_hybrid_search.py
import os
import re
import textwrap

import numpy as np
import pandas as pd
from dotenv import load_dotenv
from pinecone import Pinecone
from rank_bm25 import BM25Okapi

from common import encode, load_model

load_dotenv()

INDEX_NAME = "arxiv-papers"
TOP_K = 10   # беремо ширше, щоб RRF міг переранжувати
SHOW_K = 5
RRF_K = 60

pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])
index = pc.Index(INDEX_NAME)
model = load_model()
df = pd.read_parquet("data/arxiv_subset.parquet").reset_index(drop=True)

QUERIES = [
    ("точний термін", "BERT fine-tuning"),
    ("ім'я автора", "Yann LeCun convolutional networks"),
    ("перефразування", "making computers understand human emotions from text"),
]

# 1. BM25 по title + abstract (+ authors, щоб працював пошук за іменем)

STOPWORDS = set("""a an and are as at be by for from has have in is it its of on or
that the this to was were which with we our these those their there than then""".split())


def tokenize(text: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)*", text.lower()) if t not in STOPWORDS]


corpus = (df["title"] + " " + df["abstract"] + " " + df["authors"]).tolist()
bm25 = BM25Okapi([tokenize(doc) for doc in corpus])
print(f"BM25-індекс: {len(corpus)} документів")


# 2–4. Три методи пошуку. Кожен повертає список номерів рядків df за рангом.

def bm25_search(query: str, top_k: int = TOP_K) -> list[tuple[int, float]]:
    scores = bm25.get_scores(tokenize(query))
    top = np.argsort(-scores)[:top_k]
    return [(int(i), float(scores[i])) for i in top if scores[i] > 0]


def vector_search(query: str, top_k: int = TOP_K) -> list[tuple[int, float]]:
    q = encode(model, [query])[0].tolist()
    matches = index.query(vector=q, top_k=top_k)["matches"]
    return [(int(m["id"].removeprefix("paper_")), m["score"]) for m in matches]


def rrf(rankings: list[list[int]], k: int = RRF_K) -> list[tuple[int, float]]:
    """Reciprocal Rank Fusion: score(d) = Σ 1 / (k + rank_i(d)), rank з 1.
    Враховуються лише позиції, а не сирі скори, тому BM25 (0..∞)
    і cosine (−1..1) не треба нормалізувати до однієї шкали."""
    scores: dict[int, float] = {}
    for ranking in rankings:
        for rank, doc in enumerate(ranking, 1):
            scores[doc] = scores.get(doc, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda x: -x[1])


def hybrid_search(query: str, k: int = RRF_K, bm25_hits=None, vector_hits=None):
    bm25_hits = bm25_hits if bm25_hits is not None else bm25_search(query)
    vector_hits = vector_hits if vector_hits is not None else vector_search(query)
    return rrf([[d for d, _ in bm25_hits], [d for d, _ in vector_hits]], k=k)


def describe(doc: int) -> str:
    row = df.iloc[doc]
    return f"{row['title'][:75]} ({row['category']}, {row['year']})"


# 5–6. Демонстрація

summary = []
for label, query in QUERIES:
    print("\n" + "=" * 78 + f'\n[{label}] "{query}"\n' + "=" * 78)
    b = bm25_search(query)
    v = vector_search(query)
    h = hybrid_search(query, bm25_hits=b, vector_hits=v)
    h1 = hybrid_search(query, k=1, bm25_hits=b, vector_hits=v)

    b_rank = {d: r for r, (d, _) in enumerate(b, 1)}
    v_rank = {d: r for r, (d, _) in enumerate(v, 1)}

    print("\n--- BM25 ---")
    for r, (d, s) in enumerate(b[:SHOW_K], 1):
        print(f"{r}. [{s:6.2f}] {describe(d)}")
    if not b:
        print("(жоден токен запиту не зустрічається в корпусі)")

    print("\n--- Векторний (Pinecone) ---")
    for r, (d, s) in enumerate(v[:SHOW_K], 1):
        print(f"{r}. [{s:.4f}] {describe(d)}")

    print(f"\n--- Гібридний RRF (k={RRF_K}) ---")
    for r, (d, s) in enumerate(h[:SHOW_K], 1):
        src = f"BM25 #{b_rank.get(d, '—')}, vec #{v_rank.get(d, '—')}"
        print(f"{r}. [{s:.5f}] {describe(d)}  ← {src}")

    only_hybrid = [d for d, _ in h[:SHOW_K]
                   if d not in {x for x, _ in b[:SHOW_K]} | {x for x, _ in v[:SHOW_K]}]
    print(f"\nУ топ-5 RRF, але не в топ-5 жодного з методів: "
          f"{[describe(d) for d in only_hybrid] or 'немає'}")

    print(f"\n--- RRF k=1 (для порівняння) ---")
    for r, (d, s) in enumerate(h1[:SHOW_K], 1):
        src = f"BM25 #{b_rank.get(d, '—')}, vec #{v_rank.get(d, '—')}"
        print(f"{r}. [{s:.4f}] {describe(d)}  ← {src}")
    same = [d for d, _ in h[:SHOW_K]] == [d for d, _ in h1[:SHOW_K]]
    print(f"Топ-5 при k=60 і k=1 однаковий: {same}")

    summary.append((label, query, b[:1], v[:1], h[:1]))

print("\n" + "=" * 78 + "\nЗведення: топ-1 кожного методу\n" + "=" * 78)
for label, query, b1, v1, h1 in summary:
    print(f'\n[{label}] "{query}"')
    for name, hits in [("BM25", b1), ("Vector", v1), ("RRF", h1)]:
        print(f"  {name:6s}: {describe(hits[0][0]) if hits else '—'}")
