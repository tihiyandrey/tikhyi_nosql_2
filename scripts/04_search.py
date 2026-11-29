# scripts/04_search.py
# Запуск: python scripts/04_search.py
import os
import textwrap

import numpy as np
import pandas as pd
from dotenv import load_dotenv
from pinecone import Pinecone

from common import MODEL_NAME, encode, load_model

load_dotenv()

INDEX_NAME = "arxiv-papers"
TOP_K = 5

pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])
index = pc.Index(INDEX_NAME)
model = load_model()  # MODEL_NAME з CLS-pooling, див. common.py
df = pd.read_parquet("data/arxiv_subset.parquet")  # для отримання повного abstract


def embed_query(text: str) -> list[float]:
    """Запит кодується тією ж моделлю і з тією ж нормалізацією, що й статті."""
    return encode(model, [text])[0].tolist()


def search(query: str, top_k: int = TOP_K, filter: dict | None = None):
    response = index.query(
        vector=embed_query(query),
        top_k=top_k,
        filter=filter,
        include_metadata=True,
    )
    return response["matches"]


def print_matches(matches, title: str):
    print(f"\n--- {title} ---")
    if not matches:
        print("(нічого не знайдено)")
    for rank, m in enumerate(matches, 1):
        meta = m["metadata"]
        row = int(m["id"].removeprefix("paper_"))  # повний текст — з parquet за ID
        snippet = textwrap.shorten(df.iloc[row]["abstract"], width=220, placeholder="...")
        print(f"{rank}. [{m['score']:.4f}] {meta['title']}")
        print(f"   {meta['category']} | {int(meta['year'])} | arXiv:{meta['arxiv_id']}")
        print(f"   {snippet}")


def header(text: str):
    print("\n" + "=" * 78 + f"\n{text}\n" + "=" * 78)


# 1. Чистий семантичний пошук

header("1. Семантичний пошук")
query = "teaching machines to recognize objects in pictures"
print(f'Запит: "{query}"')
print_matches(search(query), "Топ-5 без фільтрів")


# 2. Пошук з фільтрацією за метаданими

header("2. Пошук з фільтрами")
max_year = int(df["year"].max())
recent_from = max_year - 4  # «останні 5 років» включно з поточним

query_rl = "reinforcement learning"
print(f'Запит: "{query_rl}". Останній рік у даних: {max_year}')

filter_a = {"category": {"$eq": "cs.LG"}, "year": {"$gte": recent_from}}
filter_b = {"year": {"$lt": 2015}}
matches_none = search(query_rl)
matches_a = search(query_rl, filter=filter_a)
matches_b = search(query_rl, filter=filter_b)

print_matches(matches_none, "Без фільтра (для порівняння)")
print_matches(matches_a, f"A: cs.LG, {recent_from}–{max_year}  filter={filter_a}")
print_matches(matches_b, f"B: до 2015 року, будь-яка категорія  filter={filter_b}")

# Скільки кандидатів узагалі проходить фільтр — пояснює, чому score у B нижчий
n_a = ((df["category"] == "cs.LG") & (df["year"] >= recent_from)).sum()
n_b = (df["year"] < 2015).sum()
print(f"\nСтатей, що проходять фільтр: A = {n_a}, B = {n_b}, усього = {len(df)}")
for name, ms in [("без фільтра", matches_none), ("A", matches_a), ("B", matches_b)]:
    if ms:
        scores = [m["score"] for m in ms]
        print(f"Score {name}: max={max(scores):.4f}, min={min(scores):.4f}")
overlap = {m["id"] for m in matches_none} & {m["id"] for m in matches_a}
print(f"Спільних статей у топ-5 «без фільтра» і A: {len(overlap)}")


# 3. Порівняння метрик на локальних ембеддингах

header("3. Cosine vs dot product vs L2 (локально, numpy)")
embeddings = np.load("embeddings/embeddings.npy")
q = np.array(embed_query(query), dtype="float32")

norms = np.linalg.norm(embeddings, axis=1)
print(f"Норми ембеддингів: min={norms.min():.6f}, max={norms.max():.6f}; "
      f"норма запиту: {np.linalg.norm(q):.6f}")

cosine = embeddings @ q / (norms * np.linalg.norm(q))
dot = embeddings @ q
l2 = np.linalg.norm(embeddings - q, axis=1)

rankings = {
    "cosine (більше = краще)": np.argsort(-cosine)[:TOP_K],
    "dot product (більше = краще)": np.argsort(-dot)[:TOP_K],
    "L2 distance (менше = краще)": np.argsort(l2)[:TOP_K],
}
for name, idx in rankings.items():
    print(f"\n--- {name} ---")
    for rank, i in enumerate(idx, 1):
        print(f"{rank}. cos={cosine[i]:.4f} dot={dot[i]:.4f} L2={l2[i]:.4f}  {df.iloc[i]['title'][:80]}")

same = [list(v) for v in rankings.values()]
print(f"\nТоп-5 cosine == dot: {same[0] == same[1]};  cosine == L2: {same[0] == same[2]}")
# Перевірка формули L2² = 2 − 2·cos для одиничних векторів
max_err = np.abs(l2**2 - (2 - 2 * cosine)).max()
print(f"max |L2² − (2 − 2·cos)| по всіх {len(df)} статтях: {max_err:.2e}")


# 4. Що було б без нормалізації (на підвибірці з 2000 статей)

header("4. Ті самі метрики на НЕнормалізованих ембеддингах (2000 статей)")
sample = df.sample(2000, random_state=42)
texts = (sample["title"] + f" {model.tokenizer.sep_token} " + sample["abstract"]).tolist()
raw = model.encode(texts, batch_size=64, normalize_embeddings=False, convert_to_numpy=True)
q_raw = model.encode([query], normalize_embeddings=False, convert_to_numpy=True)[0]

raw_norms = np.linalg.norm(raw, axis=1)
print(f"Норми сирих ембеддингів: min={raw_norms.min():.2f}, max={raw_norms.max():.2f}, "
      f"mean={raw_norms.mean():.2f}; норма запиту: {np.linalg.norm(q_raw):.2f}")

r_cos = raw @ q_raw / (raw_norms * np.linalg.norm(q_raw))
r_dot = raw @ q_raw
r_l2 = np.linalg.norm(raw - q_raw, axis=1)
raw_rankings = {
    "cosine": np.argsort(-r_cos)[:TOP_K],
    "dot": np.argsort(-r_dot)[:TOP_K],
    "L2": np.argsort(r_l2)[:TOP_K],
}
for name, idx in raw_rankings.items():
    print(f"\n--- {name} ---")
    for rank, i in enumerate(idx, 1):
        print(f"{rank}. cos={r_cos[i]:.4f} dot={r_dot[i]:.1f} L2={r_l2[i]:.2f} "
              f"|v|={raw_norms[i]:.2f}  {sample.iloc[i]['title'][:70]}")

base = set(raw_rankings["cosine"])
print(f"\nСпільних із cosine у топ-5: dot = {len(base & set(raw_rankings['dot']))}, "
      f"L2 = {len(base & set(raw_rankings['L2']))}")
