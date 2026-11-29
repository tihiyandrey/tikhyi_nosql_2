# scripts/05_chunking.py
# Запуск: python scripts/05_chunking.py
import os
import re
import textwrap
import time

import numpy as np
import pandas as pd
from tqdm import tqdm
from dotenv import load_dotenv
from pinecone import Pinecone, ServerlessSpec

from common import VECTOR_DIM, encode, load_model

load_dotenv()

N_PAPERS = 30
FIXED_SIZE = 60        # слів у fixed-size чанку
FIXED_OVERLAP = 15     # слів перекриття між сусідніми чанками
SEMANTIC_MAX = 80      # максимум слів у semantic-чанку
BATCH_SIZE = 100
INDEXES = {"fixed": "arxiv-chunks-fixed", "semantic": "arxiv-chunks-semantic"}

# Запити підібрані під тематику 30 найдовших анотацій вибірки
TEST_QUERIES = [
    "using machine learning to reduce software testing effort",
    "vibrations of magnetized neutron stars",
    "direct imaging of a companion around a young star",
    "shortest path algorithms on geometric graphs",
]

pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])
model = load_model()
df = pd.read_parquet("data/arxiv_subset.parquet")


# Стратегії розбиття

def fixed_size_chunks(text: str, size: int = FIXED_SIZE, overlap: int = FIXED_OVERLAP) -> list[str]:
    """Вікно з `size` слів, що зсувається на `size - overlap` слів."""
    words = text.split()
    step = size - overlap
    chunks = []
    for start in range(0, len(words), step):
        chunks.append(" ".join(words[start:start + size]))
        if start + size >= len(words):
            break
    return chunks


# Межа речення: . ! ? перед пробілом і великою літерою / цифрою / дужкою.
# Відсікаємо поширені скорочення, щоб "e.g. The" чи "et al. We" не різали речення.
_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9(\[$])")
_ABBREV = re.compile(r"\b(e\.g|i\.e|et al|etc|cf|Fig|Eq|Ref|Sec|vs|resp)\.$", re.IGNORECASE)


def split_sentences(text: str) -> list[str]:
    parts = _SENT_SPLIT.split(text)
    sentences = []
    for part in parts:
        if sentences and _ABBREV.search(sentences[-1]):
            sentences[-1] += " " + part
        else:
            sentences.append(part)
    return [s.strip() for s in sentences if s.strip()]


def semantic_chunks(text: str, max_words: int = SEMANTIC_MAX) -> list[str]:
    """Додаємо речення в поточний чанк, поки не перевищимо max_words.
    Речення довше за ліміт стає окремим чанком і не ріжеться."""
    chunks, current, current_len = [], [], 0
    for sentence in split_sentences(text):
        n = len(sentence.split())
        if current and current_len + n > max_words:
            chunks.append(" ".join(current))
            current, current_len = [], 0
        current.append(sentence)
        current_len += n
    if current:
        chunks.append(" ".join(current))
    return chunks


def ends_mid_sentence(chunk: str) -> bool:
    return not chunk.rstrip().endswith((".", "!", "?", ".)", '."'))


def starts_mid_sentence(chunk: str) -> bool:
    first = chunk.lstrip()[:1]
    return not (first.isupper() or first.isdigit() or first in "([$")


# 1. 30 статей з найдовшими анотаціями

df["n_words"] = df["abstract"].str.split().str.len()
longest = df.sort_values("n_words", ascending=False).head(N_PAPERS)
print(f"Обрано {N_PAPERS} найдовших анотацій: "
      f"{longest['n_words'].min()}–{longest['n_words'].max()} слів "
      f"(медіана по датасету — {int(df['n_words'].median())})")

tokens = [len(model.tokenizer.tokenize(t + " [SEP] " + a))
          for t, a in zip(longest["title"], longest["abstract"])]
print(f"Токенів specter2 (title [SEP] abstract): min={min(tokens)}, max={max(tokens)}; "
      f"> 512 токенів: {sum(t > 512 for t in tokens)} статей")


# 2. Чанки двома стратегіями

def build_chunks(strategy: str) -> list[dict]:
    splitter = fixed_size_chunks if strategy == "fixed" else semantic_chunks
    chunks = []
    for row_idx, row in longest.iterrows():
        for n, text in enumerate(splitter(row["abstract"])):
            chunks.append({
                "id": f"{strategy}_paper_{row_idx}_chunk_{n}",
                "text": text,
                "metadata": {
                    "arxiv_id": row["id"],
                    "title": row["title"],
                    "chunk_text": text,
                    "chunk_index": n,
                    "year": int(row["year"]),
                    "category": row["category"],
                },
            })
    return chunks


all_chunks = {s: build_chunks(s) for s in INDEXES}

print("\nСтатистика чанків:")
for strategy, chunks in all_chunks.items():
    lengths = [len(c["text"].split()) for c in chunks]
    cut_end = sum(ends_mid_sentence(c["text"]) for c in chunks)
    cut_start = sum(starts_mid_sentence(c["text"]) for c in chunks)
    print(f"  {strategy:9s}: {len(chunks):3d} чанків, слів min/avg/max = "
          f"{min(lengths)}/{np.mean(lengths):.1f}/{max(lengths)}, "
          f"обрізаних у кінці: {cut_end}, починаються з середини речення: {cut_start}")

example = longest.iloc[0]
print(f"\nПриклад розбиття: «{example['title']}» ({example['n_words']} слів)")
for strategy in INDEXES:
    print(f"\n  [{strategy}]")
    splitter = fixed_size_chunks if strategy == "fixed" else semantic_chunks
    for n, text in enumerate(splitter(example["abstract"])):
        print(f"   #{n} ({len(text.split())} сл.): {text[:90]} ... {text[-60:]}")

# Вплив overlap на кількість чанків і дублювання тексту
print(f"\nВплив overlap (chunk = {FIXED_SIZE} слів, ті ж {N_PAPERS} статей):")
total_words = int(longest["n_words"].sum())
for overlap in [0, 10, 15, 20, 30, 40]:
    n_chunks = sum(len(fixed_size_chunks(a, FIXED_SIZE, overlap)) for a in longest["abstract"])
    n_words = sum(len(c.split()) for a in longest["abstract"]
                  for c in fixed_size_chunks(a, FIXED_SIZE, overlap))
    print(f"  overlap={overlap:2d}: {n_chunks:3d} чанків, слів в індексі {n_words:5d} "
          f"({n_words / total_words:.2f}× від оригіналу)")


# 3–5. Індекси, ембеддинги, upsert

def ensure_index(name: str):
    if name not in pc.list_indexes().names():
        print(f"Створюємо індекс {name}...")
        pc.create_index(name=name, dimension=VECTOR_DIM, metric="cosine",
                        spec=ServerlessSpec(cloud="aws", region="us-east-1"))
        while not pc.describe_index(name).status["ready"]:
            time.sleep(1)
    return pc.Index(name)


indexes = {}
for strategy, index_name in INDEXES.items():
    index = ensure_index(index_name)
    index.delete(delete_all=True) if index.describe_index_stats()["total_vector_count"] else None
    chunks = all_chunks[strategy]
    # Чанк кодується сам по собі, без заголовка: так ембеддинг відображає саме
    # цей фрагмент, а не всю статтю (інакше всі чанки статті були б майже однакові).
    vectors = encode(model, [c["text"] for c in chunks], batch_size=32)
    for start in tqdm(range(0, len(chunks), BATCH_SIZE), desc=f"Upsert {index_name}"):
        batch = [
            {"id": c["id"], "values": vectors[i].tolist(), "metadata": c["metadata"]}
            for i, c in enumerate(chunks[start:start + BATCH_SIZE], start)
        ]
        index.upsert(vectors=batch)
    for _ in range(60):
        if index.describe_index_stats()["total_vector_count"] >= len(chunks):
            break
        time.sleep(2)
    print(f"{index_name}: {index.describe_index_stats()['total_vector_count']} векторів")
    indexes[strategy] = index


# 6. Пошук по чанках

def search_chunks(query: str, strategy: str, top_k: int = 5):
    q = encode(model, [query])[0].tolist()
    return indexes[strategy].query(vector=q, top_k=top_k, include_metadata=True)["matches"]


for query in TEST_QUERIES:
    print("\n" + "=" * 78 + f'\nЗапит: "{query}"\n' + "=" * 78)
    for strategy in INDEXES:
        print(f"\n--- {strategy} ---")
        for rank, m in enumerate(search_chunks(query, strategy), 1):
            meta = m["metadata"]
            print(f"{rank}. [{m['score']:.4f}] {meta['title'][:70]} (чанк #{int(meta['chunk_index'])})")
            print(f"   {textwrap.shorten(meta['chunk_text'], width=200, placeholder='...')}")
