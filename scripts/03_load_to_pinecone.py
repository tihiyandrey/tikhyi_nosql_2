# scripts/03_load_to_pinecone.py
# Запуск: python scripts/03_load_to_pinecone.py
import os
import time

import numpy as np
import pandas as pd
from tqdm import tqdm
from dotenv import load_dotenv
from pinecone import Pinecone, ServerlessSpec

load_dotenv()

INPUT_PARQUET = "data/arxiv_subset.parquet"
INPUT_EMBEDDINGS = "embeddings/embeddings.npy"
INDEX_NAME = "arxiv-papers"
VECTOR_DIM = 768
BATCH_SIZE = 200   # Pinecone рекомендує батчі до 200 векторів

# Ініціалізація клієнта
pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])

# Створюємо індекс (якщо не існує)
# metric="cosine": ембеддинги нормалізовані, тож cosine == dot product, а
# порядок результатів збігається і з L2. Cosine обрано як найбезпечніший
# варіант: він не залежить від того, чи нормалізовані вектори.
if INDEX_NAME not in pc.list_indexes().names():
    print(f"Створюємо індекс {INDEX_NAME}...")
    pc.create_index(
        name=INDEX_NAME,
        dimension=VECTOR_DIM,
        metric="cosine",
        spec=ServerlessSpec(cloud="aws", region="us-east-1"),  # регіон Starter-тіру
    )
    while not pc.describe_index(INDEX_NAME).status["ready"]:
        time.sleep(1)
else:
    print(f"Індекс {INDEX_NAME} вже існує")

index = pc.Index(INDEX_NAME)
print(pc.describe_index(INDEX_NAME))

# Дані
df = pd.read_parquet(INPUT_PARQUET)
embeddings = np.load(INPUT_EMBEDDINGS)
assert len(df) == len(embeddings), "parquet і embeddings.npy мають різну кількість рядків"
assert embeddings.shape[1] == VECTOR_DIM

# Завантаження батчами. id = "paper_<номер рядка в parquet>", тож після
# пошуку повний abstract можна дістати як df.iloc[номер].
for start in tqdm(range(0, len(df), BATCH_SIZE), desc="Upsert у Pinecone"):
    end = min(start + BATCH_SIZE, len(df))
    batch = []
    for i in range(start, end):
        row = df.iloc[i]
        batch.append({
            "id": f"paper_{i}",
            "values": embeddings[i].tolist(),
            "metadata": {
                "arxiv_id": row["id"],
                "title": row["title"],
                # Ліміт метаданих — 40 KB на вектор; повний текст лишається в parquet
                "abstract": row["abstract"][:500],
                "authors": row["authors"][:200],
                "year": int(row["year"]),
                "category": row["category"],
            },
        })
    index.upsert(vectors=batch)

# Статистика serverless-індексу оновлюється з невеликою затримкою
for _ in range(60):
    stats = index.describe_index_stats()
    if stats["total_vector_count"] >= len(df):
        break
    time.sleep(2)

print(f"\nВекторів в індексі: {stats['total_vector_count']}")
print(f"Розмірність: {stats['dimension']}")
