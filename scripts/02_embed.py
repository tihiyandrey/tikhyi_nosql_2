# scripts/02_embed.py
# Запуск: python scripts/02_embed.py
import os

import numpy as np
import pandas as pd

from common import MODEL_NAME, encode, load_model

INPUT_PARQUET = "data/arxiv_subset.parquet"
OUTPUT_EMBEDDINGS = "embeddings/embeddings.npy"
BATCH_SIZE = 64

# 1. Датасет
df = pd.read_parquet(INPUT_PARQUET)

# 2. Тексти у форматі, на якому навчена SPECTER2: title [SEP] abstract
model = load_model()
sep = model.tokenizer.sep_token  # "[SEP]"
texts = (df["title"] + f" {sep} " + df["abstract"]).tolist()
print(f"Модель: {MODEL_NAME}")
print(f"Приклад входу: {texts[0][:150]}...")

# 3–4. Кодування батчами з прогресом і нормалізацією
embeddings = encode(model, texts, batch_size=BATCH_SIZE, show_progress_bar=True)

# 5. Перевірки
print(f"\nОброблено текстів: {len(texts)}")
print(f"Розмірність ембеддингів: {embeddings.shape[1]}")
print(f"Норма першого ембеддингу: {np.linalg.norm(embeddings[0]):.6f}")
norms = np.linalg.norm(embeddings, axis=1)
print(f"Норми всіх ембеддингів: min={norms.min():.6f}, max={norms.max():.6f}")

# 6–7. Збереження
os.makedirs("embeddings", exist_ok=True)
np.save(OUTPUT_EMBEDDINGS, embeddings)
print(f"Збережено в {OUTPUT_EMBEDDINGS}: shape={embeddings.shape}, dtype={embeddings.dtype}")
