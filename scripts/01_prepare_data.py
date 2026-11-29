# scripts/01_prepare_data.py
# Запуск: python scripts/01_prepare_data.py
#
# Джерело даних (автоматично, що знайдеться):
#   1) arxiv-metadata-oai-snapshot.json — оригінальний JSONL з Kaggle;
#   2) raw/*.parquet — дзеркало того ж знімка на Hugging Face
#      (librarian-bots/arxiv-metadata-snapshot), ті самі поля.
#
# Відмінність від базового скрипту: замість ПЕРШИХ 10 000 рядків беремо
# випадкову стратифіковану вибірку з усього датасету. Знімок відсортований
# за id, тож перші 10 000 записів — це квітень–травень 2007 року: у такій
# підмножині не було б статей «за останні 5 років» і майже не було б cs.LG.
import glob
import json
import os
import random

import pandas as pd
import pyarrow.parquet as pq
from tqdm import tqdm

INPUT_FILE = "arxiv-metadata-oai-snapshot.json"
MIRROR_GLOB = "raw/*.parquet"
OUTPUT_FILE = "data/arxiv_subset.parquet"
MAX_RECORDS = 10_000
SEED = 42

# 70% вибірки — Computer Science (+ stat.ML): на цих статтях будуються всі
# демонстраційні запити; 30% — решта наук, щоб пошук мав «чужі» домени.
CS_SHARE = 0.7
COLUMNS = ["id", "title", "abstract", "authors", "authors_parsed",
           "categories", "versions", "update_date"]

os.makedirs("data", exist_ok=True)


def extract_year(paper: dict) -> int:
    """
    Беремо рік із першої версії статті — це дата публікації на arXiv.
    update_date — дата останнього оновлення, вона може бути на роки пізніше.
    Формат created: "Mon, 2 Apr 2007 19:18:42 GMT"
    """
    try:
        versions = paper.get("versions") or []
        if len(versions):
            created = versions[0]["created"]
            # Рік стоїть на 4-й позиції після split по пробілу
            return int(created.split()[3])
    except (IndexError, ValueError, KeyError, TypeError):
        pass
    # Запасний варіант: update_date у форматі "YYYY-MM-DD"
    return int(str(paper.get("update_date") or "2000-01-01")[:4])


def format_authors(paper: dict) -> str:
    """
    authors_parsed — структурований список [["Прізвище", "Ініціали", ""]].
    Збираємо у читабельний рядок "Прізвище І., Прізвище І."
    Якщо authors_parsed відсутній — беремо сирий рядок authors.
    """
    parsed = paper.get("authors_parsed") or []
    if len(parsed):
        parts = []
        for entry in parsed[:10]:  # не більше 10 авторів
            last = entry[0].strip() if len(entry) > 0 else ""
            first = entry[1].strip() if len(entry) > 1 else ""
            if last:
                parts.append(f"{last} {first}".strip())
        return ", ".join(parts)
    return clean(paper.get("authors") or "")


def clean(text: str) -> str:
    """Заголовки й анотації в arXiv містять переноси рядків і подвійні пробіли."""
    return " ".join(text.split())


def iter_papers():
    """Генератор сирих записів: JSONL з Kaggle або parquet-дзеркало."""
    if os.path.exists(INPUT_FILE):
        with open(INPUT_FILE, "r", encoding="utf-8") as f:
            for line in tqdm(f, desc="Читаємо JSONL"):
                line = line.strip()
                if line:
                    yield json.loads(line)
        return

    files = sorted(glob.glob(MIRROR_GLOB))
    if not files:
        raise FileNotFoundError(
            f"Немає ні {INPUT_FILE}, ні {MIRROR_GLOB}. Див. README, розділ «Датасет»."
        )
    total = sum(pq.ParquetFile(p).metadata.num_rows for p in files)
    with tqdm(total=total, desc="Читаємо parquet") as bar:
        for path in files:
            for batch in pq.ParquetFile(path).iter_batches(batch_size=20_000, columns=COLUMNS):
                for paper in batch.to_pylist():
                    yield paper
                bar.update(batch.num_rows)


def to_record(paper: dict) -> dict | None:
    abstract = clean(paper.get("abstract") or "")
    title = clean(paper.get("title") or "")

    # Пропускаємо записи без анотації або заголовка, а також відкликані статті
    if not abstract or not title or "paper has been withdrawn" in abstract.lower():
        return None

    # categories може містити кілька категорій через пробіл: "cs.LG cs.AI"
    # Беремо першу як основну
    primary_category = (paper.get("categories") or "unknown").split()[0]

    return {
        "id": paper["id"],
        "title": title,
        "abstract": abstract,
        "authors": format_authors(paper),
        "year": extract_year(paper),
        "category": primary_category,
    }


def is_cs(category: str) -> bool:
    return category.startswith("cs.") or category == "stat.ML"


# Reservoir sampling окремо для кожної страти: один прохід по 2.9 млн записів,
# у пам'яті лише 10 000 кандидатів, результат відтворюваний завдяки SEED.
quota = {"cs": int(MAX_RECORDS * CS_SHARE), "other": MAX_RECORDS - int(MAX_RECORDS * CS_SHARE)}
reservoir = {"cs": [], "other": []}
seen = {"cs": 0, "other": 0}
rng = random.Random(SEED)

for paper in iter_papers():
    record = to_record(paper)
    if record is None:
        continue
    stratum = "cs" if is_cs(record["category"]) else "other"
    seen[stratum] += 1
    if len(reservoir[stratum]) < quota[stratum]:
        reservoir[stratum].append(record)
    else:
        j = rng.randrange(seen[stratum])
        if j < quota[stratum]:
            reservoir[stratum][j] = record

df = (
    pd.DataFrame(reservoir["cs"] + reservoir["other"])
    .sort_values("id")
    .reset_index(drop=True)
)

print(f"\nПереглянуто статей: CS {seen['cs']:,}, інші {seen['other']:,}")
print(f"Завантажено статей: {len(df)}")
print("\nРозподіл за категоріями (топ-10):")
print(df["category"].value_counts().head(10))
print("\nРозподіл за роками (останні 10):")
print(df["year"].value_counts().sort_index().tail(10))
print("\nДовжина анотації, слів:")
print(df["abstract"].str.split().str.len().describe().round(1))
print("\nПриклад запису:")
print(df.iloc[0].to_dict())

df.to_parquet(OUTPUT_FILE, index=False)
print(f"\nЗбережено в {OUTPUT_FILE}")
