# Семантичний пошук за науковими статтями

Пайплайн від сирих метаданих arXiv до семантичного пошуку: ембеддинги `allenai/specter2_base` →
індекс Pinecone з метаданими → пошук із фільтрами → chunking → гібридний пошук BM25 + вектори через RRF.

```
.
├── .env                    # PINECONE_API_KEY (не комітиться)
├── .env.example
├── .gitignore
├── requirements.txt
├── data/
│   └── arxiv_subset.parquet      # генерується кроком 1 (у .gitignore)
├── embeddings/
│   └── embeddings.npy            # генерується кроком 2 (у .gitignore)
├── scripts/
│   ├── common.py                 # завантаження моделі з CLS-pooling, кодування
│   ├── 01_prepare_data.py
│   ├── 02_embed.py
│   ├── 03_load_to_pinecone.py
│   ├── 04_search.py
│   ├── 05_chunking.py
│   └── 06_hybrid_search.py
├── docs/                         # повний вивід кожного скрипту
└── README.md
```

---

## 0. Запуск з нуля

Потрібен Python ≥ 3.11 (через `pandas==3.0.3` і `numpy==2.4.6`).

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Створіть `.env` і впишіть ключ із консолі Pinecone (*API Keys*):

```bash
cp .env.example .env
```

**Датасет.** Варіант 1 - Kaggle (потрібен `~/.kaggle/kaggle.json`, архів ~1.5 ГБ, JSONL ~4.5 ГБ):

```bash
kaggle datasets download -d Cornell-University/arxiv && unzip arxiv.zip
```

Варіант 2 - те саме, що використано в цій роботі: дзеркало знімка на Hugging Face
([`librarian-bots/arxiv-metadata-snapshot`](https://huggingface.co/datasets/librarian-bots/arxiv-metadata-snapshot)).
Це 11 parquet-файлів (~2.7 ГБ) з тими самими полями, що й Kaggle-JSONL:

```bash
mkdir -p raw && for i in $(seq -w 0 10); do curl -L -o raw/train-000$i-of-00011.parquet "https://huggingface.co/datasets/librarian-bots/arxiv-metadata-snapshot/resolve/main/data/train-000$i-of-00011.parquet"; done
```

`01_prepare_data.py` сам обирає джерело: `arxiv-metadata-oai-snapshot.json`, якщо він є, інакше `raw/*.parquet`.

**Порядок запуску** (з кореня репозиторію; кожен крок спирається на попередній):

```bash
python scripts/01_prepare_data.py      # ~1.5 хв: 3.2 млн записів → 10 000 у data/
python scripts/02_embed.py             # ~5 хв на Apple M-серії (MPS), довше на CPU
python scripts/03_load_to_pinecone.py  # індекс arxiv-papers, 10 000 векторів
python scripts/04_search.py
python scripts/05_chunking.py          # індекси arxiv-chunks-fixed / arxiv-chunks-semantic
python scripts/06_hybrid_search.py     # додатково
```

---

## 1. Частина 1 - дані та інструменти

### 1.1. Підготовка даних (`01_prepare_data.py`)

Скрипт побудований на базовому коді із завдання (`extract_year`, `format_authors`, фільтр порожніх записів,
перша категорія як основна) з трьома змінами:

1. **Випадкова стратифікована вибірка замість перших 10 000 рядків.** Знімок arXiv відсортований за `id`,
   тому перші 10 000 рядків - це статті квітня–травня 2007 року. У такій вибірці фільтр «статті з
   reinforcement learning за останні 5 років» з частини 3 повертав би порожній результат. Скрипт робить один
   прохід по всіх 3.2 млн записів і застосовує reservoir sampling з `SEED=42`: 7 000 статей з Computer Science
   (`cs.*` + `stat.ML`), бо на них розраховані всі демонстраційні запити, і 3 000 з інших наук.
2. **Очищення пробілів:** `" ".join(text.split())` прибирає переноси рядків і подвійні пробіли
   в заголовках і анотаціях. Також відкидаються відкликані статті («This paper has been withdrawn»).
3. **Дрібне виправлення в `format_authors`:** між прізвищем та ініціалами додано пробіл
   (`"Han Z."` замість `"HanZ."`).

Вивід ([`docs/01_prepare_data.txt`](docs/01_prepare_data.txt), скорочено):

```
Переглянуто статей: CS 864,861, інші 2,358,528
Завантажено статей: 10000

Розподіл за категоріями (топ-10):
cs.CV 1276 | cs.LG 1223 | cs.CL 768 | cs.RO 417 | cs.AI 416 | cs.IT 296 | cs.CR 279 | stat.ML 197 | quant-ph 193 | cs.SE 181

Розподіл за роками (останні 10):
2017 349 | 2018 398 | 2019 485 | 2020 581 | 2021 684 | 2022 677 | 2023 851 | 2024 1061 | 2025 1236 | 2026 1377

Довжина анотації, слів: mean 160.5, median 161, max 367

Приклад запису:
{'id': '0704.0863', 'title': 'A binary model for the UV-upturn of elliptical galaxies (MNRAS version)',
 'abstract': 'The discovery of a flux excess in the far-ultraviolet (UV) spectrum ...',
 'authors': 'Han Z., Podsiadlowski Ph., Lynas-Gray A. E.', 'year': 2007, 'category': 'astro-ph'}

Збережено в data/arxiv_subset.parquet
```

### 1.2. Вибір інструментів

**1. Pinecone vs Qdrant vs Chroma: розгортання, ліцензія, продуктивність. Коли що обирати?**

*Pinecone* - повністю керований хмарний сервіс (SaaS). Його не можна встановити у власній
інфраструктурі, хіба що через enterprise-опцію BYOC. Код закритий, оплата за використання; є
безкоштовний тір Starter. Serverless-архітектура розділяє обчислення і сховище й сама масштабується,
тож DevOps-навантаження нульове. Ціна за це - мережева затримка на кожен запит, vendor lock-in і менше
контролю над параметрами індексу (HNSW-налаштування, квантизація). *Qdrant* - open source (Apache 2.0),
написаний на Rust. Його можна запускати в Docker чи Kubernetes або взяти керований Qdrant Cloud.
Qdrant дуже швидкий на одному вузлі, підтримує скалярну та бінарну квантизацію і фільтрує за payload
прямо під час обходу HNSW-графа. *Chroma* - open source (Apache 2.0), орієнтована на Python. Вона
працює вбудовано, в процесі застосунку (як SQLite для векторів), або як клієнт-сервер; є й хмарна версія.
Chroma найпростіша для старту, але розрахована на менші обсяги, ніж Qdrant чи Pinecone.
**Що обрав би:** Pinecone - для продакшн-сервісу невеликої команди без власної інфраструктури, коли
важливіше швидко запуститися й масштабуватися, ніж контролювати кожен параметр. Qdrant - коли потрібні
self-hosting (вимоги до даних, on-prem), висока продуктивність і складна фільтрація за помірну ціну.
Chroma - для прототипів, ноутбуків, локальних RAG-застосунків і тестів, де векторна БД має жити
в тому ж процесі.

**2. Чому `specter2_base`, а не `all-MiniLM-L6-v2`?**

Картка моделі ([huggingface.co/allenai/specter2_base](https://huggingface.co/allenai/specter2_base))
описує вхід так: *«the combination of title and abstract of a scientific paper or a short texual query»*.
Модель навчена на *«over 6M triplets of scientific paper citations»* і має адаптери для чотирьох
форматів задач: *Classification, Regression, Proximity (Retrieval), Adhoc Search*. Тобто SPECTER2
навчено так, щоб статті, які цитують одна одну, мали близькі вектори. Це саме те поняття
«релевантності», яке потрібне для наукового пошуку. Основа моделі - SciBERT (`Finetuned from model:
allenai/scibert`) з науковим словником `scivocab`: терміни на кшталт *magnetohydrodynamical*,
*polarimetric* чи *QMIX* розбиваються на менше шматків, ніж у загальному словнику BERT.
`all-MiniLM-L6-v2` - універсальна модель для речень, навчена на ~1 млрд пар загального тексту (Reddit,
питання-відповіді, підписи до зображень). Вона дає вектор 384-d і за замовчуванням обрізає вхід
до **256 токенів**, а медіанна анотація в нашій вибірці має ~161 слово, тобто ~220 токенів SciBERT, тож
довші анотації вона б частково обрізала. MiniLM швидша, але не знає структури «title [SEP] abstract» і
наукової лексики. Тому для пошуку за змістом статей обрано спеціалізовану модель.

**3. Що в картці моделі сказано про метрику схожості? Чому це важливо?**

Картка **не називає метрику явно**. Вона показує, як отримати ембеддинг (`title + tokenizer.sep_token +
abstract`, далі `output.last_hidden_state[:, 0, :]`, тобто вектор CLS-токена), і відсилає до статті
SPECTER за деталями навчання. Там модель навчається з triplet margin loss, де відстань між статтями - **L2
(евклідова)**. Нормалізацію картка не вмикає, тобто сирі вектори мають довжину ~21–22 (див. частину 3).
Для пошуку ми нормалізуємо вектори до одиничної довжини, і тоді L2, cosine і dot product дають
**однаковий порядок** результатів (виведення - в частині 6). Тому індекс створено з `metric="cosine"`:
вона не залежить від довжини вектора і безпечна, навіть якщо хтось забуде нормалізувати запит.
Метрика важлива, бо в Pinecone її **задають один раз при створенні індексу і змінити не можна**:
індекс доведеться перестворити й заново завантажити всі вектори. А невідповідність метрики і
векторів (наприклад, dot product на ненормалізованих векторах) тихо спотворює ранжування: помилки
немає, але довгі вектори отримують незаслужену перевагу.

> **Чому в `common.py` модель збирається вручну.** У репозиторії `specter2_base` немає конфігурації
> sentence-transformers, тому `SentenceTransformer("allenai/specter2_base")` створює модель з **mean pooling**
> (лог: *No sentence-transformers model found ... Creating a new one with mean pooling*). Картка ж
> вимагає CLS. `load_model()` явно збирає `Transformer(max_seq_length=512) + Pooling("cls")`. Я порівняв
> обидва варіанти на всіх 10 000 статтях: з CLS запит «reinforcement learning» дає 5/5 статей про RL
> (з mean - 4/5 з гіршим порядком), а «human emotions from text» дає 5/5 статей про розпізнавання
> емоцій у тексті (з mean серед них опиняється розпізнавання емоцій тварин за аудіо).

### 1.3. Ембеддинги (`02_embed.py`)

Тексти формуються як `title + " [SEP] " + abstract` (`[SEP]` береться з `model.tokenizer.sep_token`)
і кодуються батчами по 64 з `normalize_embeddings=True` та прогрес-баром.

Вивід ([`docs/02_embed.txt`](docs/02_embed.txt)):

```
Модель: allenai/specter2_base
Приклад входу: A binary model for the UV-upturn of elliptical galaxies (MNRAS version) [SEP] The discovery of a flux excess...
Оброблено текстів: 10000
Розмірність ембеддингів: 768
Норма першого ембеддингу: 1.000000
Норми всіх ембеддингів: min=1.000000, max=1.000000
Збережено в embeddings/embeddings.npy: shape=(10000, 768), dtype=float32
```

**Чому для нормалізованих векторів cosine similarity = dot product?**

За означенням `cos(a, b) = (a · b) / (‖a‖ · ‖b‖)`. Нормалізація ділить кожен вектор на його довжину,
тож після неї `‖a‖ = ‖b‖ = 1`. Знаменник дорівнює 1, і `cos(a, b) = a · b`. Геометрично: скалярний
добуток - це «довжина × довжина × косинус кута». Коли довжини однакові й рівні 1, від добутку
лишається тільки кут, тобто сама схожість напрямків. На практиці це означає, що для нормалізованих
векторів можна рахувати дешевший dot product (без коренів і ділень) і отримувати рівно косинусну схожість.
Це видно у виводі `04_search.py`: `cos=0.9137 dot=0.9137` для кожної статті.

---

## 2. Частина 2 - завантаження в Pinecone (`03_load_to_pinecone.py`)

- Індекс `arxiv-papers`: `dimension=768`, `metric="cosine"`, `ServerlessSpec(cloud="aws", region="us-east-1")`
  (регіон, доступний на Starter-тірі). Якщо індекс уже існує, скрипт не перестворює його.
  Повторний запуск лише перезаписує ті самі `id` (upsert ідемпотентний).
- `id = "paper_<номер рядка parquet>"`: за ним після пошуку дістається повна анотація (`df.iloc[номер]`).
- Метадані: `arxiv_id`, `title`, `abstract[:500]`, `authors[:200]`, `year` (int), `category`.
  Анотацію обрізано через ліміт 40 KB метаданих на вектор; повний текст лежить у parquet.
- Upsert батчами по 200 з `tqdm`. Після завантаження скрипт чекає, поки `describe_index_stats()`
  покаже всі вектори: у serverless-індексу статистика оновлюється із затримкою.

Вивід ([`docs/03_load_to_pinecone.txt`](docs/03_load_to_pinecone.txt)):

```
Створюємо індекс arxiv-papers...
{'dimension': 768,
 'host': 'arxiv-papers-233vxge.svc.aped-4627-b74a.pinecone.io',
 'metric': 'cosine',
 'name': 'arxiv-papers',
 'spec': {'serverless': {'cloud': 'aws', 'region': 'us-east-1'}},
 'status': {'ready': True, 'state': 'Ready'}}


Векторів в індексі: 10000
Розмірність: 768
```

---

## 3. Частина 3 - пошук (`04_search.py`)

Повний вивід: [`docs/04_search.txt`](docs/04_search.txt).

### 3.1. Семантичний пошук - «teaching machines to recognize objects in pictures»

```
Запит: "teaching machines to recognize objects in pictures"

--- Топ-5 без фільтрів ---
1. [0.9127] Are You Sure You Want To Do That? Classification with Verification
   cs.LG | 2018 | arXiv:1809.02652
   Classification systems typically act in isolation, meaning they are required to implicitly memorize the characteristics of all candidate classes in order to classify. The cost of this is increased memory usage and...
2. [0.9097] Iterative Teaching by Label Synthesis
   cs.LG | 2021 | arXiv:2110.14432
   In this paper, we consider the problem of iterative machine teaching, where a teacher provides examples sequentially based on the current iterative learner. In contrast to previous methods that have to scan over the...
3. [0.9073] Memory and attention in deep learning
   cs.LG | 2021 | arXiv:2107.01390
   Intelligence necessitates memory. Without memory, humans fail to perform various nontrivial tasks such as reading novels, playing games or solving maths. As the ultimate goal of machine learning is to derive...
4. [0.9058] Neural networks for abstraction and reasoning: Towards broad generalization in machines
   cs.AI | 2024 | arXiv:2402.03507
   For half a century, artificial intelligence research has attempted to reproduce the human qualities of abstraction and reasoning - creating computer systems that can learn new concepts from a minimal set of examples,...
5. [0.9039] Image classification network enhancement methods based on knowledge injection
   cs.CV | 2024 | arXiv:2401.04441
   The current deep neural network algorithm still stays in the end-to-end training supervision method like Image-Label pairs, which makes traditional algorithm is difficult to explain the reason for the results, and the...
```

Жодна стаття не містить слів *teaching machines* чи *pictures*, але в топі - класифікація зображень і
навчання моделей розпізнавати класи. Водночас видно обмеження базової моделі: запит із 7 слів -
не «title [SEP] abstract», на яких її навчали. Тому поряд із *Image classification network enhancement*
виринає загальна стаття *Memory and attention in deep learning*. Картка моделі для коротких запитів
радить адаптер `allenai/specter2_adhoc_query`, але завдання вимагає саме `specter2_base`.

### 3.2. Пошук з фільтрами - «reinforcement learning»

```
Запит: "reinforcement learning". Останній рік у даних: 2026

--- Без фільтра (для порівняння) ---
1. [0.9628] Reinforcement Learning: From Algorithms To Foundation Models
   cs.AI | 2026 | arXiv:2607.17560
   Reinforcement learning (RL) provides a framework for sequential decision making under explicit objectives. In its classical form, RL studies how an agent should act to maximise long-term reward in a dynamic...
2. [0.9565] A Comparison Between Decision Transformers and Traditional Offline Reinforcement Learning Algorithms
   cs.LG | 2025 | arXiv:2511.16475
   The field of Offline Reinforcement Learning (RL) aims to derive effective policies from pre-collected datasets without active environment interaction. While traditional offline RL algorithms like Conservative...
3. [0.9562] Regularize! Don't Mix: Multi-Agent Reinforcement Learning without Explicit Centralized Structures
   cs.LG | 2021 | arXiv:2109.09038
   We propose using regularization for Multi-Agent Reinforcement Learning rather than learning explicit cooperative structures called {\em Multi-Agent Regularized Q-learning} (MARQ). Many MARL approaches leverage...
4. [0.9557] Pretrain Soft Q-Learning with Imperfect Demonstrations
   cs.LG | 2019 | arXiv:1905.03501
   Pretraining reinforcement learning methods with demonstrations has been an important concept in the study of reinforcement learning since a large amount of computing power is spent on online simulations with existing...
5. [0.9542] Domain Knowledge Integration By Gradient Matching For Sample-Efficient Reinforcement Learning
   cs.LG | 2020 | arXiv:2005.13778
   Model-free deep reinforcement learning (RL) agents can learn an effective policy directly from repeated interactions with a black-box environment. However in practice, the algorithms often require large amounts of...

--- A: cs.LG, 2022–2026  filter={'category': {'$eq': 'cs.LG'}, 'year': {'$gte': 2022}} ---
1. [0.9565] A Comparison Between Decision Transformers and Traditional Offline Reinforcement Learning Algorithms
   cs.LG | 2025 | arXiv:2511.16475
   The field of Offline Reinforcement Learning (RL) aims to derive effective policies from pre-collected datasets without active environment interaction. While traditional offline RL algorithms like Conservative...
2. [0.9540] Finetuning from Offline Reinforcement Learning: Challenges, Trade-offs and Practical Solutions
   cs.LG | 2023 | arXiv:2303.17396
   Offline reinforcement learning (RL) allows for the training of competent agents from offline datasets without any interaction with the environment. Online finetuning of such offline models can further improve...
3. [0.9534] A Pontryagin Perspective on Reinforcement Learning
   cs.LG | 2024 | arXiv:2405.18100
   Reinforcement learning has traditionally focused on learning state-dependent policies to solve optimal control problems in a closed-loop fashion. In this work, we introduce the paradigm of open-loop reinforcement...
4. [0.9506] Learning in Sparse Rewards settings through Quality-Diversity algorithms
   cs.LG | 2022 | arXiv:2203.01027
   In the Reinforcement Learning (RL) framework, the learning is guided through a reward signal. This means that in situations of sparse rewards the agent has to focus on exploration, in order to discover which action,...
5. [0.9499] Reinforcement Learning in System Identification
   cs.LG | 2022 | arXiv:2212.07123
   System identification, also known as learning forward models, transfer functions, system dynamics, etc., has a long tradition both in science and engineering in different fields. Particularly, it is a recurring theme...

--- B: до 2015 року, будь-яка категорія  filter={'year': {'$lt': 2015}} ---
1. [0.9297] Multi-Agent Modeling Using Intelligent Agents in the Game of Lerpa
   cs.MA | 2007 | arXiv:0706.0280
   Game theory has many limitations implicit in its application. By utilizing multiagent modeling, it is possible to solve a number of problems that are unsolvable using traditional game theory. In this paper...
2. [0.9206] DJ-MC: A Reinforcement-Learning Agent for Music Playlist Recommendation
   cs.LG | 2014 | arXiv:1401.1880
   In recent years, there has been growing focus on the study of automated recommender systems. Music recommendation systems serve as a prominent domain for such works, both from an academic and a commercial perspective....
3. [0.9014] Cumulative distribution networks and the derivative-sum-product algorithm
   cs.LG | 2012 | arXiv:1206.3259
   We introduce a new type of graphical model called a "cumulative distribution network" (CDN), which expresses a joint cumulative distribution as a product of local functions. Each local function can be viewed as...
4. [0.8995] Centralized reward system gives rise to fast and efficient work sharing for intelligent Internet agents lacking direct communication
   cs.IR | 2003 | arXiv:cs/0308042
   WWW has a scale-free structure where novel information is often difficult to locate. Moreover, Intelligent agents easily get trapped in this structure. Here a novel method is put forth, which turns these traps into...
5. [0.8984] Proceedings of the Tenth Conference on Uncertainty in Artificial Intelligence (1994)
   cs.AI | 2013 | arXiv:1304.3849
   This is the Proceedings of the Tenth Conference on Uncertainty in Artificial Intelligence, which was held in Seattle, WA, July 29-31, 1994

Статей, що проходять фільтр: A = 856, B = 1760, усього = 10000
Score без фільтра: max=0.9628, min=0.9542
Score A: max=0.9565, min=0.9499
Score B: max=0.9297, min=0.8984
Спільних статей у топ-5 «без фільтра» і A: 1
```

**Порівняння.** Без фільтра в топі - статті про RL з різних років і категорій (cs.AI 2026, cs.LG 2019–2025).
**Фільтр A** (`category = cs.LG`, `year ≥ 2022`) звужує пошук до 856 статей. Результати так само суто
про RL, і score майже не падає, бо релевантних свіжих статей у cs.LG багато. Видача відображає сучасні
напрями: offline RL, decision transformers, fine-tuning після offline RL. **Фільтр B** (`year < 2015`,
1 760 статей) дає помітно нижчі score. У 2007–2014 роках у вибірці майже немає статей саме про RL,
і пошук повертає найближче з доступного: мультиагентне моделювання, RL-агента для музичних плейлистів
(2014), графові моделі. Тобто фільтр у Pinecone працює як **жорстке обмеження простору кандидатів**:
пошук іде лише серед векторів, що задовольняють фільтр, і повертає top-K найближчих серед них,
навіть якщо вони не дуже релевантні. Тому варто дивитися на абсолютне значення score, а не лише на ранг.

### 3.3. Cosine vs dot product vs L2 (локально)

```
3. Cosine vs dot product vs L2 (локально, numpy)

Норми ембеддингів: min=1.000000, max=1.000000; норма запиту: 1.000000

--- cosine (більше = краще) ---
1. cos=0.9137 dot=0.9137 L2=0.4155  Are You Sure You Want To Do That? Classification with Verification
2. cos=0.9111 dot=0.9111 L2=0.4216  Iterative Teaching by Label Synthesis
3. cos=0.9079 dot=0.9079 L2=0.4292  Memory and attention in deep learning
4. cos=0.9058 dot=0.9058 L2=0.4340  Neural networks for abstraction and reasoning: Towards broad generalization in m
5. cos=0.9054 dot=0.9054 L2=0.4350  Image classification network enhancement methods based on knowledge injection

--- dot product (більше = краще) ---
1. cos=0.9137 dot=0.9137 L2=0.4155  Are You Sure You Want To Do That? Classification with Verification
2. cos=0.9111 dot=0.9111 L2=0.4216  Iterative Teaching by Label Synthesis
3. cos=0.9079 dot=0.9079 L2=0.4292  Memory and attention in deep learning
4. cos=0.9058 dot=0.9058 L2=0.4340  Neural networks for abstraction and reasoning: Towards broad generalization in m
5. cos=0.9054 dot=0.9054 L2=0.4350  Image classification network enhancement methods based on knowledge injection

--- L2 distance (менше = краще) ---
1. cos=0.9137 dot=0.9137 L2=0.4155  Are You Sure You Want To Do That? Classification with Verification
2. cos=0.9111 dot=0.9111 L2=0.4216  Iterative Teaching by Label Synthesis
3. cos=0.9079 dot=0.9079 L2=0.4292  Memory and attention in deep learning
4. cos=0.9058 dot=0.9058 L2=0.4340  Neural networks for abstraction and reasoning: Towards broad generalization in m
5. cos=0.9054 dot=0.9054 L2=0.4350  Image classification network enhancement methods based on knowledge injection

Топ-5 cosine == dot: True;  cosine == L2: True
max |L2² − (2 − 2·cos)| по всіх 10000 статтях: 5.96e-07


4. Ті самі метрики на НЕнормалізованих ембеддингах (2000 статей)

Норми сирих ембеддингів: min=21.26, max=22.28, mean=21.74; норма запиту: 21.71

--- cosine ---
1. cos=0.9046 dot=424.6 L2=9.46 |v|=21.63  Pattern Attention Transformer with Doughnut Kernel
2. cos=0.9015 dot=425.2 L2=9.64 |v|=21.73  PhysicsAssistant: An LLM-Powered Interactive Learning Robot for Physic
3. cos=0.8960 dot=423.5 L2=9.92 |v|=21.77  Symbol-LLM: Leverage Language Models for Symbolic System in Visual Hum
4. cos=0.8943 dot=420.0 L2=9.97 |v|=21.64  Understanding Foundation Models: Are We Back in 1924?
5. cos=0.8935 dot=421.8 L2=10.03 |v|=21.75  A Survey of Current Datasets for Vision and Language Research

--- dot ---
1. cos=0.9015 dot=425.2 L2=9.64 |v|=21.73  PhysicsAssistant: An LLM-Powered Interactive Learning Robot for Physic
2. cos=0.9046 dot=424.6 L2=9.46 |v|=21.63  Pattern Attention Transformer with Doughnut Kernel
3. cos=0.8930 dot=424.5 L2=10.09 |v|=21.90  Unsupervised learning of foreground object detection
4. cos=0.8960 dot=423.5 L2=9.92 |v|=21.77  Symbol-LLM: Leverage Language Models for Symbolic System in Visual Hum
5. cos=0.8922 dot=423.1 L2=10.11 |v|=21.85  Synthesizing Training Data for Object Detection in Indoor Scenes

--- L2 ---
1. cos=0.9046 dot=424.6 L2=9.46 |v|=21.63  Pattern Attention Transformer with Doughnut Kernel
2. cos=0.9015 dot=425.2 L2=9.64 |v|=21.73  PhysicsAssistant: An LLM-Powered Interactive Learning Robot for Physic
3. cos=0.8960 dot=423.5 L2=9.92 |v|=21.77  Symbol-LLM: Leverage Language Models for Symbolic System in Visual Hum
4. cos=0.8943 dot=420.0 L2=9.97 |v|=21.64  Understanding Foundation Models: Are We Back in 1924?
5. cos=0.8935 dot=421.8 L2=10.03 |v|=21.75  A Survey of Current Datasets for Vision and Language Research

Спільних із cosine у топ-5: dot = 3, L2 = 5
```

**1. Чи збігаються топ-5 для cosine і dot product? Чому?** Так, повністю, разом зі значеннями
(`cos = dot` до 4 знаків). Усі вектори нормалізовані (`min = max = 1.000000`), тому знаменник у
формулі косинуса дорівнює 1, і cosine *тотожно* дорівнює dot product.

**2. Чи відрізняються результати для L2? Чому?** Порядок той самий: топ-5 L2 збігається з cosine,
змінюються лише числа, і для L2 «краще» означає «менше». Для одиничних векторів
`‖a − b‖² = 2 − 2·cos(a, b)`: L2 - монотонно спадна функція косинуса. Скрипт перевіряє цю
рівність на всіх 10 000 статтях: максимальна похибка `~6·10⁻⁷`, тобто похибка float32.

**3. Що було б без нормалізації?** Скрипт перекодовує 2 000 статей з `normalize_embeddings=False`.
Сирі CLS-вектори SPECTER2 мають довжину 21.3–22.3. Cosine від цього не змінюється, бо сам ділить
на довжини. **Dot product** множиться на довжини обох векторів, тож стаття з довшим вектором
отримує бонус незалежно від змісту. У демонстрації топ-5 dot збігся з cosine лише на 3/5, і в топ
потрапили статті з `|v| = 21.85–21.90` і нижчим косинусом. **L2** у цьому прикладі збігся з cosine,
бо довжини майже однакові. Загалом L2 для ненормалізованих векторів теж залежить від довжин: короткий
вектор біля початку координат може бути «близьким» до всього підряд. Тому в індексі з `dot` або
`euclidean` ненормалізовані вектори ранжуються не за змістом. Що більший розкид довжин (у моделях
без нормалізації він буває десятки відсотків), то більше спотворення.

---

## 4. Частина 4 - chunking (`05_chunking.py`)

Повний вивід: [`docs/05_chunking.txt`](docs/05_chunking.txt).

- Обрано 30 найдовших анотацій: 297–367 слів, 348–521 токен specter2. Одна анотація (521 токен)
  перевищує ліміт моделі в 512 токенів, і без chunking її кінець просто відкидається.
- **Fixed-size:** вікно 60 слів, overlap 15 слів (крок 45).
- **Semantic:** анотація ділиться на речення (регулярний вираз по `. ! ?` + велика літера, з
  винятками для `e.g.`, `i.e.`, `et al.`, `Fig.` тощо). Речення додаються в чанк, поки сума не перевищить
  80 слів. Речення ніколи не розрізається.
- Кожен чанк кодується **без заголовка статті**, щоб вектор описував саме цей фрагмент.
  Інакше всі чанки однієї статті були б майже однаковими. Індекси: `arxiv-chunks-fixed`,
  `arxiv-chunks-semantic` (cosine, 768). Метадані: `arxiv_id`, `title`, `chunk_text`, `chunk_index`,
  `year`, `category`.

```
Обрано 30 найдовших анотацій: 297–367 слів (медіана по датасету - 161)
Токенів specter2 (title [SEP] abstract): min=348, max=521; > 512 токенів: 1 статей

Статистика чанків:
  fixed    : 211 чанків, слів min/avg/max = 27/56.4/60, обрізаних у кінці: 175, починаються з середини речення: 160
  semantic : 152 чанків, слів min/avg/max = 10/60.4/84, обрізаних у кінці: 2, починаються з середини речення: 1

Приклад розбиття: «Artificial Intelligence helps making Quality Assurance processes leaner» (367 слів)

  [fixed]
   #0 (60 сл.): Lean processes focus on doing only necessery things in an efficient way. Artificial intell ... ction of regression tests. The proposed lean testing process
   #1 (60 сл.): scope is the semi-automation of the selection of regression tests. The proposed lean testi ... ring the release tests. The regression tests are the part of
   #2 (60 сл.): are execute regression tests during the release tests. The regression tests are the part o ... ual tests are expensive and time intensive [1], which is why
   #3 (60 сл.): and therefore executed manually. Manual tests are expensive and time intensive [1], which  ... f regression tests. The source code file level is a frequent
   #4 (60 сл.): identify the right set of regression tests. The source code file level is a frequent entry ...  tests can be skipped, a relevance ranking of the tests in a
   #5 (60 сл.): To decide which tests can be skipped, a relevance ranking of the tests in a regression tes ... ed by experts. The task can be time-consuming in case of big
   #6 (60 сл.): the test manager supported by experts. The task can be time-consuming in case of big (ofte ... box regression test case prioritization. Any regression test
   #7 (52 сл.): the presented ML based approach for black box regression test case prioritization. Any reg ... tems which are connected by interfaces have to be considered

  [semantic]
   #0 (55 сл.): Lean processes focus on doing only necessery things in an efficient way. Artificial intell ... is the semi-automation of the selection of regression tests.
   #1 (67 сл.): The proposed lean testing process uses Machine Learning as a supporting machine, while kee ... lity from past releases still works fine in the new release.
   #2 (79 сл.): In many projects, a significant part of these regression tests are not automated and there ... level is a frequent entry point for this identification [2].
   #3 (75 сл.): Advanced approaches combine different file level methods [3]. To handle black-box tests, m ... decision is a task of the test manager supported by experts.
   #4 (76 сл.): The task can be time-consuming in case of big (often a 4-to 5-digit number) regression tes ... code based on refactoring or implementation of new features.
   #5 (15 сл.): But also changes on externals systems which are connected by interfaces have to be conside ... tems which are connected by interfaces have to be considered

Вплив overlap (chunk = 60 слів, ті ж 30 статей):
  overlap= 0: 170 чанків, слів в індексі  9180 (1.00× від оригіналу)
  overlap=10: 188 чанків, слів в індексі 10760 (1.17× від оригіналу)
  overlap=15: 211 чанків, слів в індексі 11895 (1.30× від оригіналу)
  overlap=20: 230 чанків, слів в індексі 13180 (1.44× від оригіналу)
  overlap=30: 291 чанків, слів в індексі 17010 (1.85× від оригіналу)
  overlap=40: 413 чанків, слів в індексі 24500 (2.67× від оригіналу)
Створюємо індекс arxiv-chunks-fixed...

arxiv-chunks-fixed: 211 векторів
Створюємо індекс arxiv-chunks-semantic...

arxiv-chunks-semantic: 152 векторів


Запит: "using machine learning to reduce software testing effort"

--- fixed ---
1. [0.9509] Artificial Intelligence helps making Quality Assurance processes leane (чанк #1)
   scope is the semi-automation of the selection of regression tests. The proposed lean testing process uses Machine Learning as a supporting machine, while keeping the human test manager in charge of...
2. [0.9305] Artificial Intelligence helps making Quality Assurance processes leane (чанк #5)
   To decide which tests can be skipped, a relevance ranking of the tests in a regression test suite is needed. Based on the relevance a test is in or out of the regression test set for a specific...
3. [0.9304] Artificial Intelligence helps making Quality Assurance processes leane (чанк #3)
   and therefore executed manually. Manual tests are expensive and time intensive [1], which is why often only a relevant subset of all possible regression tests are executed in order to safe time and...
4. [0.9288] Artificial Intelligence helps making Quality Assurance processes leane (чанк #0)
   Lean processes focus on doing only necessery things in an efficient way. Artificial intelligence and Machine Learning offer new opportunities to optimizing processes. The presented approach...
5. [0.9219] Artificial Intelligence helps making Quality Assurance processes leane (чанк #2)
   are execute regression tests during the release tests. The regression tests are the part of the release test to ensure that functionality from past releases still works fine in the new release. In...

--- semantic ---
1. [0.9619] Artificial Intelligence helps making Quality Assurance processes leane (чанк #1)
   The proposed lean testing process uses Machine Learning as a supporting machine, while keeping the human test manager in charge of the adequate test case selection. 1 Introduction Many established...
2. [0.9288] Artificial Intelligence helps making Quality Assurance processes leane (чанк #4)
   The task can be time-consuming in case of big (often a 4-to 5-digit number) regression test suites because the selection is specific to each release. Trends are going to continuous prioritization...
3. [0.9283] Artificial Intelligence helps making Quality Assurance processes leane (чанк #2)
   In many projects, a significant part of these regression tests are not automated and therefore executed manually. Manual tests are expensive and time intensive [1], which is why often only a...
4. [0.9241] Artificial Intelligence helps making Quality Assurance processes leane (чанк #0)
   Lean processes focus on doing only necessery things in an efficient way. Artificial intelligence and Machine Learning offer new opportunities to optimizing processes. The presented approach...
5. [0.9037] Artificial Intelligence helps making Quality Assurance processes leane (чанк #3)
   Advanced approaches combine different file level methods [3]. To handle black-box tests, methods like [4] or [5] can be used for test case prioritiza-tion. To decide which tests can be skipped, a...

... (ще 3 запити - у docs/05_chunking.txt)
```

**1. Яка стратегія дає більш осмислені чанки?** Semantic. Кожен її чанк - це 1–4 цілі речення,
тобто закінчена думка: мотивація, метод чи результат. Fixed-size ріже текст «наосліп»: 175 з 211 чанків
закінчуються посеред речення, 160 - починаються з середини. На прикладі статті про QA-процеси
fixed-чанк #1 починається з *«scope is the semi-automation of …»* і закінчується на *«The proposed lean
testing process»*. Для запиту *«using machine learning to reduce software testing effort»* у semantic
топ-1 потрапляє цілісне речення *«The proposed lean testing process uses Machine Learning as a supporting
machine…»*, і його score (0.96) вищий, ніж у відповідного fixed-чанка (0.95). Мінус semantic - нерівна
довжина: від 10 до 84 слів. Хвостовий чанк з одного речення (наприклад, #5 на 15 слів) несе мало
контексту.

**2. Чи є розрізані речення і як це впливає на ембеддинги?** У fixed-size - так, майже в кожному чанку.
Півречення на краю чанка - шум: модель кодує підмет без присудка або висновок без того, до чого він
відноситься. Вектор чанка зсувається в бік «середнього» значення, і схожість розмивається. Overlap
частково компенсує це: обрізане речення повністю потрапляє в сусідній чанк, і хоча б один чанк містить
його цілим. У semantic-чанків розрізів практично немає: 2 з 152 через нестандартну пунктуацію в кінці
анотації.

**3. Як overlap впливає на кількість чанків і покриття?**

| overlap (слів) | чанків | слів в індексі | × від оригіналу |
|---|---|---|---|
| 0  | 170 | 9 180  | 1.00 |
| 10 | 188 | 10 760 | 1.17 |
| 15 | 211 | 11 895 | 1.30 |
| 20 | 230 | 13 180 | 1.44 |
| 30 | 291 | 17 010 | 1.85 |
| 40 | 413 | 24 500 | 2.67 |

Крок вікна дорівнює `size − overlap`, тож кількість чанків росте як `1 / (size − overlap)`: повільно при
малому overlap і різко, коли він наближається до розміру чанка. Покриття тексту завжди 100%, але без
overlap кожна межа - гарантований розріз, і факт, що стоїть на межі, не потрапляє цілим у жоден чанк.
З overlap кожна межа «пам'ятає» контекст сусіда. Ціна - дублювання: при 15 словах (25%) індекс більший
на 30%, при 40 словах - у 2.7 раза, тобто більше векторів, пам'яті й запитів на запис у Pinecone, а у видачі
з'являються майже однакові сусідні чанки однієї статті. Практичний компроміс - overlap 10–20% від розміру
чанка.

---

## 5. Частина 5 - гібридний пошук BM25 + вектори через RRF (`06_hybrid_search.py`, додатково)

- **BM25** (`rank_bm25.BM25Okapi`) по `title + abstract + authors` усіх 10 000 статей, з токенізацією
  в нижньому регістрі та невеликим списком стоп-слів. Поле `authors` додано, щоб працював запит з
  іменем автора.
- **Векторний** пошук - індекс `arxiv-papers` у Pinecone, top-10.
- **RRF:** `score(d) = Σ 1 / (k + rank_i(d))`, `k = 60`. Враховуються лише ранги, тож шкали BM25 (0…∞)
  і cosine (≈0.8…1) не треба зводити до однієї.

Повний вивід: [`docs/06_hybrid_search.txt`](docs/06_hybrid_search.txt).

```
BM25-індекс: 10000 документів


[точний термін] "BERT fine-tuning"

--- BM25 ---
1. [ 14.55] Why Can You Lay Off Heads? Investigating How BERT Heads Transfer (cs.CL, 2021)
2. [  9.98] Dynamic Self-Distillation via Previous Mini-batches for Fine-tuning Small L (cs.CL, 2024)
3. [  9.67] AMBERT: A Pre-trained Language Model with Multi-Grained Tokenization (cs.CL, 2020)
4. [  9.55] Intent Recognition and Out-of-Scope Detection using LLMs in Multi-party Con (cs.CL, 2025)
5. [  9.41] Large-Scale Differentially Private BERT (cs.LG, 2021)

--- Векторний (Pinecone) ---
1. [0.9344] Fog of Love: Engineering Virtuous Agent Behavior with Affinity-based Reinfo (cs.AI, 2026)
2. [0.9324] On Lottery Tickets and Minimal Task Representations in Deep Reinforcement L (cs.LG, 2021)
3. [0.9319] Reinforcement Learning: From Algorithms To Foundation Models (cs.AI, 2026)
4. [0.9309] Analyzing Reinforcement Learning Benchmarks with Random Weight Guessing (cs.LG, 2020)
5. [0.9308] Extending Myerson's Optimal Auctions to Correlated Bidders via Neural Netwo (cs.GT, 2026)

--- Гібридний RRF (k=60) ---
1. [0.01639] Why Can You Lay Off Heads? Investigating How BERT Heads Transfer (cs.CL, 2021)  ← BM25 #1, vec #-
2. [0.01639] Fog of Love: Engineering Virtuous Agent Behavior with Affinity-based Reinfo (cs.AI, 2026)  ← BM25 #-, vec #1
3. [0.01613] Dynamic Self-Distillation via Previous Mini-batches for Fine-tuning Small L (cs.CL, 2024)  ← BM25 #2, vec #-
4. [0.01613] On Lottery Tickets and Minimal Task Representations in Deep Reinforcement L (cs.LG, 2021)  ← BM25 #-, vec #2
5. [0.01587] AMBERT: A Pre-trained Language Model with Multi-Grained Tokenization (cs.CL, 2020)  ← BM25 #3, vec #-

У топ-5 RRF, але не в топ-5 жодного з методів: немає

--- RRF k=1 (для порівняння) ---
1. [0.5000] Why Can You Lay Off Heads? Investigating How BERT Heads Transfer (cs.CL, 2021)  ← BM25 #1, vec #-
2. [0.5000] Fog of Love: Engineering Virtuous Agent Behavior with Affinity-based Reinfo (cs.AI, 2026)  ← BM25 #-, vec #1
3. [0.3333] Dynamic Self-Distillation via Previous Mini-batches for Fine-tuning Small L (cs.CL, 2024)  ← BM25 #2, vec #-
4. [0.3333] On Lottery Tickets and Minimal Task Representations in Deep Reinforcement L (cs.LG, 2021)  ← BM25 #-, vec #2
5. [0.2500] AMBERT: A Pre-trained Language Model with Multi-Grained Tokenization (cs.CL, 2020)  ← BM25 #3, vec #-
Топ-5 при k=60 і k=1 однаковий: True


[ім'я автора] "Yann LeCun convolutional networks"

--- BM25 ---
1. [ 18.89] Video Representation Learning with Joint-Embedding Predictive Architectures (cs.CV, 2024)
2. [ 11.24] Convolutional Residual Memory Networks (cs.CV, 2016)
3. [ 10.87] On Filter Size in Graph Convolutional Networks (cs.LG, 2018)
4. [ 10.63] XNOR-Net: ImageNet Classification Using Binary Convolutional Neural Network (cs.CV, 2016)
5. [ 10.26] Le Cam meets LeCun: Deficiency and Generic Feature Learning (stat.ML, 2014)

--- Векторний (Pinecone) ---
1. [0.9533] A Selective Overview of Deep Learning (stat.ML, 2019)
2. [0.9384] How Can Deep Neural Networks Fail Even With Global Optima? (cs.LG, 2024)
3. [0.9365] Regularized Binary Network Training (cs.LG, 2018)
4. [0.9360] Truncating Wide Networks using Binary Tree Architectures (cs.CV, 2017)
5. [0.9356] Squeeze aggregated excitation network (cs.CV, 2023)

--- Гібридний RRF (k=60) ---
1. [0.03033] XNOR-Net: ImageNet Classification Using Binary Convolutional Neural Network (cs.CV, 2016)  ← BM25 #4, vec #8
2. [0.02899] EffNet: An Efficient Structure for Convolutional Neural Networks (cs.CV, 2018)  ← BM25 #8, vec #10
3. [0.01639] Video Representation Learning with Joint-Embedding Predictive Architectures (cs.CV, 2024)  ← BM25 #1, vec #-
4. [0.01639] A Selective Overview of Deep Learning (stat.ML, 2019)  ← BM25 #-, vec #1
5. [0.01613] Convolutional Residual Memory Networks (cs.CV, 2016)  ← BM25 #2, vec #-

У топ-5 RRF, але не в топ-5 жодного з методів: ['EffNet: An Efficient Structure for Convolutional Neural Networks (cs.CV, 2018)']

--- RRF k=1 (для порівняння) ---
1. [0.5000] Video Representation Learning with Joint-Embedding Predictive Architectures (cs.CV, 2024)  ← BM25 #1, vec #-
2. [0.5000] A Selective Overview of Deep Learning (stat.ML, 2019)  ← BM25 #-, vec #1
3. [0.3333] Convolutional Residual Memory Networks (cs.CV, 2016)  ← BM25 #2, vec #-
4. [0.3333] How Can Deep Neural Networks Fail Even With Global Optima? (cs.LG, 2024)  ← BM25 #-, vec #2
5. [0.3111] XNOR-Net: ImageNet Classification Using Binary Convolutional Neural Network (cs.CV, 2016)  ← BM25 #4, vec #8
Топ-5 при k=60 і k=1 однаковий: False


[перефразування] "making computers understand human emotions from text"

--- BM25 ---
1. [ 20.56] Understanding Emotional Hijacking in Metaverse (cs.HC, 2024)
2. [ 17.04] Emoji Prediction: Extensions and Benchmarking (cs.CL, 2020)
3. [ 15.07] Emotionally Colorful Reflexive Games (cs.MA, 2010)
4. [ 15.04] Ein Typenrad auf der \"Uberholspur: Die Kult-Schreibmaschine "Erika" trifft (cs.HC, 2025)
5. [ 12.95] Affective Image Editing: Shaping Emotional Factors via Text Descriptions (cs.CV, 2025)

--- Векторний (Pinecone) ---
1. [0.9441] Recent Advances in Multimodal Affective Computing: An NLP Perspective (cs.CL, 2024)
2. [0.9366] Rationale-Guided Learning for Multimodal Emotion Recognition (cs.AI, 2026)
3. [0.9362] Enhancing Cognitive Models of Emotions with Representation Learning (cs.CL, 2021)
4. [0.9357] Can Generative Agents Predict Emotion? (cs.AI, 2024)
5. [0.9349] Emotion Detection From Social Media Posts (cs.LG, 2023)

--- Гібридний RRF (k=60) ---
1. [0.03037] Enhancing Cognitive Models of Emotions with Representation Learning (cs.CL, 2021)  ← BM25 #9, vec #3
2. [0.01639] Understanding Emotional Hijacking in Metaverse (cs.HC, 2024)  ← BM25 #1, vec #-
3. [0.01639] Recent Advances in Multimodal Affective Computing: An NLP Perspective (cs.CL, 2024)  ← BM25 #-, vec #1
4. [0.01613] Emoji Prediction: Extensions and Benchmarking (cs.CL, 2020)  ← BM25 #2, vec #-
5. [0.01613] Rationale-Guided Learning for Multimodal Emotion Recognition (cs.AI, 2026)  ← BM25 #-, vec #2

У топ-5 RRF, але не в топ-5 жодного з методів: немає

--- RRF k=1 (для порівняння) ---
1. [0.5000] Understanding Emotional Hijacking in Metaverse (cs.HC, 2024)  ← BM25 #1, vec #-
2. [0.5000] Recent Advances in Multimodal Affective Computing: An NLP Perspective (cs.CL, 2024)  ← BM25 #-, vec #1
3. [0.3500] Enhancing Cognitive Models of Emotions with Representation Learning (cs.CL, 2021)  ← BM25 #9, vec #3
4. [0.3333] Emoji Prediction: Extensions and Benchmarking (cs.CL, 2020)  ← BM25 #2, vec #-
5. [0.3333] Rationale-Guided Learning for Multimodal Emotion Recognition (cs.AI, 2026)  ← BM25 #-, vec #2
Топ-5 при k=60 і k=1 однаковий: False


Зведення: топ-1 кожного методу

[точний термін] "BERT fine-tuning"
  BM25  : Why Can You Lay Off Heads? Investigating How BERT Heads Transfer (cs.CL, 2021)
  Vector: Fog of Love: Engineering Virtuous Agent Behavior with Affinity-based Reinfo (cs.AI, 2026)
  RRF   : Why Can You Lay Off Heads? Investigating How BERT Heads Transfer (cs.CL, 2021)

[ім'я автора] "Yann LeCun convolutional networks"
  BM25  : Video Representation Learning with Joint-Embedding Predictive Architectures (cs.CV, 2024)
  Vector: A Selective Overview of Deep Learning (stat.ML, 2019)
  RRF   : XNOR-Net: ImageNet Classification Using Binary Convolutional Neural Network (cs.CV, 2016)

[перефразування] "making computers understand human emotions from text"
  BM25  : Understanding Emotional Hijacking in Metaverse (cs.HC, 2024)
  Vector: Recent Advances in Multimodal Affective Computing: An NLP Perspective (cs.CL, 2024)
  RRF   : Enhancing Cognitive Models of Emotions with Representation Learning (cs.CL, 2021)
```

**Порівняльна таблиця (топ-5, ✓ - релевантний результат на мою оцінку):**

| Запит | BM25 | Векторний (Pinecone) | Гібрид RRF k=60 |
|---|---|---|---|
| **«BERT fine-tuning»** (точний термін) | **4/5 ✓** - BERT Heads Transfer, fine-tuning малих LM, AMBERT, DP-BERT; #4 лише згадує BERT | **0/5** - статті про reinforcement learning, аукціони | **3/5** - #1 BERT Heads, #3 fine-tuning LM, #5 AMBERT, чергуються з RL-статтями з векторного списку |
| **«Yann LeCun convolutional networks»** (ім'я автора) | **4/5** - JEPA (LeCun - співавтор), *Le Cam meets LeCun*, Conv Residual Memory, XNOR-Net; #3 - графові згортки | **3/5** - загальні статті про глибокі / бінарні / CNN-мережі, жодна не пов'язана з LeCun | **4/5** - XNOR-Net і EffNet (є в обох списках) нагорі, далі JEPA і Conv Residual Memory |
| **«making computers understand human emotions from text»** (перефразування) | **2/5** - Emoji Prediction, Affective Image Editing; решта - збіг окремих слів (Metaverse, друкарська машинка) | **5/5 ✓** - affective computing в NLP, emotion recognition, emotion detection у соцмережах | **4/5** - #1 Cognitive Models of Emotions (є в обох), далі по черзі найкращі з обох списків |

**1. Який метод дав кращий результат і чому?** Залежить від типу запиту. Для **«BERT fine-tuning»**
переміг BM25: 4 з 5 результатів - про BERT і fine-tuning мовних моделей. `BERT` - рідкісний точний токен
з високим IDF. Векторний пошук тут провалився і видав статті про reinforcement learning: для базової
SPECTER2 коротка фраза «… fine-tuning» схожа на «навчання агентів», а назву моделі BERT вона не сприймає
як ключовий термін. Для **«Yann LeCun …»** BM25 знайшов єдину статтю з *LeCun* у тексті (*Le Cam meets
LeCun*) і роботу про JEPA, де LeCun серед авторів. Векторний пошук імен не розуміє і повернув загальні
статті про CNN. Для **перефразування** про емоції переміг векторний пошук: 5/5 про розпізнавання емоцій
та affective computing, хоча слова *emotion recognition* у запиті немає. BM25 натомість зачепився за
окремі слова (*understanding*, *text*, *emotional*) і видав *Emotional Hijacking in Metaverse* та
німецькомовну статтю про друкарську машинку. **Гібрид виявився найстабільнішим:** у кожному запиті він
підняв нагору документи, які знайшли **обидва** методи (*XNOR-Net*: BM25 #4 + vec #8 → RRF #1;
*Enhancing Cognitive Models of Emotions*: BM25 #9 + vec #3 → RRF #1). Решту топу він чергує з
найкращих позицій кожного списку, тож провал одного методу не обнуляє видачу.

**2. Чи є в топ-5 гібриду документи, яких немає в топ-5 окремих методів?** Так. Для запиту про LeCun -
*EffNet: An Efficient Structure for Convolutional Neural Networks*: BM25 #8, vec #10, тобто нижче топ-5 в
обох методах, а в RRF - #2. Причина в самій формулі: документ, присутній в обох списках, отримує суму
двох внесків. `1/(60+8) + 1/(60+10) = 0.0290` більше, ніж `1/(60+1) = 0.0164` у документа, що став
першим лише в одному списку. Саме тому для RRF top-K окремих методів беруть ширшим (тут 10), ніж
підсумкову видачу (5): консенсус «середніх» позицій видно тільки за межами топ-5.

**3. Як k впливає на видачу (k = 60 vs k = 1)?** `k` згладжує різницю між рангами. При **k = 60** внески
рангів 1 і 10 - `1/61 ≈ 0.0164` і `1/70 ≈ 0.0143`, різниця лише ~13%. Головне - у скількох списках є
документ, тож гібрид винагороджує **консенсус**. При **k = 1** внески - `1/2 = 0.5` і `1/11 ≈ 0.09`,
різниця в 5.5 раза. Тепер вирішує **топ-позиція в будь-якому зі списків**, і RRF вироджується в
чергування «перший з BM25, перший з векторів, другий з BM25…». У нашому виводі для запитів про LeCun і
емоції топ-5 при k = 1 і k = 60 відрізняється. *XNOR-Net* (BM25 #4 + vec #8) при k = 60 - перший, а при
k = 1 - лише п'ятий, бо одиночні перші місця (0.5) переважили суму `1/5 + 1/9 = 0.31`. Для запиту
«BERT fine-tuning» перетину списків немає, тож видача однакова за будь-якого k. Значення k = 60 із
оригінальної статті про RRF - розумний дефолт: воно стійке до випадкового «першого місця» в одному з методів.

---

## 6. Частина 6 - аналіз і висновки

**1. Семантичний пошук vs пошук за ключовими словами.** Семантичний пошук добре працює, коли запит
описує **ідею** іншими словами, ніж автори. Приклади: «teaching machines to recognize objects in pictures» →
класифікація зображень; «making computers understand human emotions from text» → *emotion recognition*,
*affective computing*; у chunking «vibrations of magnetized neutron stars» → *magneto-elastic oscillations
of magnetars*, хоча спільних слів майже немає. Він також добре групує статті за темою (запит «reinforcement
learning» дав 5/5 про RL) і стійкий до синонімів та морфології. Провалюється він на **точних ідентифікаторах**:
назвах моделей і методів (BERT, XNOR, QMIX), абревіатурах, іменах авторів, номерах і кодах. Модель
переводить їх у «загальну тему», і запит «BERT fine-tuning» перетворюється на «навчання моделей узагалі».
BM25 тут точний: рідкісний токен має високий IDF і одразу витягує потрібні документи. Зате BM25
безпорадний, коли слів запиту немає в документі, і плутається на загальних словах (*understanding*,
*text*). **Загальне правило:** якщо користувач знає точну *назву* того, що шукає (термін, ім'я, ID),
працює лексичний пошук. Якщо описує *зміст* своїми словами - семантичний. Оскільки наперед це невідомо,
у продакшені варто використовувати гібрид (RRF), який у наших трьох запитах жодного разу не провалився
повністю.

**2. Вплив розміру чанка.** Занадто **малий** чанк (10–15 слів, одне речення чи його частина) втрачає
контекст: займенники («this method», «it») ні на що не посилаються, вектор кодує кілька загальних слів, і
чанк стає схожим на сотні інших. Результат - багато шуму у видачі, високий score у нерелевантних
фрагментів і в рази більше векторів (вартість, швидкість). У нашому експерименті хвостовий semantic-чанк
на 15 слів найменш інформативний. Занадто **великий** чанк (500+ слів) змішує кілька тем в один вектор:
він стає «середнім» і погано відповідає на конкретні запити, бо потрібна думка розчиняється серед інших.
Крім того, specter2 і більшість sentence-transformers бачать лише 512 токенів (~350–400 слів), і решта
тексту **мовчки обрізається**: у нас одна анотація має 521 токен. Для RAG великий чанк ще й з'їдає
контекст LLM. **Оптимум залежить від задачі:** для пошуку конкретних фактів чи відповідей - 100–300 токенів
(абзац), для пошуку документа за темою - більші чанки або весь документ, як анотації в частинах 2–3.
Також важливо, на якій довжині навчалась модель: SPECTER2 навчена на «title + abstract», тому чанки
розміром з анотацію для неї природніші, ніж окремі речення. Розмір варто підбирати експериментально на
наборі контрольних запитів.

**3. Невідповідна метрика: індекс `euclidean`, а вектори нормалізовані.** Для одиничних векторів
(`‖a‖ = ‖b‖ = 1`):

```
‖a − b‖² = (a − b)·(a − b) = ‖a‖² − 2·a·b + ‖b‖² = 1 − 2·cos(a,b) + 1 = 2 − 2·cos(a,b)
⇒ ‖a − b‖ = √(2 − 2·cos(a,b))
```

`f(c) = √(2 − 2c)` монотонно спадає на `[−1, 1]`: більший косинус завжди означає меншу відстань.
Тому **порядок результатів не зміниться**. Індекс `euclidean` з нормалізованими векторами поверне ті самі
статті в тому ж порядку, що й `cosine` або `dotproduct`. Скрипт `04_search.py` це підтверджує: топ-5
однакові, а `max |L2² − (2 − 2·cos)| = 6·10⁻⁷` на всіх 10 000 статтях. Зміниться лише **шкала score**:
Pinecone для euclidean повертає відстань, де «менше = краще», у діапазоні `[0, 2]`, а не схожість у
`[−1, 1]`. Тож будь-які пороги в коді (`if score > 0.9`) і логіка «вищий score кращий» зламаються.
Наприклад, cos = 0.91 відповідає L2 ≈ 0.42. Тобто помилка не в ранжуванні, а в інтерпретації чисел.
Справжня проблема виникає в протилежному випадку: ненормалізовані вектори в індексі з `dotproduct` або
`euclidean` (див. частину 3).

**4. Обмеження Pinecone Starter і масштаб у 10 млн статей.** Безкоштовний тір (за умовами на момент
написання, див. pinecone.io/pricing): лише serverless в одному регіоні (AWS us-east-1), до 5 індексів
на проєкт, ~2 ГБ сховища, місячні квоти на read/write units, обмежена швидкість запитів. На практиці
відчутне таке: (а) **кількість індексів**: ця робота використовує 3 з 5, тож ще кілька експериментів (інша
метрика, інший розмір чанка) вимагали б видаляти старі індекси; (б) **затримка консистентності**:
`describe_index_stats()` одразу після upsert показує неповну кількість векторів, тому скрипти чекають;
(в) **метадані** до 40 КБ на вектор, через що анотація обрізана до 500 символів; (г) неактивні
Starter-індекси можуть призупинятися. **10 млн статей:** 10 млн × 768 × 4 байти ≈ **30 ГБ** лише сирих
float32-векторів, плюс метадані. Це в ~15 разів більше за ліміт Starter, тож потрібен платний тір
(Standard/Enterprise serverless). Що б я змінив:
- **Ембеддинги:** кодувати на GPU (10 млн текстів на CPU чи MPS - це дні), батчами з чекпоінтами, і
  зберігати не в одному `.npy`, а шардами (parquet/npy по 100k), щоб не тримати 30 ГБ у RAM.
- **Завантаження:** паралельний upsert (async, кілька потоків, батчі до 2 МБ), а для початкового
  заповнення - bulk import з об'єктного сховища (S3/GCS) замість мільйонів upsert-запитів.
- **Розмір векторів:** зменшити розмірність (PCA або Matryoshka-моделі) чи квантизувати (int8/binary в
  Qdrant або Milvus). Це в 4–32 рази менше пам'яті ціною невеликої втрати точності.
- **Метадані:** у Pinecone лише поля для фільтрації (`year`, `category`, `arxiv_id`), а повні тексти - в
  окремій БД (MongoDB або Postgres) з підтягуванням за ID. Namespaces за великими категоріями (cs,
  physics, math) пришвидшать пошук усередині домену.
- **Альтернатива:** self-hosted Qdrant чи Milvus на власному кластері з HNSW і квантизацією. На такому
  обсязі це часто дешевше за керований сервіс, якщо є кому його обслуговувати.
- **Гібридний пошук на масштабі:** `rank_bm25` у пам'яті Python на 10 млн документів не працює. Потрібен
  справжній інвертований індекс (Elasticsearch/OpenSearch) або sparse-вектори в самому Pinecone
  (hybrid sparse-dense індекс).
