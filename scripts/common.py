# scripts/common.py
# Спільні налаштування моделі для всіх скриптів.
from sentence_transformers import SentenceTransformer, models

MODEL_NAME = "allenai/specter2_base"
VECTOR_DIM = 768


def load_model() -> SentenceTransformer:
    """
    specter2_base — звичайний BERT без конфігурації sentence-transformers,
    тому SentenceTransformer(MODEL_NAME) мовчки додав би mean pooling.
    Картка моделі каже брати ембеддинг першого токена:
        embeddings = output.last_hidden_state[:, 0, :]
    Тому явно збираємо Transformer + CLS-pooling.
    """
    transformer = models.Transformer(MODEL_NAME, max_seq_length=512)
    pooling = models.Pooling(
        transformer.get_word_embedding_dimension(), pooling_mode="cls"
    )
    return SentenceTransformer(modules=[transformer, pooling])


def encode(model: SentenceTransformer, texts, batch_size=64, show_progress_bar=False):
    """Нормалізовані ембеддинги float32 (одинична довжина)."""
    return model.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=show_progress_bar,
        normalize_embeddings=True,
        convert_to_numpy=True,
    ).astype("float32")
