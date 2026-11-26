
import logfire
from sentence_transformers import SentenceTransformer

# Local embedding configuration
MODEL_NAME = "sentence-transformers/all-mpnet-base-v2"

EMBEDDING_DIM = 768
BATCH_SIZE = 32

_active_model = None


def _init():
    """Load the local embedding model once."""

    global _active_model

    if _active_model is None:
        logfire.info(f"Loading local embedding model: {MODEL_NAME}")

        _active_model = SentenceTransformer(MODEL_NAME)

        logfire.info(
            f"Local embedding model loaded successfully "
            f"({EMBEDDING_DIM}-dim)."
        )


def get_embeddings_dim() -> int:
    """Return the embedding dimension."""

    return EMBEDDING_DIM


def embed_batch(batch: list[str]) -> list[list[float]]:
    """Generate embeddings for document chunks."""

    if not batch:
        return []

    _init()

    embeddings = _active_model.encode(
        batch,
        batch_size=BATCH_SIZE,
        show_progress_bar=False
    )

    return embeddings.tolist()


def embed_query(text: str) -> list[float]:
    """Generate an embedding for a search query."""

    _init()

    embedding = _active_model.encode(
        [text],
        show_progress_bar=False
    )

    return embedding[0].tolist()


def embed_texts(texts: list[str]) -> list[list[float]]:
    """Generate embeddings for multiple texts in batches."""

    if not texts:
        return []

    all_embeddings = []

    for i in range(0, len(texts), BATCH_SIZE):
        batch = texts[i:i + BATCH_SIZE]

        with logfire.span(
            "embedding_batch",
            model=MODEL_NAME,
            start_index=i,
            size=len(batch)
        ):
            all_embeddings.extend(embed_batch(batch))

    return all_embeddings
