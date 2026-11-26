
from qdrant_client import QdrantClient

from app.config import settings
from app.services.retrieval.embeddings import embed_query


if not settings.QDRANT_URL:
    raise RuntimeError("QDRANT_CLUSTER_ENDPOINT is missing from .env")

if not settings.QDRANT_API_KEY:
    raise RuntimeError("QDRANT_API_KEY is missing from .env")


qdrant_client = QdrantClient(
    url=settings.QDRANT_URL,
    api_key=settings.QDRANT_API_KEY,
)


def search_enterprise_knowledge(
    query: str,
    limit: int = 15
) -> list[dict]:

    query_vector = embed_query(query)

    results = qdrant_client.query_points(
        collection_name=settings.QDRANT_COLLECTION_NAME,
        query=query_vector,
        limit=limit,
        with_payload=True,
    )

    documents = []

    for point in results.points:
        payload = point.payload or {}

        # Ingestion saves text under "text".
        content = payload.get("text") or payload.get("content")

        if not content:
            continue

        documents.append({
            "content": content,
            "source": payload.get("source", "unknown"),
            "source_type": payload.get("source_type", "unknown"),
            "score": point.score,
        })

    return documents
