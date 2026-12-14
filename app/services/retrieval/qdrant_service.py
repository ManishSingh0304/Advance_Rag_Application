import json
import os
import re
from pathlib import Path
import logfire
from qdrant_client import QdrantClient
from app.config import settings
from app.services.retrieval.embedding import embed_query


# Initialize Qdrant Client
client = QdrantClient(
    url=settings.QDRANT_URL,
    api_key=settings.QDRANT_API_KEY,
    timeout=5,
)

_LOCAL_DATA_DIR = Path(__file__).resolve().parents[3] / "processed_data" / "true"


def _search_local_processed(query: str, limit: int = 8) -> list[dict]:
    """Fallback keyword-overlap search over local processed_data/true/*.json when Qdrant is unreachable."""
    if not _LOCAL_DATA_DIR.exists():
        return []

    tokens = {t for t in re.findall(r"[a-z0-9_]+", query.lower()) if len(t) > 2}
    scored: list[dict] = []

    for json_file in _LOCAL_DATA_DIR.glob("*.json"):
        try:
            data = json.loads(json_file.read_text(encoding="utf-8"))
        except Exception:
            continue
        source = data.get("filename", json_file.name)
        for chunk in data.get("chunks", []):
            chunk_lower = chunk.lower()
            hits = sum(1 for tok in tokens if tok in chunk_lower)
            if hits > 0 or not tokens:
                score = hits / max(len(tokens), 1)
                scored.append({"content": chunk, "source": f"{source} (local)", "score": round(score, 4)})

    scored.sort(key=lambda item: item["score"], reverse=True)
    return scored[:limit]


def search_enterprise_knowledge(query: str, limit: int = 8):
    """
    Performs a high-precision search in the enterprise knowledge base.
    Falls back to local processed_data/true/ JSON chunks if Qdrant is unreachable.
    """
    try:
        query_vector = embed_query(query)

        response = client.query_points(
            collection_name=settings.QDRANT_COLLECTION,
            query=query_vector,
            limit=limit,
            with_payload=True,
        )

        results = []
        for res in response.points:
            results.append({
                "content": res.payload.get("text", ""),
                "source": res.payload.get("source", "Unknown"),
                "score": res.score,
            })

        return results
    except Exception as e:
        logfire.warning(f"⚠️ Qdrant Search Failed ({e}); falling back to local processed_data.")
        return _search_local_processed(query, limit=limit)
