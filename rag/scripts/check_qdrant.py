"""Confirm the vector backend is reachable: create and delete a throwaway collection.

Usage (from rag/):  python -m scripts.check_qdrant
"""
from __future__ import annotations

import sys

from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

from app.config import settings


def main() -> int:
    s = settings()
    client = QdrantClient(":memory:") if s.vector_backend == "memory" else QdrantClient(url=s.qdrant_url)
    name = "_readiness_check"
    try:
        if client.collection_exists(name):
            client.delete_collection(name)
        client.create_collection(name, vectors_config=VectorParams(size=4, distance=Distance.COSINE))
        client.upsert(name, points=[PointStruct(id=1, vector=[0.1, 0.2, 0.3, 0.4], payload={"page": 1})])
        n = client.count(name).count
        client.delete_collection(name)
    except Exception as e:  # noqa: BLE001
        print(f"FAIL ({s.vector_backend} @ {s.qdrant_url}): {type(e).__name__}: {e}")
        print("Is Qdrant running?  docker compose up -d   (or set VECTOR_BACKEND=memory)")
        return 1
    print(f"OK: backend={s.vector_backend} url={s.qdrant_url} create/upsert/count({n})/delete succeeded")
    return 0


if __name__ == "__main__":
    sys.exit(main())
