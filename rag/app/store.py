"""Vector-store interface with two backends (Qdrant, in-memory).

Provenance is enforced at write time: a unit missing document, page or unit id is
rejected and logged, never written (fail closed). The full unit travels in the payload,
so a hit can always show and cite its real artefact.
"""
from __future__ import annotations

import json
import logging
import uuid
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .config import Settings, settings
from .schemas import Unit

log = logging.getLogger("store")


@dataclass
class Hit:
    unit: Unit
    score: float


@dataclass
class Rejection:
    unit_id: str | None
    reason: str


def check_provenance(u: Unit) -> str | None:
    missing = u.provenance.missing_fields()
    if missing:
        return "missing provenance: " + ", ".join(missing)
    if not u.search_text.strip():
        return "empty search_text"
    return None


def _point_id(unit_id: str) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_URL, unit_id))


class VectorStore:
    def reset(self, dim: int) -> None: ...
    def upsert(self, units: list[Unit], vectors: list[list[float]]) -> list[Rejection]: ...
    def search(self, vector: list[float], k: int, unit_type: str | None = None) -> list[Hit]: ...
    def count(self) -> int: ...
    def get(self, unit_id: str) -> Unit | None: ...
    def all_units(self) -> list[Unit]: ...

    @staticmethod
    def _filter_valid(units, vectors):
        ok_u, ok_v, rejected = [], [], []
        for u, v in zip(units, vectors):
            reason = check_provenance(u)
            if reason:
                rejected.append(Rejection(u.provenance.unit_id, reason))
                log.warning("REJECTED at write: %s (%s)", u.provenance.unit_id, reason)
            else:
                ok_u.append(u)
                ok_v.append(v)
        return ok_u, ok_v, rejected


class QdrantStore(VectorStore):
    def __init__(self, s: Settings):
        from qdrant_client import QdrantClient
        self.client = QdrantClient(url=s.qdrant_url, timeout=60)
        self.name = s.qdrant_collection

    def reset(self, dim: int) -> None:
        from qdrant_client.models import Distance, PayloadSchemaType, VectorParams
        if self.client.collection_exists(self.name):
            self.client.delete_collection(self.name)
        self.client.create_collection(self.name, vectors_config=VectorParams(size=dim, distance=Distance.COSINE))
        for field in ("type", "document_id", "unit_id"):
            self.client.create_payload_index(self.name, field, PayloadSchemaType.KEYWORD)
        self.client.create_payload_index(self.name, "page", PayloadSchemaType.INTEGER)

    def upsert(self, units, vectors):
        from qdrant_client.models import PointStruct
        units, vectors, rejected = self._filter_valid(units, vectors)
        points = [PointStruct(
            id=_point_id(u.id), vector=v,
            payload={"type": u.type, "document_id": u.provenance.document_id, "page": u.provenance.page,
                     "unit_id": u.id, "unit": u.model_dump(mode="json")}) for u, v in zip(units, vectors)]
        for i in range(0, len(points), 128):
            self.client.upsert(self.name, points=points[i:i + 128], wait=True)
        return rejected

    def search(self, vector, k, unit_type=None):
        from qdrant_client.models import FieldCondition, Filter, MatchValue
        flt = Filter(must=[FieldCondition(key="type", match=MatchValue(value=unit_type))]) if unit_type else None
        res = self.client.query_points(self.name, query=vector, limit=k, query_filter=flt, with_payload=True)
        return [Hit(Unit.model_validate(p.payload["unit"]), float(p.score)) for p in res.points]

    def count(self):
        if not self.client.collection_exists(self.name):
            return 0
        return self.client.count(self.name).count

    def get(self, unit_id):
        pts = self.client.retrieve(self.name, ids=[_point_id(unit_id)], with_payload=True)
        return Unit.model_validate(pts[0].payload["unit"]) if pts else None

    def all_units(self):
        out, offset = [], None
        while True:
            pts, offset = self.client.scroll(self.name, limit=256, offset=offset, with_payload=True)
            out += [Unit.model_validate(p.payload["unit"]) for p in pts]
            if offset is None:
                return out


class MemoryStore(VectorStore):
    """Numpy cosine search, persisted to a JSON file so it survives restarts."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self.units: list[Unit] = []
        self.vecs = np.zeros((0, 0), dtype=np.float32)
        if self.path.exists():
            d = json.loads(self.path.read_text(encoding="utf-8"))
            self.units = [Unit.model_validate(u) for u in d["units"]]
            self.vecs = np.asarray(d["vectors"], dtype=np.float32)

    def _save(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps({"units": [u.model_dump(mode="json") for u in self.units],
                                         "vectors": self.vecs.tolist()}))

    def reset(self, dim):
        self.units, self.vecs = [], np.zeros((0, dim), dtype=np.float32)
        self._save()

    def upsert(self, units, vectors):
        units, vectors, rejected = self._filter_valid(units, vectors)
        index = {u.id: i for i, u in enumerate(self.units)}
        vecs = list(self.vecs)
        for u, v in zip(units, vectors):
            v = np.asarray(v, dtype=np.float32)
            v = v / (np.linalg.norm(v) or 1.0)
            if u.id in index:
                self.units[index[u.id]], vecs[index[u.id]] = u, v
            else:
                index[u.id] = len(self.units)
                self.units.append(u)
                vecs.append(v)
        self.vecs = np.vstack(vecs) if vecs else self.vecs
        self._save()
        return rejected

    def search(self, vector, k, unit_type=None):
        if not self.units:
            return []
        q = np.asarray(vector, dtype=np.float32)
        q = q / (np.linalg.norm(q) or 1.0)
        scores = self.vecs @ q
        order = np.argsort(-scores)
        hits = []
        for i in order:
            if unit_type and self.units[i].type != unit_type:
                continue
            hits.append(Hit(self.units[i], float(scores[i])))
            if len(hits) == k:
                break
        return hits

    def count(self):
        return len(self.units)

    def get(self, unit_id):
        return next((u for u in self.units if u.id == unit_id), None)

    def all_units(self):
        return list(self.units)


_store: VectorStore | None = None


def get_store() -> VectorStore:
    global _store
    if _store is None:
        s = settings()
        _store = QdrantStore(s) if s.vector_backend == "qdrant" else MemoryStore(s.data_dir / "index" / "memory_index.json")
    return _store
