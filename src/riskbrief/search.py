"""The index in Qdrant: vectors and BM25 over the passages, filtered by company, year and section."""

import hashlib
import os
import time

import numpy as np
from fastembed import SparseTextEmbedding, TextEmbedding
from fastembed.common.model_description import ModelSource, PoolingType
from qdrant_client import QdrantClient, models

from .data import CACHE, SECTIONS, Passage, passages, years

DEPTH = 30  # candidates of each of the two searches
THREADS = 2
PREFIX = "Represent this sentence for searching relevant passages: "  # from the model card of bge
NAME = "reports"

TextEmbedding.add_custom_model(  # a small int8 model that runs on a laptop
    model="bge",
    pooling=PoolingType.CLS,
    normalization=True,
    sources=ModelSource(hf="Xenova/bge-small-en-v1.5"),
    dim=384,
    model_file="onnx/model_quantized.onnx",
)


def indexed(company: str) -> list[Passage]:
    """The whole latest report. Of the older ones only the risks and the discussion, to compare."""
    *older, latest = years(company)
    wanted = [(y, s) for y in older for s in ("1A", "7")] + [(latest, s) for s in SECTIONS]
    return [p for year, section in wanted for p in passages(company, year, section)]


class Encoder:
    """Texts to vectors. Vectors of passages are kept on disk, because they take minutes."""

    def __init__(self) -> None:
        folder = str(CACHE / "models")
        self.dense = TextEmbedding("bge", cache_dir=folder, threads=THREADS)
        self.sparse = SparseTextEmbedding("Qdrant/bm25", cache_dir=folder, avg_len=80)

    def passages(self, texts: list[str]) -> np.ndarray:
        each = sorted(set(texts), key=lambda t: (len(t), t))  # similar lengths together, less padding
        file = CACHE / "vectors" / f"bge-{hashlib.sha256(chr(0).join(each).encode()).hexdigest()[:16]}.npy"
        if not file.exists():
            file.parent.mkdir(parents=True, exist_ok=True)
            np.save(file, np.array(list(self.dense.embed(each, batch_size=32)), dtype=np.float32))
        place = {text: i for i, text in enumerate(each)}
        return np.load(file)[[place[t] for t in texts]]

    def question(self, text: str) -> tuple[list[float], models.SparseVector]:
        sparse = next(iter(self.sparse.query_embed(text)))
        return (
            next(iter(self.dense.embed([PREFIX + text]))).tolist(),
            models.SparseVector(indices=sparse.indices.tolist(), values=sparse.values.tolist()),
        )


def only(company: str, year: int | None = None, sections: tuple[str, ...] = ()) -> models.Filter:
    must = [models.FieldCondition(key="company", match=models.MatchValue(value=company))]
    if year:
        must.append(models.FieldCondition(key="year", match=models.MatchValue(value=year)))
    if sections:
        must.append(models.FieldCondition(key="section", match=models.MatchAny(any=list(sections))))
    return models.Filter(must=must)


class Index:
    def __init__(self, found: list[Passage], encoder: Encoder) -> None:
        self.all, self.encoder = found, encoder
        address = os.environ.get("QDRANT_URL")
        self.client = QdrantClient(address, timeout=120) if address else QdrantClient(":memory:")
        if self.client.collection_exists(NAME):
            self.client.delete_collection(NAME)
        self.client.create_collection(
            NAME,
            vectors_config={"dense": models.VectorParams(size=384, distance=models.Distance.COSINE)},
            sparse_vectors_config={"bm25": models.SparseVectorParams(modifier=models.Modifier.IDF)},
        )
        if address:  # the in-memory mode has no payload index
            for key, kind in (("company", "KEYWORD"), ("section", "KEYWORD"), ("year", "INTEGER")):
                self.client.create_payload_index(NAME, key, models.PayloadSchemaType[kind])
        texts = [f"{p.title}\n{p.text}" for p in found]
        dense, sparse = encoder.passages(texts), encoder.sparse.embed(texts)
        points = [
            models.PointStruct(
                id=i,
                vector={
                    "dense": vector.tolist(),
                    "bm25": models.SparseVector(indices=s.indices.tolist(), values=s.values.tolist()),
                },
                payload={
                    "company": p.company,
                    "year": p.year,
                    "section": p.section,
                    "page_content": p.text,
                    "metadata": {"point": i},
                },
            )
            for i, (p, vector, s) in enumerate(zip(found, dense, sparse, strict=True))
        ]
        for i in range(0, len(points), 512):
            self.client.upsert(NAME, points[i : i + 512], wait=True)
        while self.client.get_collection(NAME).status != models.CollectionStatus.GREEN:
            time.sleep(0.2)  # a server still rearranges the points

    def search(self, text: str, where: models.Filter, limit: int) -> list[Passage]:
        """Vector search and BM25, joined by the ranks of their results (Qdrant's RRF)."""
        dense, sparse = self.encoder.question(text)
        exact = models.SearchParams(exact=True)
        points = self.client.query_points(
            NAME,
            prefetch=[
                models.Prefetch(query=dense, using="dense", filter=where, limit=DEPTH, params=exact),
                models.Prefetch(query=sparse, using="bm25", filter=where, limit=DEPTH),
            ],
            query=models.FusionQuery(fusion=models.Fusion.RRF),
            limit=DEPTH,
            with_payload=False,
        ).points
        return [self.all[p.id] for p in sorted(points, key=lambda p: (-p.score, p.id))[:limit]]

    def several(self, texts: list[str], where: models.Filter, each: int) -> list[Passage]:
        """The best passages of several searches, without repetitions."""
        out: list[Passage] = []
        for text in texts:
            out += [p for p in self.search(text, where, DEPTH) if p not in out][:each]
        return out
