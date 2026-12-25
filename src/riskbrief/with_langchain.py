"""The same search built with LangChain on the same Qdrant collection, to compare it with the plain code."""

from langchain_core.embeddings import Embeddings
from langchain_qdrant import QdrantVectorStore, RetrievalMode, SparseEmbeddings, SparseVector
from qdrant_client import models

from .data import Passage
from .search import DEPTH, NAME, Encoder, Index


class Dense(Embeddings):
    def __init__(self, encoder: Encoder) -> None:
        self.encoder = encoder

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self.encoder.passages(texts).tolist()

    def embed_query(self, text: str) -> list[float]:
        return self.encoder.question(text)[0]


class Sparse(SparseEmbeddings):
    def __init__(self, encoder: Encoder) -> None:
        self.encoder = encoder

    def embed_documents(self, texts: list[str]) -> list[SparseVector]:
        return [vector(s) for s in self.encoder.sparse.embed(texts)]

    def embed_query(self, text: str) -> SparseVector:
        return vector(self.encoder.question(text)[1])


def vector(sparse) -> SparseVector:
    return SparseVector(indices=list(sparse.indices), values=list(sparse.values))


class LangChainIndex(Index):
    """Everything as in the plain code, only the search goes through LangChain."""

    def __init__(self, index: Index) -> None:
        self.all, self.encoder = index.all, index.encoder
        self.store = QdrantVectorStore(
            client=index.client,
            collection_name=NAME,
            embedding=Dense(index.encoder),
            sparse_embedding=Sparse(index.encoder),
            retrieval_mode=RetrievalMode.HYBRID,
            vector_name="dense",
            sparse_vector_name="bm25",
            validate_embeddings=False,
        )

    def search(self, text: str, where: models.Filter, limit: int) -> list[Passage]:
        found = self.store.similarity_search_with_score(
            text, k=DEPTH, filter=where, search_params=models.SearchParams(exact=True)
        )
        found.sort(key=lambda pair: (-pair[1], pair[0].metadata["point"]))
        return [self.all[document.metadata["point"]] for document, _ in found[:limit]]
