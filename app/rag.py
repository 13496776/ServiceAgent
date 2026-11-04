from __future__ import annotations

import hashlib
import math
import os
import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .database import Database


def _normalise(vector: list[float]) -> list[float]:
    length = math.sqrt(sum(value * value for value in vector)) or 1.0
    return [value / length for value in vector]


def _cosine(left: list[float], right: list[float]) -> float:
    return sum(a * b for a, b in zip(left, right))


class EmbeddingProvider:
    """SentenceTransformers embeddings with a deterministic local fallback."""

    def __init__(self) -> None:
        self.model_name = os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-zh-v1.5")
        self._model: Any | None = None
        self.backend = "hash-fallback"

    def _load(self) -> None:
        if self._model is not None:
            return
        if os.getenv("RAG_USE_LOCAL_MODELS", "0").lower() not in {"1", "true", "yes"}:
            self._model = False
            return
        try:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.model_name)
            self.backend = "sentence-transformers"
        except Exception:
            self._model = False

    @staticmethod
    def _hash_embedding(text: str, dimensions: int = 96) -> list[float]:
        vector = [0.0] * dimensions
        tokens = re.findall(r"[\u4e00-\u9fff]|[A-Za-z0-9_-]+", text.lower())
        for token in tokens:
            digest = hashlib.sha256(token.encode("utf-8")).digest()
            index = int.from_bytes(digest[:4], "big") % dimensions
            vector[index] += 1 if digest[4] % 2 else -1
        return _normalise(vector)

    def embed(self, texts: list[str]) -> list[list[float]]:
        self._load()
        if self._model:
            return [list(vector) for vector in self._model.encode(texts, normalize_embeddings=True)]
        return [self._hash_embedding(text) for text in texts]


class VectorStore:
    """Persistent Chroma store, with an in-memory vector fallback for local tests."""

    def __init__(self, embeddings: EmbeddingProvider) -> None:
        self.embeddings = embeddings
        self.backend = "memory-vector"
        self._documents: dict[str, dict[str, Any]] = {}
        self._vectors: dict[str, list[float]] = {}
        self._collection: Any | None = None
        try:
            import chromadb

            persist_dir = Path(os.getenv("CHROMA_PERSIST_DIR", "data/chroma"))
            persist_dir.mkdir(parents=True, exist_ok=True)
            client = chromadb.PersistentClient(path=str(persist_dir))
            self._collection = client.get_or_create_collection(name="customer_service_knowledge", metadata={"hnsw:space": "cosine"})
            self.backend = "chroma"
        except Exception:
            pass

    @staticmethod
    def _text(document: dict[str, Any]) -> str:
        return f"{document['title']}\n{document['category']}\n{document['keywords']}\n{document['content']}"

    def sync(self, documents: list[dict[str, Any]]) -> None:
        if not documents:
            return
        ids = [document["doc_no"] for document in documents]
        texts = [self._text(document) for document in documents]
        vectors = self.embeddings.embed(texts)
        if self._collection is not None:
            self._collection.upsert(
                ids=ids,
                documents=texts,
                embeddings=vectors,
                metadatas=[{"doc_no": doc["doc_no"], "title": doc["title"], "category": doc["category"], "content": doc["content"]} for doc in documents],
            )
        for document, vector in zip(documents, vectors):
            self._documents[document["doc_no"]] = document
            self._vectors[document["doc_no"]] = vector

    def search(self, query: str, limit: int) -> list[dict[str, Any]]:
        query_vector = self.embeddings.embed([query])[0]
        if self._collection is not None:
            result = self._collection.query(query_embeddings=[query_vector], n_results=limit, include=["metadatas", "distances"])
            rows = []
            for metadata, distance in zip(result.get("metadatas", [[]])[0], result.get("distances", [[]])[0]):
                rows.append({"doc_no": metadata["doc_no"], "title": metadata["title"], "category": metadata["category"], "content": metadata["content"], "vector_score": 1 - float(distance)})
            return rows
        ranked = sorted(((doc_no, _cosine(query_vector, vector)) for doc_no, vector in self._vectors.items()), key=lambda item: item[1], reverse=True)
        return [{"doc_no": doc_no, "title": self._documents[doc_no]["title"], "category": self._documents[doc_no]["category"], "content": self._documents[doc_no]["content"], "vector_score": score} for doc_no, score in ranked[:limit]]


class Reranker:
    """CrossEncoder reranker with lexical-overlap fallback."""

    def __init__(self) -> None:
        self.model_name = os.getenv("RERANKER_MODEL", "BAAI/bge-reranker-base")
        self._model: Any | None = None
        self.backend = "lexical-fallback"

    def _load(self) -> None:
        if self._model is not None:
            return
        if os.getenv("RAG_USE_LOCAL_MODELS", "0").lower() not in {"1", "true", "yes"}:
            self._model = False
            return
        try:
            from sentence_transformers import CrossEncoder

            self._model = CrossEncoder(self.model_name)
            self.backend = "cross-encoder"
        except Exception:
            self._model = False

    def rank(self, query: str, documents: list[dict[str, Any]], limit: int) -> list[dict[str, Any]]:
        self._load()
        if self._model and documents:
            scores = self._model.predict([(query, f"{doc['title']} {doc['content']}") for doc in documents])
            for document, score in zip(documents, scores):
                document["rerank_score"] = float(score)
        else:
            tokens = set(re.findall(r"[\u4e00-\u9fff]|[A-Za-z0-9_-]+", query.lower()))
            for document in documents:
                text_tokens = set(re.findall(r"[\u4e00-\u9fff]|[A-Za-z0-9_-]+", f"{document['title']} {document['content']}".lower()))
                document["rerank_score"] = len(tokens & text_tokens) + document.get("rrf_score", 0.0)
        return sorted(documents, key=lambda item: item["rerank_score"], reverse=True)[:limit]


@dataclass
class HybridRetriever:
    database: Database
    rrf_k: int = 60

    def __post_init__(self) -> None:
        self.embeddings = EmbeddingProvider()
        self.vector_store = VectorStore(self.embeddings)
        self.reranker = Reranker()
        self.sync_documents()

    @property
    def backends(self) -> dict[str, str]:
        return {"vector_store": self.vector_store.backend, "embedding": self.embeddings.backend, "reranker": self.reranker.backend}

    def sync_documents(self) -> None:
        self.vector_store.sync(self.database.active_knowledge_documents())

    @staticmethod
    def rewrite(query: str) -> list[str]:
        """Produce deterministic query variants; can be replaced by an LLM rewriter."""
        normalized = re.sub(r"[？?！!，,。.]", " ", query).strip()
        variants = [query]
        synonyms = {"售后": "退款 退货", "物流": "快递 运输", "技术问题": "故障 工单"}
        for source, target in synonyms.items():
            if source in normalized:
                variants.append(normalized.replace(source, target))
        return list(dict.fromkeys(item for item in variants if item))

    def search(self, query: str, limit: int = 5) -> dict[str, Any]:
        self.sync_documents()
        variants = self.rewrite(query)
        recall_limit = max(limit * 3, 10)
        with ThreadPoolExecutor(max_workers=2) as executor:
            keyword_future = executor.submit(lambda: [doc for variant in variants for doc in self.database.search_knowledge(variant, recall_limit)])
            vector_future = executor.submit(lambda: [doc for variant in variants for doc in self.vector_store.search(variant, recall_limit)])
            keyword_rows, vector_rows = keyword_future.result(), vector_future.result()

        fused: dict[str, dict[str, Any]] = {}
        for source, rows in (("keyword", keyword_rows), ("vector", vector_rows)):
            seen: set[str] = set()
            for rank, row in enumerate(rows, start=1):
                doc_no = row["doc_no"]
                if doc_no in seen:
                    continue
                seen.add(doc_no)
                item = fused.setdefault(doc_no, {**row, "sources": [], "rrf_score": 0.0})
                item["sources"].append(source)
                item["rrf_score"] += 1 / (self.rrf_k + rank)
        reranked = self.reranker.rank(query, list(fused.values()), limit)
        return {"query": query, "rewritten_queries": variants, "documents": reranked, "retrieval": {"keyword_candidates": len(keyword_rows), "vector_candidates": len(vector_rows), "fusion": "RRF", "backends": self.backends}}
