from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .rag import HybridRetriever


class RetrievalEvaluator:
    def __init__(self, retriever: HybridRetriever) -> None:
        self.retriever = retriever

    @staticmethod
    def _ndcg(retrieved: list[str], relevant: set[str], k: int) -> float:
        dcg = sum((1 / __import__("math").log2(index + 2)) for index, doc_no in enumerate(retrieved[:k]) if doc_no in relevant)
        ideal = sum(1 / __import__("math").log2(index + 2) for index in range(min(k, len(relevant))))
        return dcg / ideal if ideal else 0.0

    def evaluate(self, cases: list[dict[str, Any]], k: int = 5) -> dict[str, Any]:
        scores: list[dict[str, Any]] = []
        for case in cases:
            expected = set(case["expected_doc_nos"])
            retrieved = [doc["doc_no"] for doc in self.retriever.search(case["query"], k)["documents"]]
            hits = [index for index, doc_no in enumerate(retrieved, start=1) if doc_no in expected]
            scores.append({"id": case["id"], "query": case["query"], "expected": sorted(expected), "retrieved": retrieved, "recall_at_k": len(set(retrieved) & expected) / len(expected), "mrr": 1 / hits[0] if hits else 0.0, "ndcg_at_k": self._ndcg(retrieved, expected, k)})
        total = len(scores) or 1
        return {"k": k, "case_count": len(scores), "metrics": {"recall_at_k": sum(item["recall_at_k"] for item in scores) / total, "mrr": sum(item["mrr"] for item in scores) / total, "ndcg_at_k": sum(item["ndcg_at_k"] for item in scores) / total}, "cases": scores}

    def evaluate_default(self, k: int = 5) -> dict[str, Any]:
        path = Path(__file__).parent / "eval_data" / "retrieval_cases.json"
        return self.evaluate(json.loads(path.read_text(encoding="utf-8")), k)
