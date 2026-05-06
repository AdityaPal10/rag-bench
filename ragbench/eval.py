"""Standard IR metrics, expressed in numpy.

Why roll these by hand instead of pulling pytrec_eval? Mostly because pytrec_eval
is a C dependency and the install story on Windows is unfriendly. These five are
short enough to verify by eye.
"""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass
class QueryResult:
    qid: str
    ranked_doc_ids: list[str]      # in retrieval order
    relevant_doc_ids: set[str]     # ground truth


def recall_at_k(qr: QueryResult, k: int) -> float:
    if not qr.relevant_doc_ids:
        return 0.0
    hits = sum(1 for d in qr.ranked_doc_ids[:k] if d in qr.relevant_doc_ids)
    return hits / len(qr.relevant_doc_ids)


def mrr_at_k(qr: QueryResult, k: int) -> float:
    for i, d in enumerate(qr.ranked_doc_ids[:k]):
        if d in qr.relevant_doc_ids:
            return 1.0 / (i + 1)
    return 0.0


def ndcg_at_k(qr: QueryResult, k: int) -> float:
    """Binary relevance nDCG. Replace the gain function if your labels are graded."""
    dcg = 0.0
    for i, d in enumerate(qr.ranked_doc_ids[:k]):
        if d in qr.relevant_doc_ids:
            dcg += 1.0 / math.log2(i + 2)
    ideal_hits = min(k, len(qr.relevant_doc_ids))
    idcg = sum(1.0 / math.log2(i + 2) for i in range(ideal_hits))
    return dcg / idcg if idcg > 0 else 0.0


def aggregate(qrs: list[QueryResult], k: int = 10) -> dict[str, float]:
    if not qrs:
        return {"recall@k": 0.0, "mrr@k": 0.0, "ndcg@k": 0.0, "n": 0}
    n = len(qrs)
    return {
        "n": n,
        "recall@k": sum(recall_at_k(q, k) for q in qrs) / n,
        "mrr@k": sum(mrr_at_k(q, k) for q in qrs) / n,
        "ndcg@k": sum(ndcg_at_k(q, k) for q in qrs) / n,
    }
