from ragbench.eval import QueryResult, ndcg_at_k, mrr_at_k, recall_at_k


def _qr(ranked, relevant):
    return QueryResult(qid="q", ranked_doc_ids=ranked, relevant_doc_ids=set(relevant))


def test_recall_perfect_recall():
    qr = _qr(["a", "b", "c"], ["a", "b"])
    assert recall_at_k(qr, 3) == 1.0


def test_mrr_finds_first_relevant():
    qr = _qr(["x", "y", "a"], ["a"])
    assert mrr_at_k(qr, 10) == 1 / 3


def test_ndcg_monotonic_in_position():
    high = _qr(["a", "x", "x"], ["a"])
    low = _qr(["x", "x", "a"], ["a"])
    assert ndcg_at_k(high, 3) > ndcg_at_k(low, 3)


def test_empty_qrels_returns_zero():
    qr = _qr(["a", "b"], [])
    assert ndcg_at_k(qr, 10) == 0.0
    assert recall_at_k(qr, 10) == 0.0
