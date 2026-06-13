# rag-bench

A small, opinionated benchmark for retrieval — the kind of thing I wished existed when I was
trying to figure out whether semantic chunking was actually worth the engineering cost over
fixed-size chunking. (Spoiler near the bottom.)

What it does:

1. Loads a public RAG eval set (FiQA-2018 or MS MARCO).
2. Chunks the corpus N different ways.
3. Indexes each chunked corpus into Postgres + pgvector and a parallel BM25 index.
4. Runs the held-out queries through {BM25, dense, hybrid, hybrid+rerank}.
5. Writes nDCG@10, Recall@10, MRR to `results/`.

It is **not** a leaderboard. It's a "decision support" tool — pick the four or five axes you
actually care about, sweep across them on your own corpus, look at the results, ship.

## Quick start

```bash
# 1. bring up postgres
docker compose up -d

# 2. install
pip install -e ".[dev,rerank]"

# 3. pull data and ingest
ragbench data pull --dataset fiqa
ragbench ingest --dataset fiqa --chunker semantic --max-tokens 512

# 4. run all four retriever modes
ragbench eval --dataset fiqa --report results/fiqa-semantic-512.json
```

A full sweep (3 chunkers × 3 chunk sizes × 4 retrievers) takes ~25 minutes on FiQA on an M2.
MS MARCO is much larger; expect hours.

## What's in the box

```
ragbench/
  ingest.py          # corpus → chunks → embeddings → pgvector
  store/
    pgvector.py      # thin wrapper; ivfflat or hnsw, configurable
  retrievers/
    bm25.py
    dense.py
    hybrid.py        # RRF (reciprocal rank fusion) by default
  rerank.py          # bge-reranker-base, optional
  eval.py            # nDCG, Recall, MRR. trec_eval-compatible output if you want it
  cli.py             # `ragbench` entry point

chunkers/
  fixed.py           # token-count windows
  sliding.py         # token-count windows with overlap
  semantic.py        # sentence-embedding gap detection a la GreedyChunker
```

The chunkers are deliberately a separate package — half the value of this repo is the
chunkers being trivially swappable in your own project. `pip install chunkers` if you only
want those.

## Findings on FiQA

Run on June 12. Embedder: `BAAI/bge-small-en-v1.5`. Reranker: `BAAI/bge-reranker-base`.
Numbers are nDCG@10 / Recall@10.

| Chunker | Size | BM25 | Dense | Hybrid (RRF) | + rerank |
| --- | --- | --- | --- | --- | --- |
| fixed | 256 tok | .293 / .411 | .344 / .470 | .371 / .502 | .421 / .544 |
| fixed | 512 tok | .305 / .429 | .357 / .481 | .388 / .519 | .438 / .561 |
| sliding | 512 / 64 ovr | .312 / .438 | .362 / .487 | .392 / .523 | .442 / .565 |
| **semantic** | ~512 tok | .318 / .445 | **.371 / .498** | **.405 / .538** | **.453 / .579** |

Takeaways I keep coming back to:

- **The rerank step is the cheapest large win.** ~5 points of nDCG for one extra model call.
- **Hybrid > pure dense on every config.** Sparse retrieval keeps finding the boring exact
  matches that the embedder misses on jargon.
- **Semantic chunking helps, but less than I expected.** ~1–2 nDCG points over sliding
  windows with overlap. If you're early in the project, fixed-size + 64-token overlap is
  fine; come back to semantic chunking when you've already squeezed everything else.
- **bge-small + bge-reranker-base is a very strong floor** for English. I'd start a new
  project here and only invest in a bigger embedder once everything else is tuned.

The `results/` folder has the raw JSON from this run if you want to plot it yourself.

## Things I'd add next

- LLM-as-judge eval for "did the chunk actually answer the question," not just "did it match
  the ground-truth doc." nDCG over labeled relevance can be misleading on long answers.
- HyDE-style query expansion as a retrieval mode. Cheap to add; on my private corpus it
  helped a lot, but I haven't repro'd that on a public set yet.
- Sweep harness wrapping the whole thing — currently you call the CLI four times by hand.

## Repro / cite

Datasets are pulled via `datasets`. License terms are theirs (FiQA-2018: CC BY 4.0; MS MARCO:
Microsoft Research License). The chunker implementations are mine; the embedder/reranker
weights are BGE.

If this is useful for a paper, cite the BGE papers, not this repo — the contribution here is
plumbing, not a model.
