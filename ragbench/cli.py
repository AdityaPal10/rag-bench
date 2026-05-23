from __future__ import annotations

import json
from pathlib import Path

import typer
from rich.console import Console
from rich.table import Table

from .eval import QueryResult, aggregate
from .ingest import ingest_corpus
from .rerank import CrossEncoderReranker
from .retrievers import BM25Retriever, DenseRetriever, HybridRetriever
from .store.pgvector import PgVectorStore, StoreConfig

app = typer.Typer(add_completion=False, no_args_is_help=True)
data_app = typer.Typer(no_args_is_help=True)
app.add_typer(data_app, name="data")

console = Console()


@data_app.command("pull")
def data_pull(dataset: str = typer.Option("fiqa")):
    """Download a public RAG eval dataset into data/<name>/."""
    from datasets import load_dataset

    out = Path("data") / dataset
    out.mkdir(parents=True, exist_ok=True)
    if dataset == "fiqa":
        load_dataset("BeIR/fiqa", "corpus")["corpus"].to_json(out / "corpus.jsonl")
        load_dataset("BeIR/fiqa", "queries")["queries"].to_json(out / "queries.jsonl")
        load_dataset("BeIR/fiqa-qrels", "test")["test"].to_json(out / "qrels.jsonl")
    elif dataset == "msmarco":
        load_dataset("BeIR/msmarco", "corpus")["corpus"].to_json(out / "corpus.jsonl")
        load_dataset("BeIR/msmarco", "queries")["queries"].to_json(out / "queries.jsonl")
        load_dataset("BeIR/msmarco-qrels", "dev")["dev"].to_json(out / "qrels.jsonl")
    else:
        raise typer.BadParameter(f"unknown dataset {dataset}")
    console.print(f"[green]pulled {dataset} to {out}[/]")


@app.command()
def ingest(
    dataset: str = typer.Option("fiqa"),
    chunker: str = typer.Option("semantic", help="fixed | sliding | semantic"),
    max_tokens: int = typer.Option(512),
    overlap: int = typer.Option(64),
):
    """Chunk + embed + load into pgvector."""
    from chunkers import build_chunker

    ck = build_chunker(chunker, max_tokens=max_tokens, overlap=overlap)
    store = PgVectorStore(StoreConfig())
    store.reset()

    corpus_path = Path("data") / dataset / "corpus.jsonl"
    docs = _read_jsonl(corpus_path, fields=("_id", "text"))
    n = ingest_corpus(store, docs, chunker=ck)
    console.print(f"[green]ingested {n} chunks into pgvector[/]")
    store.close()


@app.command()
def eval(
    dataset: str = typer.Option("fiqa"),
    report: Path = typer.Option(Path("results/last.json")),
    rerank: bool = typer.Option(True),
    k: int = typer.Option(10),
):
    """Run BM25 / dense / hybrid / hybrid+rerank against the ingested corpus."""
    store = PgVectorStore(StoreConfig())
    bm = BM25Retriever(store)
    dn = DenseRetriever(store)
    hy = HybridRetriever(bm25=bm, dense=dn)
    rr = CrossEncoderReranker() if rerank else None

    queries = _read_jsonl(Path("data") / dataset / "queries.jsonl", fields=("_id", "text"))
    qrels = _read_qrels(Path("data") / dataset / "qrels.jsonl")

    results = {"dataset": dataset, "k": k, "modes": {}}
    for mode in ("bm25", "dense", "hybrid", "hybrid+rerank"):
        per_query: list[QueryResult] = []
        for qid, qtext in queries:
            if qid not in qrels:
                continue
            if mode == "bm25":
                hits = bm.search(qtext, k=k)
            elif mode == "dense":
                hits = dn.search(qtext, k=k)
            elif mode == "hybrid":
                hits = hy.search(qtext, k=k, candidates=50)
            else:
                base = hy.search(qtext, k=50, candidates=50)
                if rr is None:
                    hits = base[:k]
                else:
                    hits = rr.rerank(qtext, base, top_k=k)
            per_query.append(
                QueryResult(
                    qid=qid,
                    ranked_doc_ids=[h.doc_id for h in hits],
                    relevant_doc_ids=qrels[qid],
                )
            )
        results["modes"][mode] = aggregate(per_query, k=k)

    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(json.dumps(results, indent=2))
    _print_report(results)
    store.close()


def _print_report(results: dict) -> None:
    t = Table(title=f"{results['dataset']} — top-{results['k']}")
    t.add_column("mode"); t.add_column("nDCG@k"); t.add_column("Recall@k"); t.add_column("MRR@k")
    for mode, m in results["modes"].items():
        t.add_row(mode, f"{m['ndcg@k']:.3f}", f"{m['recall@k']:.3f}", f"{m['mrr@k']:.3f}")
    console.print(t)


def _read_jsonl(path: Path, fields: tuple[str, ...]) -> list[tuple]:
    out = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            obj = json.loads(line)
            out.append(tuple(obj[f] for f in fields))
    return out


def _read_qrels(path: Path) -> dict[str, set[str]]:
    out: dict[str, set[str]] = {}
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            obj = json.loads(line)
            qid, did, score = obj["query-id"], obj["corpus-id"], int(obj.get("score", 1))
            if score > 0:
                out.setdefault(qid, set()).add(did)
    return out


if __name__ == "__main__":
    app()
