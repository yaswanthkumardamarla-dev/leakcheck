"""What a defense costs: search quality on SciFact (BEIR), with the defense applied to the stored side.

Documents are embedded, defended, and searched by clean query embeddings using cosine similarity,
the way a vector database would hold them. Quality is nDCG@10: 1.0 when the relevant documents
rank first.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch


@dataclass
class Benchmark:
    doc_ids: list[str]
    doc_texts: list[str]
    query_ids: list[str]
    query_texts: list[str]
    qrels: dict[str, dict[str, int]]  # query id -> {doc id: relevance}


def load_scifact(max_docs: int | None = None) -> Benchmark:
    """SciFact's test queries over its corpus. max_docs keeps a smaller corpus (relevant docs first) for quick runs."""
    from datasets import load_dataset

    corpus = load_dataset("BeIR/scifact", "corpus", split="corpus")
    queries = load_dataset("BeIR/scifact", "queries", split="queries")
    qrels: dict[str, dict[str, int]] = {}
    for row in load_dataset("BeIR/scifact-qrels", split="test"):
        qrels.setdefault(str(row["query-id"]), {})[str(row["corpus-id"])] = int(row["score"])

    docs = [(str(d["_id"]), f"{d['title']} {d['text']}".strip()) for d in corpus]
    if max_docs is not None:
        relevant = {doc for rel in qrels.values() for doc in rel}
        docs = sorted(docs, key=lambda d: d[0] not in relevant)[:max_docs]
        kept = {d for d, _ in docs}
        qrels = {q: {d: s for d, s in rel.items() if d in kept} for q, rel in qrels.items()}
        qrels = {q: rel for q, rel in qrels.items() if rel}

    query_text = {str(q["_id"]): q["text"] for q in queries}
    query_ids = [q for q in qrels if q in query_text]
    return Benchmark(
        doc_ids=[d for d, _ in docs],
        doc_texts=[t for _, t in docs],
        query_ids=query_ids,
        query_texts=[query_text[q] for q in query_ids],
        qrels=qrels,
    )


def ndcg_at_10(query_emb: torch.Tensor, doc_emb: torch.Tensor, bench: Benchmark) -> float:
    q = torch.nn.functional.normalize(query_emb.float(), dim=1)
    d = torch.nn.functional.normalize(doc_emb.float(), dim=1)
    top = (q @ d.T).topk(min(10, len(d)), dim=1).indices.cpu().tolist()

    total = 0.0
    for qid, ranked in zip(bench.query_ids, top):
        rel = bench.qrels[qid]
        dcg = sum(rel.get(bench.doc_ids[i], 0) / math.log2(rank + 2) for rank, i in enumerate(ranked))
        ideal = sum(r / math.log2(rank + 2) for rank, r in enumerate(sorted(rel.values(), reverse=True)[:10]))
        total += dcg / ideal
    return total / len(bench.query_ids)
