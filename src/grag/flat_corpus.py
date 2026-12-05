"""
A fair flat-text baseline (experiment fixes, step 3).

The old flat controls could not see the facts the questions ask about: the
biomedical index holds node descriptions without their edges, and legal and
citation used a different retriever (Neo4j full-text) from biomedical
(dense). This module builds a flat baseline that has the same facts, the
same retriever in every domain and the same evidence budget as GraphRAG.

CORPUS: one fact sheet per node. The node's description and properties,
then every relationship it takes part in, written as a plain sentence
(`serialise.sentence`, the S3 wording), then one count sentence per relation
("... has 32 COMPOUND_RESEMBLES_COMPOUND relationships in the whole graph").
A hub's relation is capped at `MAX_PER_RELATION` sentences (neighbours in
name order); the count sentence still gives the total. Sheets are cut into
chunks of about `CHUNK_TOKENS` Qwen tokens, each starting with the node's
header line so a chunk is never anonymous.

WHICH NODES: legal and citation have 27.5M and 11.5M nodes, too many to
write out, so in every domain the corpus is POOLED: the union of the nodes
in the frozen GraphRAG evidence of all of the domain's manifest questions.
Every fact the graph evidence holds is therefore also in the corpus as
text, and each question's facts sit among the facts gathered for every
other question of the domain. A whole-graph corpus would hold more
distractors, so this choice, if anything, favours the flat baseline.

RETRIEVER: BM25 (k1 0.9, b 0.4) and one dense embedder (bge-large-en-v1.5,
with its documented query instruction), fused by reciprocal rank fusion
(k 60). The same in all three domains.

BUDGET: chunks are added in fused order until the next would take the
evidence past the domain's mean GraphRAG evidence length in Qwen tokens.
"""

from __future__ import annotations

import json
import re

from . import config, frozen, serialise
from .graph_backend import DISPLAY_EXPR, Neo4jBackend, reads_backwards
from .retrieval import Evidence, relation_code

MAX_PER_RELATION = 500
CHUNK_TOKENS = 200
DENSE_MODEL = "BAAI/bge-large-en-v1.5"
QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "
RRF_K = 60
DEPTH = 200          # how deep each ranking goes into the fusion


# --- the pool and the fact sheets -----------------------------------------

def pooled_nodes(domain: str) -> list[str]:
    """Every node in the domain's frozen GraphRAG evidence, first appearance first."""
    seen: dict[str, None] = {}
    for line in frozen.path_for(domain, "graph_rag").read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        for node in (row.get("structure") or {}).get("nodes", []):
            seen.setdefault(node["id"], None)
    return list(seen)


def _parts(labels: dict) -> dict:
    return {"labels": labels}


def _count_sentence(label: str, relation: str, n: int) -> str:
    return f"({label}) has {n} {relation} relationships in the whole graph."


def sheets_networkx(backend, nodes: list[str]) -> dict[str, list[str]]:
    """{node: [header, fact sentence, ...]} from the in-memory graph."""
    from .graph_io import _is_opaque

    graph = backend.graph

    def label(n: str) -> str:
        attrs = graph.nodes[n]
        return f"{attrs.get('node_type', '')}: {attrs.get('name', n)}"

    out = {}
    for node in nodes:
        if not graph.has_node(node):
            continue
        attrs = graph.nodes[node]
        # The same fields the dense index embeds (graph_io.text_for_embedding):
        # descriptive ones only, never identifiers such as InChI strings.
        features = {**{k: v for k, v in attrs.items() if k != "features"},
                    **(attrs.get("features") or {})}
        props = [f"{k}: {v}" for k, v in sorted(features.items())
                 if k not in ("name", "node_type") and not _is_opaque(k)
                 and v not in (None, "", [], {}) and not isinstance(v, dict)]
        header = f"({label(node)})" + (f" has {'; '.join(props)[:600]}" if props else "")
        by_relation: dict[str, list[str]] = {}
        for neighbour in graph.neighbors(node):
            for relation in backend.relations_between(node, neighbour):
                by_relation.setdefault(relation, []).append(neighbour)
        lines = [header]
        for relation in sorted(by_relation):
            neighbours = sorted(by_relation[relation],
                                key=lambda n: (str(graph.nodes[n].get("name", n)), str(n)))
            code = relation_code(relation)
            labels = {node: label(node)}
            for neighbour in neighbours[:MAX_PER_RELATION]:
                labels[neighbour] = label(neighbour)
                head, tail = node, neighbour
                if reads_backwards(relation, attrs.get("node_type", ""),
                                   graph.nodes[neighbour].get("node_type", "")):
                    head, tail = tail, head
                lines.append(serialise.sentence(_parts(labels), (head, code, tail)))
            lines.append(_count_sentence(label(node), code, len(neighbours)))
        out[node] = lines
    return out


def sheets_neo4j(backend: Neo4jBackend, nodes: list[str]) -> dict[str, list[str]]:
    """{node: [header, fact sentence, ...]} from Neo4j, outgoing relationships."""
    from .graph_backend import NODES_CYPHER, clean_display

    out = {}
    schema = backend.schema()
    with backend.driver.session(database=backend.database) as session:
        info = {r["id"]: r for r in session.run(NODES_CYPHER, ids=nodes)}
        for node in nodes:
            if node not in info:
                continue
            node_type = info[node]["label"] or ""
            name = clean_display(info[node]["name"], 200) or node
            label = f"{node_type}: {name}"
            props = {k: clean_display(v, 200) for k, v in (info[node]["props"] or {}).items()
                     if v not in (None, "", [], {})}
            header = f"({label})" + (
                " has " + ", ".join(f"{k}: {v}" for k, v in sorted(props.items()))
                if props else "")
            lines = [header]
            for start, relation, _ in schema:
                if start != node_type:
                    continue
                rows = list(session.run(
                    f"MATCH (a)-[:`{relation}`]->(n) WHERE elementId(a) = $id "
                    f"WITH n ORDER BY elementId(n) LIMIT $cap "
                    f"RETURN elementId(n) AS id, head(labels(n)) AS label, "
                    f"{DISPLAY_EXPR} AS name", id=node, cap=MAX_PER_RELATION))
                total = session.run(
                    f"MATCH (a) WHERE elementId(a) = $id "
                    f"RETURN COUNT {{ (a)-[:`{relation}`]->() }} AS n", id=node).single()["n"]
                if not total:
                    continue
                labels = {node: label}
                for row in sorted(rows, key=lambda r: (clean_display(r["name"]) or "", r["id"])):
                    labels[row["id"]] = f"{row['label'] or ''}: {clean_display(row['name']) or row['id']}"
                    lines.append(serialise.sentence(_parts(labels), (node, relation, row["id"])))
                lines.append(_count_sentence(label, relation, total))
            out[node] = lines
    return out


def chunk(lines: list[str], count_tokens, size: int = CHUNK_TOKENS) -> list[str]:
    """Cut a sheet into chunks of about `size` tokens, each led by the header."""
    header, facts = lines[0], lines[1:]
    budget = max(20, size - count_tokens(header))
    chunks, current, used = [], [], 0
    for fact in facts:
        cost = count_tokens(fact) + 1
        if current and used + cost > budget:
            chunks.append("\n".join([header] + current))
            current, used = [], 0
        current.append(fact)
        used += cost
    if current or not chunks:
        chunks.append("\n".join([header] + current))
    return chunks


def build_corpus(domain: str, backend, count_tokens) -> list[dict]:
    nodes = pooled_nodes(domain)
    sheets = (sheets_neo4j(backend, nodes) if isinstance(backend, Neo4jBackend)
              else sheets_networkx(backend, nodes))
    corpus = []
    for node in nodes:
        if node not in sheets:
            continue
        for i, text in enumerate(chunk(sheets[node], count_tokens)):
            corpus.append({"id": f"{node}#{i}", "node": node, "text": text})
    return corpus


# --- the retriever -----------------------------------------------------------

_TOKEN_RE = re.compile(r"(?u)\b\w+\b")


class BM25:
    """Okapi BM25 over a fixed corpus (Lucene's idf), scored with sparse matrices."""

    def __init__(self, texts: list[str], k1: float = 0.9, b: float = 0.4):
        import numpy as np
        from sklearn.feature_extraction.text import CountVectorizer

        self.vectorizer = CountVectorizer(token_pattern=_TOKEN_RE.pattern, lowercase=True)
        tf = self.vectorizer.fit_transform(texts).tocsc().astype(np.float64)
        n = tf.shape[0]
        lengths = np.asarray(tf.sum(axis=1)).ravel()
        df = np.diff(tf.indptr)
        self.idf = np.log(1 + (n - df + 0.5) / (df + 0.5))
        tf = tf.tocsr()
        rows = np.repeat(np.arange(n), np.diff(tf.indptr))
        norm = k1 * (1 - b + b * lengths[rows] / lengths.mean())
        tf.data = tf.data * (k1 + 1) / (tf.data + norm)
        self.weights = tf.tocsc()

    def rank(self, query: str, depth: int = DEPTH) -> list[int]:
        import numpy as np

        terms = self.vectorizer.transform([query]).indices
        if len(terms) == 0:
            return []
        scores = np.asarray(self.weights[:, terms] @ self.idf[terms]).ravel()
        top = np.argsort(-scores, kind="stable")[:depth]
        return [int(i) for i in top if scores[i] > 0]


def rrf(rankings: list[list[int]], k: int = RRF_K) -> list[int]:
    score: dict[int, float] = {}
    for ranking in rankings:
        for rank, doc in enumerate(ranking):
            score[doc] = score.get(doc, 0.0) + 1.0 / (k + rank + 1)
    return sorted(score, key=lambda d: (-score[d], d))


class FairFlat:
    """BM25 + dense, fused, filled to a token budget."""
    name = "flat_fair"

    def __init__(self, corpus: list[dict], budget_tokens: int, count_tokens,
                 device: str | None = None):
        import numpy as np
        from sentence_transformers import SentenceTransformer

        self.corpus = corpus
        self.budget = int(budget_tokens)
        self.count_tokens = count_tokens
        texts = [c["text"] for c in corpus]
        self.bm25 = BM25(texts)
        self.encoder = SentenceTransformer(DENSE_MODEL, device=device)
        self.vectors = self.encoder.encode(texts, batch_size=64, normalize_embeddings=True,
                                           show_progress_bar=True, convert_to_numpy=True)
        self.vectors = self.vectors.astype(np.float32)

    def dense_rank(self, query: str, depth: int = DEPTH) -> list[int]:
        import numpy as np

        q = self.encoder.encode([QUERY_INSTRUCTION + query], normalize_embeddings=True,
                                convert_to_numpy=True)[0].astype(np.float32)
        scores = self.vectors @ q
        return [int(i) for i in np.argsort(-scores, kind="stable")[:depth]]

    def retrieve(self, question: str) -> Evidence:
        fused = rrf([self.bm25.rank(question), self.dense_rank(question)])
        chosen, used = [], 0
        for index in fused:
            cost = self.count_tokens(self.corpus[index]["text"])
            if chosen and used + cost > self.budget:
                break
            chosen.append(index)
            used += cost
        blocks = [f"[{i}] {self.corpus[c]['text']}" for i, c in enumerate(chosen, 1)]
        return Evidence(text="\n\n".join(blocks), condition=self.name,
                        seed_count=len(chosen), node_count=len({self.corpus[c]["node"] for c in chosen}),
                        details={"chunks": [self.corpus[c]["id"] for c in chosen],
                                 "tokens": used, "budget": self.budget})


def mean_graph_tokens(domain: str, count_tokens) -> float:
    rows = [json.loads(line) for line in
            frozen.path_for(domain, "graph_rag").read_text(encoding="utf-8").splitlines()]
    return sum(count_tokens(r["text"]) for r in rows) / max(1, len(rows))
