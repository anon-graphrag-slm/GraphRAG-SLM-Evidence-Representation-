"""
The retrieval conditions being compared, behind one interface.

Every condition is a `Retriever` with the same `.retrieve(question) ->
Evidence` signature. That uniformity is the point: the SLM layer
(`slm.py`) takes a retriever and a question and knows nothing else, so
adding a condition never means touching the generation code, and no
condition can accidentally get a different generation path than the others
- which would silently confound the comparison.

THE CONDITIONS
--------------
  `NoRetrieval`   - closed-book. The SLM answers from parameters alone.
                    The floor: any retrieval condition that fails to beat
                    this is not contributing.
  `VectorRAG`     - dense retrieval over node text (ChromaDB). Topology is
                    never consulted. The standard RAG control.
  `GraphRAG`      - bounded BFS traversal from seed nodes, evidence
                    linearised as relationship triples. Seeds come from the
                    same dense retriever, so the *only* difference from
                    VectorRAG is the traversal and the triple format. That
                    is what isolates the contribution of graph structure.
  `HybridRAG`     - both node text and traversed triples.
  `Node2VecRAG`   - the seeds plus the nodes nearest to them in node2vec
                    space, as flat node text. Selection by graph structure,
                    presentation without it.
  `SemanticStructuralRAG`
                  - candidates ranked by a blend of text similarity to the
                    question and node2vec similarity to the seeds, as flat
                    node text.

The two node2vec conditions exist only where node2vec vectors have been
trained, which is biomedical: the other two graphs are too large to walk in
memory.

Keeping seed-finding identical between VectorRAG and GraphRAG is a
deliberate experimental-design choice. The original notebook used keyword
`CONTAINS` matching for graph seeds and would have used embeddings for
vector search; any difference measured that way would partly be a
difference between two retrievers, not between flat and structured
evidence.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from typing import Protocol

from . import config


@dataclass
class Evidence:
    """What a retriever hands to the SLM."""
    text: str
    condition: str
    seed_count: int = 0
    node_count: int = 0
    edge_count: int = 0
    truncated: bool = False
    details: dict = field(default_factory=dict)

    @property
    def is_empty(self) -> bool:
        return not self.text.strip()

    def render(self, max_chars: int = 1200) -> str:
        head = (f"[{self.condition}] seeds={self.seed_count} "
                f"nodes={self.node_count} edges={self.edge_count}"
                f"{' (truncated)' if self.truncated else ''}")
        body = self.text if len(self.text) <= max_chars else (
            self.text[:max_chars] + f"\n... [{len(self.text) - max_chars} more chars]")
        return f"{head}\n{body}"


class Retriever(Protocol):
    name: str

    def retrieve(self, question: str) -> Evidence: ...


# --- Relevance of a relation to the question --------------------------------

_RELATION_VECTORS: dict[str, object] = {}


def relation_text(relation: str) -> str:
    """'Anatomy-downregulates-Gene' / 'CITED_BY' -> plain lowercase words."""
    return " ".join(str(relation).replace("-", " ").replace("_", " ").lower().split())


class RelationScorer:
    """
    How much each relation has to do with a question: the cosine similarity
    between the question and the relation's name read as words ("compound
    treats disease"), with the same small embedder the dense index uses.

    A backend asks through `.get(relation, default)` while it expands a node,
    so only the relations actually met are embedded, once each per process.
    """

    def __init__(self, question: str):
        from . import vector_store

        self._embed = vector_store.embed
        self.question = self._embed([question])[0]

    def get(self, relation: str, default: float = 0.0) -> float:
        key = relation_text(relation)
        if not key:
            return default
        if key not in _RELATION_VECTORS:
            _RELATION_VECTORS[key] = self._embed([key])[0]
        return float(_RELATION_VECTORS[key] @ self.question)


# --- Linearisation ---------------------------------------------------------

def linearize_triples(subgraph, max_edges: int = 60,
                      relation_scores=None, max_counts: int = 8,
                      max_near: int = 6) -> str:
    """
    Render a subgraph as lines of evidence.

    Three kinds of line, in this order:

      `(Type: node) has key: value, ...`            properties of a seed node
                                                    or of one next to it
      `(Type: seed) relationship counts: REL n, ...` how many neighbours the
                                                    seed has by each relation
                                                    in the whole graph
      `(Type: head) --[RELATION]--> (Type: tail)`   one relationship

    Names are used rather than IDs: `DB00201` means nothing to a language
    model, `Caffeine` means a great deal.

    Edges are sorted so that, when `max_edges` truncates, what survives is
    what was asked about: facts about a node that links two seeds first,
    then facts about a seed, and within each the relations most relevant to
    the question (`relation_scores`) first.
    """
    return render_parts(linearize_parts(subgraph, max_edges=max_edges,
                                        relation_scores=relation_scores,
                                        max_counts=max_counts, max_near=max_near))


def relation_code(relation: str) -> str:
    """How a relation is written in the evidence: `Compound-treats-Disease` -> `COMPOUND_TREATS_DISEASE`."""
    return str(relation).replace(" ", "_").replace("-", "_").upper()


def linearize_parts(subgraph, max_edges: int = 60, relation_scores=None,
                    max_counts: int = 8, max_near: int = 6) -> dict:
    """
    The pieces `linearize_triples` joins, kept apart so the same evidence can
    be written in other forms (`serialise.py`) with nothing else changed:

      labels          {node id: "Type: name"} for every node of the subgraph
      property_lines  "(Type: node) has key: value, ..." lines
      count_lines     "(Type: seed) relationship counts: ..." lines
      edges           the relationships shown, in order: [head, RELATION, tail]
                      (ids and the relation code), at most `max_edges`
      summary_lines   the "via ... reaches" tallies
      fallback        the node lines used when there is nothing else
    """
    names = subgraph.name_by_id
    types = subgraph.type_by_id
    hops = {n.node_id: n.hop for n in subgraph.nodes}
    bridges = getattr(subgraph, "bridges", set())
    score = relation_scores.get if relation_scores is not None else (lambda r, d=0.0: 0.0)

    def label(node_id: str) -> str:
        name = names.get(node_id, node_id)
        node_type = types.get(node_id)
        return f"{node_type}: {name}" if node_type else name

    code = relation_code

    edges = sorted(
        subgraph.edges,
        key=lambda e: (not (e.source in bridges or e.target in bridges),
                       min(hops.get(e.source, 99), hops.get(e.target, 99)),
                       -score(e.relation, 0.0)),
    )

    property_lines = []
    # Seed node properties come FIRST, before any triple.
    #
    # A large share of GRBench questions ask for a property, not a
    # relationship: "what is the start date of court X" is answered by
    # court.start_date, and no triple can express it. Without this the
    # pipeline could retrieve exactly the right node and still hand the model
    # evidence that does not contain the answer - which looks like a
    # reasoning failure in the results and is actually a linearisation gap.
    #
    # The nodes one step from a seed follow, a few of them: the judges of the
    # cluster an opinion belongs to are a property of the cluster.
    near = 0
    for node in sorted(subgraph.nodes, key=lambda n: n.hop):
        if node.hop > 2 or not node.properties:
            continue
        if node.hop >= 1:
            near += 1
            if near > max_near:
                break
        facts = ", ".join(f"{k}: {v}" for k, v in sorted(node.properties.items()))
        property_lines.append(f"({label(node.node_id)}) has {facts}")

    # Then the totals. The triples below are a sample of at most `max_edges`
    # relationships, so "how many compounds resemble Prazepam" cannot be
    # answered by counting them: the graph has 32 and the sample shows three.
    count_lines = []
    for seed in subgraph.seeds:
        counts = (getattr(subgraph, "counts", None) or {}).get(seed)
        if not counts:
            continue
        ranked = sorted(counts, key=lambda r: (-score(r, 0.0), -counts[r], r))
        shown = ", ".join(f"{code(r)} {counts[r]}" for r in ranked[:max_counts])
        count_lines.append(f"({label(seed)}) relationship counts: {shown}")

    # Last, the tallies along chains of relations ("which ... has the most
    # ..."). After the triples, because most questions do not need them.
    summary_lines = []
    for summary in getattr(subgraph, "summaries", []):
        chain = " > ".join(code(r) for r in summary.relations)
        ranked = ", ".join(f"{name} ({count})" for _, name, count in summary.top)
        summary_lines.append(
            f"({label(summary.seed)}) via {chain}: reaches {summary.total} "
            f"{summary.reached_type} nodes; linked to the most "
            f"{summary.through_type} nodes: {ranked}")

    return {
        "labels": {n.node_id: label(n.node_id) for n in subgraph.nodes},
        "property_lines": property_lines,
        "count_lines": count_lines,
        "edges": [[e.source, code(e.relation), e.target] for e in edges[:max_edges]],
        "summary_lines": summary_lines,
        # An isolated seed with no edges inside the budget. Hetionet has
        # 1,874 such nodes, so this is a real case, not a theoretical one.
        # Emit the node text so the condition still has *something* to work
        # with rather than an empty prompt.
        "fallback": [f"({label(n.node_id)})" for n in subgraph.nodes],
    }


def edge_line(parts: dict, edge) -> str:
    """One relationship in the original arrow notation."""
    head, relation, tail = edge
    labels = parts["labels"]
    return f"({labels.get(head, head)}) --[{relation}]--> ({labels.get(tail, tail)})"


def render_parts(parts: dict, edge_lines: list[str] | None = None) -> str:
    """
    The evidence text: properties, counts, relationships, tallies.
    `edge_lines` replaces the relationship block (`serialise.py`); by default
    it is the arrow notation the GraphRAG condition has always used.
    """
    if edge_lines is None:
        edge_lines = [edge_line(parts, e) for e in parts["edges"]]
    lines = (parts["property_lines"] + parts["count_lines"] + list(edge_lines)
             + parts["summary_lines"])
    if not lines:
        lines = parts["fallback"]
    return "\n".join(lines)


def format_hits(hits, max_chars_each: int = 600) -> str:
    """Render dense-retrieval hits as labelled passages."""
    blocks = []
    for i, hit in enumerate(hits, 1):
        body = hit.document[:max_chars_each]
        blocks.append(f"[{i}] {body}")
    return "\n\n".join(blocks)


# --- Conditions ------------------------------------------------------------

class NoRetrieval:
    """Closed-book control."""
    name = "no_retrieval"

    def retrieve(self, question: str) -> Evidence:
        return Evidence(text="", condition=self.name)


class VectorRAG:
    """Dense retrieval over node text. No topology."""
    name = "vector_rag"

    def __init__(self, domain: str | None = None, top_k: int = 8):
        self.domain = domain or config.ACTIVE_DOMAIN
        self.top_k = top_k

    def retrieve(self, question: str) -> Evidence:
        from . import vector_store

        # hybrid_search, not search: dense-only retrieval cannot reliably
        # find an entity the question names explicitly. See
        # vector_store.lexical_lookup for the failure this fixes.
        hits = vector_store.hybrid_search(question, domain=self.domain,
                                          top_k=self.top_k)
        return Evidence(
            text=format_hits(hits),
            condition=self.name,
            seed_count=len(hits),
            node_count=len(hits),
            details={"hits": [h.render() for h in hits]},
        )


class GraphRAG:
    """
    Find the entities the question names, expand from them with a bounded
    traversal, linearise as triples.

    Three things steer the traversal toward the question, each of which can
    be switched off to measure what it adds (`scripts/retrieval_recall.py`):

      `relevance`  relations whose name is close to the question are expanded
                   first and take more of the budget;
      `bridges`    nodes linked to two or more seeds are taken before
                   anything else;
      `counts`     each seed's number of neighbours per relation is stated;
      `summaries`  where chains of the most relevant relations lead, tallied
                   over the whole graph (`PathSummary`). Needs `relevance`.
      `planner`    the exact query for a recognised question shape, stated
                   first (`query_plan.py`). Off by default, so earlier results
                   stay reproducible; needs the in-memory graph.

    The traversal itself is unchanged: breadth-first, at most `max_hops`
    hops and `budget` nodes. Three hops, not two: on legal the court of a
    quoted opinion is opinion -> cluster -> docket -> court. On the dense
    biomedical graph the budget is spent long before the third hop, so the
    extra hop changes nothing there.
    """
    name = "graph_rag"

    def __init__(self, backend=None, domain: str | None = None,
                 top_k_seeds: int = 3, max_seeds: int = 4, max_hops: int = 3,
                 budget: int = 30, max_edges: int = 60, relevance: bool = True,
                 bridges: bool = True, counts: bool = True,
                 summaries: bool = True, planner: bool = False):
        self.domain = domain or config.ACTIVE_DOMAIN
        self._backend = backend
        self.planner = planner
        self._planner = None
        self.top_k_seeds = top_k_seeds
        self.max_seeds = max_seeds
        self.max_hops = max_hops
        self.budget = budget
        self.max_edges = max_edges
        self.relevance = relevance
        self.bridges = bridges
        self.counts = counts
        self.summaries = summaries
        self.keep_structure = False

    def settings(self) -> dict:
        """The traversal settings, as recorded beside frozen evidence."""
        return {"seed_linking": "vector_store.seed_search (exact names, else dense top_k)"
                if self._has_vector_index() else "Neo4j full-text (exact names, else index rank)",
                "top_k_seeds": self.top_k_seeds, "max_seeds": self.max_seeds,
                "max_hops": self.max_hops, "budget_nodes": self.budget,
                "max_edges": self.max_edges, "relevance": self.relevance,
                "bridges": self.bridges, "counts": self.counts,
                "summaries": self.summaries, "planner": self.planner}

    @property
    def backend(self):
        if self._backend is None:
            from . import graph_backend
            self._backend = graph_backend.get_backend(domain=self.domain)
        return self._backend

    def find_seeds(self, question: str):
        """
        Seed node ids, in whatever form THIS backend expects.

        Always returns identifiers the backend's `traverse()` accepts -
        elementIds for Neo4j, graph node ids for networkx - so the caller
        never has to know which is in play.

        Route depends on the domain, because the domains differ in scale:

          biomedical  has a Chroma index, so seeds come from
                      `vector_store.seed_search`: the nodes the question
                      names, or the nearest by dense similarity when it
                      names none. On the Neo4j backend those hits are then
                      resolved to elementIds by name.
          legal /     far too large to embed - 27.5M and 11.5M nodes - so
          citation    seeds come from Neo4j full-text indexes, with the same
                      named-entities-first rule (`Neo4jBackend.search_text`).

        The asymmetry is between domains, never between conditions: within a
        domain every condition seeds identically, which is what keeps the
        comparison valid.
        """
        from .graph_backend import Neo4jBackend

        on_neo4j = isinstance(self.backend, Neo4jBackend)

        if self._has_vector_index():
            from . import vector_store
            hits = vector_store.seed_search(question, domain=self.domain,
                                            top_k=self.top_k_seeds,
                                            max_exact=self.max_seeds)
            if on_neo4j:
                # Chroma knows GRBench node ids; Neo4j does not store them.
                return self.backend.resolve_hits(hits)
            return [h.node_id for h in hits]

        if on_neo4j:
            return self.backend.search_text(question, top_k=self.top_k_seeds,
                                            max_exact=self.max_seeds)
        return []

    def _has_vector_index(self) -> bool:
        """True if a Chroma collection exists for this domain."""
        try:
            from . import vector_store
            return vector_store.get_collection(self.domain,
                                               create=False).count() > 0
        except Exception:  # noqa: BLE001
            return False

    def _plan(self, question: str):
        if not self.planner:
            return None
        if self._planner is None:
            from .query_plan import QueryPlanner
            self._planner = QueryPlanner(self.backend)
        return self._planner.plan(question)

    def retrieve(self, question: str) -> Evidence:
        plan = self._plan(question)
        plan_lines = plan.lines if plan else []
        seed_ids = self.find_seeds(question)
        if not seed_ids:
            return Evidence(text="\n".join(plan_lines), condition=self.name)

        scores = RelationScorer(question) if self.relevance else None
        subgraph = self.backend.traverse(
            seed_ids,
            max_hops=self.max_hops,
            budget=self.budget,
            relation_scores=scores,
            bridges=self.bridges,
            summaries=self.summaries,
        )
        if not self.counts:
            subgraph.counts = {}
        parts = linearize_parts(subgraph, max_edges=self.max_edges,
                                relation_scores=scores)
        details = {"seeds": list(seed_ids),
                   "bridges": len(subgraph.bridges),
                   "plan": plan.shape if plan else None}
        if self.keep_structure:
            # Everything `frozen.py` stores, so the evidence can be written
            # again in another form without retrieving it again.
            details["structure"] = {
                "plan_lines": list(plan_lines),
                "parts": parts,
                "nodes": [{"id": n.node_id, "type": n.node_type, "name": n.name,
                           "hop": n.hop, "properties": n.properties}
                          for n in subgraph.nodes],
                "edges_all": [[e.source, relation_code(e.relation), e.target]
                              for e in subgraph.edges],
                "bridges": sorted(map(str, subgraph.bridges)),
            }
        return Evidence(
            text="\n".join(plan_lines + [render_parts(parts)]),
            condition=self.name,
            seed_count=len(seed_ids),
            node_count=len(subgraph.nodes),
            edge_count=len(subgraph.edges),
            truncated=subgraph.truncated,
            details=details,
        )


class HybridRAG:
    """Node text AND traversed triples, clearly separated in the prompt."""
    name = "hybrid_rag"

    def __init__(self, domain: str | None = None, **kwargs):
        self.domain = domain or config.ACTIVE_DOMAIN
        self.vector = VectorRAG(domain=self.domain,
                                top_k=kwargs.pop("top_k", 5))
        # Passages first. The other order was tried on the biomedical
        # development questions and was worse (0.52 against 0.63).
        self.graph_first = kwargs.pop("graph_first", False)
        self.graph = GraphRAG(domain=self.domain, **kwargs)

    def retrieve(self, question: str) -> Evidence:
        vector_ev = self.vector.retrieve(question)
        graph_ev = self.graph.retrieve(question)
        passages = f"== Passages ==\n{vector_ev.text or '(none)'}"
        facts = f"== Graph facts ==\n{graph_ev.text or '(none)'}"
        text = (f"{facts}\n\n{passages}" if self.graph_first
                else f"{passages}\n\n{facts}")
        return Evidence(
            text=text,
            condition=self.name,
            seed_count=graph_ev.seed_count,
            node_count=vector_ev.node_count + graph_ev.node_count,
            edge_count=graph_ev.edge_count,
            truncated=graph_ev.truncated,
            details={"vector": vector_ev.details, "graph": graph_ev.details},
        )


class TextRAG:
    """
    Flat node-text retrieval for domains too large to embed.

    The VectorRAG stand-in for legal (27.5M nodes) and citation (11.5M).
    Embedding those is days of compute and tens of GB of vectors, so the
    flat-retrieval control uses Neo4j's full-text indexes over node text
    instead.

    THIS IS LEXICAL, NOT DENSE, and that must be stated wherever its numbers
    appear. Against biomedical's VectorRAG it is a different retriever, so
    the flat-vs-graph gap is only strictly comparable *within* a domain. What
    it does hold constant is the thing being tested: it returns node text
    without any relationships, exactly as VectorRAG does, so the contrast
    with GraphRAG still isolates the contribution of graph structure.
    """
    name = "text_rag"

    def __init__(self, backend, domain: str | None = None, top_k: int = 8):
        self.backend = backend
        self.domain = domain or config.ACTIVE_DOMAIN
        self.top_k = top_k

    def retrieve(self, question: str) -> Evidence:
        rows = self.backend.search_passages(question, top_k=self.top_k)
        if not rows:
            return Evidence(text="", condition=self.name)
        # A node's own properties are part of its text (as they are in the
        # documents VectorRAG embeds); its relationships are not.
        blocks = []
        for i, r in enumerate(rows, 1):
            facts = "; ".join(f"{k}: {v}" for k, v in
                              sorted((r.get("properties") or {}).items()))
            blocks.append(f"[{i}] {r['node_type']}: {r['name']}"
                          + (f" ({facts})" if facts else ""))
        return Evidence(
            text="\n\n".join(blocks),
            condition=self.name,
            seed_count=len(rows),
            node_count=len(rows),
            details={"hits": blocks},
        )


class Node2VecRAG:
    """
    Structural retrieval: the seeds, then their nearest neighbours in
    node2vec space, with the relationships among the chosen nodes.

    Seeds are found exactly as in GraphRAG, the node budget is the same, and
    the evidence is written the same way. What differs is how the node set
    grows from the seeds: not by walking edges, but by similarity of position
    in the graph. So against GraphRAG this condition isolates the SELECTION
    rule.

    (The first version handed over the chosen nodes' text with no
    relationships at all. It scored below the closed-book model: a list of
    names of structurally similar nodes gives a model nothing to read.)
    """
    name = "node2vec_rag"

    def __init__(self, backend=None, domain: str | None = None, budget: int = 30,
                 top_k_seeds: int = 3, max_seeds: int = 4, max_edges: int = 60,
                 vectors=None):
        self.domain = domain or config.ACTIVE_DOMAIN
        self._backend = backend
        self.budget = budget
        self.top_k_seeds = top_k_seeds
        self.max_seeds = max_seeds
        self.max_edges = max_edges
        self._vectors = vectors

    @property
    def backend(self):
        if self._backend is None:
            from . import graph_backend
            self._backend = graph_backend.get_backend("networkx", domain=self.domain)
        return self._backend

    @property
    def vectors(self):
        if self._vectors is None:
            from . import node2vec
            self._vectors = node2vec.load(self.domain)
        return self._vectors

    def seeds(self, question: str):
        from . import vector_store

        return vector_store.seed_search(question, domain=self.domain,
                                        top_k=self.top_k_seeds,
                                        max_exact=self.max_seeds)

    def structural_neighbours(self, seed_ids, top_n: int) -> dict[str, float]:
        """{node id: highest node2vec similarity to any seed}, seeds excluded."""
        scores: dict[str, float] = {}
        for seed in seed_ids:
            if seed not in self.vectors:
                continue
            for other, score in self.vectors.most_similar(seed, topn=top_n):
                if other not in seed_ids:
                    scores[other] = max(scores.get(other, -1.0), float(score))
        return scores

    def select(self, question: str, seeds) -> list[str]:
        """The non-seed nodes to show, best first."""
        scores = self.structural_neighbours([h.node_id for h in seeds], self.budget)
        return sorted(scores, key=scores.get, reverse=True)

    def retrieve(self, question: str) -> Evidence:
        seeds = self.seeds(question)
        seed_ids = [h.node_id for h in seeds]
        chosen = self.select(question, seeds)[:max(0, self.budget - len(seed_ids))]
        subgraph = self.backend.induced(chosen, seed_ids)
        scores = RelationScorer(question)
        return Evidence(
            text=linearize_triples(subgraph, max_edges=self.max_edges,
                                   relation_scores=scores),
            condition=self.name,
            seed_count=len(seed_ids),
            node_count=len(subgraph.nodes),
            edge_count=len(subgraph.edges),
            details={"seeds": seed_ids},
        )


class SemanticStructuralRAG(Node2VecRAG):
    """
    Hybrid selection: text similarity to the question blended with node2vec
    similarity to the seeds.

    The candidate pool is the dense hits for the question plus the structural
    neighbours of the seeds. Each candidate gets
    `alpha * semantic + (1 - alpha) * structural`, both scaled to [0, 1]
    within the pool so neither dominates by having a wider raw range. The
    pool is bounded, not an all-node search. The best `budget` nodes are
    shown with the relationships among them, as in `Node2VecRAG`.
    """
    name = "semantic_structural_rag"

    def __init__(self, *args, pool: int = 60, alpha: float = 0.5, **kwargs):
        super().__init__(*args, **kwargs)
        self.pool = pool
        self.alpha = alpha

    def select(self, question: str, seeds) -> list[str]:
        from . import vector_store

        seed_ids = [h.node_id for h in seeds]
        structural = self.structural_neighbours(seed_ids, self.pool)
        dense = vector_store.search(question, domain=self.domain, top_k=self.pool)
        candidates = [n for n in dict.fromkeys(
            [h.node_id for h in dense] + list(structural)) if n not in seed_ids]
        if not candidates:
            return []
        semantic = vector_store.similarity(question, candidates, domain=self.domain)

        def scaled(values: dict[str, float]) -> dict[str, float]:
            low, high = min(values.values()), max(values.values())
            span = (high - low) or 1.0
            return {k: (v - low) / span for k, v in values.items()}

        semantic = scaled({n: semantic.get(n, 0.0) for n in candidates})
        structural = scaled({n: structural.get(n, 0.0) for n in candidates})
        blended = {n: self.alpha * semantic[n] + (1 - self.alpha) * structural[n]
                   for n in candidates}
        return sorted(blended, key=blended.get, reverse=True)


class CachedRetriever:
    """
    Remembers a retriever's evidence per question, and how long it took.

    The reasoning conditions (`reasoning.py`) all start from the GraphRAG
    evidence for a question. Retrieving it once and reusing it guarantees
    they reason over byte-identical evidence, and on legal and citation it
    saves a Neo4j query of several seconds per condition per question.
    """

    def __init__(self, retriever):
        self.retriever = retriever
        self.name = retriever.name
        self._cache: dict[str, tuple[Evidence, float]] = {}
        self._locks: dict[str, threading.Lock] = {}
        self._guard = threading.Lock()

    def retrieve_timed(self, question: str) -> tuple[Evidence, float]:
        """(evidence, seconds the original retrieval took)."""
        import time

        # One lock per question: several conditions asking for the same
        # question at once wait for a single retrieval, while different
        # questions do not wait for each other.
        with self._guard:
            lock = self._locks.setdefault(question, threading.Lock())
        with lock:
            if question not in self._cache:
                start = time.time()
                evidence = self.retriever.retrieve(question)
                self._cache[question] = (evidence, time.time() - start)
        return self._cache[question]

    def retrieve(self, question: str) -> Evidence:
        return self.retrieve_timed(question)[0]


def all_retrievers(domain: str | None = None, backend=None,
                   planner: bool = False) -> dict[str, Retriever]:
    """
    Every condition available for a domain, sharing one backend.

    The flat-retrieval control differs by domain out of necessity:

      biomedical -> `vector_rag`, dense retrieval over a Chroma index.
      legal / citation -> `text_rag`, Neo4j full-text over node text,
          because embedding 27.5M / 11.5M nodes is not feasible here.

    Both are flat: node text, no relationships. The graph conditions are
    identical across domains.

    The GraphRAG retriever is cached, so `graph_rag`, `hybrid_rag` and the
    reasoning conditions built on it all read one retrieval per question.
    """
    domain = domain or config.ACTIVE_DOMAIN

    graph = GraphRAG(backend=backend, domain=domain, planner=planner)
    resolved = graph.backend           # force resolution once, then reuse
    graph = CachedRetriever(graph)

    from .graph_backend import Neo4jBackend
    on_neo4j = isinstance(resolved, Neo4jBackend)

    retrievers: dict[str, Retriever] = {NoRetrieval.name: NoRetrieval()}

    if on_neo4j and domain != "biomedical":
        retrievers[TextRAG.name] = TextRAG(resolved, domain=domain)
    else:
        retrievers[VectorRAG.name] = VectorRAG(domain=domain)

    # The node2vec conditions need trained vectors, the dense index and the
    # graph in memory.
    from . import node2vec
    if (node2vec.model_path(domain).exists() and VectorRAG.name in retrievers
            and not on_neo4j):
        structural = Node2VecRAG(backend=resolved, domain=domain)
        retrievers[Node2VecRAG.name] = structural
        retrievers[SemanticStructuralRAG.name] = SemanticStructuralRAG(
            backend=resolved, domain=domain, vectors=structural.vectors)

    retrievers[GraphRAG.name] = graph

    hybrid = HybridRAG(domain=domain)
    hybrid.graph = graph               # the same cached retrieval
    if on_neo4j and domain != "biomedical":
        # HybridRAG's vector half has no index for these domains; give it
        # the same flat retriever the standalone condition uses.
        hybrid.vector = TextRAG(resolved, domain=domain, top_k=5)
    retrievers[HybridRAG.name] = hybrid

    return retrievers
