"""
Bounded subgraph traversal, over two interchangeable backends.

This implements formula 2 from the methodology - G_x^B = T_BFS(G, S_x, h, B):
expand outward from seed nodes S_x, at most `h` hops, capped at a budget of
`B` nodes.

TWO BACKENDS, ONE INTERFACE
---------------------------
`NetworkXBackend` holds the graph in memory and traverses it in Python.
`Neo4jBackend` issues Cypher against a live server. Both return the same
`Subgraph`, so the retrieval and prompting layers above never learn which
one is in use, and the experiment can be run either way.

Use networkx for biomedical (47K nodes, ~10s to load, ~1.5 GB) when you want
traversal without a running server. Use Neo4j for legal (27.5M nodes /
113.6M relationships) and dblp (11.5M / 109.7M), which cannot be held in RAM
- both are already imported into the Neo4j Desktop DBMS and query in
milliseconds.

WHY NO APOC, EVEN THOUGH APOC IS INSTALLED
------------------------------------------
The Desktop DBMS does have APOC (and Graph Data Science). The Cypher here
still avoids it, for two reasons that outlast this machine: the queries stay
runnable against any instance, including the plugin-less apt install; and
`apoc.path.subgraphAll` gives no control over WHICH neighbours are kept when
the budget binds, which is precisely what `per_relation` below exists to
control. GDS is worth using for node2vec at legal scale - that is a separate
question from traversal.

SEEDS ARE elementIds
--------------------
`traverse()` takes Neo4j elementIds, not GRBench node ids. `neo4j-admin
import` uses the CSV `:ID` column as the node's identity and does not store
it as a property unless the column was named, and these CSVs did not name
it. Use `resolve_hits()` (vector hits -> elementIds, for biomedical) or
`search_text()` (text -> elementIds, for legal and dblp) to obtain them.
"""

from __future__ import annotations

import re
from collections import deque
from dataclasses import dataclass, field
from typing import Iterable, Protocol, Sequence

from . import config


@dataclass
class SubgraphNode:
    node_id: str
    node_type: str
    name: str
    hop: int = 0          # distance from the nearest seed; 0 means it is one
    # Scalar properties, minus the huge text fields. Carried because many
    # GRBench questions ask for a PROPERTY, not a relationship - "what is the
    # start date of court X" is answered by court.start_date, which no triple
    # can express. Without these the right node could be retrieved and the
    # answer still be absent from the evidence.
    properties: dict = field(default_factory=dict)


@dataclass
class SubgraphEdge:
    # `source` and `target` follow the way the relation READS: the head of
    # `Anatomy-expresses-Gene` is the anatomy, whichever endpoint the
    # traversal happened to reach first. See `reads_backwards`.
    source: str
    target: str
    relation: str


@dataclass
class Subgraph:
    nodes: list[SubgraphNode] = field(default_factory=list)
    edges: list[SubgraphEdge] = field(default_factory=list)
    seeds: list[str] = field(default_factory=list)
    truncated: bool = False   # True if the budget stopped the expansion
    # seed id -> {relation: how many neighbours the seed has by it, in the
    # WHOLE graph}. The traversal shows a few neighbours per relation; a
    # question asking "how many" needs the total, which no sample can give.
    counts: dict[str, dict[str, int]] = field(default_factory=dict)
    # Nodes linked to two or more seeds. They are what a question naming two
    # entities is usually about, so their facts are listed first.
    bridges: set[str] = field(default_factory=set)
    # Aggregates over chains of relations, for "which ... has the most ..."
    summaries: list[PathSummary] = field(default_factory=list)

    def __len__(self) -> int:
        return len(self.nodes)

    @property
    def name_by_id(self) -> dict[str, str]:
        return {n.node_id: n.name for n in self.nodes}

    @property
    def type_by_id(self) -> dict[str, str]:
        return {n.node_id: n.node_type for n in self.nodes}


@dataclass
class PathSummary:
    """
    What a chain of relations leads to from a seed, counted over the WHOLE
    graph: "from the symptom Paresis, through the diseases that present it
    and the genes those diseases downregulate, 143 cellular components are
    reached; `neuron projection` is linked to the most of those genes (57)".

    `top` is [(node type, node name, how many of the previous step's nodes
    link to it)], most linked first.
    """
    seed: str
    relations: list[str]
    total: int
    reached_type: str
    through_type: str
    top: list[tuple[str, str, int]]
    # Mean relevance of the chain's relations to the question; the summaries
    # are listed best first.
    score: float = 0.0


def reads_backwards(relation: str, source_type: str, target_type: str) -> bool:
    """
    True when `(source) --[relation]--> (target)` is the wrong way round.

    GRBench names a relation after its two node types, head first
    (`Anatomy-expresses-Gene`), and stores the edge on both endpoints under
    that one name. Reached from the gene, the edge used to be written
    `(Gene: KXD1) --[ANATOMY_EXPRESSES_GENE]--> (Anatomy: brain)`: an arrow
    from the gene under a name that says the anatomy is the subject. Most
    triples about genes were written that way, and a model asked "which
    anatomy does this gene downregulate" would argue with the arrow until it
    ran out of tokens.

    Only relations that name two different types can be checked; the rest
    are left as they are.
    """
    parts = [p.strip().replace(" ", "_").lower()
             for p in re.split(r"[-]", str(relation))]
    if len(parts) != 3:
        return False
    head, tail = parts[0], parts[2]
    source_type = str(source_type).replace(" ", "_").lower()
    target_type = str(target_type).replace(" ", "_").lower()
    return head != tail and (head, tail) == (target_type, source_type)


def weighted_round_robin(buckets: list[list], quotas: Sequence[int]) -> list:
    """
    Interleave several ranked lists, taking `quotas[i]` items from list `i`
    on each pass (the last quota repeats for any further lists). Items are
    returned once, at their first appearance.
    """
    out, seen = [], set()
    positions = [0] * len(buckets)
    while any(pos < len(b) for pos, b in zip(positions, buckets)):
        for i, bucket in enumerate(buckets):
            quota = quotas[min(i, len(quotas) - 1)] if quotas else 1
            taken = 0
            while taken < quota and positions[i] < len(bucket):
                item = bucket[positions[i]]
                positions[i] += 1
                key = item if not isinstance(item, dict) else item["id"]
                if key in seen:
                    continue
                seen.add(key)
                out.append(item)
                taken += 1
    return out


# How many neighbours each relation contributes per pass of the expansion,
# most relevant relation first. With no relevance scores every relation gets
# one (the plain round-robin). Chosen on the development questions; see
# REPORT section 4.
RELEVANCE_QUOTAS = (4, 2, 1)


class GraphBackend(Protocol):
    def traverse(self, seed_ids: Iterable[str], max_hops: int = 2,
                 budget: int = 30) -> Subgraph: ...


_TAG_RE = re.compile(r"<[^>]+>")
_WS_RE = re.compile(r"\s+")


def clean_display(text: str, max_chars: int = 120) -> str:
    """
    Flatten a node's display text to a single readable line.

    Necessary for legal, whose `opinion` nodes have no name at all - their
    only text is `plain_text`, the full court opinion. Those values carry
    hard newlines, runs of alignment spaces and, for older records, raw HTML
    (`<div>`, `<center>`, `<b>`). Dropped into a triple unaltered they span
    a dozen lines each and turn the evidence block into something neither a
    reader nor the SLM can follow as a list of facts.

    Stripping tags and collapsing whitespace keeps one triple on one line,
    which is what the GraphRAG prompt tells the model to expect.
    """
    if not text:
        return ""
    text = _TAG_RE.sub(" ", str(text))
    text = _WS_RE.sub(" ", text).strip()
    if len(text) > max_chars:
        text = text[:max_chars].rstrip() + "..."
    return text


_LUCENE_SPECIAL = re.compile(r'([+\-&|!(){}\[\]^"~*?:\\/])')


def _lucene_escape(text: str) -> str:
    """
    Make a natural-language question safe for a Lucene full-text query.

    `db.index.fulltext.queryNodes` parses its argument as Lucene, so a
    question containing `?`, `"`, `:` or `-` - which GRBench questions do,
    constantly ("who are the authors of \"Long Range Optical Truck
    Tracking?\"") - is either a syntax error or silently means something
    other than the literal text. Escaping the operators keeps the query a
    plain term match.
    """
    text = _LUCENE_SPECIAL.sub(r"\\\1", str(text or ""))
    return " ".join(text.split()).strip()


# --- networkx --------------------------------------------------------------

class NetworkXBackend:
    """
    In-memory traversal. Build once per kernel, reuse for every question.

    Measured on biomedical: ~10 seconds to load and ~1.5 GB resident, giving
    47,031 nodes and 2,107,709 undirected edges. `get_backend` caches the
    instance in a module-level global so repeated questions are instant.
    """

    def __init__(self, graph=None, domain: str | None = None):
        self.domain = domain or config.ACTIVE_DOMAIN
        if graph is None:
            from .graph_io import load_networkx
            graph = load_networkx(domain=self.domain)
        self.graph = graph

    @property
    def node_count(self) -> int:
        return self.graph.number_of_nodes()

    @property
    def edge_count(self) -> int:
        return self.graph.number_of_edges()

    def relations_between(self, a: str, b: str) -> list[str]:
        data = self.graph[a][b]
        return data.get("relations") or [data.get("relation", "RELATED_TO")]

    def _expansion_order(self, node: str, diverse: bool,
                         relation_scores: dict | None = None) -> list[str]:
        """
        Decide which neighbours to spend the budget on, and in what order.

        Plain BFS takes neighbours in whatever order networkx stores them,
        which on this graph means one relation type swamps everything. Seeding
        on "epilepsy syndrome" and expanding with a budget of 25 returned 22
        edges that were *all* `Disease-localizes-Anatomy` - a list of body
        parts - while the `Compound-treats-Disease` edges that actually answer
        "what compounds treat epilepsy" never fit in the budget. Hetionet's
        hubs make this the normal case, not an edge case: the dominant
        relation simply has more neighbours than the budget.

        Round-robin across relation types instead, so a budget of B covers as
        many distinct relations as it can before spending a second slot on any
        one of them.

        `relation_scores` (relation -> relevance to the question) goes one
        step further: the relations are visited most relevant first and the
        leading ones take more than one neighbour per pass
        (`RELEVANCE_QUOTAS`). Every relation is still represented; the ones
        the question is about are represented more.
        """
        neighbours = list(self.graph.neighbors(node))
        if not diverse or len(neighbours) <= 1:
            return neighbours

        by_relation: dict[str, list[str]] = {}
        for neighbour in neighbours:
            for relation in self.relations_between(node, neighbour):
                by_relation.setdefault(relation, []).append(neighbour)

        if len(by_relation) <= 1:
            return neighbours

        if relation_scores:
            ranked = sorted(by_relation, key=lambda r: -relation_scores.get(r, 0.0))
            return weighted_round_robin([by_relation[r] for r in ranked],
                                        RELEVANCE_QUOTAS)
        return weighted_round_robin(list(by_relation.values()), (1,))

    def _bridges(self, seeds: list[str], limit: int,
                 relation_scores: dict | None = None) -> list[str]:
        """
        Nodes that link the seeds to one another, best first.

        A question that names two entities ("a compound that treats both A
        and B", "the disease in anatomy X that gene Y downregulates") is
        answered by a node adjacent to both. Breadth-first expansion finds
        such a node only by luck: each seed has hundreds of neighbours and a
        budget of thirty. So the nodes adjacent to two or more seeds are
        taken first. When no node is adjacent to two seeds, pairs of
        neighbours that are themselves linked (a two-step connection) are
        taken instead.
        """
        if len(seeds) < 2 or limit <= 0:
            return []
        scores = relation_scores or {}
        seed_set = set(seeds)
        touching: dict[str, list[str]] = {}
        for seed in seeds:
            for neighbour in self.graph.neighbors(seed):
                if neighbour not in seed_set:
                    touching.setdefault(neighbour, []).append(seed)

        def relevance(node: str, linked: list[str]) -> float:
            return sum(max(scores.get(r, 0.0)
                           for r in self.relations_between(node, s))
                       for s in linked)

        shared = [n for n, linked in touching.items() if len(linked) >= 2]
        shared.sort(key=lambda n: (-len(touching[n]),
                                   -relevance(n, touching[n]), str(n)))
        if shared:
            return shared[:limit]

        # Two-step connections: x next to one seed, y next to another, x - y.
        pairs: list[tuple[float, str, str]] = []
        for x, linked_x in touching.items():
            if len(pairs) > 2000:
                break
            for y in self.graph.neighbors(x):
                linked_y = touching.get(y)
                if not linked_y or set(linked_y) == set(linked_x):
                    continue
                if str(x) < str(y):
                    pairs.append((-(relevance(x, linked_x) + relevance(y, linked_y)),
                                  x, y))
        pairs.sort(key=lambda p: (p[0], str(p[1]), str(p[2])))
        out: list[str] = []
        for _, x, y in pairs:
            for node in (x, y):
                if node not in out:
                    out.append(node)
            if len(out) >= limit:
                break
        return out[:limit]

    def relation_counts(self, node: str) -> dict[str, int]:
        """{relation: number of neighbours `node` has by it}, whole graph."""
        counts: dict[str, int] = {}
        for neighbour in self.graph.neighbors(node):
            for relation in self.relations_between(node, neighbour):
                counts[relation] = counts.get(relation, 0) + 1
        return counts

    def _edges_among(self, selected: Iterable[str]) -> list[SubgraphEdge]:
        """
        Every relationship whose two endpoints are both in `selected`.

        Walked in the order `selected` is given, never through a set: a
        set of strings iterates in an order that changes with the
        per-process hash seed, and the edge order then decided which
        triples survived `max_edges` - so two runs of the same question
        could hand the model different evidence.
        """
        ordered = list(dict.fromkeys(selected))
        selected = set(ordered)
        types = {n: self.graph.nodes[n].get("node_type", "") for n in ordered}
        edges = []
        for source, target in self.graph.edges(ordered):
            if source not in selected or target not in selected:
                continue
            for relation in self.relations_between(source, target):
                head, tail = source, target
                if reads_backwards(relation, types[head], types[tail]):
                    head, tail = tail, head
                edges.append(SubgraphEdge(source=head, target=tail,
                                          relation=relation))
        return edges

    def induced(self, node_ids: Iterable[str], seed_ids: Iterable[str] = ()) -> Subgraph:
        """
        The subgraph on exactly these nodes: for retrievers that choose nodes
        some other way (node2vec similarity) and want the relationships among
        them. Seeds are marked hop 0, everything else hop 1.
        """
        seeds = [s for s in seed_ids if self.graph.has_node(s)]
        order = seeds + [n for n in node_ids
                         if self.graph.has_node(n) and n not in seeds]
        result = Subgraph(seeds=seeds)
        for node_id in order:
            attrs = self.graph.nodes[node_id]
            result.nodes.append(SubgraphNode(
                node_id=node_id, node_type=attrs.get("node_type", ""),
                name=attrs.get("name", node_id),
                hop=0 if node_id in seeds else 1))
        result.edges = self._edges_among(order)
        result.counts = {s: self.relation_counts(s) for s in seeds}
        return result

    def traverse(self, seed_ids: Iterable[str], max_hops: int = 2,
                 budget: int = 30, diverse_relations: bool = True,
                 relation_scores: dict | None = None,
                 bridges: bool = True, summaries: bool = True) -> Subgraph:
        seeds = list(dict.fromkeys(s for s in seed_ids if self.graph.has_node(s)))
        result = Subgraph(seeds=seeds)
        if not seeds:
            return result

        # Breadth-first from all seeds simultaneously, so the budget is spent
        # on the nodes *closest* to any seed rather than exhausting the first
        # seed's neighbourhood before the second seed is touched. A per-seed
        # loop would bias evidence toward whichever seed happened to be first.
        depth: dict[str, int] = {s: 0 for s in seeds}
        order: list[str] = list(seeds)

        if bridges:
            # At most half of what is left, so a pair of hub seeds with
            # hundreds of common neighbours still leaves room for each
            # seed's own facts.
            for node in self._bridges(seeds, (budget - len(order)) // 2,
                                      relation_scores):
                depth[node] = 1
                order.append(node)
                result.bridges.add(node)

        # Level by level, and within a level a few neighbours per node per
        # pass. Taking each node's whole neighbour list in turn - what this
        # loop used to do - let the first seed spend the entire budget when
        # it had thirty neighbours, which on this graph is nearly always.
        # Bridges expand alongside the seeds: what a bridging node links to
        # (the venue of the paper two authors share) is the second hop of
        # the same question.
        chunk = sum(RELEVANCE_QUOTAS) if relation_scores else 3
        level = list(order)
        while level and len(order) < budget:
            pending = {
                node: iter(self._expansion_order(node, diverse_relations,
                                                 relation_scores))
                for node in level if depth[node] < max_hops}
            next_level: list[str] = []
            while pending and len(order) < budget:
                for node in list(pending):
                    taken = 0
                    for neighbour in pending[node]:
                        if neighbour in depth:
                            continue
                        depth[neighbour] = depth[node] + 1
                        order.append(neighbour)
                        next_level.append(neighbour)
                        taken += 1
                        if taken >= chunk or len(order) >= budget:
                            break
                    else:
                        del pending[node]
                    if len(order) >= budget:
                        break
            if pending:
                result.truncated = True
            level = next_level

        for node_id in order:
            attrs = self.graph.nodes[node_id]
            result.nodes.append(SubgraphNode(
                node_id=node_id,
                node_type=attrs.get("node_type", ""),
                name=attrs.get("name", node_id),
                hop=depth[node_id],
                # The same seed properties the Neo4j backend returns.
                properties={} if depth[node_id] else {
                    k: clean_display(v, 200)
                    for k, v in (attrs.get("features") or {}).items()
                    if k in SEED_PROPERTIES and v not in (None, "")},
            ))

        # Induced subgraph: every edge whose endpoints both survived the
        # budget. This is what makes the evidence a connected story rather
        # than a list of disconnected facts - edges *between* two retrieved
        # neighbours are exactly the multi-hop links the SLM needs.
        result.edges = self._edges_among(order)
        result.counts = {s: self.relation_counts(s) for s in seeds}
        if relation_scores is not None and summaries:
            for seed in seeds[:2]:
                result.summaries += self.path_summaries(seed, relation_scores)
        return result

    def path_summaries(self, seed: str, relation_scores, depth: int = 3,
                       beam: int = 2, top: int = 5,
                       max_frontier: int = 30_000) -> list[PathSummary]:
        """
        Follow the relations most relevant to the question outward from a
        seed, over every neighbour, and count where they lead.

        A bounded traversal cannot answer "which cellular component do most
        genes downregulated in diseases with Paresis take part in": that is
        twenty diseases, several thousand genes and a tally, against a budget
        of thirty nodes. What it needs is the tally itself. At each step the
        `beam` relations closest to the question are followed from all the
        nodes reached so far; the step never goes straight back to the node
        type it came from (the relation names here are symmetric, so that
        would only undo the step). Summaries of two and three steps are
        returned - one step is what the triples and the counts already show.
        """
        graph = self.graph
        node_type = lambda n: graph.nodes[n].get("node_type", "")  # noqa: E731
        out: list[PathSummary] = []
        states = [([], {seed}, None, None)]
        for hop in range(1, depth + 1):
            next_states = []
            for path, frontier, came_by, came_from in states:
                if len(frontier) > max_frontier:
                    continue
                reached: dict[str, dict[str, int]] = {}
                for node in frontier:
                    for neighbour in graph.neighbors(node):
                        if neighbour == seed or node_type(neighbour) == came_from:
                            continue
                        for relation in self.relations_between(node, neighbour):
                            if relation != came_by:
                                tally = reached.setdefault(relation, {})
                                tally[neighbour] = tally.get(neighbour, 0) + 1
                through = node_type(min(frontier, key=str))
                ranked = sorted(reached, key=lambda r: (-relation_scores.get(r, 0.0), r))
                for relation in ranked[:beam]:
                    tally = reached[relation]
                    best = sorted(tally, key=lambda n: (
                        -tally[n], str(graph.nodes[n].get("name", n))))[:top]
                    if hop >= 2:
                        out.append(PathSummary(
                            seed=seed, relations=path + [relation],
                            total=len(tally),
                            reached_type=node_type(best[0]),
                            through_type=through,
                            top=[(node_type(n), graph.nodes[n].get("name", n),
                                  tally[n]) for n in best],
                            score=sum(relation_scores.get(r, 0.0)
                                      for r in path + [relation]) / hop))
                    next_states.append((path + [relation], set(tally),
                                        relation, through))
            states = next_states
        return sorted(out, key=lambda summary: -summary.score)


# --- Neo4j -----------------------------------------------------------------

# The display expression is shared by every query below.
#
# TRUNCATION HAPPENS IN THE DATABASE, via left(). This is not cosmetic: the
# legal graph's `opinion.plain_text` holds entire court opinions and totals
# 74 GB across 9.6M nodes. Returning whole nodes and trimming in Python
# would stream hundreds of MB over Bolt for a single traversal and can
# exhaust the server's 1 GB heap. `left(..., 200)` keeps each value small
# before it ever leaves the server.
#
# coalesce() walks the naming conventions of both domains: biomedical uses
# `name`; legal uses `case_name` (clusters, dockets), `full_name` (courts)
# and has opinions whose only text is `plain_text`.
DISPLAY_EXPR = (
    "coalesce(n.name, n.case_name, n.full_name, n.title, "
    "left(n.syllabus, 200), left(n.plain_text, 200), 'unnamed')"
)

# The scalar properties shown for a seed node, on either backend.
SEED_PROPERTIES = ("start_date", "end_date", "citation_string", "judges",
                   "attorneys", "year", "lang", "organization", "class_type",
                   "chromosome", "description", "syllabus", "pacer_case_id")

PROPS_EXPR = """{
  start_date: n.start_date, end_date: n.end_date,
  citation_string: n.citation_string,
  judges: n.judges, attorneys: n.attorneys,
  year: n.year, lang: n.lang, organization: n.organization,
  pacer_case_id: n.pacer_case_id,
  class_type: n.class_type, chromosome: n.chromosome,
  description: left(n.description, 200),
  syllabus: left(n.syllabus, 200)
}"""


# One bounded expansion step. Driving BFS from Python with a per-node LIMIT
# is deliberate: a single variable-length `(seed)-[*1..2]-(x)` match on a
# legal docket or a Hetionet hub gene enumerates millions of paths before
# any LIMIT applies, which is what makes the APOC-free version slow rather
# than the lack of APOC. Expanding one hop at a time with an explicit cap
# keeps every query bounded and mirrors the networkx backend's semantics.
#
# The cap is PER RELATIONSHIP TYPE, one small sub-query each, so a node's
# dominant relation cannot consume the whole budget (the Cypher equivalent
# of NetworkXBackend._expansion_order's round-robin) and so a hub is never
# read in full. The first version collected all of a node's relationships
# and sliced the list afterwards; for a court with 100,000 dockets that was
# 100,000 rows to keep three, and several seconds a question on legal.
#
# `outgoing` records the stored direction of the relationship, which
# `(a)-[r]-(n)` alone throws away: without it every triple was written as
# leaving the node the traversal started from.
def _expand_cypher(types: Sequence[str]) -> str:
    branches = "\n        UNION ALL\n".join(
        f"        MATCH (a)-[r:`{t}`]-(n) RETURN r, n "
        f"ORDER BY elementId(n), elementId(r) LIMIT $per_relation"
        for t in types)
    return """
UNWIND $ids AS seed_id
MATCH (a) WHERE elementId(a) = seed_id
CALL (a) {
%(branches)s
}
RETURN elementId(a)  AS source,
       elementId(n)  AS target,
       type(r)       AS relation,
       startNode(r) = a AS outgoing,
       head(labels(n)) AS target_label,
       %(display)s   AS target_name
""" % {"branches": branches, "display": DISPLAY_EXPR}


# Fetch display info for an explicit set of element ids.
NODES_CYPHER = """
UNWIND $ids AS nid
MATCH (n) WHERE elementId(n) = nid
RETURN elementId(n) AS id, head(labels(n)) AS label, %(display)s AS name,
       %(props)s AS props
""" % {"display": DISPLAY_EXPR, "props": PROPS_EXPR}

# Every stored relationship between two nodes of a given set.
EDGES_AMONG_CYPHER = """
MATCH (x) WHERE elementId(x) IN $ids
MATCH (x)-[r]->(y) WHERE elementId(y) IN $ids
RETURN elementId(x) AS source, elementId(y) AS target, type(r) AS relation
ORDER BY source, target, relation
"""

# Nodes adjacent to both of two seeds.
BRIDGE_CYPHER = """
MATCH (a) WHERE elementId(a) = $a
MATCH (b) WHERE elementId(b) = $b
MATCH (a)--(n)--(b)
WITH DISTINCT n ORDER BY elementId(n) LIMIT $k
RETURN elementId(n) AS id, head(labels(n)) AS label, %(display)s AS name
""" % {"display": DISPLAY_EXPR}

# Words too common to be worth sending to a full-text index over 9.6M court
# opinions: each one matches most of the documents.
_STOPWORDS = frozenset(
    "a an and are as at be been but by can could did do does for from had "
    "has have he her his how i if in into is it its may more most must no "
    "not of on or other our she should so some such than that the their "
    "them then there these they this those to under upon was we were what "
    "when where which who whom will with would you your p div b br center "
    "h1 h2 span".split())
_WORD_RE = re.compile(r"[a-z0-9]+")


def _timed(query: str, seconds: float):
    """A query the server abandons after `seconds`, so a hub cannot stall a run."""
    from neo4j import Query

    return Query(query, timeout=seconds)


def _words(text: str) -> list[str]:
    return _WORD_RE.findall(_TAG_RE.sub(" ", str(text or "")).lower())


def _find_run(needle: list[str], haystack: list[str]) -> int:
    """Index at which `needle` occurs as consecutive items of `haystack`, or -1."""
    if not needle or len(needle) > len(haystack):
        return -1
    first = needle[0]
    for i in range(len(haystack) - len(needle) + 1):
        if haystack[i] == first and haystack[i:i + len(needle)] == needle:
            return i
    return -1


class Neo4jBackend:
    """
    Traversal against a live Neo4j server.

    Requires the server running and the domain's data imported - see
    `neo4j_admin.py`, which does both (the Linux package install needs
    interactive sudo; a Desktop DBMS does not).
    """

    def __init__(self, driver=None, database: str | None = None,
                 domain: str | None = None):
        self.domain = domain or config.ACTIVE_DOMAIN
        self.database = database or config.database_for(self.domain)
        self.driver = driver if driver is not None else make_driver()

    # --- seed resolution ---------------------------------------------------
    #
    # `neo4j-admin import` uses the CSV's `:ID` column as the node's internal
    # identity and does NOT store it as a property, unless the column was
    # named (`node_id:ID`). These CSVs were not, so there is no `node_id` to
    # match on and seeds have to be resolved some other way. An earlier
    # version of this file matched `seed.node_id`, which silently matched
    # nothing and returned empty subgraphs - worse than an error, because it
    # looked like "the graph has no relevant evidence".

    # Property holding the GRBench key (`<node_type>:<node_id>`, the CSV
    # `:ID` and the Chroma id). The DBLP and legal CSVs name their ID column
    # `grag_key:ID` so the key is stored; the biomedical import predates that.
    KEY_PROPERTY = "grag_key"
    # Labels whose nodes are in the domain's Chroma index, so need a key index.
    KEYED_LABELS = {"citation": ["paper", "author", "venue"],
                    "legal": ["court", "opinion_cluster"]}

    def _has_key_property(self) -> bool:
        """True if this database stores `grag_key` (checked once)."""
        if getattr(self, "_keyed", None) is None:
            with self.driver.session(database=self.database) as session:
                rows = session.run(
                    "CALL db.propertyKeys() YIELD propertyKey "
                    "WHERE propertyKey = $k RETURN propertyKey", k=self.KEY_PROPERTY).data()
            self._keyed = bool(rows)
        return self._keyed

    def resolve_hits(self, hits) -> list[str]:
        """
        Map vector-store hits to Neo4j elementIds.

        By `grag_key` where the import stored it (DBLP, legal): exact and
        unique, and an index lookup per hit. DBLP papers carry `title`, not
        `name`, and author names repeat, so matching by name there drops
        paper seeds and merges namesakes.

        Otherwise by (label, name) - biomedical, where every node has a
        unique `name`. Kept as-is so biomedical results are unchanged.
        """
        if self._has_key_property():
            pairs = [{"label": h.node_type, "key": h.key} for h in hits]
            labels = sorted({p["label"] for p in pairs})
            # One labelled MATCH per label so the range index is used.
            parts = [f"""
            UNWIND range(0, size($pairs) - 1) AS i
            WITH i, $pairs[i] AS p WHERE p.label = '{lab}'
            MATCH (n:`{lab}` {{{self.KEY_PROPERTY}: p.key}})
            RETURN i, elementId(n) AS id""" for lab in labels if lab.isidentifier()]
            if not parts:
                return []
            query = ("CALL () {" + " UNION ALL ".join(parts) +
                     " } RETURN i, id ORDER BY i, id")
        else:
            pairs = [{"label": h.node_type, "name": h.name} for h in hits]
            query = """
            UNWIND range(0, size($pairs) - 1) AS i
            WITH i, $pairs[i] AS p
            MATCH (n)
            WHERE head(labels(n)) = p.label AND n.name = p.name
            RETURN elementId(n) AS id
            ORDER BY i, id
            """
        with self.driver.session(database=self.database) as session:
            return [r["id"] for r in session.run(query, pairs=pairs)]

    # --- seed search -------------------------------------------------------

    # Full-text indexes over a node's NAME, and the property that holds it.
    NAME_INDEXES = {
        "grag_ft_court": "full_name",
        "grag_ft_opinion_cluster": "case_name",
        "grag_ft_docket": "case_name",
        "grag_ft_paper": "title",
        "grag_ft_author": "name",
        "grag_ft_author_org": "name",
        "grag_ft_venue": "name",
    }
    # Full-text indexes over a node's BODY TEXT. A question that quotes an
    # opinion or a syllabus is matched against these.
    TEXT_INDEXES = {
        "grag_ft_cluster_syllabus": "syllabus",
        "grag_ft_opinion_text": "plain_text",
    }
    # Properties holding an identifier a question may quote as a number.
    ID_FIELDS = {"legal": [("docket", "pacer_case_id")]}

    CANDIDATE_CYPHER = """
    CALL db.index.fulltext.queryNodes($index, $q) YIELD node, score
    WITH node, score ORDER BY score DESC, elementId(node) LIMIT $k
    RETURN elementId(node) AS id, head(labels(node)) AS label,
           left(toString(node[$property]), 300) AS text,
           node.organization AS organization
    """

    def _candidates(self, question: str, per_index: int = 8) -> list[dict]:
        """
        What each full-text index returns for the question, each row marked
        with whether the question actually NAMES that node.

        A row is `exact` when the node's whole name occurs in the question
        word for word (for an author, the affiliation given in the question
        is compared too), or, for a body-text index, when the node's text
        begins the way the quoted passage does. Lucene's score cannot make
        that distinction: it rewards any node sharing words with the
        question, so "how many papers did Rui He write at Anhui University"
        returned an author called "Author" and a paper titled "Did he jump
        or was he pushed?".
        """
        asked = _words(question)
        if not asked:
            return []
        indexes = set(self._fulltext_index_names())
        # One author index is enough; prefer the one that also covers the
        # affiliation, which is how a question tells two namesakes apart.
        if "grag_ft_author_org" in indexes:
            indexes.discard("grag_ft_author")

        # A long question is long because it quotes a document. The entity
        # names are in its first sentence; the quotation is after the colon.
        head = " ".join(str(question).split()[:60])
        _, colon, quoted = str(question).partition(":")
        body = [w for w in _words(quoted if colon and len(quoted) > 80 else question)
                if w not in _STOPWORDS and len(w) > 2][:24]

        rows: list[dict] = []
        with self.driver.session(database=self.database) as session:
            for label, prop in self.ID_FIELDS.get(self.domain, []):
                numbers = re.findall(r"\b\d{3,}(?:\.\d+)?\b", str(question))
                if not numbers:
                    continue
                found = session.run(
                    f"MATCH (n:`{label}`) WHERE n.`{prop}` IN $values "
                    f"RETURN elementId(n) AS id ORDER BY id LIMIT 5", values=numbers)
                rows += [{"id": r["id"], "index": prop, "rank": i, "exact": True,
                          "size": 99, "start": -1, "end": -1, "affiliated": False,
                          "also": ()}
                         for i, r in enumerate(found)]

            for index in sorted(indexes):
                is_text = index in self.TEXT_INDEXES
                prop = self.TEXT_INDEXES.get(index) or self.NAME_INDEXES.get(index)
                if prop is None:
                    continue
                if is_text and len(asked) < 25:
                    continue                 # nothing is being quoted
                query = " ".join(body) if is_text else _lucene_escape(head)
                if not query:
                    continue
                try:
                    found = list(session.run(self.CANDIDATE_CYPHER, index=index,
                                             q=query, k=per_index, property=prop))
                except Exception:  # noqa: BLE001
                    # A malformed Lucene query or a still-building index
                    # should degrade to the other indexes, not abort the
                    # whole question.
                    continue
                for rank, record in enumerate(found):
                    words = _words(record["text"])
                    # Body text: compare how it starts - a long stretch,
                    # because many opinions open with the same boilerplate.
                    # A name: all of it.
                    needle = words[2:40] if is_text else words
                    start = _find_run(needle, asked) if len(needle) >= (6 if is_text else 1) else -1
                    exact = start >= 0 and (is_text or len(words) >= 2
                                            or len("".join(words)) >= 5)
                    organisation = _words(record["organization"])
                    at = _find_run(organisation, asked) if exact else -1
                    rows.append({
                        "id": record["id"], "index": index, "rank": rank,
                        "exact": exact, "size": len(needle),
                        "start": start, "end": start + len(needle),
                        "affiliated": at >= 0,
                        # The words of the question that are this author's
                        # affiliation: not to be read as another entity (a
                        # venue called "Boston, MA").
                        "also": range(at, at + len(organisation)) if at >= 0 else (),
                    })
        return rows

    def search_text(self, question: str, top_k: int = 3,
                    labels: Sequence[str] | None = None,
                    max_exact: int | None = None, fill: bool = False) -> list[str]:
        """
        Find seeds by text, for domains too large to embed (legal, dblp).

        The nodes the question names come first, longest name first, up to
        `max_exact` (default `top_k`); a name inside a longer matched name is
        dropped, as in `vector_store.lexical_lookup`. Only when the question
        names nothing - or when `fill` asks for a full list, as the flat
        retriever does - are the remaining places filled from the indexes'
        own rankings.

        Those are taken round-robin ACROSS indexes. Merging on raw Lucene
        score and taking the global top-k does NOT work, because scores are
        not comparable across indexes: longer text fields simply match more
        query terms. Asking legal for "the start date of court U.S. Circuit
        Court for the District of Western Kentucky" returned three dockets
        and an opinion_cluster named "Zenchak v. United States District
        Court for the Western District of Kentucky" - all scoring above the
        `court` node that actually holds the answer.

        Without any full-text index this falls back to a CONTAINS scan, which
        on legal's 27.5M nodes is slow; `ensure_seed_indexes()` creates them.
        """
        max_exact = top_k if max_exact is None else max_exact
        if self._fulltext_index_names():
            rows = self._candidates(question)
            chosen: list[str] = []
            covered: set[int] = set()
            exact = sorted((r for r in rows if r["exact"]),
                           key=lambda r: (-r["affiliated"], -r["size"], r["rank"]))
            for row in exact:
                span = set(range(row["start"], row["end"]))
                if span and span <= covered and not row["affiliated"]:
                    # Inside a longer name already taken - unless it is the
                    # very same span (two dockets with one case name).
                    same = any(o["start"] == row["start"] and o["end"] == row["end"]
                               for o in exact if o["id"] in chosen)
                    if not same:
                        continue
                if row["id"] not in chosen:
                    chosen.append(row["id"])
                    covered |= span | set(row["also"])
                if len(chosen) >= max_exact:
                    break
            if chosen and not fill:
                return chosen

            buckets: dict[str, list[str]] = {}
            for row in sorted(rows, key=lambda r: r["rank"]):
                buckets.setdefault(row["index"], []).append(row["id"])
            for rank in range(top_k):
                for bucket in buckets.values():
                    if len(chosen) >= top_k:
                        return chosen
                    if rank < len(bucket) and bucket[rank] not in chosen:
                        chosen.append(bucket[rank])
            # Full-text indexes exist but matched nothing more. Do NOT fall
            # through to the CONTAINS scan: on legal that is 27.5M nodes and
            # on dblp 11.5M, tens of seconds per question, to confirm what
            # the index already established.
            return chosen

        label_filter = ""
        if labels:
            label_filter = "WHERE head(labels(n)) IN $labels"
        query = f"""
        MATCH (n) {label_filter}
        WITH n, {DISPLAY_EXPR} AS disp
        WHERE toLower(disp) CONTAINS toLower($q)
        RETURN elementId(n) AS id
        ORDER BY id
        LIMIT $k
        """
        with self.driver.session(database=self.database) as session:
            return [r["id"] for r in session.run(
                query, q=question, k=int(top_k), labels=list(labels or []))]

    def _fulltext_index_names(self) -> list[str]:
        """Every ONLINE full-text index on this database (looked up once)."""
        if getattr(self, "_indexes", None) is None:
            query = ("SHOW INDEXES YIELD name, type, state "
                     "WHERE type = 'FULLTEXT' AND state = 'ONLINE' RETURN name")
            try:
                with self.driver.session(database=self.database) as session:
                    self._indexes = [r["name"] for r in session.run(query)]
            except Exception:  # noqa: BLE001
                return []
        return self._indexes

    def schema(self) -> list[tuple[str, str, str]]:
        """[(start label, relationship type, end label)] of this database."""
        if getattr(self, "_schema", None) is None:
            query = ("CALL db.schema.visualization() YIELD relationships "
                     "UNWIND relationships AS r "
                     "RETURN head(labels(startNode(r))) AS a, type(r) AS t, "
                     "head(labels(endNode(r))) AS b")
            with self.driver.session(database=self.database) as session:
                self._schema = sorted({(r["a"], r["t"], r["b"])
                                       for r in session.run(query)})
        return self._schema

    # Which labels/properties are worth searching for seeds, per domain.
    #
    # Chosen from what the GRBench questions actually name. Legal questions
    # cite courts by `full_name` and cases by `case_name`; dblp questions
    # quote a paper `title` or an author `name`. `opinion.plain_text` is
    # deliberately excluded: it is 74 GB of full opinions, and full-text
    # indexing it would cost far more than it helps for questions that
    # always name a case or court.
    SEED_FIELDS = {
        "legal": [("court", ["full_name"]),
                  ("opinion_cluster", ["case_name"]),
                  ("docket", ["case_name"]),
                  ("cluster_syllabus", ["syllabus"]),
                  ("opinion_text", ["plain_text"])],
        "citation": [("paper", ["title"]),
                     ("author_org", ["name", "organization"]),
                     ("venue", ["name"])],
        "biomedical": [],   # biomedical uses the Chroma index instead
    }

    def search_passages(self, question: str, top_k: int = 8) -> list[dict]:
        """
        Retrieve node *text* for the TextRAG condition, without traversal.

        The flat-retrieval control for domains too large to embed. Returns
        dicts shaped like the vector store's hits so `retrieval.format_hits`
        can render either.
        """
        ids = self.search_text(question, top_k=top_k, fill=True)
        if not ids:
            return []
        with self.driver.session(database=self.database) as session:
            rows = {r["id"]: r for r in session.run(NODES_CYPHER, ids=ids)}
        return [{"node_id": i, "node_type": rows[i]["label"] or "",
                 "name": clean_display(rows[i]["name"], 400),
                 "properties": {k: clean_display(v, 200)
                                for k, v in (rows[i]["props"] or {}).items()
                                if v not in (None, "", [], {})}}
                for i in ids if i in rows]

    def ensure_seed_indexes(self, domain: str | None = None) -> list[str]:
        """
        Create the full-text indexes seed search needs for this domain.

        Without them, `search_text` falls back to a CONTAINS scan: on legal
        that is 27.5M nodes per question, and on dblp 11.5M. Building them is
        a one-off that runs in the background; queries become millisecond.
        """
        domain = domain or self.domain
        created = []
        # An index is named after its label, or after what it covers when a
        # label has two (`cluster_syllabus` is on opinion_cluster).
        labels = {"cluster_syllabus": "opinion_cluster", "opinion_text": "opinion",
                  "author_org": "author"}
        for key, props in self.SEED_FIELDS.get(domain, []):
            created.append(self.ensure_fulltext_index(
                labels.get(key, key), props, name=f"grag_ft_{key}"))
        for label, prop in self.ID_FIELDS.get(domain, []):
            with self.driver.session(database=self.database) as session:
                session.run(f"CREATE INDEX grag_{label}_{prop} IF NOT EXISTS "
                            f"FOR (n:`{label}`) ON (n.`{prop}`)")
        if self._has_key_property():
            for label in self.KEYED_LABELS.get(domain, []):
                with self.driver.session(database=self.database) as session:
                    session.run(f"CREATE INDEX grag_key_{label} IF NOT EXISTS "
                                f"FOR (n:`{label}`) ON (n.`{self.KEY_PROPERTY}`)")
        self._indexes = None
        return created

    def ensure_fulltext_index(self, label: str, properties: Sequence[str],
                              name: str = "grag_seed_ft") -> str:
        """
        Create a full-text index for seed finding, if absent.

        On legal this is what makes seed search usable: without it, finding a
        case by name scans 27.5M nodes. Building it over the 8.96M
        `opinion_cluster` nodes is a one-off cost and the index is populated
        in the background - `SHOW INDEXES` reports state until it is ONLINE.
        """
        props = ", ".join(f"n.{p}" for p in properties)
        query = (f"CREATE FULLTEXT INDEX {name} IF NOT EXISTS "
                 f"FOR (n:{label}) ON EACH [{props}]")
        with self.driver.session(database=self.database) as session:
            session.run(query)
        return name

    # --- traversal ---------------------------------------------------------

    def traverse(self, seed_ids: Iterable[str], max_hops: int = 2,
                 budget: int = 30, relation_scores=None,
                 bridges: bool = True, summaries: bool = True) -> Subgraph:
        """
        Bounded BFS, one hop per round-trip, matching NetworkXBackend.

        `seed_ids` are Neo4j elementIds - use `resolve_hits` or
        `search_text` to obtain them.
        """
        seeds = list(dict.fromkeys(s for s in seed_ids if s))
        result = Subgraph(seeds=seeds)
        if not seeds:
            return result

        known: dict[str, SubgraphNode] = {}
        score = relation_scores.get if relation_scores is not None else None
        types = sorted({t for _, t, _ in self.schema()})

        with self.driver.session(database=self.database) as session:
            # Display info for the seeds themselves.
            for record in session.run(NODES_CYPHER, ids=seeds):
                known[record["id"]] = SubgraphNode(
                    node_id=record["id"], node_type=record["label"] or "",
                    name=clean_display(record["name"]) or record["id"], hop=0,
                    properties={k: clean_display(v, 200)
                                for k, v in (record["props"] or {}).items()
                                if v not in (None, "", [], {})})
            result.seeds = seeds = [s for s in seeds if s in known]

            if bridges and len(seeds) >= 2:
                limit = (budget - len(known)) // 2
                for i, a in enumerate(seeds):
                    for b in seeds[i + 1:]:
                        if len(result.bridges) >= limit:
                            break
                        try:
                            rows = list(session.run(
                                _timed(BRIDGE_CYPHER, 5), a=a, b=b,
                                k=limit - len(result.bridges)))
                        except Exception:  # noqa: BLE001 - two hubs; do without
                            continue
                        for record in rows:
                            if record["id"] not in known:
                                known[record["id"]] = SubgraphNode(
                                    node_id=record["id"],
                                    node_type=record["label"] or "",
                                    name=clean_display(record["name"]) or record["id"],
                                    hop=1)
                                result.bridges.add(record["id"])

            frontier = list(known)
            for hop in range(1, int(max_hops) + 1):
                if not frontier or len(known) >= budget or not types:
                    break
                # Spread the remaining budget across the frontier so one hub
                # node cannot consume it all.
                remaining = budget - len(known)
                per_node = max(1, remaining // max(1, len(frontier)))

                # node -> relation -> neighbours, a few per relation.
                found: dict[str, dict[str, list[dict]]] = {}
                for record in session.run(
                        _expand_cypher(types), ids=frontier,
                        per_relation=max(2, min(per_node, 8))):
                    found.setdefault(record["source"], {}).setdefault(
                        record["relation"], []).append(
                        {"id": record["target"], "label": record["target_label"],
                         "name": record["target_name"]})

                next_frontier: list[str] = []
                for source in frontier:
                    by_relation = found.get(source, {})
                    ranked = sorted(by_relation, key=lambda r: (
                        -(score(r, 0.0) if score else 0.0), r))
                    picks = weighted_round_robin(
                        [by_relation[r] for r in ranked],
                        RELEVANCE_QUOTAS if score else (1,))
                    taken = 0
                    for pick in picks:
                        if pick["id"] in known:
                            continue
                        if len(known) >= budget or taken >= per_node:
                            result.truncated = True
                            break
                        known[pick["id"]] = SubgraphNode(
                            node_id=pick["id"], node_type=pick["label"] or "",
                            name=clean_display(pick["name"]) or pick["id"],
                            hop=known[source].hop + 1)
                        next_frontier.append(pick["id"])
                        taken += 1
                frontier = next_frontier

            # Induced subgraph, in the direction each relationship is stored.
            # legal and dblp store every link twice, once from each end under
            # a different name (author -PAPER-> paper, paper -AUTHOR->
            # author); one line per pair of nodes is enough, and the one that
            # leaves the node nearer a seed reads most naturally.
            pairs: dict[frozenset, SubgraphEdge] = {}
            for record in session.run(EDGES_AMONG_CYPHER, ids=list(known)):
                edge = SubgraphEdge(source=record["source"], target=record["target"],
                                    relation=record["relation"])
                key = frozenset((edge.source, edge.target, ))
                held = pairs.get(key)
                if held is None or known[edge.source].hop < known[held.source].hop:
                    pairs[key] = edge
            result.edges = list(pairs.values())

            # Properties of the nodes one or two steps from a seed. A question
            # that quotes an opinion and asks for its judges seeds on the
            # opinion; the judges are a property of the cluster next to it,
            # and the docket number a property of the docket after that.
            near = [n.node_id for n in known.values() if 1 <= n.hop <= 2]
            for record in session.run(NODES_CYPHER, ids=near):
                known[record["id"]].properties = {
                    k: clean_display(v, 200)
                    for k, v in (record["props"] or {}).items()
                    if v not in (None, "", [], {})}

            result.counts = self._relation_counts(session, seeds, known)
            if relation_scores is not None and summaries:
                for seed in seeds[:2]:
                    result.summaries += self._path_summaries(
                        session, known[seed], relation_scores)

        result.nodes = list(known.values())
        return result

    def _relation_counts(self, session, seeds: list[str],
                         known: dict[str, SubgraphNode]) -> dict[str, dict[str, int]]:
        """Outgoing relationships of each seed, counted per type (degree store)."""
        counts: dict[str, dict[str, int]] = {}
        for seed in seeds:
            types = [t for a, t, _ in self.schema() if a == known[seed].node_type]
            if not types:
                continue
            columns = ", ".join(f"COUNT {{ (a)-[:`{t}`]->() }} AS `{t}`" for t in types)
            record = session.run(
                f"MATCH (a) WHERE elementId(a) = $id RETURN {columns}", id=seed).single()
            if record:
                counts[seed] = {t: record[t] for t in types if record[t]}
        return counts

    def _path_summaries(self, session, seed: SubgraphNode, relation_scores,
                        beam: int = 2, top: int = 5, cap: int = 3000,
                        timeout: float = 6.0) -> list[PathSummary]:
        """
        Two-step tallies from a seed, as `NetworkXBackend.path_summaries`
        (which also takes a third step: these graphs are too large for one).
        The first step is capped at `cap` nodes and each query at `timeout`
        seconds; a summary that cannot be had in that time is left out.
        """
        schema = self.schema()
        first = sorted((t for a, t, _ in schema if a == seed.node_type),
                       key=lambda t: (-relation_scores.get(t, 0.0), t))[:beam]
        out: list[PathSummary] = []
        for t1 in first:
            middle = next(b for a, t, b in schema if a == seed.node_type and t == t1)
            second = sorted((t for a, t, _ in schema if a == middle),
                            key=lambda t: (-relation_scores.get(t, 0.0), t))[:beam]
            for t2 in second:
                query = f"""
                MATCH (a) WHERE elementId(a) = $id
                MATCH (a)-[:`{t1}`]->(m) WITH a, m ORDER BY elementId(m) LIMIT $cap
                MATCH (m)-[:`{t2}`]->(n) WHERE n <> a
                WITH n, count(DISTINCT m) AS linked
                ORDER BY linked DESC, elementId(n)
                WITH collect({{label: head(labels(n)), name: {DISPLAY_EXPR},
                              linked: linked}}) AS rows
                RETURN size(rows) AS total, rows[0..$top] AS best
                """
                try:
                    record = session.run(_timed(query, timeout), id=seed.node_id,
                                         cap=cap, top=top).single()
                except Exception:  # noqa: BLE001
                    continue
                if not record or not record["total"]:
                    continue
                best = record["best"]
                out.append(PathSummary(
                    seed=seed.node_id, relations=[t1, t2], total=record["total"],
                    reached_type=best[0]["label"] or "", through_type=middle,
                    top=[(r["label"] or "", clean_display(r["name"]), r["linked"])
                         for r in best],
                    score=(relation_scores.get(t1, 0.0)
                           + relation_scores.get(t2, 0.0)) / 2))
        return sorted(out, key=lambda summary: -summary.score)


def make_driver():
    """
    Build a Neo4j driver from config, failing with an actionable message.
    """
    from neo4j import GraphDatabase

    # Resolved at call time, so a password set after `grag.config` was first
    # imported (a .env written later, an export, set_neo4j_password()) is
    # still picked up. See config.neo4j_password().
    password = config.neo4j_password()
    if not password:
        raise RuntimeError(
            "Neo4j password is not set.\n"
            "\n"
            "From inside a running notebook (no kernel restart needed):\n"
            "    from grag import config\n"
            "    config.set_neo4j_password()              # prompts, hidden\n"
            "    config.set_neo4j_password(persist=True)  # also saves to .env\n"
            "\n"
            "Or before launching Jupyter:\n"
            "    export NEO4J_PASSWORD='your-password'\n"
            "\n"
            "Or put this in a gitignored .env at the repo root:\n"
            "    NEO4J_PASSWORD=your-password\n"
            "\n"
            "It is never hardcoded in the notebook or in config.py, so that a "
            "credential cannot reach git history."
        )
    # notifications_min_severity="OFF" suppresses a flood of
    # "property key does not exist" warnings.
    #
    # The display expression deliberately coalesces over property names from
    # every domain (`name`, `case_name`, `full_name`, `plain_text`, ...), so
    # when it runs against one domain the others' properties are genuinely
    # absent and the server warns once per missing key per query. That is
    # dozens of multi-line warnings per traversal - noise that would bury the
    # actual evidence in a notebook cell, for a condition that is expected
    # and harmless. Real errors still raise.
    try:
        return GraphDatabase.driver(
            config.NEO4J_URI,
            auth=(config.NEO4J_USER, password),
            notifications_min_severity="OFF",
        )
    except (TypeError, ValueError):
        # Older drivers do not accept the parameter.
        return GraphDatabase.driver(
            config.NEO4J_URI,
            auth=(config.NEO4J_USER, password),
        )


def check_connection(domain: str | None = None) -> tuple[bool, str]:
    """
    Report whether a DOMAIN's database is reachable, without raising.

    Takes the domain, not just the server: each domain lives in its own
    database, so "Neo4j is up" is not the same question as "this domain's
    graph is queryable". Checking the wrong one is how a backend pointed at
    the wrong database passes a connection test.
    """
    database = config.database_for(domain)
    try:
        driver = make_driver()
        with driver.session(database=database) as session:
            count = session.run("MATCH (n) RETURN count(n) AS c").single()["c"]
        if not count:
            # A server that is up but was never imported into answers every
            # query with nothing, which reads as "no evidence found" rather
            # than as a problem. An empty database is not a usable one.
            return False, (f"database '{database}' at {config.NEO4J_URI} is "
                           f"empty - this domain has not been imported")
        return True, (f"connected to {config.NEO4J_URI}, database "
                      f"'{database}' holds {count:,} nodes")
    except Exception as exc:  # noqa: BLE001 - the point is to never raise
        return False, f"{type(exc).__name__}: {exc}"


def domain_ready(domain: str | None = None) -> tuple[bool, str]:
    """
    Can this domain be traversed on this computer at all? Never raises.

    Yes if its database is reachable in Neo4j, or if it is one of the
    domains small enough to load from its graph JSON. Lets a sweep over all
    domains skip the ones a given machine has no data for instead of
    stopping at the first of them.
    """
    domain = domain or config.ACTIVE_DOMAIN
    ok, message = check_connection(domain=domain)
    if ok:
        return True, message
    if not config.domain_config(domain).get("in_memory"):
        return False, (f"needs Neo4j, which is not available for it "
                       f"({message.splitlines()[0]})")
    try:
        path = config.graph_json_path(domain)
    except FileNotFoundError:
        return False, "its graph JSON has not been downloaded"
    return True, f"in-memory traversal of {path.name}"


# --- convenience -----------------------------------------------------------

_backend_cache: dict[str, object] = {}


def get_backend(prefer: str = "auto", domain: str | None = None):
    """
    Return a traversal backend.

    `prefer`: "neo4j", "networkx", or "auto" (try Neo4j, fall back to
    networkx with a printed explanation). Backends are cached per domain so
    the expensive networkx load happens once per kernel.
    """
    domain = domain or config.ACTIVE_DOMAIN

    if prefer in ("auto", "neo4j"):
        # `domain=domain` is load-bearing, not tidiness. Omitting it made
        # Neo4jBackend fall back to config.ACTIVE_DOMAIN, so
        # get_backend(domain="legal") handed back a backend pointed at the
        # *biomedical* database. Every legal and citation question was then
        # answered against the wrong graph - and, because the wrong graph
        # still returns plausible-looking evidence, the run completed
        # normally and simply scored badly.
        ok, message = check_connection(domain=domain)
        if ok:
            return Neo4jBackend(domain=domain)
        if prefer == "neo4j":
            raise RuntimeError(f"Neo4j backend requested but unavailable: {message}")
        print(f"[backend] Neo4j unavailable ({message})")
        print("[backend] falling back to in-memory networkx traversal")

    key = f"networkx:{domain}"
    if key not in _backend_cache:
        print(f"[backend] loading '{domain}' into memory (one-off, ~10s)...")
        _backend_cache[key] = NetworkXBackend(domain=domain)
        backend = _backend_cache[key]
        print(f"[backend] ready: {backend.node_count:,} nodes, "
              f"{backend.edge_count:,} edges")
    return _backend_cache[key]
