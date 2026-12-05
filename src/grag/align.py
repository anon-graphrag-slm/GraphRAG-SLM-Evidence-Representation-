"""
Graph <-> corpus alignment validation.

Corpus validation (`corpus_validate`) proves the raw download is intact.
This module proves something stronger and more important to the experiment:
that the **prebuilt GRBench graph actually corresponds to the raw corpus it
claims to be derived from**.

Why this matters for the results
--------------------------------
The experiment compares retrieval conditions over a knowledge graph. Every
claim of the form "GraphRAG retrieved the right evidence" rests on the graph
being a faithful view of the corpus. If the prebuilt graph were built from a
different Hetionet release than the one downloaded, the retrieval numbers
would still look perfectly reasonable - they would just be measuring
something other than what the write-up says they measure. That is a silent
validity failure, and it is exactly the kind of thing an examiner asks about.

So this checks, per domain:

  * **Node coverage** - is every graph node present in the corpus, and how
    much of the corpus made it into the graph?
  * **Name agreement** - for shared IDs, do the names match? A mismatch means
    two different source releases.
  * **Edge coverage** - is every graph edge backed by a corpus edge?
  * **Type/kind agreement** - does the graph's node_type match the corpus kind?

ID NORMALISATION
----------------
This is the subtle part. Hetionet's JSON stores Gene identifiers as JSON
**numbers** (`["Gene", 9489]`) while the GRBench graph stores every node ID
as a JSON object **key**, which is necessarily a string (`"9489"`). Comparing
them naively reports 100% of genes missing - a completely spurious finding.
`_norm_id` collapses that difference, and the same applies to the metaedge
naming, where Hetionet uses a `kind` plus endpoint kinds while GRBench
flattens them into one `"Compound-treats-Disease"` string.
"""

from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import ijson

from . import config
from .graph_io import iter_nodes, open_maybe_compressed


def _norm_id(value) -> str:
    """
    Canonicalise a node identifier for cross-source comparison.

    Hetionet gene IDs are JSON numbers, GRBench's are object keys (strings).
    `9489` and `"9489"` are the same entity and must compare equal; without
    this every Gene looks absent from the corpus.
    """
    if isinstance(value, bool):
        return str(value)
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value)


def _norm_kind(value: str) -> str:
    """
    Canonicalise a node type / metanode kind.

    Hetionet writes `"Molecular Function"` (space); the GRBench graph writes
    `Molecular_Function` (underscore) because it came from a section key.
    Compare on a single spelling.
    """
    return str(value).strip().replace(" ", "_")


def _norm_name(value) -> str:
    return " ".join(str(value or "").split()).casefold()


# --- Hetionet corpus reader -----------------------------------------------

@dataclass
class CorpusIndex:
    """A light index of the raw corpus, keyed for comparison against the graph."""
    # (kind, id) -> name
    nodes: dict[tuple[str, str], str] = field(default_factory=dict)
    # id -> kind, for resolving an edge endpoint whose kind we know anyway
    id_to_kind: dict[str, str] = field(default_factory=dict)
    # set of (source_id, relation, target_id), relation in GRBench spelling
    edges: set[tuple[str, str, str]] = field(default_factory=set)
    node_count: int = 0
    edge_count: int = 0


def load_hetionet_index(path: Path | None = None, with_edges: bool = True) -> CorpusIndex:
    """
    Stream the Hetionet corpus into a comparison index.

    Hetionet is ~47K nodes / ~2.25M edges, so the full edge set fits in RAM
    (roughly 400 MB as tuples). `with_edges=False` skips it for a nodes-only
    check when memory is tight.
    """
    path = Path(path) if path else (config.corpus_dir("biomedical")
                                    / "hetionet-v1.0.json.bz2")
    index = CorpusIndex()

    with open_maybe_compressed(path) as handle:
        for node in ijson.items(handle, "nodes.item"):
            kind = _norm_kind(node.get("kind"))
            ident = _norm_id(node.get("identifier"))
            index.nodes[(kind, ident)] = str(node.get("name") or "")
            index.id_to_kind[ident] = kind
            index.node_count += 1

    if not with_edges:
        return index

    with open_maybe_compressed(path) as handle:
        for edge in ijson.items(handle, "edges.item"):
            src_kind, src_id = edge["source_id"]
            tgt_kind, tgt_id = edge["target_id"]
            src_kind, tgt_kind = _norm_kind(src_kind), _norm_kind(tgt_kind)
            src_id, tgt_id = _norm_id(src_id), _norm_id(tgt_id)

            # Rebuild the GRBench relation spelling:
            #   kind="treats", source Compound, target Disease
            #     -> "Compound-treats-Disease"
            # Hetionet's own `kind` is only the verb; GRBench's neighbour keys
            # carry the full metaedge. Reconstructing it here is what lets the
            # two edge sets be compared as sets at all.
            relation = f"{src_kind.replace('_', ' ')}-{edge['kind']}-{tgt_kind.replace('_', ' ')}"
            index.edges.add((src_id, relation, tgt_id))
            index.edge_count += 1

            # GRBench materialises each edge on BOTH endpoints' neighbour
            # lists, but keeps the metaedge name in its canonical direction.
            # So the Anatomy node UBERON:0001533 carries
            #     "Disease-localizes-Anatomy": ["DOID:5559", ...]
            # - the relation reads Disease->Anatomy even though it is stored
            # on the Anatomy side. The reverse entry therefore keeps the SAME
            # relation string and only swaps the endpoints; renaming it to
            # "Anatomy-localizes-Disease" (the intuitive guess) matches
            # nothing, because no such metaedge exists.
            #
            # Verified arithmetically against this corpus: graph edges
            # (4,234,722) == 2 x corpus edges (2,250,197) minus exactly the
            # Gene-regulates-Gene count (265,672). That relation is directed
            # and stored once, on the source node only; everything else is
            # doubled. Both cases are covered by adding the reverse
            # unconditionally, since `edges` is a set and a directed edge's
            # reverse simply never gets looked up.
            index.edges.add((tgt_id, relation, src_id))

    return index


# --- Alignment report ------------------------------------------------------

@dataclass
class AlignmentReport:
    domain: str
    graph_path: Path | None = None
    corpus_path: Path | None = None

    graph_nodes: int = 0
    corpus_nodes: int = 0
    nodes_in_both: int = 0
    graph_only_nodes: int = 0          # in graph, absent from corpus - BAD
    corpus_only_nodes: int = 0         # in corpus, not in graph - expected (GRBench subsets)

    name_checked: int = 0
    name_mismatches: int = 0

    kind_mismatches: int = 0

    graph_edges: int = 0
    corpus_edges: int = 0
    edges_backed: int = 0
    edges_unbacked: int = 0            # in graph, absent from corpus - BAD

    samples: dict[str, list] = field(default_factory=lambda: defaultdict(list))
    notes: list[str] = field(default_factory=list)
    skipped: str | None = None

    @property
    def node_coverage(self) -> float:
        """Fraction of graph nodes that exist in the corpus. Should be 1.0."""
        return self.nodes_in_both / self.graph_nodes if self.graph_nodes else 0.0

    @property
    def edge_coverage(self) -> float:
        """Fraction of graph edges backed by a corpus edge. Should be 1.0."""
        return self.edges_backed / self.graph_edges if self.graph_edges else 0.0

    @property
    def ok(self) -> bool:
        """
        Alignment passes when the graph is a faithful *subset* of the corpus.

        Note the asymmetry: `corpus_only_nodes > 0` is fine and expected -
        GRBench deliberately samples a subgraph. `graph_only_nodes > 0` is
        not: a node in the graph with no corpus counterpart means the two
        artefacts came from different source releases.
        """
        return (
            self.skipped is None
            and self.graph_only_nodes == 0
            and self.edges_unbacked == 0
            and self.name_mismatches == 0
            and self.kind_mismatches == 0
        )

    def as_dict(self) -> dict:
        return {
            "domain": self.domain,
            "ok": self.ok,
            "skipped": self.skipped,
            "graph_path": str(self.graph_path) if self.graph_path else None,
            "corpus_path": str(self.corpus_path) if self.corpus_path else None,
            "nodes": {
                "graph": self.graph_nodes,
                "corpus": self.corpus_nodes,
                "in_both": self.nodes_in_both,
                "graph_only": self.graph_only_nodes,
                "corpus_only": self.corpus_only_nodes,
                "coverage": round(self.node_coverage, 6),
            },
            "names": {
                "checked": self.name_checked,
                "mismatches": self.name_mismatches,
            },
            "kinds": {"mismatches": self.kind_mismatches},
            "edges": {
                "graph": self.graph_edges,
                "corpus": self.corpus_edges,
                "backed": self.edges_backed,
                "unbacked": self.edges_unbacked,
                "coverage": round(self.edge_coverage, 6),
            },
            "samples": {k: v[:10] for k, v in self.samples.items()},
            "notes": self.notes,
        }

    def render(self) -> str:
        if self.skipped:
            return f"[SKIP] graph/corpus alignment - domain '{self.domain}': {self.skipped}"

        head = "PASS" if self.ok else "FAIL"
        lines = [
            f"[{head}] graph/corpus alignment - domain '{self.domain}'",
            "",
            f"  nodes   graph={self.graph_nodes:,}  corpus={self.corpus_nodes:,}",
            f"          in both        : {self.nodes_in_both:,} "
            f"({self.node_coverage:.2%} of graph nodes)",
            f"          graph-only     : {self.graph_only_nodes:,}   <- must be 0",
            f"          corpus-only    : {self.corpus_only_nodes:,}   "
            f"(expected: GRBench samples a subgraph)",
            "",
            f"  names   checked={self.name_checked:,}  mismatches={self.name_mismatches:,}   <- must be 0",
            f"  kinds   mismatches={self.kind_mismatches:,}   <- must be 0",
            "",
            f"  edges   graph={self.graph_edges:,}  corpus={self.corpus_edges:,}",
            f"          backed by corpus: {self.edges_backed:,} ({self.edge_coverage:.2%})",
            f"          unbacked        : {self.edges_unbacked:,}   <- must be 0",
        ]
        for label, items in self.samples.items():
            if items:
                lines.append("")
                lines.append(f"  sample {label} (first {min(5, len(items))}):")
                for item in items[:5]:
                    lines.append(f"    {item}")
        for note in self.notes:
            lines.append(f"\n  note: {note}")
        return "\n".join(lines)


def align_biomedical(graph_path: Path | None = None,
                     corpus_path: Path | None = None,
                     check_edges: bool = True,
                     max_samples: int = 25) -> AlignmentReport:
    """
    Align the GRBench biomedical graph against the raw Hetionet corpus.
    """
    graph_path = Path(graph_path) if graph_path else config.graph_json_path("biomedical")
    corpus_path = Path(corpus_path) if corpus_path else (
        config.corpus_dir("biomedical") / "hetionet-v1.0.json.bz2")

    report = AlignmentReport(domain="biomedical", graph_path=graph_path,
                             corpus_path=corpus_path)

    if not corpus_path.exists():
        report.skipped = f"corpus file not found at {corpus_path}"
        return report

    index = load_hetionet_index(corpus_path, with_edges=check_edges)
    report.corpus_nodes = index.node_count
    report.corpus_edges = index.edge_count

    seen_graph_ids: set[str] = set()

    for node in iter_nodes(graph_path):
        report.graph_nodes += 1
        nid = _norm_id(node.node_id)
        kind = _norm_kind(node.node_type)
        seen_graph_ids.add(nid)

        corpus_name = index.nodes.get((kind, nid))
        if corpus_name is None:
            # Either genuinely absent, or present under a different kind -
            # distinguish the two, because they mean different things.
            other_kind = index.id_to_kind.get(nid)
            if other_kind is None:
                report.graph_only_nodes += 1
                if len(report.samples["graph-only nodes"]) < max_samples:
                    report.samples["graph-only nodes"].append(
                        f"{kind}:{nid} ({node.name})")
            else:
                report.kind_mismatches += 1
                if len(report.samples["kind mismatches"]) < max_samples:
                    report.samples["kind mismatches"].append(
                        f"{nid}: graph says {kind}, corpus says {other_kind}")
            continue

        report.nodes_in_both += 1
        report.name_checked += 1
        if _norm_name(corpus_name) != _norm_name(node.name):
            report.name_mismatches += 1
            if len(report.samples["name mismatches"]) < max_samples:
                report.samples["name mismatches"].append(
                    f"{kind}:{nid} graph={node.name!r} corpus={corpus_name!r}")

        if check_edges:
            for relation, targets in (node.neighbors or {}).items():
                for target in targets:
                    report.graph_edges += 1
                    triple = (nid, str(relation), _norm_id(target))
                    if triple in index.edges:
                        report.edges_backed += 1
                    else:
                        report.edges_unbacked += 1
                        if len(report.samples["unbacked edges"]) < max_samples:
                            report.samples["unbacked edges"].append(
                                f"{triple[0]} -[{triple[1]}]-> {triple[2]}")

    report.corpus_only_nodes = report.corpus_nodes - report.nodes_in_both

    if report.corpus_only_nodes > 0:
        report.notes.append(
            f"{report.corpus_only_nodes:,} corpus nodes are absent from the graph. "
            "This is expected - GRBench ships a sampled subgraph, not all of Hetionet."
        )

    return report


def align(domain: str | None = None, **kwargs) -> AlignmentReport:
    """
    Dispatch to the right aligner for a domain.

    Only biomedical has a corpus-level aligner today: Hetionet ships as a
    single self-describing JSON with explicit node and edge lists, so a
    set-comparison is exact. Legal (six relational CSV tables joined by
    foreign keys) and dblp (a 15 GB nested archive) each need their own
    join logic before the same comparison is meaningful, and neither corpus
    is fully downloaded on this machine yet.
    """
    domain = domain or config.ACTIVE_DOMAIN
    if domain == "biomedical":
        return align_biomedical(**kwargs)
    report = AlignmentReport(domain=domain)
    report.skipped = (
        f"no corpus aligner implemented for '{domain}' yet - "
        f"needs domain-specific join logic (see align() docstring)"
    )
    return report


def save_report(report: AlignmentReport, path: Path | None = None) -> Path:
    config.ensure_artifact_dirs()
    path = path or config.REPORTS_DIR / f"alignment_{report.domain}.json"
    path.write_text(json.dumps(report.as_dict(), indent=2))
    return path
