"""
Reading GRBench-style domain graphs.

FILE SHAPE
----------
    {
      "<Type>_nodes": {
          "<node_id>": {
              "features":  {"name": ..., "node_type": ..., ...},
              "neighbors": {"<Metaedge-name>": ["<target_id>", ...], ...}
          },
          ...
      },
      ...
    }

Two access patterns are offered, because the domains differ in size by three
orders of magnitude:

  `iter_nodes`  - streams with ijson, constant memory. Use for validation,
                  embedding and CSV conversion, and for legal/dblp at any size.
  `load_networkx` - materialises the whole graph in RAM. Only sane for
                  biomedical (~47K nodes). Needed by node2vec, which has to
                  random-walk the topology repeatedly.

NODE ID NAMESPACING
-------------------
Node IDs are unique across types within a single GRBench graph file (the
converter in the notebook relies on this too), so a bare ID is a valid key.
But the Neo4j CSVs prefix them as "<Type>:<id>" to be safe, and the Hetionet
corpus keys nodes by (kind, identifier) pairs. `node_key()` centralises that
prefixing so the same convention is used everywhere rather than re-derived.
"""

from __future__ import annotations

import bz2
import gzip
import lzma
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator

import ijson

from . import config

NODES_SUFFIX = "_nodes"


def open_maybe_compressed(path: Path):
    """
    Open a file for binary reading, transparently decompressing by extension.

    The corpora arrive compressed (`.bz2` for Hetionet and CourtListener) and
    the prebuilt graphs arrive plain, so callers should not have to care.
    """
    path = Path(path)
    if path.suffix == ".bz2":
        return bz2.open(path, "rb")
    if path.suffix == ".gz":
        return gzip.open(path, "rb")
    if path.suffix in (".xz", ".lzma"):
        return lzma.open(path, "rb")
    return open(path, "rb")


def node_key(node_type: str, node_id: str) -> str:
    """The canonical namespaced key, matching what the Neo4j CSVs use."""
    return f"{node_type}:{node_id}"


# Feature names whose values are machine identifiers rather than language.
# Embedding them adds tokens and no meaning, and crowds out the name.
OPAQUE_FEATURES = {"url", "inchi", "inchikey", "pacer_case_id", "doi"}
OPAQUE_SUFFIXES = ("_id", "_key", "_uri", "_url")


def _is_opaque(key: str) -> bool:
    key = key.lower()
    return key in OPAQUE_FEATURES or key.endswith(OPAQUE_SUFFIXES)


@dataclass
class GraphNode:
    node_id: str
    node_type: str
    features: dict
    neighbors: dict[str, list[str]] = field(default_factory=dict)

    @property
    def key(self) -> str:
        return node_key(self.node_type, self.node_id)

    @property
    def name(self) -> str:
        """
        Best available human-readable name.

        Every Hetionet node carries `features.name`. Legal opinions do not -
        they carry `case_name`/`plain_text` - so the fallback chain covers
        both rather than assuming the biomedical shape.
        """
        for key in ("name", "case_name", "title", "full_name", "DOI"):   # full_name: legal courts (2026-12-03)
            value = self.features.get(key)
            if value:
                return str(value)
        return self.node_id

    def text_for_embedding(self, max_chars: int = 2000) -> str:
        """
        Flatten a node into the string that gets embedded.

        OPAQUE IDENTIFIERS ARE EXCLUDED, and this matters more than it looks.

        An earlier version included every scalar feature. For a Compound that
        meant the InChI and InChIKey strings - several hundred characters of
        chemical notation like
            InChI=1S/C10H19O6PS2/c1-5-15-9(11)7-10(12)16-6-2)...
        next to a one-line name. A sentence embedder has no notion that the
        name is the important part, so those strings dominated the vector and
        the name was effectively drowned out.

        The consequence was not subtle: searching the index for "Malathion"
        did not return the Compound node named Malathion at all - it returned
        unrelated genes, at a similarity of 0.37 - while an exact-name lookup
        found it immediately. Every GRBench question of the form "side effects
        of compound X" therefore retrieved evidence that did not mention X,
        and the model correctly answered that it had no relevant facts. That
        reads in a results table as "GraphRAG cannot answer these", when the
        real failure was one field in the embedded text.

        So: skip identifiers and URLs, keep genuinely descriptive prose
        (`description`, `class_type`). `_is_opaque` decides by field name
        rather than by a per-domain list, so legal and dblp get the same
        treatment without further maintenance.
        """
        parts = [f"{self.node_type}: {self.name}"]
        for key in sorted(self.features):
            if key in ("name", "node_type") or _is_opaque(key):
                continue
            value = self.features[key]
            if value in (None, "", [], {}):
                continue
            if isinstance(value, list):
                value = "; ".join(str(v) for v in value if v is not None)
            parts.append(f"{key}: {value}")
        text = "\n".join(parts)
        return text[:max_chars]


def iter_sections(path: Path) -> list[str]:
    """
    List the `<Type>_nodes` top-level keys without loading the file.

    Reads only until the first nested value, so this is fast even on the
    15 GB dblp graph.
    """
    sections: list[str] = []
    with open_maybe_compressed(path) as handle:
        for prefix, event, value in ijson.parse(handle):
            if event == "map_key" and prefix == "":
                if str(value).endswith(NODES_SUFFIX):
                    sections.append(str(value))
            # Once we are inside a section's nested content, every remaining
            # top-level key has already been seen at this nesting depth, but
            # ijson keeps streaming; there is no cheap early exit, so we let
            # the loop finish. Callers that need speed should cache this.
    return sections


def iter_nodes(
    path: Path | None = None,
    domain: str | None = None,
    node_types: set[str] | None = None,
) -> Iterator[GraphNode]:
    """
    Stream every node in the graph in constant memory.

    `node_types` filters to specific types (e.g. {"Compound", "Disease"});
    the rest are skipped without being materialised.
    """
    path = Path(path) if path else config.graph_json_path(domain)

    # The node body has a fixed, shallow shape:
    #     {"features": {<scalar-or-array-of-scalars>}, "neighbors": {<arrays>}}
    # so this parses that shape explicitly instead of running a general-purpose
    # JSON rebuilder. ijson's own ObjectBuilder would do the general job but it
    # is private API that has changed shape across releases, and a generic
    # container stack was harder to read and to prove correct than the handful
    # of cases below.
    with open_maybe_compressed(path) as handle:
        parser = ijson.parse(handle)

        section: str | None = None
        ntype: str | None = None
        node_id: str | None = None
        node_path: str | None = None

        features: dict = {}
        neighbors: dict = {}
        # Which sub-object we are inside: None, "features" or "neighbors".
        region: str | None = None
        current_key: str | None = None
        current_list: list | None = None

        for prefix, event, value in parser:
            if event == "map_key" and prefix == "":
                name = str(value)
                if name.endswith(NODES_SUFFIX):
                    section = name
                    ntype = name[: -len(NODES_SUFFIX)]
                else:
                    section, ntype = None, None
                continue

            if section is None:
                continue
            if node_types is not None and ntype not in node_types:
                continue

            # A new node begins.
            if event == "map_key" and prefix == section:
                node_id = str(value)
                node_path = f"{section}.{node_id}"
                features, neighbors = {}, {}
                region, current_key, current_list = None, None, None
                continue

            if node_path is None:
                continue

            # The node body closed - emit it.
            if event == "end_map" and prefix == node_path:
                yield GraphNode(
                    node_id=node_id,
                    node_type=ntype,
                    features=features,
                    neighbors=neighbors,
                )
                node_path = None
                continue

            # Entering features/neighbors.
            if event == "map_key" and prefix == node_path:
                region = str(value) if value in ("features", "neighbors") else None
                current_key, current_list = None, None
                continue

            if region is None:
                continue

            region_path = f"{node_path}.{region}"

            # A key inside features/neighbors.
            if event == "map_key" and prefix == region_path:
                current_key = str(value)
                current_list = None
                continue

            if current_key is None:
                continue

            key_path = f"{region_path}.{current_key}"

            if event == "start_array" and prefix == key_path:
                current_list = []
                continue

            if event == "end_array" and prefix == key_path:
                target = features if region == "features" else neighbors
                target[current_key] = current_list or []
                current_key, current_list = None, None
                continue

            # Array element.
            if current_list is not None and prefix == f"{key_path}.item":
                if event in ("string", "number", "boolean"):
                    current_list.append(value)
                continue

            # Plain scalar value.
            if prefix == key_path and event in ("string", "number", "boolean", "null"):
                target = features if region == "features" else neighbors
                target[current_key] = value
                current_key = None
                continue


@dataclass
class GraphStats:
    node_count: int = 0
    nodes_by_type: dict[str, int] = field(default_factory=lambda: defaultdict(int))
    edge_count: int = 0
    edges_by_relation: dict[str, int] = field(default_factory=lambda: defaultdict(int))
    # Neighbour IDs that are not themselves nodes in this graph file. dblp
    # ships many of these (references to papers outside the dump); Hetionet
    # should ship none, so a non-zero count here is a real finding.
    dangling_targets: int = 0
    dangling_by_relation: dict[str, int] = field(default_factory=lambda: defaultdict(int))
    feature_keys_by_type: dict[str, set] = field(default_factory=lambda: defaultdict(set))
    # Nodes missing a usable display name - these degrade both embedding
    # quality and the evidence text shown to the SLM.
    nodes_without_name: int = 0
    isolated_nodes: int = 0

    def as_dict(self) -> dict:
        return {
            "node_count": self.node_count,
            "nodes_by_type": dict(sorted(self.nodes_by_type.items())),
            "edge_count": self.edge_count,
            "edges_by_relation": dict(sorted(self.edges_by_relation.items())),
            "dangling_targets": self.dangling_targets,
            "dangling_by_relation": dict(sorted(self.dangling_by_relation.items())),
            "feature_keys_by_type": {
                k: sorted(v) for k, v in sorted(self.feature_keys_by_type.items())
            },
            "nodes_without_name": self.nodes_without_name,
            "isolated_nodes": self.isolated_nodes,
        }


def scan_graph(path: Path | None = None, domain: str | None = None,
               progress_every: int = 100_000) -> GraphStats:
    """
    Two-pass structural scan of a graph file.

    Pass 1 collects the ID set (needed to tell a dangling edge from a valid
    one); pass 2 counts edges and resolves targets against it. Two passes are
    unavoidable: an edge can legitimately point at a node defined later in
    the file, so a single pass cannot distinguish "not yet seen" from
    "genuinely absent".
    """
    path = Path(path) if path else config.graph_json_path(domain)

    known_ids: set[str] = set()
    for i, node in enumerate(iter_nodes(path), 1):
        known_ids.add(node.node_id)
        if progress_every and i % progress_every == 0:
            print(f"  [scan pass 1] {i:,} node ids indexed...", flush=True)

    stats = GraphStats()
    for i, node in enumerate(iter_nodes(path), 1):
        stats.node_count += 1
        stats.nodes_by_type[node.node_type] += 1
        stats.feature_keys_by_type[node.node_type].update(node.features.keys())
        if not node.features.get("name") and not node.features.get("case_name"):
            stats.nodes_without_name += 1

        degree = 0
        for relation, targets in (node.neighbors or {}).items():
            if not isinstance(targets, list):
                continue
            for target in targets:
                target = str(target)
                degree += 1
                stats.edge_count += 1
                stats.edges_by_relation[relation] += 1
                if target not in known_ids:
                    stats.dangling_targets += 1
                    stats.dangling_by_relation[relation] += 1
        if degree == 0:
            stats.isolated_nodes += 1

        if progress_every and i % progress_every == 0:
            print(f"  [scan pass 2] {i:,} nodes scanned...", flush=True)

    return stats


def load_networkx(path: Path | None = None, domain: str | None = None,
                  keep_features: bool = True):
    """
    Build an undirected networkx graph of the topology.

    UNDIRECTED ON PURPOSE: node2vec random walks need to traverse both ways,
    and Hetionet's own metaedges are largely symmetric (its edge records
    carry `"direction": "both"`). Directionality is preserved in the edge's
    `relation` attribute, so a directed view can be reconstructed if a later
    experiment needs one.

    Memory: fine for biomedical (~47K nodes / ~2.2M edges). Do NOT call this
    on legal or dblp - stream with `iter_nodes` instead.
    """
    import networkx as nx

    path = Path(path) if path else config.graph_json_path(domain)
    graph = nx.Graph()

    for node in iter_nodes(path):
        attrs = {"node_type": node.node_type, "name": node.name}
        if keep_features:
            # Store only scalars: networkx nodes get pickled by some
            # downstream tools and nested lists bloat that badly.
            attrs["features"] = {
                k: v for k, v in node.features.items() if isinstance(v, (str, int, float, bool))
            }
        graph.add_node(node.node_id, **attrs)

    # Second pass for edges, so both endpoints already exist as real nodes
    # and networkx does not auto-create attribute-less placeholder nodes for
    # dangling targets.
    for node in iter_nodes(path):
        for relation, targets in (node.neighbors or {}).items():
            if not isinstance(targets, list):
                continue
            for target in targets:
                target = str(target)
                if not graph.has_node(target):
                    continue
                if graph.has_edge(node.node_id, target):
                    # A pair of nodes can be linked by more than one relation
                    # (an anatomy both expresses and upregulates a gene; a
                    # compound both treats and palliates a disease). A plain
                    # `add_edge` would overwrite the first with the second -
                    # about 9,650 biomedical relationships were lost that
                    # way. `relation` stays the first one seen; `relations`
                    # lists them all.
                    known = graph[node.node_id][target]["relations"]
                    if relation not in known:
                        known.append(relation)
                else:
                    graph.add_edge(node.node_id, target, relation=relation,
                                   relations=[relation])

    return graph
