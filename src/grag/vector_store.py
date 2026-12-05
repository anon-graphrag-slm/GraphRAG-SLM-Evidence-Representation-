"""
ChromaDB-backed dense vector index over graph nodes.

This is the retrieval substrate for two things:

  1. The **VectorRAG** condition - a pure dense-retrieval baseline that never
     touches the graph topology. It is the control the GraphRAG condition is
     measured against.
  2. **Semantic seed finding** for GraphRAG, replacing the keyword `CONTAINS`
     seed-finder in the original notebook. That keyword version could not
     match a question to a node unless the question literally repeated a
     substring of the node's text, which made GraphRAG look weak for reasons
     that had nothing to do with graph traversal.

WHAT GETS EMBEDDED
------------------
One document per node, built by `GraphNode.text_for_embedding()`: the node's
type, name, and remaining scalar features. Node *text*, not edges - the edges
are what traversal is for, and baking neighbours into the embedded document
would blur the line between the two conditions being compared.

PERSISTENCE
-----------
A `PersistentClient` writes to `data/artifacts/chroma/`. Building the
biomedical index is a few minutes of CPU embedding; persisting means the
notebook pays that once rather than on every kernel restart. `build_index`
is therefore idempotent by default and skips a collection that already has
the expected number of documents.
"""

from __future__ import annotations

import re
import threading
import time
from dataclasses import dataclass
from typing import Iterable, Sequence

from . import config
from .graph_io import iter_nodes


def collection_name(domain: str) -> str:
    """
    Chroma collection names must be 3-512 chars, alphanumeric/underscore/hyphen.
    The domain names used here already satisfy that; prefixing keeps several
    domains side by side in one persistent directory.
    """
    return f"grbench_{domain}"


def _make_embedder_class():
    """
    Build the embedding-function class lazily, at first use.

    It has to subclass `chromadb.api.types.EmbeddingFunction` - Chroma 1.5+
    validates against that protocol and supplies `embed_query`,
    `embed_with_retries` and config (de)serialisation through it; a plain
    duck-typed object fails at query time with a missing `embed_query`.
    Defining it inside a function keeps `import grag.vector_store` from
    pulling in chromadb, so the validation and node2vec code paths stay
    usable in an environment where chromadb is not installed.
    """
    from chromadb.api.types import EmbeddingFunction, Documents, Embeddings

    class SentenceTransformerEmbedder(EmbeddingFunction[Documents]):
        """
        Chroma embedding function wrapping sentence-transformers.

        Chroma ships its own ONNX MiniLM default, but it downloads a separate
        copy of the model and gives no control over batch size or device.
        Using sentence-transformers directly means the *same* embedder
        instance serves both indexing and queries, so vectors are guaranteed
        to come from one model rather than two lookalikes.
        """

        def __init__(self, model_name: str = config.EMBED_MODEL,
                     batch_size: int = config.EMBED_BATCH_SIZE,
                     device: str | None = None):
            from sentence_transformers import SentenceTransformer

            self.model_name = model_name
            self.batch_size = batch_size
            self.device = device or config.EMBED_DEVICE
            # device=None lets sentence-transformers auto-select CUDA.
            self.model = SentenceTransformer(model_name, device=self.device)

        def __call__(self, input: Documents) -> Embeddings:  # noqa: A002
            vectors = self.model.encode(
                list(input),
                batch_size=self.batch_size,
                show_progress_bar=False,
                convert_to_numpy=True,
                # L2-normalise so cosine distance and dot product agree, and
                # the `1 - distance` similarity reported downstream is real.
                normalize_embeddings=True,
            )
            return vectors.tolist()

        @staticmethod
        def name() -> str:
            # Chroma persists this string with the collection and refuses to
            # reopen it with a differently-named function, so it must stay
            # stable across runs.
            return "grag_sentence_transformer"

        def default_space(self):
            return "cosine"

        def get_config(self) -> dict:
            return {"model_name": self.model_name, "batch_size": self.batch_size}

        def describe(self) -> str:
            return f"{self.model_name} on {self.model.device}"

        @staticmethod
        def build_from_config(cfg: dict) -> "SentenceTransformerEmbedder":
            return SentenceTransformerEmbedder(
                model_name=cfg.get("model_name", config.EMBED_MODEL),
                batch_size=cfg.get("batch_size", config.EMBED_BATCH_SIZE),
            )

    return SentenceTransformerEmbedder


_embedder = None

# One query at a time. Chroma's client and the sentence-transformers model
# are shared by every retriever, and the benchmark answers several questions
# at once (`benchmark.run(workers=...)`).
_lock = threading.RLock()


def get_embedder():
    """Lazily construct and cache the embedder (model load is ~2s and ~90MB)."""
    global _embedder
    if _embedder is None:
        _embedder = _make_embedder_class()()
    return _embedder


def get_client():
    import chromadb

    config.ensure_artifact_dirs()
    return chromadb.PersistentClient(path=str(config.CHROMA_DIR))


# HNSW index parameters.
#
# THESE ARE NOT TUNING NICETIES - Chroma's defaults silently break retrieval
# on this graph.
#
# Measured on biomedical (47,031 nodes). Querying for "Malathion", whose node
# sits at cosine 0.766 from the query and is the true nearest neighbour by
# brute force over the same stored vectors:
#
#     max_neighbors=16, ef_search=100 (Chroma default)
#         -> Gene: TST 0.376, Gene: GALNS 0.361, Gene: STH 0.349
#            and Compound: Malathion absent from the top 200.
#     max_neighbors=64, ef_search=400
#         -> Compound: Malathion 0.766  (matches brute force exactly)
#
# The cause is the shape of this data rather than anything exotic: 20,945 of
# the 47,031 nodes are genes whose embedded text is a short, near-identical
# "Gene: SYMBOL" string. They form one very dense cluster, and at M=16 the
# greedy search enters it and cannot escape to the sparse Compound region, so
# it returns confident-looking neighbours that are not the nearest ones.
#
# Nothing about that failure is visible from outside: `get()` returns correct
# documents, the stored embeddings are correct, and the distances reported
# look plausible. It only shows up against a brute-force ranking.
#
# Cost of the higher settings: a slower build and a larger index, both of
# which are one-off. Recall is not optional here.
HNSW_CONFIG = {
    "space": "cosine",       # not Chroma's default L2; the embedder
                             # L2-normalises, so `1 - distance` is a real
                             # cosine similarity in [0, 1].
    "max_neighbors": 64,     # graph connectivity (the "M" parameter)
    "ef_construction": 400,  # candidate breadth while building
    "ef_search": 400,        # candidate breadth per query
}


def get_collection(domain: str | None = None, create: bool = True):
    domain = domain or config.ACTIVE_DOMAIN
    client = get_client()
    name = collection_name(domain)
    kwargs = {"name": name, "embedding_function": get_embedder()}
    if create:
        try:
            return client.get_or_create_collection(
                **kwargs, configuration={"hnsw": dict(HNSW_CONFIG)})
        except TypeError:
            # Older Chroma: HNSW settings go in metadata with `hnsw:` keys.
            return client.get_or_create_collection(
                **kwargs,
                metadata={f"hnsw:{k}": v for k, v in HNSW_CONFIG.items()})
    return client.get_collection(**kwargs)


@dataclass
class BuildResult:
    domain: str
    collection: str
    documents_indexed: int
    skipped_existing: bool
    elapsed_seconds: float

    def render(self) -> str:
        if self.skipped_existing:
            return (f"[skip] vector index '{self.collection}' already holds "
                    f"{self.documents_indexed:,} documents - not rebuilding "
                    f"(pass rebuild=True to force)")
        return (f"[done] indexed {self.documents_indexed:,} nodes into "
                f"'{self.collection}' in {self.elapsed_seconds:.1f}s")


def _batched(iterable: Iterable, size: int):
    batch = []
    for item in iterable:
        batch.append(item)
        if len(batch) >= size:
            yield batch
            batch = []
    if batch:
        yield batch


def build_index(domain: str | None = None, rebuild: bool = False,
                batch_size: int = 1000, limit: int | None = None,
                progress: bool = True) -> BuildResult:
    """
    Embed every node of a domain's graph into the Chroma collection.

    Idempotent: if the collection already holds documents and `rebuild` is
    False, this returns immediately. Set `limit` to index only the first N
    nodes for a fast smoke test.
    """
    domain = domain or config.ACTIVE_DOMAIN
    start = time.time()
    client = get_client()
    name = collection_name(domain)

    if rebuild:
        # Delete, then VERIFY the delete happened.
        #
        # This used to be a bare `except Exception: pass`, on the reasoning
        # that deleting a non-existent collection is harmless. It hid a far
        # worse failure: when the delete did not take effect, the subsequent
        # `add()` upserted into the existing collection. The stored documents
        # and embeddings were updated, but Chroma's HNSW graph was still built
        # over the OLD vectors, and it does not rebuild on update.
        #
        # The result was silent and severe: `get()` returned the new text,
        # brute-force cosine ranked the right node first at 0.77, and
        # `query()` returned unrelated nodes at 0.38 and could not find the
        # right one in its top 200. Every VectorRAG answer was drawn from a
        # stale index while every diagnostic said the data was fine.
        #
        # So: delete, confirm the collection is gone, and refuse to build on
        # top of a stale index rather than produce results nobody can trust.
        try:
            client.delete_collection(name)
        except Exception as exc:  # noqa: BLE001
            # A genuine "not found" is fine; anything else is not.
            if "not" not in str(exc).lower() and "exist" not in str(exc).lower():
                raise RuntimeError(
                    f"Could not delete collection {name!r} for a rebuild: {exc}. "
                    f"Refusing to add on top of it - the HNSW index would keep "
                    f"indexing the old vectors. Delete {config.CHROMA_DIR} "
                    f"manually and retry."
                ) from exc

        surviving = [getattr(c, "name", c) for c in client.list_collections()]
        if name in surviving:
            raise RuntimeError(
                f"Collection {name!r} still exists after delete_collection(). "
                f"Rebuilding on top of it would leave a stale HNSW index that "
                f"silently returns wrong neighbours. Delete "
                f"{config.CHROMA_DIR} manually and retry."
            )

    collection = get_collection(domain)

    existing = collection.count()
    if existing > 0 and not rebuild:
        return BuildResult(domain, name, existing, True, time.time() - start)
    if existing > 0 and rebuild:
        raise RuntimeError(
            f"Collection {name!r} was recreated but already holds {existing:,} "
            f"documents - the delete did not take. Refusing to build a stale "
            f"index; delete {config.CHROMA_DIR} manually and retry."
        )

    indexed = 0

    def node_stream():
        for i, node in enumerate(iter_nodes(domain=domain)):
            if limit is not None and i >= limit:
                return
            yield node

    for batch in _batched(node_stream(), batch_size):
        ids = [n.key for n in batch]
        documents = [n.text_for_embedding() for n in batch]
        metadatas = [
            {
                "node_id": n.node_id,
                "node_type": n.node_type,
                "name": n.name,
            }
            for n in batch
        ]
        collection.add(ids=ids, documents=documents, metadatas=metadatas)
        indexed += len(batch)
        if progress:
            print(f"  [vector index] {indexed:,} nodes embedded...", flush=True)

    return BuildResult(domain, name, indexed, False, time.time() - start)


@dataclass
class Hit:
    node_id: str
    node_type: str
    name: str
    document: str
    score: float          # cosine similarity in [0, 1]; higher is better

    @property
    def key(self) -> str:
        return f"{self.node_type}:{self.node_id}"

    def render(self) -> str:
        return f"[{self.score:.3f}] {self.node_type}: {self.name}"


def search(query: str, domain: str | None = None, top_k: int = 5,
           node_types: Sequence[str] | None = None) -> list[Hit]:
    """
    Dense-retrieve the top_k most similar nodes to a natural-language query.

    `node_types` restricts the search to given types via Chroma's metadata
    filter - useful when a question is known to be about compounds, say, and
    unrestricted search keeps returning genes.
    """
    collection = get_collection(domain, create=False)

    where = None
    if node_types:
        types = list(node_types)
        where = {"node_type": types[0]} if len(types) == 1 else {
            "$or": [{"node_type": t} for t in types]}

    with _lock:
        result = collection.query(
            query_texts=[query],
            n_results=top_k,
            where=where,
            include=["documents", "metadatas", "distances"],
        )

    hits: list[Hit] = []
    # Chroma returns one list per query; we sent exactly one.
    ids = result["ids"][0]
    docs = result["documents"][0]
    metas = result["metadatas"][0]
    dists = result["distances"][0]
    for _id, doc, meta, dist in zip(ids, docs, metas, dists):
        hits.append(Hit(
            node_id=meta.get("node_id", _id),
            node_type=meta.get("node_type", ""),
            name=meta.get("name", ""),
            document=doc or "",
            # Cosine distance -> similarity. Clamped because floating-point
            # error can push a perfect match microscopically below 0.
            score=max(0.0, 1.0 - float(dist)),
        ))
    return hits


_NAME_INDEX: dict[str, dict[str, list[str]]] = {}
_TOKEN_RE = re.compile(r"[a-z0-9]+")

# Single words that are also node names but, in a question, are almost never
# the entity being asked about ("What DISEASE ...", "which GENE ...").
_GENERIC_WORDS = frozenset(
    "a an and are as at be both by can do does for from gene genes disease "
    "diseases compound compounds anatomy symptom symptoms pathway pathways "
    "has have how in is it its kind list many me most number of on or part "
    "parts tell that the there to true false was what when where which who "
    "with you your process function component class side effect effects "
    "illness sickness ailment malady located found present "
    # DBLP question wording (2026-12-02): authors literally named "Authors"
    # and "can you" exist and were taken as seeds.
    "author authors paper papers could inform wrote written".split())


def _name_key(text: str) -> str:
    """Lowercase alphanumeric tokens, single-spaced: 'Gait Disorders, Neurologic' -> 'gait disorders neurologic'."""
    return " ".join(_TOKEN_RE.findall(str(text).lower()))


def _name_index_sqlite(domain: str, collection) -> dict[str, list[str]] | None:
    """
    `name_index` read in one pass straight from Chroma's SQLite file, cached
    on disk.

    WHY: paging with `collection.get(limit, offset)` makes SQLite step past
    every earlier row on each page, so the cost is quadratic. It went
    unnoticed on biomedical's 47k nodes; on DBLP's 11.45M it ran for 3 h
    (14 TB read) without finishing. The result is the same dict, in the same
    order (rows by `embeddings.id`, i.e. insertion order, as `get` returns
    them). Returns None if the file layout is not as expected, and the
    caller then falls back to paging.
    """
    import pickle
    import sqlite3

    path = config.CHROMA_DIR / "chroma.sqlite3"
    if not path.exists():
        return None
    try:
        con = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    except sqlite3.Error:
        return None
    try:
        seg = con.execute(
            "SELECT id FROM segments WHERE collection = ? AND scope = 'METADATA'",
            (str(collection.id),)).fetchone()
        if not seg:
            return None
        count, last = con.execute(
            "SELECT count(*), max(id) FROM embeddings WHERE segment_id = ?",
            (seg[0],)).fetchone()
        signature = (str(collection.id), count, last)
        cache = config.ARTIFACTS_DIR / "name_index" / f"{domain}.pkl"
        if cache.exists():
            try:
                with cache.open("rb") as fh:
                    saved = pickle.load(fh)
                if saved.get("signature") == signature:
                    return saved["index"]
            except Exception:  # noqa: BLE001 - a bad cache is rebuilt
                pass

        index: dict[str, list[str]] = {}
        rows = con.execute(
            "SELECT e.embedding_id, m.string_value FROM embeddings e "
            "JOIN embedding_metadata m ON m.id = e.id "
            "WHERE e.segment_id = ? AND m.key IN ('name', 'node_id') "
            "ORDER BY e.id", (seg[0],))
        current, aliases = None, set()

        def flush():
            for alias in aliases:
                index.setdefault(alias, []).append(current)

        for _id, value in rows:
            if _id != current:
                if current is not None:
                    flush()
                current, aliases = _id, set()
            alias = _name_key(value or "")
            if alias:
                aliases.add(alias)
        if current is not None:
            flush()
    except sqlite3.Error:
        return None
    finally:
        con.close()

    cache.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache.with_suffix(".tmp")
    with tmp.open("wb") as fh:
        pickle.dump({"signature": signature, "index": index}, fh,
                    protocol=pickle.HIGHEST_PROTOCOL)
    tmp.replace(cache)
    return index


def name_index(domain: str | None = None) -> dict[str, list[str]]:
    """
    {normalised name or node id: [chroma ids]} for every node of a domain.

    Read once from the collection's metadata and kept in memory. 47,031
    names is a few MB; the alternative, a metadata query per question, could
    only match a name spelled and capitalised exactly as stored.
    """
    domain = domain or config.ACTIVE_DOMAIN
    if domain not in _NAME_INDEX:
        with _lock:
            collection = get_collection(domain, create=False)
            index = _name_index_sqlite(domain, collection)
            if index is not None:
                _NAME_INDEX[domain] = index
                return index
        index = {}
        with _lock:
            # In pages: one `get` of everything exceeds SQLite's limit on
            # bound variables.
            page, offset = 5000, 0
            while True:
                found = collection.get(include=["metadatas"], limit=page,
                                       offset=offset)
                for _id, meta in zip(found["ids"], found["metadatas"]):
                    meta = meta or {}
                    for alias in {_name_key(meta.get("name", "")),
                                  _name_key(meta.get("node_id", ""))}:
                        if alias:
                            index.setdefault(alias, []).append(_id)
                if len(found["ids"]) < page:
                    break
                offset += page
        _NAME_INDEX[domain] = index
    return _NAME_INDEX[domain]


def lexical_lookup(query: str, domain: str | None = None,
                   max_hits: int = 5, min_len: int = 3,
                   max_words: int = 32) -> list[Hit]:
    """
    Find the nodes a question names, longest name first.

    WHY THIS EXISTS ALONGSIDE DENSE SEARCH

    GRBench questions name their entity explicitly - "Are there any side
    effects of using compound Malathion?" - and the answer depends entirely
    on retrieving *that* node. Dense retrieval is poorly suited to that job:
    it matches on overall sentence similarity, so the boilerplate ("are there
    any side effects of using compound") dominates a single proper noun, and
    the nearest neighbours come back as other side-effect nodes with similar
    spelling (Malabsorption, Malaise) rather than the compound itself.

    HOW IT MATCHES

    Every run of up to `max_words` consecutive words in the question is
    looked up in `name_index`, ignoring case and punctuation, so "Gait
    Disorders, Neurologic", "peripheral nervous system neoplasm" and a bare
    node id such as "D021501" are all found. The longest names win, and a
    match inside a longer match is dropped: "bile duct cancer" is one
    disease, not also the nodes "bile" and "cancer". (The first version
    tried spans of one to three words in four capitalisations and returned
    whichever five Chroma listed first. It missed every longer name and
    could return the fragment instead of the entity.)

    `max_words` was 8 until 2026-12-02. Most DBLP paper titles are longer, so
    a quoted title never matched whole and its fragments matched other nodes
    instead: on the old run the title was in the evidence for 7 of the 45
    questions quoting a title over 8 words, against 15 of 15 for shorter ones.
    """
    domain = domain or config.ACTIVE_DOMAIN
    index = name_index(domain)
    tokens = _TOKEN_RE.findall(str(query).lower())

    matches: list[tuple[int, int, str]] = []       # (start, end, key)
    covered: set[int] = set()
    for size in range(min(max_words, len(tokens)), 0, -1):
        for start in range(len(tokens) - size + 1):
            span = range(start, start + size)
            if covered.intersection(span):
                continue
            key = " ".join(tokens[start:start + size])
            if len(key) < min_len or key not in index:
                continue
            # Spans made only of generic words ("can you", "authors") are
            # question wording, not an entity. Was single words only until 2026-12-02.
            if all(w in _GENERIC_WORDS for w in tokens[start:start + size]):
                continue
            matches.append((start, start + size, key))
            covered.update(span)
    if not matches:
        return []

    # Longest first; ties in question order.
    matches.sort(key=lambda m: (-(m[1] - m[0]), m[0]))
    chroma_ids = [i for _, _, key in matches for i in index[key]][:max_hits]
    with _lock:
        found = get_collection(domain, create=False).get(
            ids=chroma_ids, include=["documents", "metadatas"])
    by_id = dict(zip(found["ids"], zip(found["documents"], found["metadatas"])))
    hits: list[Hit] = []
    for _id in chroma_ids:
        if _id not in by_id:
            continue
        doc, meta = by_id[_id]
        meta = meta or {}
        hits.append(Hit(
            node_id=meta.get("node_id", _id),
            node_type=meta.get("node_type", ""),
            name=meta.get("name", ""),
            document=doc or "",
            # An exact name match is a stronger signal than any cosine score,
            # so it sorts above every dense hit.
            score=1.0,
        ))
    return hits


def embed(texts: Sequence[str]):
    """Unit-length embeddings of `texts` as a numpy array, one row each."""
    import numpy as np

    with _lock:
        return np.asarray(get_embedder()(list(texts)), dtype=float)


def seed_search(query: str, domain: str | None = None, top_k: int = 3,
                max_exact: int = 4) -> list[Hit]:
    """
    The nodes a traversal should start from.

    The entities the question names (up to `max_exact`), and only when it
    names none, the `top_k` nearest nodes by dense similarity. `hybrid_search`
    always fills up to `top_k`, which is right for a list of passages but
    wrong for seeds: asked about gene ENTPD2 it added ENTHD2 and DENND2D,
    look-alike symbols that then took two thirds of the traversal budget.
    """
    hits = lexical_lookup(query, domain=domain, max_hits=max_exact)
    return hits or search(query, domain=domain, top_k=top_k)


def hybrid_search(query: str, domain: str | None = None, top_k: int = 5,
                  node_types: Sequence[str] | None = None) -> list[Hit]:
    """
    Exact name matches first, then dense hits to fill the remaining slots.

    This is the seed finder the retrieval conditions should use. Pure dense
    search misses explicitly named entities; pure lexical search misses
    paraphrased questions. Together they cover both.
    """
    hits = lexical_lookup(query, domain=domain, max_hits=top_k)
    seen = {h.key for h in hits}

    if len(hits) < top_k:
        for hit in search(query, domain=domain, top_k=top_k * 2,
                          node_types=node_types):
            if hit.key in seen:
                continue
            hits.append(hit)
            seen.add(hit.key)
            if len(hits) >= top_k:
                break
    return hits[:top_k]


def get_nodes(node_ids: Sequence[str], domain: str | None = None) -> list[Hit]:
    """
    The indexed documents for specific graph node ids, in the order given.

    For retrievers that choose nodes by something other than text similarity
    (node2vec neighbours) and then need their text. Ids without a document
    are skipped. `score` is 0: these were not ranked against a query.
    """
    if not node_ids:
        return []
    collection = get_collection(domain, create=False)
    with _lock:
        found = collection.get(where={"node_id": {"$in": list(node_ids)}},
                               include=["documents", "metadatas"])
    by_id = {}
    for _id, doc, meta in zip(found["ids"], found["documents"], found["metadatas"]):
        meta = meta or {}
        by_id[meta.get("node_id", _id)] = Hit(
            node_id=meta.get("node_id", _id), node_type=meta.get("node_type", ""),
            name=meta.get("name", ""), document=doc or "", score=0.0)
    return [by_id[n] for n in node_ids if n in by_id]


def similarity(query: str, node_ids: Sequence[str],
               domain: str | None = None) -> dict[str, float]:
    """Cosine similarity between a query and each given node's stored embedding."""
    import numpy as np

    if not node_ids:
        return {}
    collection = get_collection(domain, create=False)
    with _lock:
        found = collection.get(where={"node_id": {"$in": list(node_ids)}},
                               include=["embeddings", "metadatas"])
        query_vector = np.asarray(get_embedder()([query])[0], dtype=float)
    query_vector /= np.linalg.norm(query_vector) or 1.0
    scores = {}
    for _id, vector, meta in zip(found["ids"], found["embeddings"], found["metadatas"]):
        vector = np.asarray(vector, dtype=float)
        scores[(meta or {}).get("node_id", _id)] = float(
            vector @ query_vector / (np.linalg.norm(vector) or 1.0))
    return scores


def index_stats(domain: str | None = None) -> dict:
    domain = domain or config.ACTIVE_DOMAIN
    try:
        collection = get_collection(domain, create=False)
    except Exception as exc:
        return {"domain": domain, "exists": False, "error": str(exc)}
    return {
        "domain": domain,
        "exists": True,
        "collection": collection_name(domain),
        "count": collection.count(),
        "path": str(config.CHROMA_DIR),
        "embed_model": config.EMBED_MODEL,
    }
