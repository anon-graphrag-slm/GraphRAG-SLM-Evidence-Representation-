"""
node2vec structural embeddings over the knowledge graph.

WHY THIS EXISTS IN THIS PROJECT
-------------------------------
The dense index in `vector_store.py` embeds each node's *text*. Two nodes
with similar descriptions land near each other even if nothing in the graph
connects them. node2vec is the complement: it embeds each node's *position
in the topology*, so two nodes land near each other when they sit in similar
neighbourhoods, regardless of what their text says.

That gives the experiment a third kind of retrieval to compare, and a
concrete way to test whether graph structure carries signal that text
retrieval alone misses - which is the project's central question.

IMPLEMENTATION CHOICE
---------------------
Walks are generated here rather than with the `node2vec` PyPI package. That
package materialises every walk in a Python list of lists before training
(for this graph: 47K nodes x 10 walks x 80 steps = 37.6M strings, several GB)
and its transition-probability precomputation is O(sum of squared degrees),
which is punishing on Hetionet's hub genes - some have over 10,000
neighbours.

PERFORMANCE
-----------
Walk generation is single-threaded Python and is the bottleneck: gensim's
training workers finish their share and wait on it. Three changes took a
full biomedical run from roughly 96 minutes to about 8, measured on this
machine (47,031 nodes / 2,107,709 undirected edges, walk_length=40,
num_walks=10, epochs=5):

  1. **Walk once, not once per pass.** gensim restarts its corpus on every
     pass - a vocabulary scan plus one per epoch - so a re-iterable that
     regenerates walks was doing 6x the necessary walking. `write_walks`
     generates them once to a temp file and training reads it back with
     `corpus_file=`. (~6x)
  2. **Bounded candidate sets.** The exact second-order transition is
     O(degree); `max_candidates` caps how many neighbours are weighted.
     (~7x on this degree distribution)
  3. **Flattened adjacency.** `list(graph.neighbors(n))` rebuilt a list from
     a networkx AtlasView on every step; plain lists and sets are built once
     in `WalkCorpus.__init__`. (~2x)

Points 2 and 3 are exact-for-speed trades only in case 2; see
`Node2VecParams.max_candidates` for what that approximation costs.

ON A GPU
--------
With a CUDA GPU present (`Node2VecParams.device`, default from
`config.NODE2VEC_DEVICE`) both stages run there in PyTorch instead: every
walk of a round advances one step at a time as a single tensor operation,
and skip-gram with negative sampling is trained on batches of walks. gensim
has no GPU path, so this is a second trainer, not the same one moved over.
What differs, and should be said when the vectors are reported:

  * The walk transition is **exact**. Candidates are drawn by rejection
    sampling, which costs the same at a hub as anywhere else, so
    `max_candidates` is not needed and is ignored.
  * The objective and its settings follow gensim's defaults (5 negatives
    drawn from counts^0.75, frequent-node subsampling at 1e-3, a shrinking
    window), but the optimiser is Adam over batches rather than per-pair
    SGD, so the vectors are comparable in kind and not numerically equal.

Reading the graph into tensors and writing the vectors out still happen on
the CPU; `load()` and `most_similar()` are unchanged.

THE p AND q PARAMETERS
----------------------
node2vec's second-order walk interpolates between two notions of similarity:

  * **q > 1** keeps the walk local (BFS-like), so embeddings encode
    *structural role* - nodes with similar immediate neighbourhoods.
  * **q < 1** lets the walk wander outward (DFS-like), so embeddings encode
    *community* - nodes in the same region of the graph.

For retrieval seeded by a question about related entities, community
structure is the more useful signal, so the default is q=0.5. p=1 leaves
backtracking unbiased. These are defaults, not conclusions - `train()` takes
both, and comparing settings is a reasonable experiment in its own right.
"""

from __future__ import annotations

import json
import os
import random
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path

from . import config


@dataclass
class Node2VecParams:
    dimensions: int = 128
    walk_length: int = 80
    num_walks: int = 10
    p: float = 1.0          # return parameter
    q: float = 0.5          # in-out parameter; <1 favours outward exploration
    window: int = 10
    min_count: int = 0      # keep every node; a node seen once still needs a vector
    epochs: int = 5
    # gensim training threads: one per core of whatever this runs on. Speed
    # only - it is not a property of the vectors that come out.
    workers: int = field(default_factory=lambda: os.cpu_count() or 1)
    seed: int = 42
    # Cap on how many neighbours are weighted at each second-order step.
    #
    # The exact node2vec transition is O(degree) per step, and this graph
    # averages ~90 neighbours per node with hub genes above 10,000. Weighting
    # every neighbour made a full run take tens of minutes, almost all of it
    # in the single-threaded Python walk generator while gensim's workers sat
    # idle. Sampling a bounded candidate set first makes the cost per step
    # constant.
    #
    # This is an approximation, and worth stating as one in the write-up: for
    # a node with 10,000 neighbours, the p/q bias is applied within a random
    # 100-neighbour subset rather than across all of them. The walk
    # distribution it induces is very close, because the p/q weights only
    # distinguish three cases (back, shared-neighbour, further) and a random
    # subset preserves their relative proportions in expectation. Set to 0 to
    # disable and compute the exact transition.
    max_candidates: int = 100
    # "cuda" trains with the PyTorch trainer below, "cpu" with gensim. Unlike
    # `workers` this does shape the vectors - see ON A GPU in the module
    # docstring - so it is saved with them.
    device: str = field(default_factory=lambda: _default_device())

    def as_dict(self) -> dict:
        return dict(self.__dict__)


def _default_device() -> str:
    if config.NODE2VEC_DEVICE:
        return config.NODE2VEC_DEVICE
    try:
        import torch
    except ImportError:
        return "cpu"
    return "cuda" if torch.cuda.is_available() else "cpu"


def _model_settings(params: Node2VecParams) -> dict:
    """The parameters that shape the vectors - everything except `workers`."""
    return {k: v for k, v in params.as_dict().items() if k != "workers"}


class WalkCorpus:
    """
    A re-iterable stream of random walks.

    gensim's Word2Vec restarts its corpus on every pass - one vocabulary scan
    plus one per epoch - so it needs a re-iterable, not a one-shot generator.

    Regenerating walks on each `__iter__` satisfies that and keeps memory
    flat, but it means the walk generator runs `epochs + 1` times. Walk
    generation is single-threaded Python and is the bottleneck here (gensim's
    own training threads finish early and wait), so with the default 5 epochs
    that is six times more walking than the algorithm needs.

    `write_walks` below generates the walks **once** to a file instead, and
    training reads that back with gensim's `LineSentence`. Memory stays flat,
    the walks stay identical across epochs (which is what node2vec actually
    specifies), and the cost drops by roughly the number of passes.
    """

    def __init__(self, graph, params: Node2VecParams):
        self.graph = graph
        self.params = params
        self.nodes = list(graph.nodes())
        self._epoch = 0

        # Flatten the adjacency once, up front.
        #
        # `list(graph.neighbors(n))` builds a fresh list from a networkx
        # AtlasView on *every* step of *every* walk - tens of millions of
        # allocations, and it dominated the walk cost. Materialising plain
        # lists (for sampling) and sets (for the O(1) "is this a neighbour of
        # the previous node" test) turns each step into dict lookups.
        # Costs roughly 2 x |E| references, which is fine for the domains
        # small enough to be walked in memory at all.
        self._adj: dict = {}
        self._adj_set: dict = {}
        for node in self.nodes:
            neighbours = list(graph.neighbors(node))
            self._adj[node] = neighbours
            self._adj_set[node] = set(neighbours)

    def __iter__(self):
        params = self.params
        # Vary the seed per epoch so epochs see different walks, but keep it
        # derived from the base seed so the whole run stays reproducible.
        rng = random.Random(params.seed + self._epoch)
        self._epoch += 1

        order = list(self.nodes)
        rng.shuffle(order)

        for _ in range(params.num_walks):
            for start in order:
                yield self._walk(start, rng)

    def write_walks(self, path: Path, progress_every: int = 100_000) -> int:
        """
        Generate every walk once and write it to `path`, one walk per line.

        Returns the number of walks written. The file is plain whitespace-
        separated text, which is exactly what `gensim.models.word2vec
        .LineSentence` consumes.
        """
        params = self.params
        rng = random.Random(params.seed)
        order = list(self.nodes)
        rng.shuffle(order)

        written = 0
        with open(path, "w", encoding="utf-8") as handle:
            for _ in range(params.num_walks):
                for start in order:
                    handle.write(" ".join(self._walk(start, rng)))
                    handle.write("\n")
                    written += 1
                    if progress_every and written % progress_every == 0:
                        print(f"  [node2vec] {written:,} walks written...",
                              flush=True)
        return written

    def _walk(self, start, rng: random.Random) -> list[str]:
        adj = self._adj
        adj_set = self._adj_set
        p, q = self.params.p, self.params.q
        length = self.params.walk_length
        cap = self.params.max_candidates
        first_order = (p == 1.0 and q == 1.0)
        inv_p, inv_q = 1.0 / p, 1.0 / q
        choice, sample, choices = rng.choice, rng.sample, rng.choices

        neighbours = adj[start]
        if not neighbours:
            return [str(start)]
        walk = [start, choice(neighbours)]

        while len(walk) < length:
            current = walk[-1]
            neighbours = adj[current]
            if not neighbours:
                break

            if first_order:
                # Uniform first-order walk (DeepWalk); skip the weight maths.
                walk.append(choice(neighbours))
                continue

            # Bound the candidate set before weighting - see `max_candidates`.
            if cap and len(neighbours) > cap:
                neighbours = sample(neighbours, cap)

            # Second-order node2vec transition weights, computed on the fly:
            #   1/p  to step back to where we came from
            #   1    to a neighbour of the previous node (distance stays 1)
            #   1/q  to anything further away
            previous = walk[-2]
            prev_neighbours = adj_set[previous]
            weights = [
                inv_p if candidate == previous
                else 1.0 if candidate in prev_neighbours
                else inv_q
                for candidate in neighbours
            ]
            walk.append(choices(neighbours, weights=weights, k=1)[0])

        return [str(n) for n in walk]


# gensim's Word2Vec defaults, which the CPU path uses without naming them.
# The GPU trainer has to spell them out to optimise the same objective.
NEGATIVES = 5
NOISE_EXPONENT = 0.75
SUBSAMPLE = 1e-3
# Walks per optimiser step, and Adam's step size. A step scores about
# 2 x walks x walk_length x window slots, roughly half of them real pairs -
# some 350,000 slots at the notebook's settings. The number of steps is
# therefore walks / 512 per epoch: thousands on a real graph, but a graph of
# a few hundred nodes gets too few to train on without lowering this.
WALKS_PER_STEP = 512
LEARNING_RATE = 0.01


def _adjacency_tensors(graph, device):
    """
    The graph as CSR tensors: (node list, row pointers, neighbour indices).

    Neighbours are sorted within each row, which makes `row * n + neighbour`
    increasing over the whole array - `_walks_torch` relies on that to test
    for an edge with a binary search.
    """
    import torch

    nodes = list(graph.nodes())
    index = {node: i for i, node in enumerate(nodes)}
    rowptr, col = [0], []
    for node in nodes:
        col.extend(sorted(index[other] for other in graph.neighbors(node)))
        rowptr.append(len(col))
    return (nodes,
            torch.tensor(rowptr, dtype=torch.long, device=device),
            torch.tensor(col, dtype=torch.long, device=device))


def _walks_torch(rowptr, col, params: Node2VecParams, generator):
    """
    Every walk, as one (nodes x num_walks, walk_length) tensor of node
    indices. A walk that reaches a node with no neighbours is padded with -1.

    All walks of a round take each step together. The second-order step uses
    rejection sampling: propose a neighbour uniformly, accept it with
    probability weight / largest weight, and propose again for the walks
    that were refused. That draws from exactly the node2vec transition
    without ever weighting a whole neighbour list, so a hub with 10,000
    neighbours costs the same as a leaf.
    """
    import torch

    device = rowptr.device
    n = rowptr.numel() - 1
    degree = rowptr[1:] - rowptr[:-1]
    edge_keys = torch.repeat_interleave(
        torch.arange(n, device=device), degree) * n + col
    inv_p, inv_q = 1.0 / params.p, 1.0 / params.q
    ceiling = max(inv_p, 1.0, inv_q)

    def uniform_neighbour(nodes):
        span = degree[nodes]
        offset = (torch.rand(nodes.numel(), device=device,
                             generator=generator) * span).long()
        # rand() is below 1, but the product can still round up to `span`.
        return col[rowptr[nodes] + torch.minimum(offset, span - 1)]

    rounds = []
    for _ in range(params.num_walks):
        walk = torch.full((n, params.walk_length), -1, dtype=torch.long,
                          device=device)
        walk[:, 0] = torch.randperm(n, device=device, generator=generator)
        for step in range(1, params.walk_length):
            rows = (walk[:, step - 1] >= 0).nonzero().squeeze(1)
            current = walk[rows, step - 1]
            has_next = degree[current] > 0
            rows, current = rows[has_next], current[has_next]
            if rows.numel() == 0:
                break
            if step == 1:
                walk[rows, step] = uniform_neighbour(current)
                continue

            previous = walk[rows, step - 2]
            pending = torch.arange(rows.numel(), device=device)
            while pending.numel():
                candidate = uniform_neighbour(current[pending])
                came_from = previous[pending]
                # 1/p to step back, 1 to a neighbour of the previous node,
                # 1/q to anything further away - as in WalkCorpus._walk.
                key = came_from * n + candidate
                slot = torch.searchsorted(edge_keys, key).clamp_(
                    max=edge_keys.numel() - 1)
                weight = torch.full_like(key, inv_q, dtype=torch.float)
                weight[edge_keys[slot] == key] = 1.0
                weight[candidate == came_from] = inv_p
                accepted = torch.rand(pending.numel(), device=device,
                                      generator=generator) * ceiling < weight
                walk[rows[pending[accepted]], step] = candidate[accepted]
                pending = pending[~accepted]
        rounds.append(walk)
    return torch.cat(rounds)


def _skipgram_torch(walks, node_count: int, params: Node2VecParams, generator):
    """
    Skip-gram with negative sampling over `walks`; returns the node vectors
    as a (node_count, dimensions) tensor.

    The objective is gensim's: frequent nodes are thinned out of each walk
    first, each centre node sees a window drawn between 1 and `window`, and
    every true pair is contrasted with NEGATIVES nodes drawn by frequency.
    """
    import torch
    import torch.nn.functional as F

    device = walks.device
    counts = torch.bincount(walks[walks >= 0], minlength=node_count).float()
    frequency = (counts / counts.sum()).clamp_(min=1e-12)
    keep = ((frequency / SUBSAMPLE).sqrt() + 1) * (SUBSAMPLE / frequency)
    noise = counts.pow(NOISE_EXPONENT)

    # word2vec's initialisation: small input vectors, zero output vectors.
    # One extra row at index `node_count` stands in for "no node here".
    padding = node_count
    centre_vectors = torch.nn.Embedding(node_count + 1, params.dimensions,
                                        device=device)
    context_vectors = torch.nn.Embedding(node_count + 1, params.dimensions,
                                         device=device)
    with torch.no_grad():
        centre_vectors.weight.copy_(
            (torch.rand(centre_vectors.weight.shape, device=device,
                        generator=generator) - 0.5) / params.dimensions)
        context_vectors.weight.zero_()
    # Dense Adam: both tables together are a few tens of MB for any graph
    # small enough to walk in memory, and sparse gradients were seven times
    # slower here once half the slots point at the padding row.
    optimiser = torch.optim.Adam(
        list(centre_vectors.parameters()) + list(context_vectors.parameters()),
        lr=LEARNING_RATE)

    window = min(params.window, walks.shape[1] - 1)
    for _ in range(params.epochs):
        order = torch.randperm(walks.shape[0], device=device, generator=generator)
        for chunk in order.split(WALKS_PER_STEP):
            batch = walks[chunk]
            kept = (batch >= 0) & (
                torch.rand(batch.shape, device=device, generator=generator)
                < keep[batch.clamp(min=0)])
            # Close the gaps subsampling leaves, as gensim does by dropping
            # the node from the sentence: survivors slide left, in order.
            slide = torch.argsort((~kept).to(torch.uint8), dim=1, stable=True)
            batch = batch.gather(1, slide).masked_fill(~kept.gather(1, slide), -1)

            # Every (position, gap) slot is scored, and the slots that are
            # not a real pair - past the end of a walk, or beyond the window
            # drawn for that centre - are pointed at the padding row and
            # given no weight. Selecting only the real pairs would be less
            # work per step, but their number changes every step, and tensors
            # of ever-changing size fragment the GPU allocator until it holds
            # most of the card (11 GB reserved for 3 GB in use, measured).
            reach = torch.randint(1, params.window + 1, batch.shape,
                                  device=device, generator=generator)
            centres, contexts, real = [], [], []
            for gap in range(1, window + 1):
                left, right = batch[:, :-gap], batch[:, gap:]
                both = (left >= 0) & (right >= 0)
                centres += [left, right]
                contexts += [right, left]
                real += [both & (reach[:, :-gap] >= gap),
                         both & (reach[:, gap:] >= gap)]
            real = torch.cat([part.reshape(-1) for part in real])
            if not real.any():
                continue
            centre = torch.cat([part.reshape(-1) for part in centres])
            context = torch.cat([part.reshape(-1) for part in contexts])
            centre = centre.masked_fill(~real, padding)
            context = context.masked_fill(~real, padding)
            negatives = torch.multinomial(
                noise, centre.numel() * NEGATIVES, replacement=True,
                generator=generator).view(-1, NEGATIVES)
            negatives = negatives.masked_fill(~real.unsqueeze(1), padding)

            vector = centre_vectors(centre)
            positive = (vector * context_vectors(context)).sum(-1)
            negative = torch.bmm(context_vectors(negatives),
                                 vector.unsqueeze(-1)).squeeze(-1)
            per_pair = -(F.logsigmoid(positive)
                         + F.logsigmoid(-negative).sum(-1))
            loss = (per_pair * real).sum() / real.sum()
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()

    return centre_vectors.weight.detach()[:node_count]


def _train_torch(graph, params: Node2VecParams, device: str | None = None):
    """Walk and train on `device`; returns (node ids as str, vector matrix)."""
    import torch

    device = device or params.device
    generator = torch.Generator(device=device).manual_seed(params.seed)
    nodes, rowptr, col = _adjacency_tensors(graph, device)

    walk_start = time.time()
    walks = _walks_torch(rowptr, col, params, generator)
    print(f"[node2vec] {walks.shape[0]:,} walks generated in "
          f"{time.time() - walk_start:.0f}s; training...", flush=True)
    matrix = _skipgram_torch(walks, len(nodes), params, generator)
    return [str(node) for node in nodes], matrix.float().cpu().numpy()


@dataclass
class Node2VecResult:
    model_path: Path
    params: Node2VecParams
    node_count: int
    elapsed_seconds: float
    reused_existing: bool = False

    def render(self) -> str:
        if self.reused_existing:
            return (f"[skip] node2vec: reusing {self.node_count:,} existing "
                    f"node vectors ({self.params.dimensions}d) from "
                    f"{self.model_path}\n"
                    f"       pass rebuild=True to retrain (~9 min)")
        return (f"[done] node2vec: {self.node_count:,} node vectors "
                f"({self.params.dimensions}d) in {self.elapsed_seconds:.1f}s\n"
                f"       saved to {self.model_path}")


def model_path(domain: str | None = None) -> Path:
    domain = domain or config.ACTIVE_DOMAIN
    return config.EMBEDDINGS_DIR / f"node2vec_{domain}.kv"


def _train_gensim(graph, params: Node2VecParams):
    """Walk in Python, train with gensim on the CPU; returns KeyedVectors."""
    from gensim.models import Word2Vec

    print(f"[node2vec] walking (p={params.p}, q={params.q}, "
          f"{params.num_walks} walks x {params.walk_length} steps, "
          f"max_candidates={params.max_candidates})...", flush=True)

    corpus = WalkCorpus(graph, params)

    # Walks go to a temporary file and are read back for every gensim pass,
    # rather than being regenerated per pass. See WalkCorpus.write_walks.
    # The file is deleted afterwards; it runs to a few hundred MB on
    # biomedical at the default settings.
    walk_start = time.time()
    with tempfile.NamedTemporaryFile("w", suffix=".walks.txt",
                                     delete=False) as handle:
        walks_path = Path(handle.name)
    try:
        count = corpus.write_walks(walks_path)
        print(f"[node2vec] {count:,} walks written in "
              f"{time.time() - walk_start:.0f}s "
              f"({walks_path.stat().st_size / 1e6:.0f} MB); training...",
              flush=True)

        model = Word2Vec(
            corpus_file=str(walks_path),
            vector_size=params.dimensions,
            window=params.window,
            min_count=params.min_count,
            sg=1,           # skip-gram: the formulation node2vec specifies
            workers=params.workers,
            epochs=params.epochs,
            seed=params.seed,
        )
    finally:
        walks_path.unlink(missing_ok=True)
    return model.wv


def train(graph=None, domain: str | None = None,
          params: Node2VecParams | None = None,
          save: bool = True, rebuild: bool = False) -> Node2VecResult:
    """
    Train node2vec and save the resulting keyed vectors.

    Pass an already-loaded networkx graph to avoid re-reading the JSON; the
    traversal backend (`graph_backend.NetworkXBackend.graph`) holds one.

    Idempotent by default, matching `vector_store.build_index`: a full run
    takes about nine minutes on biomedical, so re-running the notebook
    top-to-bottom should not silently repeat it. Pass `rebuild=True` (or
    delete the .kv file) to retrain - which you must do after changing any
    parameter, since the saved vectors would otherwise no longer match the
    `params` you think produced them.
    """
    domain = domain or config.ACTIVE_DOMAIN
    params = params or Node2VecParams()
    config.ensure_artifact_dirs()
    start = time.time()

    existing = model_path(domain)
    if existing.exists() and not rebuild:
        from gensim.models import KeyedVectors

        vectors = KeyedVectors.load(str(existing))
        saved_params = params
        params_file = existing.with_suffix(".params.json")
        if params_file.exists():
            stored = json.loads(params_file.read_text())
            stored.pop("domain", None)
            # Vectors saved before the GPU trainer existed came from gensim.
            stored.setdefault("device", "cpu")
            # Report the parameters the vectors on disk were ACTUALLY trained
            # with, not the ones just passed in - otherwise a caller who
            # changed p or q would be told their new settings were used when
            # the old vectors were simply reloaded.
            known = {f for f in Node2VecParams().as_dict()}
            saved_params = Node2VecParams(
                **{k: v for k, v in stored.items() if k in known})
            if _model_settings(saved_params) != _model_settings(params):
                print("[node2vec] NOTE: existing vectors were trained with "
                      "different parameters than the ones passed here.")
                print(f"           on disk : {saved_params.as_dict()}")
                print("           pass rebuild=True to retrain with the new ones.")
        return Node2VecResult(
            model_path=existing, params=saved_params,
            node_count=len(vectors), elapsed_seconds=time.time() - start,
            reused_existing=True,
        )

    if graph is None:
        from .graph_io import load_networkx
        print(f"[node2vec] loading '{domain}' graph...", flush=True)
        graph = load_networkx(domain=domain)

    print(f"[node2vec] {graph.number_of_nodes():,} nodes, "
          f"{graph.number_of_edges():,} edges", flush=True)
    if params.device != "cpu":
        from gensim.models import KeyedVectors

        print(f"[node2vec] walking on {params.device} (p={params.p}, "
              f"q={params.q}, {params.num_walks} walks x "
              f"{params.walk_length} steps, exact transition)...", flush=True)
        keys, matrix = _train_torch(graph, params)
        # Stored in gensim's format so `load` and `most_similar` do not care
        # which trainer produced the vectors.
        vectors = KeyedVectors(vector_size=params.dimensions)
        vectors.add_vectors(keys, matrix)
    else:
        vectors = _train_gensim(graph, params)

    path = model_path(domain)
    if save:
        vectors.save(str(path))
        # Save the parameters beside the vectors: a set of embeddings whose
        # p/q/walk settings are unknown cannot be reported in a write-up.
        path.with_suffix(".params.json").write_text(
            json.dumps({"domain": domain, **params.as_dict()}, indent=2))

    return Node2VecResult(
        model_path=path,
        params=params,
        node_count=len(vectors),
        elapsed_seconds=time.time() - start,
    )


def load(domain: str | None = None):
    """Load previously trained vectors."""
    from gensim.models import KeyedVectors

    path = model_path(domain)
    if not path.exists():
        raise FileNotFoundError(
            f"No node2vec vectors at {path} - run grag.node2vec.train() first"
        )
    return KeyedVectors.load(str(path))


def most_similar(node_id: str, domain: str | None = None, top_k: int = 10,
                 vectors=None, graph=None) -> list[tuple[str, str, float]]:
    """
    Structurally most-similar nodes to a given node.

    Returns (node_id, name, similarity). `graph` is optional and only used to
    resolve display names; without it the IDs are returned bare.
    """
    vectors = vectors if vectors is not None else load(domain)
    if node_id not in vectors:
        raise KeyError(f"{node_id!r} has no node2vec vector")

    results = []
    for other, score in vectors.most_similar(node_id, topn=top_k):
        name = ""
        if graph is not None and graph.has_node(other):
            name = graph.nodes[other].get("name", "")
        results.append((other, name, float(score)))
    return results
