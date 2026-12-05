"""
The serialisation sweep: the same frozen GraphRAG evidence written five ways.

The old ablation compared "nodes + edges" with "nodes only". Removing the
edges removed facts as well as structure, so its +17 points could not be
attributed to either. Here the BFS evidence is fixed (`frozen.py`) and only
the block of relationships is rewritten; the property lines, the
relationship counts and the path tallies around it are byte-identical in all
five conditions.

  S1  structured   the GraphRAG evidence exactly as the main table uses it:
                   (Type: A) --[RELATION]--> (Type: B)
  S2  triples      (Type: A | RELATION | Type: B)
  S3  sentences    The compound Metformin treats the disease type 2 diabetes.
  S4  entities     the entities of those relationships, one per line, and no
                   relationships: (Type: A)
  S5  corrupted    S1's format, with the tails shuffled within each relation
                   type, so the lines look the same and say the wrong thing

Each pair differs in one thing:

  S3 - S4   relational content: do the facts on the edges help?
  S1 - S3   format: does graph notation help beyond the same facts in prose?
  S1 - S2   arrow notation against a plain structured listing
  S1 - S5   use: does the model read what the relations say?

`corrupt_edges` reports how many edges actually changed: a relation type
with one edge cannot be shuffled, and a shuffled edge that happens to exist
in the graph is shuffled again (the frozen file holds every edge among the
retrieved nodes, which is the whole graph as far as these nodes go).
"""

from __future__ import annotations

import random
import re

from .retrieval import edge_line, render_parts

CONDITIONS = ("S1", "S2", "S3", "S4", "S5", "S4L", "S5R")
NAMES = {"S1": "sweep_s1_structured", "S2": "sweep_s2_triples",
         "S3": "sweep_s3_sentences", "S4": "sweep_s4_entities",
         "S5": "sweep_s5_corrupted",
         # Added 2026-12-04 in response to review (confound controls for RQ2):
         #   S4L  S1 with every relation's verb replaced by RELATED_TO
         #        (COMPOUND_RELATED_TO_SIDE_EFFECT), in the
         #        edges, the count lines and the path summaries: the same
         #        entities, structure and (near) length, no relation meaning.
         #   S5R  S1 with every relation's verb swapped for another verb of the
         #        domain (fixed seeded derangement, see build_relabel), applied
         #        consistently everywhere; entities and their types untouched,
         #        so the gold answer stays in the evidence.
         "S4L": "sweep_s4l_related", "S5R": "sweep_s5r_relabel"}
GENERIC_RELATION = "RELATED_TO"

# legal and dblp name a relationship after the node it points to; written as
# words it needs a verb. (head type, RELATION) -> verb phrase.
NEO4J_VERBS = {
    ("court", "DOCKET"): "has the docket",
    ("docket", "COURT"): "was filed in the court",
    ("docket", "OPINION_CLUSTER"): "has the opinion cluster",
    ("opinion_cluster", "DOCKET"): "belongs to the docket",
    ("opinion_cluster", "OPINION"): "contains the opinion",
    ("opinion", "OPINION_CLUSTER"): "belongs to the opinion cluster",
    ("opinion", "CITED_BY"): "is cited by the opinion",
    ("opinion", "REFERENCE"): "cites the opinion",
    ("author", "PAPER"): "wrote the paper",
    ("paper", "AUTHOR"): "was written by the author",
    ("paper", "CITED_BY"): "is cited by the paper",
    ("paper", "REFERENCE"): "cites the paper",
    ("paper", "VENUE"): "was published in the venue",
    ("venue", "PAPER"): "published the paper",
}


def _split_label(label: str) -> tuple[str, str]:
    """"Side Effect: Rash" -> ("Side Effect", "Rash")."""
    node_type, sep, name = str(label).partition(": ")
    return (node_type, name) if sep else ("", str(label))


def _type_code(node_type: str) -> str:
    return re.sub(r"[\s-]+", "_", node_type.strip()).upper()


def sentence(parts: dict, edge) -> str:
    """One relationship as an English sentence, types kept as words."""
    head, relation, tail = edge
    h_type, h_name = _split_label(parts["labels"].get(head, head))
    t_type, t_name = _split_label(parts["labels"].get(tail, tail))
    verb = NEO4J_VERBS.get((h_type, relation))
    if verb:
        return f"The {h_type.replace('_', ' ')} {h_name} {verb} {t_name}."
    start, end = _type_code(h_type), _type_code(t_type)
    if (start and end and relation.startswith(start + "_")
            and relation.endswith("_" + end) and len(relation) > len(start) + len(end) + 2):
        verb = relation[len(start) + 1:-len(end) - 1].replace("_", " ").lower()
        return (f"The {h_type.replace('_', ' ').lower()} {h_name} {verb} "
                f"the {t_type.replace('_', ' ').lower()} {t_name}.")
    words = relation.replace("_", " ").lower()
    return f"{parts['labels'].get(head, head)} {words} {parts['labels'].get(tail, tail)}."


def triple(parts: dict, edge) -> str:
    head, relation, tail = edge
    labels = parts["labels"]
    return f"({labels.get(head, head)} | {relation} | {labels.get(tail, tail)})"


def entity_lines(parts: dict) -> list[str]:
    """Every entity the relationship block names, in order of first mention."""
    seen: list[str] = []
    for head, _, tail in parts["edges"]:
        for node in (head, tail):
            if node not in seen:
                seen.append(node)
    return [f"({parts['labels'].get(n, n)})" for n in seen]


def corrupt_edges(edges: list, real: list | None = None, seed: int = 0,
                  tries: int = 50) -> tuple[list, dict]:
    """
    Tails shuffled within each relation type of one question's evidence.

    A shuffle is retried until no edge keeps its own tail, none becomes a
    self-loop and none is a real edge (either direction, from `real`, every
    edge among the retrieved nodes); relation types where that cannot be done
    within `tries` keep the best attempt. Returns (edges, report).

    Within one question this often cannot work: when a single seed holds all
    of a relation's edges ("the side effects of Pyridoxine"), every shuffle
    is still a true edge. `build_corruption` therefore finishes the job with
    tails from the rest of the domain, checked against the whole graph.
    """
    rng = random.Random(seed)
    real_set = _edge_set(real or [])
    by_relation: dict[str, list[int]] = {}
    for i, (_, relation, _) in enumerate(edges):
        by_relation.setdefault(relation, []).append(i)
    out = [list(e) for e in edges]
    for relation, idx in by_relation.items():
        if len(idx) < 2:
            continue
        original = [edges[i][2] for i in idx]
        best, best_bad = original, len(idx) + 1
        for _ in range(tries):
            tails = original[:]
            rng.shuffle(tails)
            bad = sum(t == edges[i][2] or t == edges[i][0]
                      or (edges[i][0], relation, t) in real_set
                      for t, i in zip(tails, idx))
            if bad < best_bad:
                best, best_bad = tails, bad
            if bad == 0:
                break
        for t, i in zip(best, idx):
            out[i][2] = t
    return out, corruption_report(edges, out, real_set)


def _edge_set(edges) -> set:
    found = {(h, r, t) for h, r, t in edges}
    return found | {(t, r, h) for h, r, t in edges}


def corruption_report(original: list, corrupted: list, real_set: set) -> dict:
    return {"edges": len(original),
            "changed": sum(o[2] != e[2] for o, e in zip(corrupted, original)),
            "still_true": sum((o[0], o[1], o[2]) in real_set for o in corrupted)}


def build_corruption(rows: list[dict], is_edge, seed: int = 0) -> tuple[dict, dict]:
    """
    S5's edges for every frozen row of a domain, checked against the graph.

    1. `corrupt_edges` shuffles within the question.
    2. Every edge that is still unchanged or still true gets a tail of the
       same relation and type drawn from the other questions' evidence
       (sorted pool, seeded), retried until `is_edge(head, relation, tail)`
       - a lookup in the whole graph - says the new edge does not exist.

    Returns ({uid: {"edges": [...], "labels": {new node: label}}},
    report over the domain).
    """
    pool: dict[str, dict[str, str]] = {}
    for row in rows:
        parts = (row.get("structure") or {}).get("parts")
        if not parts:
            continue
        for _, relation, tail in parts["edges"]:
            pool.setdefault(relation, {})[tail] = parts["labels"].get(tail, tail)
    pool_lists = {r: sorted(tails) for r, tails in pool.items()}

    out, total = {}, {"edges": 0, "changed": 0, "still_true": 0, "from_pool": 0,
                      "shuffled": 0, "uncorruptible": 0}
    for row in rows:
        structure = row.get("structure")
        if not structure:
            continue
        parts = structure["parts"]
        original = parts["edges"]
        local_real = _edge_set(structure.get("edges_all") or [])
        corrupted, _ = corrupt_edges(original, structure.get("edges_all"), seed)
        rng = random.Random(f"{seed}:{row['uid']}")
        labels = {}
        for i, (head, relation, tail) in enumerate(corrupted):
            needs = (tail == original[i][2] or (head, relation, tail) in local_real
                     or is_edge(head, relation, tail))
            if not needs:
                total["shuffled"] += 1
                continue
            candidates = pool_lists.get(relation, [])
            placed = False
            for _ in range(30):
                if not candidates:
                    break
                pick = candidates[rng.randrange(len(candidates))]
                if pick in (head, original[i][2]):
                    continue
                if (head, relation, pick) in local_real or is_edge(head, relation, pick):
                    continue
                corrupted[i][2] = pick
                if pick not in parts["labels"]:
                    labels[pick] = pool[relation][pick]
                placed = True
                total["from_pool"] += 1
                break
            if not placed:
                corrupted[i][2] = original[i][2]
                total["uncorruptible"] += 1
        still = sum(is_edge(h, r, t) or (h, r, t) in local_real for h, r, t in corrupted)
        total["edges"] += len(original)
        total["changed"] += sum(c[2] != o[2] for c, o in zip(corrupted, original))
        total["still_true"] += still
        out[row["uid"]] = {"edges": corrupted, "labels": labels}
    total["share_changed"] = round(total["changed"] / max(1, total["edges"]), 4)
    total["share_still_true"] = round(total["still_true"] / max(1, total["edges"]), 4)
    return out, total


_CORRUPTION: dict[str, dict] = {}


def load_corruption(path) -> dict:
    """The S5 edges written by scripts/make_corruption.py, cached per path."""
    import json
    key = str(path)
    if key not in _CORRUPTION:
        _CORRUPTION[key] = json.loads(open(path, encoding="utf-8").read())["rows"]
    return _CORRUPTION[key]


def render(row: dict, condition: str, corruption: dict | None = None) -> str:
    """The evidence text of a frozen graph_rag row under one sweep condition."""
    structure = row.get("structure")
    if not structure:
        return row["text"]          # no seeds: nothing to rewrite
    parts = structure["parts"]
    plan = structure.get("plan_lines") or []
    if condition == "S1":
        edges = None
    elif condition == "S2":
        edges = [triple(parts, e) for e in parts["edges"]]
    elif condition == "S3":
        edges = [sentence(parts, e) for e in parts["edges"]]
    elif condition == "S4":
        edges = entity_lines(parts)
    elif condition == "S5":
        if corruption is None:
            raise ValueError("S5 needs the corruption file (scripts/make_corruption.py)")
        made = corruption[row["uid"]]
        parts = {**parts, "labels": {**parts["labels"], **made["labels"]}}
        edges = [edge_line(parts, e) for e in made["edges"]]
    else:
        raise ValueError(condition)
    return "\n".join(plan + [render_parts(parts, edges)])


def _type_codes(rows: list[dict]) -> set[str]:
    codes = set()
    for row in rows:
        parts = (row.get("structure") or {}).get("parts") or {}
        for label in parts.get("labels", {}).values():
            node_type, _ = _split_label(label)
            if node_type:
                codes.add(_type_code(node_type))
    return codes


def split_relation(relation: str, codes: set[str]) -> tuple[str, str, str]:
    """COMPOUND_CAUSES_SIDE_EFFECT -> ("COMPOUND", "CAUSES", "SIDE_EFFECT")."""
    for head in sorted(codes, key=len, reverse=True):
        if not relation.startswith(head + "_"):
            continue
        for tail in sorted(codes, key=len, reverse=True):
            if relation.endswith("_" + tail) and len(relation) > len(head) + len(tail) + 2:
                return head, relation[len(head) + 1:-len(tail) - 1], tail
    return "", relation, ""


def build_relabel(rows: list[dict], seed: int = 0) -> tuple[dict, dict]:
    """
    S5R's relation mapping for one domain: every relation keeps its head and
    tail types and gets another verb, from a seeded derangement of the
    domain's verbs (no verb maps to itself). Returns ({relation: new}, report);
    the report counts shown edges whose relabelled form is nonetheless a real
    edge among the retrieved nodes (`edges_all`).
    """
    codes = _type_codes(rows)
    relations = sorted({rel for row in rows if row.get("structure")
                        for _, rel, _ in row["structure"]["parts"]["edges"]})
    split = {rel: split_relation(rel, codes) for rel in relations}
    verbs = sorted({v for _, v, _ in split.values()})
    rng = random.Random(seed)
    while True:
        shuffled = verbs[:]
        rng.shuffle(shuffled)
        if len(verbs) < 2 or all(a != b for a, b in zip(verbs, shuffled)):
            break
    verb_map = dict(zip(verbs, shuffled))
    mapping = {}
    for rel, (head, verb, tail) in split.items():
        mapping[rel] = "_".join(x for x in (head, verb_map[verb], tail) if x)
    edges = still_true = 0
    for row in rows:
        structure = row.get("structure")
        if not structure:
            continue
        real = _edge_set(structure.get("edges_all") or [])
        for h, rel, t in structure["parts"]["edges"]:
            edges += 1
            still_true += (h, mapping[rel], t) in real
    report = {"seed": seed, "verb_map": verb_map, "edges": edges,
              "still_true": still_true,
              "share_still_true": round(still_true / max(1, edges), 4)}
    return mapping, report


def _relabel_parts(parts: dict, mapping: dict) -> tuple[dict, list[str]]:
    """parts with relation names rewritten in count and summary lines, plus edge lines."""
    if not mapping:
        return parts, [edge_line(parts, e) for e in parts["edges"]]
    pattern = re.compile(r"(?<![A-Za-z0-9_])("
                         + "|".join(map(re.escape, sorted(mapping, key=len, reverse=True)))
                         + r")(?![A-Za-z0-9_])")
    sub = lambda line: pattern.sub(lambda m: mapping[m.group(1)], line)  # noqa: E731
    new = {**parts, "count_lines": [sub(x) for x in parts["count_lines"]],
           "summary_lines": [sub(x) for x in parts["summary_lines"]]}
    edges = [edge_line(parts, (h, mapping.get(r, r), t)) for h, r, t in parts["edges"]]
    return new, edges


def render_relabelled(row: dict, mapping: dict) -> str:
    structure = row.get("structure")
    if not structure:
        return row["text"]
    parts, edges = _relabel_parts(structure["parts"], mapping)
    return "\n".join((structure.get("plan_lines") or []) + [render_parts(parts, edges)])


def generic_mapping(row: dict) -> dict:
    """Every relation that the row's evidence names -> RELATED_TO."""
    structure = row.get("structure") or {}
    parts = structure.get("parts") or {}
    rels = {r for _, r, _ in parts.get("edges", [])}
    for line in parts.get("count_lines", []):
        _, _, tail = line.partition("relationship counts: ")
        rels |= {item.rsplit(" ", 1)[0] for item in tail.split(", ") if item}
    for line in parts.get("summary_lines", []):
        _, _, tail = line.partition(" via ")
        rels |= set(tail.split(":", 1)[0].split(" > ")) if tail else set()
    codes = _type_codes([row])
    out = {}
    for r in rels:
        if not r:
            continue
        head, _, tail = split_relation(r, codes)
        # keep the type codes (the node labels show them anyway), drop the verb,
        # so S4L matches S1 in length and differs from S5R only in the verb
        out[r] = "_".join(x for x in (head, GENERIC_RELATION, tail) if x)
    return out


def renderer(condition: str, corruption_path=None):
    if condition == "S4L":
        return lambda row: render_relabelled(row, generic_mapping(row))
    if condition == "S5R":
        import json
        mapping = json.loads(open(corruption_path, encoding="utf-8").read())["mapping"]
        return lambda row: render_relabelled(row, mapping)
    corruption = load_corruption(corruption_path) if corruption_path else None
    return lambda row: render(row, condition, corruption)
