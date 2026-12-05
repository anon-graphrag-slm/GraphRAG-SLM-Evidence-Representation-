"""
PROTOTYPE: a query planner that reads the graph's schema instead of rules.

`query_plan.py` recognises question shapes with regexes written against
biomedical GRBench wording and hard-codes biomedical relation names, so on any
other graph it plans nothing. This module keeps the idea (answer the question
with one exact query and put its result first in the evidence) but removes
everything domain-specific:

  1. Entity linking: the backend's own seed search (`Neo4jBackend.search_text`,
     full-text indexes, names the question spells out first). Nodes with the
     same label and the same name as a linked node join it (a case name
     shared by several dockets).
  2. Candidate queries are ENUMERATED from the schema: every path of up to
     `max_hops` relationships from the anchor's label, combined with a small
     fixed set of generic operators:
        list       the nodes at the end of the path
        count      how many distinct nodes are at the end of the path
        attribute  a property of the anchor, or of the nodes at the path's end
        most       the end node with the most relationships of some type
        frequent   the end node reached by the most paths
        both       nodes reached from TWO anchors by the same path (list/count,
                   or the most frequent node one hop further)
        distance   how many nodes lie between two anchors on a shortest path
     and, with `Options.extra_ops`:
        values     the most common values of a (list) property over the end
                   nodes, e.g. keywords
        filtered   list / count / frequent restricted to path nodes whose
                   property equals a number the question states (a year)
  3. Each candidate is written as an English phrase built only from label,
     relationship and property names, and the candidates are ranked by
     semantic similarity to the question (bge-large-en-v1.5). With
     `Options.rerank="slm"` the small language model then chooses among the
     top `rerank_k` (it picks from a list; it never writes a query). The
     candidates are executed in that order until one returns a result.

VERSIONS (all switches generic; none names a label, relation or property)
  v1  bi-encoder ranking only.
  v2  + `group_by_mentioned`: namesakes join an anchor only if they also share
        the anchor's property values the question states (an author's
        affiliation), so two authors called "Yi Chen" are not merged;
      + `echo_filter`: an answer the question already contains (the docket
        number it quotes, the title it names) is not an answer;
      + `self_variants`: a path that returns to the anchor's own label is
        offered both with and without the anchor (an author's co-authors
        exclude the author; the opinions of a cluster include the one named);
      + `extra_ops`, shorter timeouts and more tries, and the SLM reranker.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "
DENSE_MODEL = "BAAI/bge-large-en-v1.5"
NAME_PROPS = ("name", "full_name", "title", "case_name")
MAX_VALUE_CHARS = 300        # longer property values are body text, not answers
LISTED = 10                  # items listed for a list answer
TOP_VALUES = 3               # values listed for a "values" answer
NUMBER_OPS = ("count", "both_count", "distance")


def words(identifier: str) -> str:
    """'opinion_cluster' / 'CITED_BY' / 'pacer_case_id' -> plain words."""
    return re.sub(r"[_\-]+", " ", identifier).lower().strip()


def _norm(text: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", str(text).lower()))


@dataclass
class Options:
    group_by_mentioned: bool = False
    echo_filter: bool = False
    self_variants: bool = False
    extra_ops: bool = False
    rerank: str = "none"            # "none" | "slm"
    rerank_k: int = 20
    slm_rounds: int = 3
    inverses: bool = False
    timeout: float = 20.0
    tries: int = 5

    @classmethod
    def version(cls, name: str) -> "Options":
        if name == "v1":
            return cls()
        base = dict(group_by_mentioned=True, echo_filter=True, self_variants=True,
                    extra_ops=True, timeout=8.0, tries=10, inverses=True)
        if name == "v2":
            return cls(**base, rerank="slm")
        if name == "v2_norerank":
            return cls(**base)
        raise ValueError(name)


@dataclass
class Candidate:
    op: str
    anchor: int                              # which anchor group (0, 1)
    path: tuple = ()                         # ((relationship, label), ...)
    prop: str | None = None                  # attribute / values / filter property
    rank_rel: str | None = None              # most
    extra: tuple | None = None               # both: one more hop
    keep_self: bool = False                  # path back to the anchor's label
    where: tuple | None = None               # filtered: (hop index, prop, value)
    text: str = ""                           # phrase for the bi-encoder
    desc: str = ""                           # explicit form for the SLM
    score: float = 0.0


@dataclass
class SchemaPlan:
    candidate: Candidate
    answers: list[str] = field(default_factory=list)
    line: str = ""


class SchemaPlanner:
    def __init__(self, backend, encoder=None, max_hops: int = 3,
                 options: Options | None = None):
        self.backend = backend
        self.db = backend.database
        self.max_hops = max_hops
        self.opt = options or Options()
        if encoder is None:
            from sentence_transformers import SentenceTransformer
            encoder = SentenceTransformer(DENSE_MODEL)
        self.encoder = encoder
        self.edges = backend.schema()                    # (A, R, B)
        self.props = self._properties()                  # label -> [prop]
        self.inverse = self._inverses() if self.opt.inverses else {}

    # kept for scripts written against v1
    @property
    def tries(self) -> int:
        return self.opt.tries

    # --- schema --------------------------------------------------------------
    def _properties(self) -> dict[str, list[str]]:
        query = ("CALL db.schema.nodeTypeProperties() YIELD nodeLabels, propertyName "
                 "RETURN nodeLabels[0] AS label, collect(DISTINCT propertyName) AS props")
        with self.backend.driver.session(database=self.db) as s:
            return {r["label"]: sorted(p for p in r["props"] if p and p != "grag_key")
                    for r in s.run(query)}

    def _inverses(self, sample: int = 50) -> dict[tuple, str]:
        """
        {(A, R, B): R'} when the data stores every sampled (a)-[R]->(b) also
        as (b)-[R']->(a). Read from edges, not from names, so it holds for any
        graph (court-DOCKET-docket / docket-COURT-court, paper CITED_BY /
        REFERENCE paper).
        """
        found = {}
        for a, r, b in self.edges:
            for a2, r2, b2 in self.edges:
                if (a2, b2) != (b, a) or (r2 == r and a == b):
                    continue
                q = (f"MATCH (x:`{a}`)-[:`{r}`]->(y:`{b}`) WITH x, y LIMIT {sample} "
                     f"RETURN count(*) AS n, sum(CASE WHEN EXISTS "
                     f"{{ (y)-[:`{r2}`]->(x) }} THEN 1 ELSE 0 END) AS back")
                try:
                    row = self._run(q)[0]
                except Exception:  # noqa: BLE001
                    continue
                if row["n"] and row["back"] == row["n"]:
                    found[(a, r, b)] = r2
        return found

    def _display(self, label: str) -> str | None:
        for prop in NAME_PROPS:
            if prop in self.props.get(label, []):
                return prop
        return None

    def _paths(self, label: str) -> list[tuple]:
        """Every outgoing path of 1..max_hops relationships from `label`."""
        out, frontier = [], [((), label)]
        for _ in range(self.max_hops):
            nxt = []
            for path, at in frontier:
                for a, r, b in self.edges:
                    if a == at:
                        p = path + ((r, b),)
                        out.append(p)
                        nxt.append((p, b))
            frontier = nxt
        return out

    # --- phrasing --------------------------------------------------------------
    @staticmethod
    def _hop(rel: str, label: str) -> str:
        r, l = words(rel), words(label)
        return l if r == l else f"{l} ({r})"

    def _chain(self, label: str, path: tuple) -> str:
        """'the court of the docket of the opinion cluster of the opinion'."""
        parts = [self._hop(r, b) for r, b in reversed(path)]
        return "the " + " of the ".join(parts + [words(label)])

    def _arrows(self, label: str, path: tuple, given: str = "given") -> str:
        """
        '[given paper] -CITED_BY-> paper' and, when the data stores the
        inverse, '(i.e. paper -REFERENCE-> [given paper])', so a reader can
        take whichever direction the question is phrased in.
        """
        out = f"[{given} {label}]" + "".join(f" -{r}-> {b}" for r, b in path)
        if self.inverse:
            labels = [label] + [b for _r, b in path]
            back, ok = [], True
            for k in range(len(path) - 1, -1, -1):
                inv = self.inverse.get((labels[k], path[k][0], labels[k + 1]))
                if inv is None:
                    ok = False
                    break
                back.append((inv, labels[k]))
            if ok:
                rev = labels[-1] + "".join(
                    f" -{r}-> " + (f"[{given} {b}]" if k == len(back) - 1 else b)
                    for k, (r, b) in enumerate(back))
                out += f" (i.e. {rev})"
        return out

    def candidates(self, labels: list[str], numbers: list[str] = ()) -> list[Candidate]:
        o = self.opt
        cands: list[Candidate] = []
        for i, label in enumerate(labels):
            L = words(label)
            given = "given" if len(labels) == 1 else f"first" if i == 0 else "second"
            for prop in self.props.get(label, []):
                cands.append(Candidate(
                    "attribute", i, (), prop,
                    text=f"what is the {words(prop)} of the {L}",
                    desc=f"VALUE of property '{prop}' of [{given} {label}]"))
            for path in self._paths(label):
                end = path[-1][1]
                chain = self._chain(label, path)
                arrows = self._arrows(label, path, given)
                variants = [False]
                if o.self_variants and end == label and len(path) >= 2:
                    variants = [False, True]
                for keep in variants:
                    who = (f" (including the {given} {label} itself)" if keep else
                           f" (other than the {given} {label})" if end == label else "")
                    tw = (" including itself" if keep else
                          " other than itself" if o.self_variants and end == label and len(path) >= 2 else "")
                    cands.append(Candidate(
                        "list", i, path, keep_self=keep,
                        text=f"which {words(end)}{tw}: {chain}",
                        desc=f"LIST the {end} nodes{who} reached by {arrows}"))
                    cands.append(Candidate(
                        "count", i, path, keep_self=keep,
                        text=f"how many {words(end)}{tw}: the number of {chain}",
                        desc=f"COUNT the distinct {end} nodes{who} reached by {arrows}"))
                    if len(path) >= 2:
                        cands.append(Candidate(
                            "frequent", i, path, keep_self=keep,
                            text=f"which {words(end)} most often: {chain}",
                            desc=f"the {end}{who} reached by the MOST paths {arrows}"))
                for prop in self.props.get(end, []):
                    if prop != self._display(end):
                        cands.append(Candidate(
                            "attribute", i, path, prop,
                            text=f"what is the {words(prop)} of {chain}",
                            desc=f"VALUE of property '{prop}' of the {end} reached by {arrows}"))
                        if o.extra_ops:
                            cands.append(Candidate(
                                "values", i, path, prop,
                                text=f"the top {TOP_VALUES} most common {words(prop)} "
                                     f"of {chain}",
                                desc=f"the {TOP_VALUES} MOST COMMON values of property "
                                     f"'{prop}' over the {end} nodes reached by {arrows}"))
                for a, r, _b in self.edges:
                    if a == end:
                        cands.append(Candidate(
                            "most", i, path, rank_rel=r,
                            text=f"which {words(end)} has the most {words(r)}: {chain}",
                            desc=f"the {end} with the MOST outgoing {r} relationships, "
                                 f"among those reached by {arrows}"))
                if o.extra_ops and numbers:
                    for k, (_r, b) in enumerate(path):
                        for prop in self.props.get(b, []):
                            if prop == self._display(b):
                                continue
                            for num in numbers:
                                for op in ("count", "list", "frequent"):
                                    if op == "frequent" and len(path) < 2:
                                        continue
                                    word = {"count": "how many", "list": "which",
                                            "frequent": "which most often"}[op]
                                    cands.append(Candidate(
                                        op, i, path, where=(k, prop, num),
                                        text=f"{word} {words(end)} with {words(b)} "
                                             f"{words(prop)} {num}: {chain}",
                                        desc=f"{op.upper()} the {end} nodes reached by "
                                             f"{arrows}, keeping only paths whose {b} "
                                             f"has {prop} = {num}"))
        if len(labels) == 2 and labels[0] == labels[1]:
            lab = labels[0]
            L = words(lab)
            for path in self._paths(lab):
                if len(path) > 2:
                    continue
                end = path[-1][1]
                chain = self._chain(lab, path).replace(f"the {L}", f"both {L}s")
                both = f"[first {lab}] and [second {lab}]" + "".join(
                    f" -{r}-> {b}" for r, b in path)
                cands.append(Candidate(
                    "both", 0, path,
                    text=f"which {words(end)} do both {L}s share: {chain}",
                    desc=f"LIST the {end} nodes reached from BOTH by {both}"))
                cands.append(Candidate(
                    "both_count", 0, path,
                    text=f"how many {words(end)} do both {L}s share: the number of {chain}",
                    desc=f"COUNT the {end} nodes reached from BOTH by {both}"))
                for a, r, b in self.edges:
                    if a == end:
                        cands.append(Candidate(
                            "both", 0, path, extra=(r, b),
                            text=f"which {words(b)} most often for the "
                                 f"{words(end)} shared by both {L}s",
                            desc=f"the {b} reached MOST OFTEN by -{r}-> from the {end} "
                                 f"nodes reached from BOTH by {both}"))
            cands.append(Candidate(
                "distance", 0, (),
                text=f"how many {L}s at minimum between the two {L}s "
                     f"on the shortest connection",
                desc=f"COUNT the {lab} nodes strictly between [first {lab}] and "
                     f"[second {lab}] on the SHORTEST path connecting them"))
        return cands

    # --- linking -------------------------------------------------------------
    def anchors(self, question: str) -> list[tuple[str, list[str], str]]:
        """[(label, [elementIds sharing that name], name)], at most two groups."""
        ids = self.backend.search_text(question, top_k=2, max_exact=2)
        asked = _norm(question)
        groups: list[tuple[str, list[str], str]] = []
        with self.backend.driver.session(database=self.db) as s:
            for nid in ids:
                if any(nid in g[1] for g in groups):
                    continue
                rec = s.run("MATCH (n) WHERE elementId(n) = $id "
                            "RETURN head(labels(n)) AS label, properties(n) AS p",
                            id=nid).single()
                if rec is None:
                    continue
                label, props = rec["label"], rec["p"]
                disp = self._display(label)
                name = str(props.get(disp, "")) if disp else ""
                same = [nid]
                if disp and name:
                    conds, params = [f"n.`{disp}` = $v"], {"v": name}
                    if self.opt.group_by_mentioned:
                        # Properties the question states must match too.
                        for k, (p, val) in enumerate(sorted(props.items())):
                            if p in (disp, "grag_key") or not isinstance(val, str):
                                continue
                            nv = _norm(val)
                            if len(nv) >= 4 and nv in asked:
                                conds.append(f"n.`{p}` = $p{k}")
                                params[f"p{k}"] = val
                    same = [r["id"] for r in s.run(
                        f"MATCH (n:`{label}`) WHERE {' AND '.join(conds)} "
                        f"RETURN elementId(n) AS id LIMIT 200", **params)] or [nid]
                    if nid not in same:
                        same = [nid] + same
                groups.append((label, same, name))
        return groups

    @staticmethod
    def _strip(question: str, names: list[str], labels: list[str]) -> str:
        """The question without the entity it names (quotations, HTML, the name)."""
        q = re.split(r"<", question)[0]
        q = re.sub(r'"[^"]*"', " ", q)
        for name, label in zip(names, labels):
            if name and len(name) > 2:
                q = re.sub(re.escape(name), f" the {words(label)} ", q, flags=re.I)
        q = " ".join(q.split()[:40])
        return q

    # --- execution -----------------------------------------------------------
    def _match(self, path: tuple, var: str = "a") -> tuple[str, str]:
        parts, prev = [], var
        for k, (r, b) in enumerate(path):
            node = f"n{k}" if var == "a" else f"m{k}"
            parts.append(f"-[:`{r}`]->({node}:`{b}`)")
            prev = node
        return f"({var})" + "".join(parts), prev

    def _run(self, query: str, **params) -> list:
        from neo4j import Query
        with self.backend.driver.session(database=self.db) as s:
            return list(s.run(Query(query, timeout=self.opt.timeout), **params))

    def _name_expr(self, var: str, label: str) -> str:
        disp = self._display(label)
        return f"toString({var}.`{disp}`)" if disp else f"elementId({var})"

    def execute(self, c: Candidate, groups) -> list[str]:
        label, ids, _ = groups[c.anchor]
        exclude = [] if c.keep_self else [i for g in groups for i in g[1]]
        head = "MATCH (a) WHERE elementId(a) IN $ids "
        if c.op == "attribute" and not c.path:
            rows = self._run(head + f"RETURN DISTINCT toString(a.`{c.prop}`) AS v", ids=ids)
            return [r["v"] for r in rows if r["v"] and len(r["v"]) <= MAX_VALUE_CHARS]
        if c.op == "distance":
            rows = self._run(
                "MATCH (a) WHERE elementId(a) = $x MATCH (b) WHERE elementId(b) = $y "
                "MATCH p = shortestPath((a)-[*..8]-(b)) "
                "RETURN size([n IN nodes(p)[1..-1] WHERE head(labels(n)) = $label]) AS v",
                x=groups[0][1][0], y=groups[1][1][0], label=label)
            return [str(r["v"]) for r in rows]
        if c.op.startswith("both"):
            pa, end = self._match(c.path, "a")
            pb, endb = self._match(c.path, "b")
            q = (f"MATCH {pa} WHERE elementId(a) IN $ids "
                 f"MATCH {pb.replace(f'({endb}', f'({end}')} WHERE elementId(b) IN $ids2 "
                 f"AND NOT elementId({end}) IN $ex ")
            endlabel = c.path[-1][1]
            if c.op == "both_count":
                rows = self._run(q + f"RETURN count(DISTINCT {end}) AS v",
                                 ids=ids, ids2=groups[1][1], ex=exclude)
                return [str(r["v"]) for r in rows]
            if c.extra:
                r, b = c.extra
                q += (f"WITH DISTINCT {end} MATCH ({end})-[:`{r}`]->(x:`{b}`) "
                      f"RETURN {self._name_expr('x', b)} AS v, count(*) AS c "
                      f"ORDER BY c DESC, v LIMIT {LISTED}")
            else:
                q += (f"RETURN DISTINCT {self._name_expr(end, endlabel)} AS v "
                      f"ORDER BY v LIMIT {LISTED}")
            rows = self._run(q, ids=ids, ids2=groups[1][1], ex=exclude)
            return [r["v"] for r in rows if r["v"]]

        pattern, end = self._match(c.path)
        endlabel = c.path[-1][1]
        q = f"MATCH {pattern} WHERE elementId(a) IN $ids AND NOT elementId({end}) IN $ex "
        params = {"ids": ids, "ex": exclude}
        if c.where:
            k, prop, num = c.where
            q += f"AND toString(n{k}.`{prop}`) = $num "
            params["num"] = num
        name = self._name_expr(end, endlabel)
        if c.op == "list":
            q += f"RETURN DISTINCT {name} AS v ORDER BY v LIMIT {LISTED}"
        elif c.op == "count":
            q += f"RETURN count(DISTINCT {end}) AS v"
        elif c.op == "frequent":
            q += f"RETURN {name} AS v, count(*) AS c ORDER BY c DESC, v LIMIT {LISTED}"
        elif c.op == "attribute":
            q += (f"RETURN DISTINCT toString({end}.`{c.prop}`) AS v "
                  f"ORDER BY v LIMIT {LISTED}")
        elif c.op == "values":
            q += (f"WITH DISTINCT {end} WHERE {end}.`{c.prop}` IS NOT NULL "
                  f"UNWIND (CASE WHEN {end}.`{c.prop}` IS :: LIST<ANY> "
                  f"THEN {end}.`{c.prop}` ELSE [{end}.`{c.prop}`] END) AS x "
                  f"RETURN toString(x) AS v, count(*) AS c ORDER BY c DESC, v "
                  f"LIMIT {TOP_VALUES}")
        elif c.op == "most":
            q += (f"WITH DISTINCT {end} MATCH ({end})-[:`{c.rank_rel}`]->(x) "
                  f"RETURN {name} AS v, count(x) AS c ORDER BY c DESC, v LIMIT {LISTED}")
        rows = self._run(q, **params)
        vals = [str(r["v"]) for r in rows if r["v"] is not None]
        vals = [v for v in vals if v and len(v) <= MAX_VALUE_CHARS]
        if c.op == "count" and vals == ["0"]:
            return []
        return vals

    def _echo(self, values: list[str], question: str, groups) -> list[str]:
        """Drop answers the question itself already states."""
        asked = _norm(question)
        names = {_norm(g[2]) for g in groups}
        kept = []
        for v in values:
            nv = _norm(v)
            if nv and (nv in names or (len(nv) >= 3 and nv in asked)):
                continue
            kept.append(v)
        return kept

    # --- planning --------------------------------------------------------------
    def ranked(self, question: str):
        groups = self.anchors(question)
        if not groups:
            return groups, []
        labels = [g[0] for g in groups]
        numbers = sorted(set(re.findall(r"\b(1[89]\d\d|20\d\d)\b", question)))
        cands = self.candidates(labels, numbers)
        if not cands:
            return groups, []
        asked = self._strip(question, [g[2] for g in groups], labels)
        q = self.encoder.encode([QUERY_INSTRUCTION + asked], normalize_embeddings=True)
        c = self.encoder.encode([x.text for x in cands], normalize_embeddings=True,
                                batch_size=128)
        for cand, s in zip(cands, (c @ q[0]).tolist()):
            cand.score = s
        cands = sorted(cands, key=lambda x: -x.score)
        return groups, cands

    def _slm_pick(self, question: str, groups, top: list[Candidate]) -> Candidate | None:
        """The SLM's choice among `top` (it picks a number; it writes no query)."""
        from . import slm

        named = "; ".join(
            f"{'first' if i == 0 else 'second'} {g[0]}: \"{g[2][:120]}\"" if len(groups) > 1
            else f"given {g[0]}: \"{g[2][:120]}\"" for i, g in enumerate(groups))
        listing = "\n".join(f"{k + 1}. {c.desc}" for k, c in enumerate(top))
        asked = re.split(r"<", question)[0][:400]
        system = ("You map a question to the database query that answers it. "
                  "A relationship 'A -REL-> B' is read as the sentence 'A REL B'. "
                  "Pay attention to direction: who does what to whom. "
                  "Reply with the number of the best query only.")
        user = (f"Question: {asked}\n"
                f"Entities the question names: {named}\n\n"
                f"Candidate queries:\n{listing}\n\n"
                f"Which query's result answers the question? Reply with its number.")
        try:
            reply, _ = slm.call_slm(system, user, think=False,
                                    options={"num_predict": 8, "temperature": 0.0})
        except Exception:  # noqa: BLE001
            return None
        m = re.search(r"\d+", reply or "")
        if not m or not (1 <= int(m.group()) <= len(top)):
            return None
        return top[int(m.group()) - 1]

    def _try(self, cand: Candidate, question: str, groups) -> list[str]:
        try:
            answers = self.execute(cand, groups)
        except Exception:  # noqa: BLE001  (timeout, too-large expansion)
            return []
        if self.opt.echo_filter and cand.op not in NUMBER_OPS:
            answers = self._echo(answers, question, groups)
        return answers

    def first_answer(self, question: str, groups, cands) -> tuple | None:
        """
        Execute candidates until one gives an answer. With the SLM reranker,
        the SLM chooses among the top `rerank_k`; a choice that returns
        nothing (or only what the question already says) is removed and the
        SLM asked again, up to `slm_rounds` times, before falling back to the
        bi-encoder order.
        """
        tried: set[int] = set()
        if self.opt.rerank == "slm":
            pool = list(cands[: self.opt.rerank_k])
            for _ in range(self.opt.slm_rounds):
                if not pool:
                    break
                pick = self._slm_pick(question, groups, pool)
                if pick is None:
                    break
                tried.add(id(pick))
                pool = [c for c in pool if c is not pick]
                answers = self._try(pick, question, groups)
                if answers:
                    return pick, answers
        for cand in [c for c in cands if id(c) not in tried][: self.opt.tries]:
            answers = self._try(cand, question, groups)
            if answers:
                return cand, answers
        return None

    def plan(self, question: str) -> SchemaPlan | None:
        groups, cands = self.ranked(question)
        found = self.first_answer(question, groups, cands)
        if found is None:
            return None
        cand, answers = found
        shown = answers[:TOP_VALUES] if cand.op == "values" else answers[:LISTED]
        line = f"Query result ({cand.text}): " + ", ".join(shown) + "."
        return SchemaPlan(cand, answers, line)
