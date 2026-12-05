"""
Answer the shape of a question with one exact query over the whole graph.

WHY THIS EXISTS
---------------
`GraphRAG` samples a neighbourhood: thirty nodes, sixty edges. That cannot
hold "which pathway do most genes downregulated in diseases with Paresis take
part in" (a tally over thousands of genes) or "how many genes share the
processes of ARPP21" (a comparison against every gene). `path_summaries`
already tallies chains of relations, but it picks them by similarity of names,
so the right number arrives among about nine other summaries and the model has
to guess which one the question meant. An answer the model picks from noise
is not grounded in any useful sense, whatever an entailment score says.

So the question is first read for what it asks, and when that is recognised
the query is run and its result written as the first lines of the evidence,
in plain sentences that name the relations used. The sampled evidence still
follows. A question that is not recognised gets no plan and is untouched.

THE QUESTION SHAPES (biomedical)
--------------------------------
    same_profile  "how many genes share the biological processes of G" /
                  "how many diseases have the same symptoms as D"
    most          "which pathway / cellular component do most genes (down-,
                  up-regulated in, associated with) diseases with symptom S
                  take part in", "which pharmacologic class has the most
                  compounds for a disease with symptom S"
    located       "which disease in anatomy A is treated by compound C /
                  regulated by gene G"
    both          "which compound treats both D1 and D2"
    linked        "is there a relation between gene G and symptom <mesh id>"
    count         "how many compounds resemble C / treat D", "how many diseases
                  resemble D"

Four definitions here are GRBench's, found by testing candidates against the
TRAINING questions with no model involved (`scripts/query_plan_check.py`):

  * "the same as X" means holding ALL of X's items, not exactly X's items.
    The superset count reproduces 13 of 13 training answers; the exact-set
    count 6 of 13.
  * tallies count each gene or compound once, however many diseases reach it.
  * "alleviate", "ease", "relieve" and "mitigate" mean Compound-palliates-Disease;
    "treat" and "cure" mean Compound-treats-Disease.
  * gene and symptom are "linked" when a disease connects them; they share no
    direct edge.

These rules read one benchmark's phrasing. They are a typed query layer, not
general question understanding, and report text should say so.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field

from . import benchmark as bm

TOP = 5                     # entries listed for a "most" tally
MAX_LISTED = 8              # entries listed for an intersection

PRESENTS = "Disease-presents-Symptom"
TREATS = "Compound-treats-Disease"
PALLIATES = "Compound-palliates-Disease"
INCLUDES = "Pharmacologic Class-includes-Compound"
LOCALIZES = "Disease-localizes-Anatomy"
RESEMBLES_C = "Compound-resembles-Compound"
RESEMBLES_D = "Disease-resembles-Disease"
GENE_DISEASE = ("Disease-downregulates-Gene", "Disease-upregulates-Gene",
                "Disease-associates-Gene")
PROCESS = "Gene-participates-Biological Process"
SIDE_EFFECT = "Compound-causes-Side Effect"

_SAME = re.compile(r"\b(same|identical)\b")
_MOST = re.compile(r"\b(most|majority|greatest|largest|highest)\b")
_COUNT = re.compile(r"\b(how many|count|number)\b")
_DOWN = re.compile(r"downregulat|decreas|suppress|reduc|lower|diminish|less active")
_UP = re.compile(r"upregulat|increas|more active|elevat|enhanc|amplif|heighten")
_EASES = re.compile(r"alleviat|relie|\beas(e|es|ing)\b|mitigat|palliat|sooth|help")
_TRUE_FALSE = re.compile(r"\btrue or false\b")
_MESH = re.compile(r"\b[Dd]\d{6}\b")


@dataclass
class Plan:
    """What was recognised, and the sentences to put first in the evidence."""
    shape: str
    lines: list[str] = field(default_factory=list)
    # Best answers, best first. Used to measure the planner, not shown as such.
    answers: list[str] = field(default_factory=list)


class QueryPlanner:
    """Reads a question and runs its query over a `NetworkXBackend`."""

    def __init__(self, backend, max_words: int = 8):
        if not hasattr(backend, "graph"):
            raise NotImplementedError("the query planner needs the in-memory graph")
        self.backend = backend
        self.graph = backend.graph
        self.max_words = max_words
        self._names: dict[str, list] = {}
        self._mesh: dict[str, list] = {}
        for node, attrs in self.graph.nodes(data=True):
            self._names.setdefault(bm.normalise(str(attrs.get("name", node))), []).append(node)
            mesh = (attrs.get("features") or {}).get("mesh_id")
            for key in (mesh, str(node)):
                if key:
                    self._mesh.setdefault(str(key).upper(), []).append(node)

    # helpers ----------------------------------------------------------------
    def _type(self, node) -> str:
        return self.graph.nodes[node].get("node_type", "")

    def _name(self, node) -> str:
        return str(self.graph.nodes[node].get("name", node))

    def _via(self, node, relation: str) -> set:
        return {n for n in self.graph.neighbors(node)
                if relation in self.backend.relations_between(node, n)}

    def entities(self, question: str) -> dict[str, list]:
        """
        {node type: nodes the question names}, longest names first; a name
        inside a longer name does not count. Bare mesh ids are looked up too.
        """
        words = bm.normalise(question).split()
        spans = sorted(((i, j) for i in range(len(words))
                        for j in range(i + 1, min(i + self.max_words, len(words)) + 1)),
                       key=lambda s: (s[0] - s[1], s[0]))
        taken: set[int] = set()
        found: dict[str, list] = {}
        for i, j in spans:
            if taken & set(range(i, j)):
                continue
            nodes = self._names.get(" ".join(words[i:j]))
            if not nodes or len(" ".join(words[i:j])) < 2:
                continue
            taken |= set(range(i, j))
            for node in nodes:
                found.setdefault(self._type(node), []).append(node)
        for mesh in _MESH.findall(question):
            for node in self._mesh.get(mesh.upper(), []):
                found.setdefault(self._type(node), []).append(node)
        return found

    def _ranked(self, tally: Counter) -> list:
        return sorted(tally, key=lambda n: (-tally[n], self._name(n).lower(), str(n)))

    # shapes -----------------------------------------------------------------
    def _same_profile(self, text: str, found: dict) -> Plan | None:
        if not _SAME.search(text):
            return None
        if re.search(r"symptom", text) and found.get("Disease"):
            subject, relation, kind, items = found["Disease"][0], PRESENTS, "Disease", "symptoms"
            plural = "diseases"
        elif re.search(r"biological|process|operation", text) and found.get("Gene"):
            subject, relation, kind, items = found["Gene"][0], PROCESS, "Gene", "biological processes"
            plural = "genes"
        else:
            return None
        profile = self._via(subject, relation)
        if not profile:
            return None
        # Only nodes linked to the first item can hold all of them.
        anchor = min(profile, key=self.graph.degree)
        count = sum(1 for other in self._via(anchor, relation)
                    if other != subject and self._type(other) == kind
                    and profile <= self._via(other, relation))
        return Plan("same_profile", [
            f"Query result: {self._name(subject)} has {len(profile)} {items}. {count} other "
            f"{plural} have all of those {items}, so the number of {plural} with the same "
            f"{items} as {self._name(subject)} is {count}."], [str(count)])

    def _tally(self, sources: set, relation: str) -> Counter:
        tally: Counter = Counter()
        for source in sources:
            tally.update(self._via(source, relation))
        return tally

    def _most(self, text: str, found: dict) -> Plan | None:
        if not _MOST.search(text) or not found.get("Symptom"):
            return None
        symptom = found["Symptom"][0]
        diseases = self._via(symptom, PRESENTS)
        if not diseases:
            return None
        if re.search(r"pharmac|drug|class", text):
            relation, verb = ((PALLIATES, "palliating") if _EASES.search(text)
                              else (TREATS, "treating"))
            compounds: set = set()
            for disease in diseases:
                compounds |= self._via(disease, relation)
            members: Counter = Counter()
            for compound in compounds:
                members.update(self._via(compound, INCLUDES))
            through, target, tally = f"compounds {verb}", "pharmacologic class", members
            count = len(compounds)
        else:
            if "pathway" in text:
                relation, target = "Gene-participates-Pathway", "pathway"
            elif re.search(r"cellular|component", text):
                relation, target = "Gene-participates-Cellular Component", "cellular component"
            else:
                return None
            if _DOWN.search(text):
                link, verb = GENE_DISEASE[0], "downregulated in"
            elif _UP.search(text):
                link, verb = GENE_DISEASE[1], "upregulated in"
            else:
                link, verb = GENE_DISEASE[2], "associated with"
            genes: set = set()
            for disease in diseases:
                genes |= self._via(disease, link)
            through, tally, count = f"genes {verb}", self._tally(genes, relation), len(genes)
        if not tally:
            return None
        ranked = self._ranked(tally)[:TOP]
        listed = ", ".join(f"{self._name(n)} ({tally[n]})" for n in ranked)
        return Plan("most", [
            f"Query result: {len(diseases)} diseases present {self._name(symptom)}. "
            f"Across the {count} {through} those diseases, the {target} with the most of "
            f"them is {self._name(ranked[0])}. Ranking: {listed}."],
            [self._name(n) for n in ranked])

    def _located(self, text: str, found: dict) -> Plan | None:
        if not found.get("Anatomy") or not (found.get("Gene") or found.get("Compound")):
            return None
        place = found["Anatomy"][0]
        actor = (found.get("Compound") or found["Gene"])[0]
        local = self._via(place, LOCALIZES)
        wanted = ((PALLIATES,) if _EASES.search(text) else (TREATS,)
                  ) if self._type(actor) == "Compound" else (
            (GENE_DISEASE[0],) if _DOWN.search(text) else
            (GENE_DISEASE[1],) if _UP.search(text) else ())

        def matches(disease) -> bool:
            return any(r in wanted for r in self.backend.relations_between(actor, disease))
        # The relation the wording asks for first, any other link after it.
        shared = sorted((d for d in self.graph.neighbors(actor) if d in local),
                        key=lambda d: (not matches(d), self._name(d).lower()))
        if not shared:
            return Plan("located", [f"Query result: no disease located in {self._name(place)} "
                                    f"is linked to {self._name(actor)}."])
        facts = [f"{self._name(d)} ({', '.join(self.backend.relations_between(actor, d))})"
                 for d in shared[:MAX_LISTED]]
        return Plan("located", [
            f"Query result: diseases located in {self._name(place)} and linked to "
            f"{self._name(actor)}: {'; '.join(facts)}."], [self._name(d) for d in shared])

    def _both(self, text: str, found: dict) -> Plan | None:
        diseases = list(dict.fromkeys(found.get("Disease", [])))
        if not re.search(r"\bboth\b", text) or len(diseases) < 2:
            return None
        first, second = diseases[:2]
        shared = sorted(self._via(first, TREATS) & self._via(second, TREATS),
                        key=lambda c: self._name(c).lower())
        names = [self._name(c) for c in shared]
        return Plan("both", [
            f"Query result: compounds that treat both {self._name(first)} and "
            f"{self._name(second)}: {', '.join(names[:MAX_LISTED]) or 'none'}."], names)

    def _linked(self, text: str, found: dict) -> Plan | None:
        if not _TRUE_FALSE.search(text) or not found.get("Gene") or not found.get("Symptom"):
            return None
        gene, symptom = found["Gene"][0], found["Symptom"][0]
        through = sorted((n for n in self.graph.neighbors(gene)
                          if self._type(n) == "Disease"
                          and self.graph.has_edge(n, symptom)),
                         key=lambda d: self._name(d).lower())
        # The question gives the symptom's MeSH id; a line with only its name
        # reads to the model as "that id is not in the evidence".
        mesh = _MESH.search(text)
        label = f"{self._name(symptom)} ({mesh.group().upper()})" if mesh else self._name(symptom)
        if through:
            names = ", ".join(self._name(d) for d in through[:MAX_LISTED])
            return Plan("linked", [
                f"Query result: {self._name(gene)} and {label} are linked "
                f"through the disease(s) {names}. The statement of a relation is True."],
                ["True"])
        return Plan("linked", [
            f"Query result: no disease links {self._name(gene)} and {label}. "
            "The statement of a relation is False."], ["False"])

    def _count(self, text: str, found: dict) -> Plan | None:
        if not _COUNT.search(text):
            return None
        options = []
        if re.search(r"compound", text) and found.get("Disease"):
            options.append((found["Disease"][0], TREATS, "compounds treat"))
        if re.search(r"compound|drug", text) and found.get("Compound"):
            options.append((found["Compound"][0], RESEMBLES_C, "compounds resemble"))
        if re.search(r"disease|similar", text) and found.get("Disease"):
            options.append((found["Disease"][0], RESEMBLES_D, "diseases resemble"))
        if not options:
            return None
        subject, relation, phrase = options[0]
        count = len(self._via(subject, relation))
        return Plan("count", [f"Query result: {count} {phrase} {self._name(subject)}."],
                    [str(count)])

    def _listing(self, text: str, found: dict) -> Plan | None:
        """Every item one relation gives an entity, for "what are the X of Y"."""
        if found.get("Compound") and re.search(r"side effect", text):
            subject, relation, kind = found["Compound"][0], SIDE_EFFECT, "side effects"
        elif found.get("Disease") and re.search(r"symptom", text):
            subject, relation, kind = found["Disease"][0], PRESENTS, "symptoms"
        elif not found.get("Gene"):
            return None
        else:
            subject = found["Gene"][0]
            if re.search(r"anatom", text):
                if _DOWN.search(text):
                    relation, kind = "Anatomy-downregulates-Gene", "anatomy downregulating it"
                elif _UP.search(text):
                    relation, kind = "Anatomy-upregulates-Gene", "anatomy upregulating it"
                else:
                    relation, kind = "Anatomy-expresses-Gene", "anatomy expressing it"
            elif re.search(r"molecular function", text):
                relation, kind = "Gene-participates-Molecular Function", "molecular functions"
            elif re.search(r"biological|\bprocess", text):
                relation, kind = PROCESS, "biological processes"
            else:
                return None
        names = sorted(self._name(n) for n in self._via(subject, relation))
        if not names:
            return None
        listed = ", ".join(names)
        return Plan("listing", [f"Query result: the complete list of {kind} for "
                                f"{self._name(subject)}: {listed}."], [listed])

    def plan(self, question: str) -> Plan | None:
        """The plan for a question, or None when its shape is not recognised."""
        text = question.lower()
        found = self.entities(question)
        for shape in (self._same_profile, self._most, self._both, self._linked,
                      self._located, self._count, self._listing):
            result = shape(text, found)
            if result is not None:
                return result
        return None
