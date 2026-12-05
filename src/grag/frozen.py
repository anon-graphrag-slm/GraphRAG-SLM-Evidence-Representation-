"""
Frozen evidence: retrieve once, save it, and read it back in every run.

Before this, every run retrieved its own evidence, and the graph expansion
walked Python sets whose order changes with the per-process hash seed. The
same question could get different evidence in two runs, so comparisons
across runs were not truly paired. Now:

  1. `freeze(domain)` retrieves the evidence for every manifest question
     once, per retrieval condition, and writes one JSON line per question to
     data/artifacts/evidence/<domain>/<condition>.jsonl. The graph_rag file
     keeps the structure (nodes, every edge, the lines it was written from),
     so `serialise.py` can write the same evidence in other forms.
  2. `FrozenRetriever` serves those files through the ordinary `Retriever`
     interface, so the benchmark loop, the reasoning conditions and the
     prompts are unchanged; only where the evidence comes from changes.
  3. `sha256` of every file goes into the results log.

Nothing time-dependent is written to an evidence file (retrieval seconds go
to a separate `<condition>.timing.json`), so two freezes in two processes
must produce byte-identical files; `scripts/freeze_evidence.py --verify`
checks exactly that.

IRCoT asks for more evidence mid-answer, about entities the model names.
Those follow-up queries cannot be known in advance: `FrozenRetriever` runs
them live (retrieval is deterministic now) and appends each to
`<condition>.followups.jsonl`, so a rerun reads the same text back.
"""

from __future__ import annotations

import hashlib
import json
import threading
import time
from pathlib import Path

from . import config
from .retrieval import Evidence

EVIDENCE_DIR = config.ARTIFACTS_DIR / "evidence"


def path_for(domain: str, condition: str) -> Path:
    return EVIDENCE_DIR / domain / f"{condition}.jsonl"


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def text_sha(text: str) -> str:
    return hashlib.sha256(str(text).encode("utf-8")).hexdigest()[:16]


def _row(uid: str, qid: str, question: str, evidence: Evidence) -> dict:
    details = dict(evidence.details or {})
    structure = details.pop("structure", None)
    row = {"uid": uid, "qid": qid, "question": question,
           "condition": evidence.condition, "text": evidence.text,
           "text_sha": text_sha(evidence.text),
           "seed_count": evidence.seed_count, "node_count": evidence.node_count,
           "edge_count": evidence.edge_count, "truncated": evidence.truncated,
           "details": details}
    if structure is not None:
        row["structure"] = structure
    return row


def freeze_condition(domain: str, condition: str, retriever, entries, questions,
                     out: Path | None = None, progress: bool = True) -> Path:
    """Retrieve every question once with `retriever` and write the file."""
    out = out or path_for(domain, condition)
    out.parent.mkdir(parents=True, exist_ok=True)
    timing = {}
    rows = []
    from tqdm.auto import tqdm
    for entry, question in tqdm(list(zip(entries, questions)), disable=not progress,
                                desc=f"freeze {domain}/{condition}"):
        started = time.time()
        try:
            evidence = retriever.retrieve(question.question)
        except Exception as exc:  # noqa: BLE001 - recorded, never silently empty
            evidence = Evidence(text="", condition=condition,
                                details={"error": f"{type(exc).__name__}: {exc}"})
        timing[entry.uid] = round(time.time() - started, 3)
        rows.append(_row(entry.uid, entry.qid, question.question, evidence))
    with out.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True, ensure_ascii=False) + "\n")
    out.with_suffix(".timing.json").write_text(json.dumps(timing, indent=1))
    return out


def retrievers_to_freeze(domain: str) -> dict:
    """
    {condition name: retriever} whose evidence a domain's runs read:
    GraphRAG (with its structure), the flat control at the main table's
    top_k and at Graph+Text's top_k, and the node2vec conditions where they
    exist.
    """
    from . import preferences as prefs
    from . import retrieval

    backend = prefs.graph_backend_for(domain)
    available = retrieval.all_retrievers(domain=domain, backend=backend)
    graph = available["graph_rag"].retriever      # unwrap the cache
    graph.keep_structure = True
    chosen = {"graph_rag": graph}
    for name in ("vector_rag", "text_rag", "node2vec_rag", "semantic_structural_rag"):
        if name in available:
            chosen[name] = available[name]
    hybrid = available["hybrid_rag"]
    chosen["graph_text_passages"] = hybrid.vector  # Graph+Text's passage half (top 5)
    return chosen


class FrozenRetriever:
    """
    A `Retriever` that answers from a frozen evidence file.

    `render` turns a frozen row into the evidence text; by default the text
    as it was frozen. `serialise.py` passes its S1-S5 writers here.
    Questions are matched by their text, which is what the benchmark loop
    passes to `retrieve`.
    """

    def __init__(self, domain: str, source: str, name: str | None = None,
                 render=None, live=None, path: Path | None = None):
        self.domain = domain
        self.source = source
        self.name = name or source
        self.render = render
        self.live = live
        self.path = Path(path or path_for(domain, source))
        self.sha256 = sha256(self.path)
        self.rows = {}
        for line in self.path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                self.rows[row["question"]] = row
        self._followups_path = self.path.with_name(f"{source}.followups.jsonl")
        self._followups = {}
        if self._followups_path.exists():
            for line in self._followups_path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    row = json.loads(line)
                    self._followups[row["query"]] = row["text"]
        self._lock = threading.Lock()

    def row(self, question: str) -> dict:
        return self.rows[question]

    def retrieve(self, question: str) -> Evidence:
        row = self.rows.get(question)
        if row is None:
            return self._followup(question)
        text = self.render(row) if self.render else row["text"]
        return Evidence(text=text, condition=self.name,
                        seed_count=row["seed_count"], node_count=row["node_count"],
                        edge_count=row["edge_count"], truncated=row["truncated"],
                        details={"uid": row["uid"], "frozen_sha": row["text_sha"],
                                 "text_sha": text_sha(text)})

    def retrieve_timed(self, question: str) -> tuple[Evidence, float]:
        return self.retrieve(question), 0.0

    def _followup(self, query: str) -> Evidence:
        """A query that is not a manifest question (an IRCoT follow-up)."""
        with self._lock:
            if query not in self._followups:
                if self.live is None:
                    raise KeyError(f"no frozen evidence for {query[:80]!r} "
                                   f"in {self.path}")
                text = self.live.retrieve(query).text
                self._followups[query] = text
                with self._followups_path.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps({"query": query, "text": text},
                                            ensure_ascii=False) + "\n")
            text = self._followups[query]
        return Evidence(text=text, condition=self.name,
                        details={"followup": True, "text_sha": text_sha(text)})
