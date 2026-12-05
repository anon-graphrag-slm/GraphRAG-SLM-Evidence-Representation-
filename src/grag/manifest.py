"""
One question manifest that every experiment script reads.

Before this file, each script chose its own questions: the main table used
all 600, the Node2Vec section 54 or 270, the DPO evaluation the study test
split, and the ablation 100 biomedical questions. Numbers for the same
condition then disagreed between tables. Now there is one list:

    data/manifest/questions.csv
        uid          globally unique id, e.g. "bio_0042"
        domain       biomedical | legal | citation
        qid          the id inside the domain's GRBench file
        difficulty   GRBench level: easy | medium | hard
        split        study partition from `preferences.split_questions`
        answer_type  entity | number | list | yes/no | date
        subset       "" or a named group reported separately (legal_hard)
        include      1 = part of every main table, 0 = left out everywhere

`load()` reads it and `questions()` returns `benchmark.Question` objects in
manifest order, which is the order every 0/1 correctness array in
`stats` follows.

THE LEGAL HARD RULE. Legal's 20 `hard` questions are 10 yes/no questions
("Can the sentence given be validated with the given case?", 9 of 10 "No")
and 10 that ask for a judge or docket from a quoted passage. They are kept
(include = 1) and marked `subset = legal_hard`, so every table can report
them in a separate row. They are not dropped for being unanswered by every
condition: that would be choosing questions by outcome.
"""

from __future__ import annotations

import csv
import hashlib
import re
from dataclasses import dataclass
from pathlib import Path

from . import benchmark as bm
from . import config

MANIFEST_DIR = config.REPO_ROOT / "data" / "manifest"
MANIFEST_PATH = MANIFEST_DIR / "questions.csv"
PREFIX = {"biomedical": "bio", "legal": "legal", "citation": "cit"}
FIELDS = ("uid", "domain", "qid", "difficulty", "split", "answer_type",
          "subset", "include")

_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_NUM_RE = re.compile(r"^-?\d+(?:\.\d+)?$")


@dataclass(frozen=True)
class Entry:
    uid: str
    domain: str
    qid: str
    difficulty: str
    split: str
    answer_type: str
    subset: str
    include: bool


def uid_for(domain: str, qid: str) -> str:
    return f"{PREFIX[domain]}_{int(qid):04d}" if str(qid).isdigit() \
        else f"{PREFIX[domain]}_{qid}"


def answer_type(answer: str) -> str:
    text = str(answer).strip()
    if bm.normalise(text) in ("yes", "no", "true", "false"):
        return "yes/no"
    if ", " not in text and _NUM_RE.match(text.replace(",", "")):
        return "number"
    if _DATE_RE.match(text):
        return "date"
    if len([p for p in text.split(",") if p.strip()]) >= 2:
        return "list"
    return "entity"


def build() -> list[Entry]:
    """The manifest computed from the question files and the study split."""
    from . import preferences as prefs

    entries = []
    for domain in bm.DOMAIN_QUESTION_FILES:
        split_of = {q.qid: part for part, qs in prefs.split_questions(domain).items()
                    for q in qs}
        for q in bm.load_questions(domain):
            subset = "legal_hard" if domain == "legal" and q.level == "hard" else ""
            entries.append(Entry(uid=uid_for(domain, q.qid), domain=domain, qid=q.qid,
                                 difficulty=q.level, split=split_of[q.qid],
                                 answer_type=answer_type(q.answer), subset=subset,
                                 include=True))
    return entries


def write(entries: list[Entry], path: Path = MANIFEST_PATH) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(FIELDS)
        for e in entries:
            writer.writerow([e.uid, e.domain, e.qid, e.difficulty, e.split,
                             e.answer_type, e.subset, int(e.include)])
    return path


def load(path: Path = MANIFEST_PATH) -> list[Entry]:
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing; run scripts/build_manifest.py")
    with path.open(encoding="utf-8") as handle:
        return [Entry(uid=r["uid"], domain=r["domain"], qid=r["qid"],
                      difficulty=r["difficulty"], split=r["split"],
                      answer_type=r["answer_type"], subset=r["subset"],
                      include=r["include"] == "1")
                for r in csv.DictReader(handle)]


def sha256(path: Path = MANIFEST_PATH) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def select(domain: str | None = None, split: str | None = None,
           include_only: bool = True, path: Path = MANIFEST_PATH) -> list[Entry]:
    out = []
    for e in load(path):
        if domain and e.domain != domain:
            continue
        if split and e.split != split:
            continue
        if include_only and not e.include:
            continue
        out.append(e)
    return _limit_per_domain(out)


def _limit_per_domain(entries: list[Entry]) -> list[Entry]:
    """
    Smoke tests only: with GRAG_QUESTION_LIMIT=N, keep N questions per domain,
    taken round-robin over the difficulty levels so every level is exercised.
    Order within a level is manifest order. Unset (the default) changes nothing.
    The notebook refuses the limit unless GRAG_DATA_DIR points away from the
    real data, so a partial run can never overwrite a reported one.
    """
    import os
    limit = int(os.environ.get("GRAG_QUESTION_LIMIT") or 0)
    if limit <= 0:
        return entries
    by_domain: dict = {}
    for e in entries:
        by_domain.setdefault(e.domain, {}).setdefault(e.difficulty, []).append(e)
    keep = set()
    for levels in by_domain.values():
        queues = [list(v) for v in levels.values()]
        taken = 0
        while taken < limit and any(queues):
            for q in queues:
                if q and taken < limit:
                    keep.add(id(q.pop(0)))
                    taken += 1
    return [e for e in entries if id(e) in keep]


def questions(domain: str, split: str | None = None,
              path: Path = MANIFEST_PATH) -> list[bm.Question]:
    """The domain's included questions as `benchmark.Question`, in manifest order."""
    by_qid = {q.qid: q for q in bm.load_questions(domain)}
    return [by_qid[e.qid] for e in select(domain, split, path=path)]
