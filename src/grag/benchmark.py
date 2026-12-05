"""
Running the GRBench question sets across every retrieval condition.

This turns the demo into an actual experiment: the same questions, the same
model, the same decoding parameters, with only the retrieval condition
varying.

THE QUESTION SETS
-----------------
From https://huggingface.co/datasets/PeterJinGo/GRBench, one JSON-lines file
per graph. The two that match graphs this project holds:

    healthcare.json  270 questions  (Hetionet -> our `biomedical`)
    legal.json       180 questions  (CourtListener -> our `legal`)

Each record is {qid, question, answer, level}, where level is easy (single-hop
lookup), medium (multi-hop reasoning) or hard (inductive reasoning over
retrieved context). The level split matters more than the headline number:
GraphRAG should help most on medium, where the answer needs a chain of
relationships that no single node states.

SCORING
-------
GRBench's own `eval.py` reports exact match, BLEU, ROUGE and a GPT-4 judge.
This module implements the first three locally and substitutes a containment
metric for the fourth, for reasons worth stating explicitly in a write-up:

  * **exact_match** is reported because GRBench reports it, but it is close
    to meaningless for a chat-tuned SLM: the gold answer is "Etoposide" and
    the model says "The compound is Etoposide." That scores 0. Read it as a
    lower bound, not as accuracy.

  * **contains** (gold answer appears in the prediction, normalised) is the
    primary metric here. It is exactly what GRBench's *own* alternate judge
    prompt asks GPT-4 to decide - "judge if the ground truth is inside the
    model prediction with string match" - and it does not punish a model for
    answering in a sentence.

  * **rouge_l** captures partial credit on multi-part answers, where gold is
    a list like "Conjunctivitis, Sensitisation, Chemical burn" and a
    prediction may get some of them.

  * **GPT-4 judge: not implemented.** It needs an OpenAI key this project
    does not use. Judging with the same local SLM that produced the answers
    would bias every condition toward its own phrasing, which is worse than
    not judging at all. `contains` plus `rouge_l` is the honest substitute,
    and the gap between exact_match and contains is itself informative -
    it measures verbosity, not knowledge.

No metric here is a substitute for reading the evidence on a few failures;
`run()` keeps the retrieved evidence on every record so that is possible.
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

from . import config, slm

# The question sets are small (a few hundred KB) and ship with the repo, so
# they are looked up there and do not move with GRAG_DATA_DIR.
QUESTIONS_DIR = config.REPO_ROOT / "data" / "grbench_questions"

# The domain in this project -> its GRBench question file.
#
#   biomedical <- healthcare.json   Hetionet. An exact match: the questions
#                                   were written against this graph.
#   legal      <- legal.json        CourtListener. Also an exact match.
#   citation   <- computer_science.json
#                                   NOT an exact match, and this must be
#                                   stated wherever its numbers appear.
#                                   GRBench ships no dblp.json; its academic
#                                   questions were written against MAPLE,
#                                   while the graph here is DBLP v14. The
#                                   schemas line up (paper / author / venue,
#                                   and the questions ask "who are the
#                                   authors of <title>"), and a spot check of
#                                   10 question titles found 8 present in
#                                   DBLP - so most questions are answerable,
#                                   but a systematic ~20% are unanswerable
#                                   because the paper is simply absent.
#                                   Those depress every condition equally, so
#                                   comparisons BETWEEN conditions stay
#                                   meaningful while the absolute scores
#                                   understate performance.
DOMAIN_QUESTION_FILES = {
    "biomedical": "healthcare.json",
    "legal": "legal.json",
    "citation": "computer_science.json",
}


@dataclass
class Question:
    qid: str
    question: str
    answer: str
    level: str
    domain: str

    @property
    def gold_answers(self) -> list[str]:
        """
        Gold answers split on commas.

        Many healthcare answers are lists ("Conjunctivitis, Sensitisation,
        ..."). Splitting lets `contains` award credit for finding any of
        them, and `rouge_l` still scores the whole string.
        """
        parts = [p.strip() for p in str(self.answer).split(",")]
        return [p for p in parts if p]


def load_questions(domain: str | None = None, level: str | None = None,
                   limit: int | None = None,
                   path: Path | None = None) -> list[Question]:
    """
    Load a domain's GRBench questions.

    The files are JSON-lines despite the .json extension, so this handles
    both shapes rather than assuming one.
    """
    domain = domain or config.ACTIVE_DOMAIN
    if path is None:
        filename = DOMAIN_QUESTION_FILES.get(domain)
        if filename is None:
            raise KeyError(
                f"No GRBench question file is mapped to domain {domain!r}. "
                f"Known: {sorted(DOMAIN_QUESTION_FILES)}"
            )
        path = QUESTIONS_DIR / filename

    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Download the question sets first:\n"
            f"    from huggingface_hub import hf_hub_download\n"
            f"    hf_hub_download('PeterJinGo/GRBench', "
            f"'{path.name}', repo_type='dataset')"
        )

    text = path.read_text(encoding="utf-8")
    try:
        raw = json.loads(text)
        if isinstance(raw, dict):
            raw = [raw]
    except json.JSONDecodeError:
        raw = [json.loads(line) for line in text.splitlines() if line.strip()]

    questions = [
        Question(qid=str(r.get("qid", i)), question=r["question"],
                 answer=r.get("answer", ""), level=r.get("level", "unknown"),
                 domain=domain)
        for i, r in enumerate(raw)
    ]
    if level:
        questions = [q for q in questions if q.level == level]
    if limit:
        questions = questions[:limit]
    return questions


# --- metrics ---------------------------------------------------------------

_PUNCT_RE = re.compile(r"[^\w\s]")
_WS_RE = re.compile(r"\s+")
_ARTICLES_RE = re.compile(r"\b(a|an|the)\b")


def normalise(text: str) -> str:
    """
    SQuAD-style normalisation: lowercase, strip punctuation and articles,
    collapse whitespace. Used by every metric so they agree on what counts
    as the same string.
    """
    text = str(text or "").lower()
    text = _PUNCT_RE.sub(" ", text)
    text = _ARTICLES_RE.sub(" ", text)
    return _WS_RE.sub(" ", text).strip()


# GRBench writes the answer to a yes/no question as "Yes"/"No" in legal and
# as "True"/"False" in healthcare. The answer format asks every condition for
# True/False, so without this a correct "False" is marked wrong against a
# gold "No" - which cost the direct-answer conditions every legal `hard`
# yes/no question while the reasoning conditions, which answer in a
# sentence ("No, the case does not..."), were unaffected.
_BOOLEAN = {"true": "yes", "false": "no"}
_BOOLEAN_RE = re.compile(r"\b(true|false)\b")


def _is_boolean(gold: str) -> bool:
    return normalise(gold) in ("yes", "no", "true", "false")


def _booleans(text: str) -> str:
    """A normalised string with true/false rewritten as yes/no."""
    return _BOOLEAN_RE.sub(lambda m: _BOOLEAN[m.group(1)], text)


def exact_match(prediction: str, gold: str) -> float:
    pred, gold_norm = normalise(prediction), normalise(gold)
    if _is_boolean(gold):
        pred, gold_norm = _booleans(pred), _booleans(gold_norm)
    return float(pred == gold_norm)


def _list_items(text: str) -> set[str]:
    """The items of a list answer. An item holding a comma splits the same way on both sides."""
    parts = re.split(r",|;|\band\b", text)
    return {item for item in (normalise(p) for p in parts) if item}


def exact_set(prediction: str, gold: str) -> float:
    """
    `exact_match` with list order and list punctuation ignored. GRBench's list
    answers have no meaningful order, so a correct list in another order fails
    `exact_match`; the same items, no more and no fewer, pass here.
    """
    if _is_boolean(gold):
        return exact_match(prediction, gold)
    return float(_list_items(prediction) == _list_items(gold))


def contains(prediction: str, question: Question) -> float:
    """
    1.0 if any gold answer appears in the prediction, matched on WORD
    BOUNDARIES.

    The word-boundary requirement is not pedantry; plain substring matching
    silently inverts the results on yes/no questions. GRBench's legal `hard`
    set asks "Can the sentence given be validated with the given case?" with
    a gold answer of "No" - and "no" is a substring of "not", "nothing",
    "known" and "cannot". So a model answering "The evidence does **not**
    contain any information about this case" scored a perfect 1.0 for a
    non-answer, and the closed-book condition scored 1.000 on `hard` purely
    by hedging. Every short gold answer has this problem; yes/no answers
    have it severely.

    For multi-part gold answers the match stays deliberately lenient (any,
    not all): a model naming three of five real side effects has
    demonstrably retrieved the right evidence.
    """
    pred = normalise(prediction)
    if not pred:
        return 0.0

    # SHORT GOLD ANSWERS ARE SCORED AGAINST THE CONCLUSION ONLY.
    #
    # A large part of GRBench is counting and yes/no questions: 61 of
    # computer_science's 150 answers are 4 characters or fewer ("1" x19,
    # "2" x10), as are 34 of legal's 90 medium ("2" x22) and 55 of
    # healthcare's 270. For a gold of "2", scanning the whole prediction
    # matches any incidental standalone "2" - "there are 3 papers, 2 venues
    # and 1 author" scores a point against gold "2" whatever it concluded.
    #
    # Restricting short-answer matching to the tail of the response scores
    # what the model actually concluded rather than anything it happened to
    # mention while reasoning. Longer gold answers (entity names, author
    # lists) are distinctive enough that a full-text match is safe, and
    # staying lenient there is what lets a partial list still count.
    short = all(len(normalise(g)) <= 4 for g in question.gold_answers)
    haystacks = [pred]
    if short:
        tail = pred[-160:]
        haystacks = [tail]

    for gold in question.gold_answers:
        gold_norm = normalise(gold)
        if not gold_norm:
            continue
        searched = haystacks
        if _is_boolean(gold):
            gold_norm = _booleans(gold_norm)
            searched = [_booleans(h) for h in haystacks]
        pattern = rf"(?<!\w){re.escape(gold_norm)}(?!\w)"
        if any(re.search(pattern, h) for h in searched):
            return 1.0
    return 0.0


def rescore(report: Path) -> int:
    """
    Score a saved report's answers again with the current metrics, in place.

    Returns how many rows changed. The answers themselves are untouched, so
    a change to the scoring never needs the model to be run again.
    """
    payload = json.loads(Path(report).read_text())
    questions = {q.qid: q for q in load_questions(payload["domain"])}
    changed = 0
    for row in payload["results"]:
        question = questions[row["qid"]]
        new = {"exact_match": exact_match(row["prediction"], question.answer),
               "contains": contains(row["prediction"], question),
               "rouge_l": rouge_l(row["prediction"], question.answer)}
        changed += any(row[k] != v for k, v in new.items())
        row.update(new)
    Path(report).write_text(json.dumps(payload, indent=2))
    return changed


def _lcs_length(a: list[str], b: list[str]) -> int:
    if not a or not b:
        return 0
    previous = [0] * (len(b) + 1)
    for token_a in a:
        current = [0]
        for j, token_b in enumerate(b):
            if token_a == token_b:
                current.append(previous[j] + 1)
            else:
                current.append(max(current[j], previous[j + 1]))
        previous = current
    return previous[-1]


def rouge_l(prediction: str, gold: str) -> float:
    """
    ROUGE-L F1, implemented directly.

    Written here rather than pulled from `evaluate`/`rouge_score` to keep the
    benchmark runnable offline: those packages fetch metric scripts from the
    Hub on first use, which turns a local evaluation into a network
    dependency that fails opaquely behind a proxy.
    """
    pred_tokens = normalise(prediction).split()
    gold_tokens = normalise(gold).split()
    if not pred_tokens or not gold_tokens:
        return 0.0
    lcs = _lcs_length(pred_tokens, gold_tokens)
    if lcs == 0:
        return 0.0
    precision = lcs / len(pred_tokens)
    recall = lcs / len(gold_tokens)
    return 2 * precision * recall / (precision + recall)


# --- running ---------------------------------------------------------------

@dataclass
class Result:
    qid: str
    level: str
    condition: str
    question: str
    gold: str
    prediction: str
    exact_match: float
    contains: float
    rouge_l: float
    latency_seconds: float
    retrieval_seconds: float
    evidence: str = ""
    error: str | None = None
    # Filled by runs from frozen evidence (scripts/run_frozen.py): what the
    # model returned before any final-line extraction, a hash of the first
    # prompt it was sent and of the evidence, and how many calls it made.
    raw_output: str = ""
    prompt_sha: str = ""
    evidence_sha: str = ""
    model_calls: int = 0

    def as_dict(self) -> dict:
        d = dict(self.__dict__)
        # Evidence can be several KB per row; keep a capped excerpt so the
        # saved file stays readable while still supporting failure analysis.
        d["evidence"] = self.evidence[:2000]
        return d


@dataclass
class BenchmarkRun:
    domain: str
    model: str
    results: list[Result] = field(default_factory=list)
    elapsed_seconds: float = 0.0

    def as_dict(self) -> dict:
        return {
            "domain": self.domain,
            "model": self.model,
            "elapsed_seconds": round(self.elapsed_seconds, 1),
            "n_results": len(self.results),
            "results": [r.as_dict() for r in self.results],
        }

    def save(self, path: Path | None = None) -> Path:
        config.ensure_artifact_dirs()
        path = path or (config.REPORTS_DIR /
                        f"benchmark_{self.domain}_{config.model_tag(self.model)}.json")
        path.write_text(json.dumps(self.as_dict(), indent=2))
        return path


def run(questions, retrievers: dict, model: str | None = None,
        progress: bool = True, checkpoint: Path | None = None,
        workers: int | None = None) -> BenchmarkRun:
    """
    Run every question through every condition.

    A condition is either a retriever, answered through `slm.answer`, or an
    object with its own `answer(question, model)` - the reasoning conditions
    in `reasoning.py`, which make more than one model call per question.

    Failures are recorded on the row rather than raised, so one bad question
    cannot abort a run of several hundred.

    `checkpoint` is a JSON-lines file each answer is appended to as it is
    produced. A run started again with the same file skips what is already
    there, so a full sweep that dies in its sixth hour loses minutes, not
    the night.

    `workers` answers that many (question, condition) pairs at once
    (default `config.SLM_WORKERS`). It only helps when the Ollama server was
    started with OLLAMA_NUM_PARALLEL at least as large; otherwise the
    requests queue on the server and nothing is gained. Results come back in
    the same order whatever the setting.
    """
    from concurrent.futures import ThreadPoolExecutor, as_completed
    import threading

    model = model or config.model_label()
    workers = max(1, int(workers or config.SLM_WORKERS))
    domain = questions[0].domain if questions else config.ACTIVE_DOMAIN
    run_result = BenchmarkRun(domain=domain, model=model)
    start = time.time()

    saved: dict[tuple[str, str], Result] = {}
    if checkpoint is not None and Path(checkpoint).exists():
        for line in Path(checkpoint).read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = Result(**json.loads(line))
                saved[row.qid, row.condition] = row

    def answer_one(question: Question, name: str) -> Result:
        import hashlib

        retriever = retrievers[name]
        slm.reset_prompt_log()
        if hasattr(retriever, "answer"):
            record = retriever.answer(question.question, model=model)
        else:
            record = slm.answer(question.question, retriever, model=model)
        prediction = record.answer or ""
        prompts = slm.prompt_log()
        raw = record.raw or {}
        raw_output = (raw.get("text") if isinstance(raw.get("text"), str) else None)
        if raw_output is None and raw.get("samples"):
            raw_output = "\n\n=====\n\n".join(raw["samples"])
        if raw_output is None:
            raw_output = prediction
        return Result(
            raw_output=raw_output,
            prompt_sha=(hashlib.sha256(prompts[0].encode("utf-8")).hexdigest()[:16]
                        if prompts else ""),
            evidence_sha=hashlib.sha256(record.evidence.text.encode("utf-8")
                                        ).hexdigest()[:16],
            model_calls=len(prompts),
            qid=question.qid,
            level=question.level,
            condition=name,
            question=question.question,
            gold=question.answer,
            prediction=prediction,
            exact_match=exact_match(prediction, question.answer),
            contains=contains(prediction, question),
            rouge_l=rouge_l(prediction, question.answer),
            latency_seconds=record.latency_seconds,
            retrieval_seconds=record.retrieval_seconds,
            evidence=record.evidence.text,
            error=record.error,
        )

    # A live bar instead of a log line every so often: how far along, how
    # long is left, and the running `contains` score of each condition - so a
    # run that is going badly can be seen (and stopped) early rather than
    # discovered at the end.
    from tqdm.auto import tqdm

    tasks = [(question, name) for question in questions for name in retrievers]
    bar = tqdm(total=len(tasks), unit="answer",
               desc=f"benchmark {domain}", disable=not progress)
    hits = {name: 0.0 for name in retrievers}
    seen = {name: 0 for name in retrievers}
    done: dict[tuple[str, str], Result] = {}
    write_lock = threading.Lock()

    def record(result: Result, fresh: bool) -> None:
        with write_lock:
            done[result.qid, result.condition] = result
            if fresh and checkpoint is not None:
                with Path(checkpoint).open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(result.as_dict()) + "\n")
            hits[result.condition] += result.contains
            seen[result.condition] += 1
            bar.update(1)
            bar.set_postfix({n: f"{hits[n] / seen[n]:.2f}"
                             for n in retrievers if seen[n]}, refresh=False)

    if workers > 1:
        slm.warm_up()

    todo = []
    for question, name in tasks:
        if (question.qid, name) in saved:
            record(saved[question.qid, name], fresh=False)
        else:
            todo.append((question, name))

    if workers == 1:
        for question, name in todo:
            record(answer_one(question, name), fresh=True)
    else:
        # One condition at a time across the questions, not one question at
        # a time across the conditions: requests of the same kind then arrive
        # together, which is what lets a batching backend fill its batches.
        position = {name: i for i, name in enumerate(retrievers)}
        todo.sort(key=lambda task: position[task[1]])
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(answer_one, q, n) for q, n in todo]
            for future in as_completed(futures):
                record(future.result(), fresh=True)
    bar.close()

    run_result.results = [done[q.qid, name] for q, name in tasks]
    run_result.elapsed_seconds = time.time() - start
    return run_result


# --- reporting -------------------------------------------------------------

METRICS = ("contains", "exact_match", "rouge_l")


def summarise(run_result: BenchmarkRun) -> dict:
    """Aggregate scores by condition, and by condition x level."""
    by_condition: dict[str, dict] = {}
    conditions = sorted({r.condition for r in run_result.results})
    levels = sorted({r.level for r in run_result.results})

    for condition in conditions:
        rows = [r for r in run_result.results if r.condition == condition]
        entry: dict = {"n": len(rows),
                       "errors": sum(1 for r in rows if r.error),
                       "mean_latency": round(
                           sum(r.latency_seconds for r in rows) / max(1, len(rows)), 2),
                       "mean_retrieval": round(
                           sum(r.retrieval_seconds for r in rows) / max(1, len(rows)), 3)}
        for metric in METRICS:
            entry[metric] = round(
                sum(getattr(r, metric) for r in rows) / max(1, len(rows)), 4)
        entry["by_level"] = {}
        for level in levels:
            level_rows = [r for r in rows if r.level == level]
            if not level_rows:
                continue
            entry["by_level"][level] = {
                "n": len(level_rows),
                **{m: round(sum(getattr(r, m) for r in level_rows)
                            / len(level_rows), 4) for m in METRICS},
            }
        by_condition[condition] = entry

    return {"domain": run_result.domain, "model": run_result.model,
            "conditions": by_condition}


def render(summary: dict) -> str:
    lines = [
        f"GRBench benchmark - domain '{summary['domain']}', model {summary['model']}",
        "=" * 90,
        "",
        f"{'condition':<26}{'n':>5}{'contains':>10}{'exact':>8}{'rougeL':>8}"
        f"{'retr(s)':>9}{'total(s)':>10}{'err':>5}",
        "-" * 90,
    ]
    for name, entry in summary["conditions"].items():
        lines.append(
            f"{name:<26}{entry['n']:>5}{entry['contains']:>10.3f}"
            f"{entry['exact_match']:>8.3f}{entry['rouge_l']:>8.3f}"
            f"{entry['mean_retrieval']:>9.3f}{entry['mean_latency']:>10.2f}"
            f"{entry['errors']:>5}")

    levels = sorted({lvl for e in summary["conditions"].values()
                     for lvl in e["by_level"]})
    if levels:
        lines += ["", "contains, broken down by question level", "-" * 90]
        header = f"{'condition':<26}" + "".join(f"{lvl:>12}" for lvl in levels)
        lines.append(header)
        for name, entry in summary["conditions"].items():
            row = f"{name:<26}"
            for lvl in levels:
                cell = entry["by_level"].get(lvl)
                row += f"{cell['contains']:>12.3f}" if cell else f"{'-':>12}"
            lines.append(row)
        lines += [
            "",
            "Levels: easy = single-hop lookup, medium = multi-hop reasoning,",
            "hard = inductive reasoning over retrieved context. Graph structure",
            "should pay off most on medium, where the answer is a chain of",
            "relationships rather than a property of one node.",
        ]

    lines += [
        "",
        "'contains' = gold answer appears in the prediction; this is the primary",
        "metric and matches GRBench's own string-match judge prompt. 'exact' is",
        "reported for comparability with the GRBench paper but is a lower bound:",
        "a chat model answering 'The compound is Etoposide.' scores 0 against a",
        "gold of 'Etoposide'. The gap between them measures verbosity.",
    ]
    return "\n".join(lines)


def save_summary(summary: dict, domain: str, path: Path | None = None) -> Path:
    config.ensure_artifact_dirs()
    path = path or config.REPORTS_DIR / f"benchmark_summary_{domain}.json"
    path.write_text(json.dumps(summary, indent=2))
    return path


# --- multi-domain ----------------------------------------------------------

def sample_questions(domain: str, per_level: int | None = None,
                     levels: Sequence[str] | None = None) -> list[Question]:
    """
    Stratified sample: up to `per_level` questions from EACH level.

    Sampling per level rather than off the top of the file matters, because
    the files are ordered by level - the first 50 questions of
    healthcare.json are all `easy`. A naive `limit=50` therefore measures
    single-hop lookup only and says nothing about multi-hop reasoning, which
    is the case graph structure is supposed to help with.

    `per_level=None` returns everything.
    """
    questions = load_questions(domain)
    available = sorted({q.level for q in questions})
    wanted = list(levels) if levels else available

    out: list[Question] = []
    for level in wanted:
        rows = [q for q in questions if q.level == level]
        out.extend(rows if per_level is None else rows[:per_level])
    return out


def run_all_domains(domains: Sequence[str] | None = None,
                    per_level: int | None = None,
                    levels: Sequence[str] | None = None,
                    model: str | None = None,
                    progress: bool = True,
                    reasoning: bool = True,
                    workers: int | None = None,
                    conditions: Sequence[str] | None = None,
                    questions: dict | None = None,
                    tag: str | None = None,
                    retry_failed: bool = False) -> dict[str, BenchmarkRun]:
    """
    Run the benchmark across several domains, each with its own backend.

    Each domain gets the retrieval conditions it can actually support -
    biomedical uses the dense Chroma index, legal and citation use Neo4j
    full-text - so `all_retrievers` is rebuilt per domain rather than shared.

    NOTE ON LEVELS: GRBench does not ship `hard` questions for every graph.
    healthcare and computer_science have easy + medium only; `hard` exists
    only for legal (20 questions). A missing level here is a property of the
    benchmark, not a gap in this code.

    `conditions` restricts the run to the named conditions; `questions`
    ({domain: [Question]}) replaces the stratified sample; `tag` names the
    run, giving it its own checkpoint and report so a trial on the
    development questions never overwrites the full sweep. `retry_failed`
    reopens a finished report and generates again only the answers that
    failed to be produced.

    `reasoning=True` adds the four inference-time reasoning conditions over
    GraphRAG (see `reasoning.py`) to every domain. They cost about ten model
    calls per question between them, so the full sweep - 600 questions, up
    to ten conditions - runs for many hours on a single GPU. It checkpoints
    as it goes: start it again after an interruption and it carries on. Pass
    `per_level` for a stratified subset.

    A domain this computer cannot serve - no Neo4j database for it, and too
    large to hold in memory - is reported and skipped, so the sweep still
    runs the domains that are available.
    """
    from . import graph_backend, retrieval
    from . import reasoning as reasoning_conditions

    domains = list(domains) if domains else list(DOMAIN_QUESTION_FILES)
    runs: dict[str, BenchmarkRun] = {}

    chosen = questions or {}
    for domain in domains:
        questions = chosen.get(domain) or sample_questions(
            domain, per_level=per_level, levels=levels)
        if not questions:
            print(f"[{domain}] no questions for levels={levels} - skipped")
            continue

        counts: dict[str, int] = {}
        for q in questions:
            counts[q.level] = counts.get(q.level, 0) + 1
        print(f"\n=== {domain}: {len(questions)} questions {counts}")

        ready, reason = graph_backend.domain_ready(domain)
        if not ready:
            print(f"    SKIPPED - {reason}")
            continue

        # The same backend the DPO stages use: in memory when the domain
        # fits, whether or not a Neo4j server happens to be running. Picking
        # "whatever is up" made the evidence depend on the day.
        from .preferences import graph_backend_for
        backend = graph_backend_for(domain)
        retrievers = retrieval.all_retrievers(domain=domain, backend=backend)
        if conditions:
            retrievers = {n: r for n, r in retrievers.items() if n in conditions}
        if reasoning:
            # `graph_rag` is one cached retrieval, shared with all four
            # reasoning conditions, so they see identical evidence.
            reasoners = reasoning_conditions.graph_reasoners(
                retrieval.all_retrievers(domain=domain, backend=backend)["graph_rag"]
                if "graph_rag" not in retrievers else retrievers["graph_rag"])
            retrievers.update({n: r for n, r in reasoners.items()
                               if not conditions or n in conditions})
        print(f"    conditions: {list(retrievers)}")

        # A sample and the full set checkpoint separately, so a quick trial
        # never feeds stale rows into the real run or the other way round.
        size = tag or ("full" if per_level is None and not levels
                       else f"n{len(questions)}")
        stem = f"benchmark_{domain}_{config.model_tag(model)}"
        checkpoint = config.REPORTS_DIR / f"{stem}.{size}.partial.jsonl"
        config.ensure_artifact_dirs()
        report = config.REPORTS_DIR / (f"{stem}.{tag}.json" if tag else f"{stem}.json")
        if retry_failed and report.exists() and not checkpoint.exists():
            # Start from the finished report, minus the answers that were
            # never produced (out of memory, a dropped connection), so only
            # those are generated again.
            kept = [row for row in json.loads(report.read_text())["results"]
                    if not str(row.get("error") or "").startswith("generation failed")]
            checkpoint.write_text("".join(json.dumps(row) + "\n" for row in kept),
                                  encoding="utf-8")
        run_result = run(questions, retrievers, model=model, progress=progress,
                         checkpoint=checkpoint, workers=workers)
        # A named run keeps its own report; only an untagged run writes the
        # default file the notebook and the charts read.
        run_result.save(config.REPORTS_DIR / f"{stem}.{tag}.json" if tag else None)
        checkpoint.unlink(missing_ok=True)
        runs[domain] = run_result
        print(f"    done in {run_result.elapsed_seconds / 60:.1f} min")

    return runs


def render_all(runs: dict[str, BenchmarkRun]) -> str:
    """One table per domain, plus a combined `contains` view by level."""
    blocks = []
    summaries = {}
    for domain, run_result in runs.items():
        summary = summarise(run_result)
        summaries[domain] = summary
        save_summary(summary, domain)
        blocks.append(render(summary))

    levels = sorted({lvl for s in summaries.values()
                     for e in s["conditions"].values() for lvl in e["by_level"]})
    conditions = sorted({c for s in summaries.values() for c in s["conditions"]})

    lines = ["", "=" * 90,
             "ALL DOMAINS - 'contains' by condition and level",
             "=" * 90, ""]
    header = f"{'domain':<12}{'condition':<26}" + "".join(f"{lv:>10}" for lv in levels) + f"{'overall':>10}"
    lines.append(header)
    lines.append("-" * len(header))
    for domain, summary in summaries.items():
        for condition in conditions:
            entry = summary["conditions"].get(condition)
            if not entry:
                continue
            row = f"{domain:<12}{condition:<26}"
            for lv in levels:
                cell = entry["by_level"].get(lv)
                row += f"{cell['contains']:>10.3f}" if cell else f"{'-':>10}"
            row += f"{entry['contains']:>10.3f}"
            lines.append(row)
        lines.append("")

    lines += [
        "The flat-retrieval control differs by domain: `vector_rag` is dense",
        "(Chroma) for biomedical, `text_rag` is lexical (Neo4j full-text) for",
        "legal and citation, which are too large to embed. Both return node",
        "text without relationships, so flat-vs-graph is comparable WITHIN a",
        "domain but the absolute numbers are not comparable ACROSS domains.",
        "",
        "citation questions come from GRBench's computer_science.json (MAPLE)",
        "while the graph is DBLP v14 - roughly 20% of its papers are absent,",
        "which depresses every condition equally.",
        "",
        "GRBench ships `hard` questions only for legal (20).",
    ]
    return "\n\n".join(blocks) + "\n" + "\n".join(lines)
