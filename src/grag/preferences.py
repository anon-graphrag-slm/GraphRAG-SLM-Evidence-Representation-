"""
Building the preference data that DPO trains on.

DPO learns from pairs: for one prompt, an answer to prefer (`chosen`) and an
answer to avoid (`rejected`). Nobody labels these by hand. For every training
question the model answers K times at a non-zero temperature, each answer is
scored, and the best and worst become the pair.

The experiment builds this dataset TWICE from the same questions - once with
VectorRAG evidence in the prompt, once with GraphRAG evidence - and trains
one adapter on each. Whatever then differs between the two adapters is
attributable to the evidence the preferences were grounded in, provided
everything else was held equal. Most of this module exists to hold it equal:

  * the same questions, sampling seeds, K, temperature and prompt wording
    for both sources;
  * the same scoring rules for both sources;
  * `symmetric_pairs`: a question is kept only if it produced a usable pair
    under BOTH sources, so neither adapter sees questions the other did not.

HOW AN ANSWER IS SCORED
-----------------------
  correct     the gold answer appears in the model's final answer
              (`benchmark.contains`, the project's primary metric).
  grounded    the share of the answer's sentences that the retrieved
              evidence entails, judged by an NLI model.
  entities    the share of graph entities named in the answer that also
              appear in the evidence. Logged as a sanity signal only; it is
              not used to pick pairs.

Correct-and-grounded beats correct-but-ungrounded beats wrong-but-grounded
beats wrong-and-ungrounded: four tiers, see `preference_tier`.

WHAT THE NLI SCORE IS NOT
-------------------------
It is a proxy, not ground truth. It checks one sentence against one window of
evidence, so a conclusion that needs two facts from different windows can be
marked unsupported; and it was trained on prose, so graph triples are turned
into sentences first (`verbalise_evidence`) to avoid penalising the GraphRAG
source for its notation. `report()` prints the mean score per source so a
remaining bias is visible rather than assumed away. A human check of a
sample of pairs is still owed before the results are relied on.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

from . import benchmark as bm
from . import config, slm

# The two evidence sources, and the retrieval condition behind each. `vector`
# falls back to `text_rag` for the domains too large to embed.
SOURCES = ("vector", "graph")
SOURCE_CONDITIONS = {"vector": ("vector_rag", "text_rag"), "graph": ("graph_rag",)}

FINAL_MARKER = "Final answer:"

# Appended to the per-condition system prompts from `slm.py`, which are reused
# unchanged. The reasoning has to be written out - it is what gets scored for
# groundedness and what the adapter is trained to produce - and the fixed
# last line lets correctness be judged on the conclusion alone.
COT_INSTRUCTION = (
    "Reason step by step in a few short sentences. Then give the answer on a "
    f"final line that starts with '{FINAL_MARKER}' and contains only the answer."
)

# Off by default, so earlier results stay reproducible; --strict-answers sets it.
# The first rule answers the extra list items, the second the arrows an
# entailment model cannot read, the third the sentences that fail exact match.
STRICT_ANSWER_RULES = (
    "If the evidence opens with a 'Query result' line, that line is the exact "
    "result for this question: answer from it and add nothing else. Otherwise "
    "list only items joined to the entity by the relationship the question "
    "asks about, in the direction it asks about. "
    "Write your reasoning in plain sentences, naming things in words and "
    "never copying the arrow notation. "
    f"After '{FINAL_MARKER}' give only the name, number or True/False, or for "
    "a list only the items separated by commas, with no sentence around them, "
    "no 'and' and no full stop."
)
ANSWER_RULES = ""


def run_dir(domain: str | None = None, run: str = "main") -> Path:
    """Where one DPO run keeps its files: data/artifacts/dpo/<domain>/<run>/."""
    return config.DPO_DIR / (domain or config.ACTIVE_DOMAIN) / run


def _append_jsonl(path: Path, record: dict) -> None:
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record) + "\n")


def _read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in
            path.read_text(encoding="utf-8").splitlines() if line.strip()]


# --- train / dev / test ----------------------------------------------------

def split_questions(domain: str | None = None, seed: int | None = None,
                    fractions: tuple | None = None) -> dict[str, list[bm.Question]]:
    """
    Deterministic train / dev / test partition of a domain's questions.

    The adapters are trained on `train` and evaluated on `test`; nothing from
    `test` may reach preference generation. `dev` is reserved for tuning the
    values in `config.DPO`.

    Stratified by level so each part keeps the easy/medium mix, and ordered
    by a hash of the question text rather than by position, because the
    question files are sorted by level and template. Questions with identical
    wording hash together and so always land in the same part.
    """
    domain = domain or config.ACTIVE_DOMAIN
    seed = config.DPO["seed"] if seed is None else seed
    train_share, dev_share, _ = fractions or config.DPO["split"]

    def group_key(question: bm.Question) -> str:
        text = f"{seed}:{bm.normalise(question.question)}"
        return hashlib.sha1(text.encode("utf-8")).hexdigest()

    parts: dict[str, list[bm.Question]] = {"train": [], "dev": [], "test": []}
    questions = bm.load_questions(domain)
    for level in sorted({q.level for q in questions}):
        groups: dict[str, list[bm.Question]] = {}
        for question in questions:
            if question.level == level:
                groups.setdefault(group_key(question), []).append(question)
        total = sum(len(g) for g in groups.values())
        placed = 0
        for key in sorted(groups):
            share = placed / total
            part = ("train" if share < train_share
                    else "dev" if share < train_share + dev_share else "test")
            parts[part].extend(groups[key])
            placed += len(groups[key])
    return parts


def first_per_level(questions, limit: int | None) -> list:
    """The first `limit` questions of each level, for a small trial run."""
    if limit is None:
        return list(questions)
    kept, seen = [], {}
    for question in questions:
        seen[question.level] = seen.get(question.level, 0) + 1
        if seen[question.level] <= limit:
            kept.append(question)
    return kept


# --- prompts and answers ---------------------------------------------------

def build_prompt(question: str, evidence, generator) -> str:
    """
    The rendered prompt for one question under one condition's evidence.

    The system part is `slm.base_prompt`, so it follows `slm.PROMPT_MODE`:
    per-condition (the default, which the adapters were trained with) or
    the unified template of the experiment fixes, under which the base row
    is the same prompt as the main table's `graph_cot`.
    """
    system = slm.base_prompt(evidence.condition)
    rules = f"\n\n{ANSWER_RULES}" if ANSWER_RULES else ""
    return generator.render(f"{system}\n\n{COT_INSTRUCTION}{rules}",
                            slm.build_user_prompt(question, evidence))


def extract_final(text: str) -> tuple[str, bool]:
    """
    (final answer, whether the marker was found).

    Without the marker the whole text is returned, so an evaluation can still
    score it; preference generation discards such answers instead.
    """
    index = text.rfind(FINAL_MARKER)
    if index < 0:
        return text.strip(), False
    return text[index + len(FINAL_MARKER):].strip(), True


def split_claims(text: str) -> list[str]:
    """
    The sentences of an answer that assert something.

    The final-answer line and fragments under four words ("Step 2:") are
    dropped: a bare "testis, nipple, kidney" is not a proposition the NLI
    model can test, and the reasoning above it already states the same thing
    as a sentence.
    """
    cleaned = re.sub(rf"{re.escape(FINAL_MARKER)}[^\n]*", " ", text).replace("**", "")
    sentences = re.split(r"(?<=[.!?])\s+|\n+", cleaned)
    claims = [s.strip(" -*#\t") for s in sentences]
    return [c for c in claims if len(c.split()) >= 4]


# --- evidence as sentences, for the NLI model ------------------------------

_TRIPLE_RE = re.compile(r"^\((.+?)\) --\[(.+?)\]--> \((.+?)\)$")
_PROPERTY_RE = re.compile(r"^\((.+?)\) has (.+)$")


def _split_label(label: str) -> tuple[str, str]:
    """'Disease: migraine' -> ('disease', 'migraine'); no type -> ('', label)."""
    node_type, separator, name = label.partition(": ")
    if not separator:
        return "", label
    return node_type.replace("_", " ").lower(), name


_INLINE_TRIPLE_RE = re.compile(r"\(([^()]*)\) --\[([^\]]+)\]--> \(([^()]*)\)")

# Off by default, so earlier results stay reproducible; --plain-nli sets it for
# the preference stage, whose reward then reads what `plain_sentences` writes.
PLAIN_NLI = False


def plain_sentences(text: str) -> str:
    """
    Every triple in a text as words, wherever it stands: "(Disease: gout)
    --[DISEASE_PRESENTS_SYMPTOM]--> (Symptom: Pain)" becomes "The disease gout
    presents the symptom Pain".

    `verbalise_evidence` looks for hyphenated relation names and reads only
    whole lines, but the evidence names relations with underscores and answers
    quote triples inside sentences, so neither reached the NLI model as words.
    """
    def words(match: re.Match) -> str:
        first_type, first = _split_label(match.group(1))
        second_type, second = _split_label(match.group(3))
        relation = match.group(2).lower().replace("-", "_")
        for s_type, s_name, o_type, o_name in ((first_type, first, second_type, second),
                                               (second_type, second, first_type, first)):
            start, end = s_type.replace(" ", "_"), o_type.replace(" ", "_")
            if s_type and o_type and relation.startswith(f"{start}_") and relation.endswith(f"_{end}"):
                verb = relation[len(start) + 1:-len(end) - 1].replace("_", " ")
                if verb:
                    return f"The {s_type} {s_name} {verb} the {o_type} {o_name}"
        return f"{first} {relation.replace('_', ' ')} {second}"

    return _INLINE_TRIPLE_RE.sub(words, text)


def verbalise_evidence(text: str) -> str:
    """
    Rewrite graph triples as plain sentences; leave everything else alone.

    `(Gene: KXD1) --[ANATOMY-EXPRESSES-GENE]--> (Anatomy: brain)` becomes
    "The anatomy brain expresses the gene KXD1."

    Note the swap. GRBench stores each edge on both endpoints but keeps the
    relation name in its canonical direction, so the arrow in a triple does
    not always point the way the relation reads. When the relation names its
    two node types, they are used to put subject and object the right way
    round; a sentence saying "KXD1 expresses brain" would have the NLI model
    reject correct answers.

    This is only what the NLI model reads. The SLM is always shown the
    original triples.
    """
    lines = []
    for line in text.splitlines():
        triple = _TRIPLE_RE.match(line.strip())
        if triple:
            source_type, source = _split_label(triple.group(1))
            target_type, target = _split_label(triple.group(3))
            parts = [p.replace("_", " ").lower() for p in triple.group(2).split("-")]
            verb = " ".join(parts)
            if len(parts) == 3:
                verb = parts[1]
                if (parts[0], parts[2]) == (target_type, source_type) != (source_type, target_type):
                    source_type, source, target_type, target = (
                        target_type, target, source_type, source)
            subject = f"The {source_type} {source}" if source_type else source
            obj = f"the {target_type} {target}" if target_type else target
            lines.append(f"{subject} {verb} {obj}.")
            continue
        prop = _PROPERTY_RE.match(line.strip())
        if prop:
            node_type, name = _split_label(prop.group(1))
            subject = f"The {node_type} {name}" if node_type else name
            lines.append(f"{subject} has {prop.group(2)}.")
            continue
        lines.append(line)
    return "\n".join(lines)


class NLIScorer:
    """
    Share of an answer's sentences that the evidence entails.

    The evidence is longer than the NLI model's 512-token input, so it is cut
    into overlapping windows and each sentence is credited with its best
    window.
    """

    def __init__(self, model_id: str | None = None, device: str | None = None,
                 window_tokens: int = 256, batch_size: int = 64):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.model_id = model_id or config.NLI_MODEL
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_id)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            self.model_id).to(self.device)
        self.model.eval()
        self.window_tokens = window_tokens
        self.batch_size = batch_size

        # Label order differs between NLI checkpoints, so it is read from the
        # model rather than assumed; a wrong index would silently score
        # contradiction as support.
        labels = {int(i): str(name).lower()
                  for i, name in self.model.config.id2label.items()}
        entailment = [i for i, name in labels.items() if name == "entailment"]
        if not entailment:
            raise ValueError(f"{self.model_id} has no 'entailment' label: {labels}")
        self.entailment_index = entailment[0]

    def _windows(self, evidence: str) -> list[str]:
        ids = self.tokenizer(evidence, add_special_tokens=False)["input_ids"]
        step = self.window_tokens // 2
        return [self.tokenizer.decode(ids[i:i + self.window_tokens])
                for i in range(0, max(1, len(ids) - step), step)]

    def _entailment(self, batch: list[tuple[str, str]]) -> list[float]:
        """Entailment probability of each (premise, claim) pair."""
        import torch

        encoded = self.tokenizer(
            [p for p, _ in batch], [c for _, c in batch],
            return_tensors="pt", padding=True, truncation="longest_first",
            max_length=512).to(self.device)
        with torch.inference_mode():
            logits = self.model(**encoded).logits
        return torch.softmax(logits.float(), dim=-1)[:, self.entailment_index].tolist()

    def score(self, answer: str, evidence: str, threshold: float | None = None) -> dict:
        """`evidence` should already be verbalised."""
        import torch

        threshold = (config.DPO["entailment_probability"]
                     if threshold is None else threshold)
        claims = split_claims(answer)
        if not claims or not evidence.strip():
            return {"entailment_fraction": 0.0 if claims else None,
                    "claim_count": len(claims), "claims": []}

        windows = self._windows(evidence)
        pairs = [(window, claim) for claim in claims for window in windows]
        probabilities: list[float] = []
        start, size = 0, self.batch_size
        while start < len(pairs):
            batch = pairs[start:start + size]
            try:
                probabilities.extend(self._entailment(batch))
                start += len(batch)
                continue
            except torch.OutOfMemoryError:
                if size == 1:
                    raise
            # The GPU is shared or nearly full: halve the batch for this
            # answer and retry. Released outside the handler, where the failed
            # call's tensors are no longer referenced by the traceback. The
            # next answer starts at full size again.
            size //= 2
            torch.cuda.empty_cache()

        details = []
        for i, claim in enumerate(claims):
            best = max(probabilities[i * len(windows):(i + 1) * len(windows)])
            details.append({"claim": claim, "entailment": round(best, 4),
                            "supported": best >= threshold})
        return {
            "entailment_fraction": sum(d["supported"] for d in details) / len(details),
            "claim_count": len(details),
            "claims": details,
        }


# --- entity sanity check ---------------------------------------------------

class EntityLexicon:
    """
    Finds graph entities named in a piece of text, by exact name.

    The graph's own node names are the entity list, so no separate entity
    recogniser has to be chosen and validated. Names under four characters
    are skipped: two- and three-letter gene symbols collide with ordinary
    words.
    """

    def __init__(self, names, max_words: int = 8):
        self.names = {n for n in (bm.normalise(name) for name in names)
                      if len(n) >= 4 and not n.isdigit()}
        self.max_words = max_words

    @classmethod
    def for_domain(cls, domain: str | None = None, backend=None):
        """A lexicon from the in-memory graph, or None when there is not one."""
        backend = backend or graph_backend_for(domain)
        graph = getattr(backend, "graph", None)
        if graph is None:        # Neo4j-only domain: names are not in memory
            return None
        return cls(data.get("name") or "" for _, data in graph.nodes(data=True))

    def find(self, text: str) -> set[str]:
        words = bm.normalise(text).split()
        found = set()
        for start in range(len(words)):
            for length in range(1, self.max_words + 1):
                candidate = " ".join(words[start:start + length])
                if candidate in self.names:
                    found.add(candidate)
        return found

    def overlap(self, answer: str, evidence: str) -> dict:
        claimed = self.find(answer)
        haystack = f" {bm.normalise(evidence)} "
        unsupported = sorted(e for e in claimed if f" {e} " not in haystack)
        return {
            "entity_overlap": (1 - len(unsupported) / len(claimed)) if claimed else None,
            "unsupported_entities": unsupported,
        }


# --- tiers and pair selection ----------------------------------------------

def preference_tier(correct: bool, fraction: float,
                    grounded_fraction: float | None = None) -> int:
    """
    0 correct and grounded      2 wrong but grounded
    1 correct, not grounded     3 wrong and not grounded

    Lower is better. Correctness outranks groundedness: an answer that cites
    its evidence faithfully and still reaches the wrong conclusion must never
    be preferred over a right one.
    """
    threshold = (config.DPO["grounded_fraction"]
                 if grounded_fraction is None else grounded_fraction)
    grounded = fraction >= threshold
    if correct:
        return 0 if grounded else 1
    return 2 if grounded else 3


def select_pairs(candidates: list[dict], within_tier_gap: float | None = None,
                 limit: int | None = None) -> tuple[list[dict], str]:
    """
    (pairs, reason). The best candidate against the answers it is clearly
    better than, worst first, at most `limit` of them (default
    `config.DPO["pairs_per_question"]`); empty when no two are clearly apart.

    "Clearly" means a different tier, or the same tier with supported
    fractions at least `within_tier_gap` apart. A question whose candidates
    are all much alike is discarded rather than forced into a pair: training
    on a coin-flip preference teaches noise.

    More than one pair per question is worth having because the sampled
    answers are few and expensive: six answers can hold two differently
    wrong ones, and each is a separate thing to steer away from.
    """
    gap = config.DPO["within_tier_gap"] if within_tier_gap is None else within_tier_gap
    limit = config.DPO.get("pairs_per_question", 1) if limit is None else limit
    valid = [c for c in candidates
             if c["parse_ok"] and not c["truncated"]
             and c["entailment_fraction"] is not None]
    if len(valid) < 2:
        return [], "fewer_than_two_valid_candidates"

    ranked = sorted(valid, key=lambda c: (c["tier"], -c["entailment_fraction"],
                                          c["sample_index"]))
    for chosen in ranked:
        pairs, used = [], {chosen["text"]}
        for rejected in reversed(ranked):
            if rejected["text"] in used:
                continue
            better_tier = chosen["tier"] < rejected["tier"]
            separated = (chosen["tier"] == rejected["tier"]
                         and chosen["entailment_fraction"]
                         - rejected["entailment_fraction"] >= gap)
            if better_tier or separated:
                pairs.append({"chosen": chosen, "rejected": rejected})
                used.add(rejected["text"])
                if len(pairs) >= limit:
                    break
        if pairs:
            return pairs, "retained"
    return [], "no_clear_separation"


def select_pair(candidates: list[dict], within_tier_gap: float | None = None):
    """(pair, reason): the single strongest pair of `select_pairs`, or None."""
    pairs, reason = select_pairs(candidates, within_tier_gap, limit=1)
    return (pairs[0] if pairs else None), reason


def symmetric_pairs(vector: dict, graph: dict) -> tuple[dict, dict, dict]:
    """Keep only the questions that produced a pair under both sources."""
    shared = sorted(set(vector) & set(graph))
    attrition = {
        "vector_pairs": len(vector),
        "graph_pairs": len(graph),
        "matched": len(shared),
        "vector_only": sorted(set(vector) - set(graph)),
        "graph_only": sorted(set(graph) - set(vector)),
    }
    return ({q: vector[q] for q in shared}, {q: graph[q] for q in shared}, attrition)


# --- generation ------------------------------------------------------------

def graph_backend_for(domain: str | None = None):
    """
    The traversal backend every DPO stage uses for a domain.

    A domain small enough to hold in memory is always traversed in memory,
    even when Neo4j happens to be running. `get_backend` would otherwise pick
    whichever is available at that moment, so preference data built before
    the server was started and an evaluation run after it would see evidence
    from two different traversal implementations.
    """
    from . import graph_backend

    domain = domain or config.ACTIVE_DOMAIN
    in_memory = bool(config.domain_config(domain).get("in_memory"))
    return graph_backend.get_backend("networkx" if in_memory else "auto",
                                     domain=domain)


def source_retrievers(domain: str | None = None, backend=None,
                      planner: bool = False) -> dict:
    """{'vector': <flat retriever>, 'graph': <GraphRAG retriever>} for a domain."""
    from . import retrieval

    available = retrieval.all_retrievers(
        domain=domain, backend=backend or graph_backend_for(domain), planner=planner)
    chosen = {}
    for source, names in SOURCE_CONDITIONS.items():
        chosen[source] = next(available[n] for n in names if n in available)
    return chosen


def generate_candidates(questions, generator, nli, retrievers: dict,
                        out_dir: Path, lexicon: EntityLexicon | None = None,
                        settings: dict | None = None, progress: bool = True) -> Path:
    """
    Sample and score K answers per question per source.

    One line per (question, source) is appended to `candidates.jsonl` as it
    completes, and anything already there is skipped, so an interrupted run
    resumes where it stopped instead of repeating an hour of sampling.
    """
    from tqdm.auto import tqdm

    settings = settings or config.DPO
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "candidates.jsonl"
    done = {(r["qid"], r["source"]) for r in _read_jsonl(path)}

    bar = tqdm(total=len(questions) * len(retrievers), unit="prompt",
               desc="preference candidates", disable=not progress)
    for question in questions:
        # The same seed for both sources: the sampling noise is then shared,
        # and only the evidence differs between a question's two prompts.
        digest = hashlib.sha1(f"{settings['seed']}:{question.qid}".encode()).hexdigest()
        seed = int(digest[:8], 16)
        for source, retriever in retrievers.items():
            bar.update(1)
            if (question.qid, source) in done:
                continue
            evidence = retriever.retrieve(question.question)
            prompt = build_prompt(question.question, evidence, generator)
            premise = verbalise_evidence(plain_sentences(evidence.text) if PLAIN_NLI
                                         else evidence.text)
            candidates = []
            for index, sample in enumerate(generator.sample(
                    prompt, n=settings["k"], temperature=settings["temperature"],
                    top_p=settings["top_p"],
                    max_new_tokens=settings["max_new_tokens"], seed=seed)):
                final, parse_ok = extract_final(sample["text"])
                nli_score = nli.score(plain_sentences(sample["text"]) if PLAIN_NLI
                                      else sample["text"], premise,
                                      settings["entailment_probability"])
                fraction = nli_score["entailment_fraction"]
                correct = bool(parse_ok and bm.contains(final, question))
                candidate = {
                    "sample_index": index,
                    "text": sample["text"],
                    "final_answer": final,
                    "parse_ok": parse_ok,
                    "truncated": sample["truncated"],
                    "correct": correct,
                    "rouge_l": round(bm.rouge_l(final, question.answer), 4),
                    "entailment_fraction": fraction,
                    "claims": nli_score["claims"],
                    "tier": (preference_tier(correct, fraction,
                                             settings["grounded_fraction"])
                             if fraction is not None else None),
                }
                if lexicon is not None:
                    candidate.update(lexicon.overlap(sample["text"], evidence.text))
                candidates.append(candidate)
            _append_jsonl(path, {
                "qid": question.qid, "source": source, "level": question.level,
                "question": question.question, "gold": question.answer,
                "condition": evidence.condition, "prompt": prompt,
                "prompt_tokens": generator.count_tokens(prompt),
                "candidates": candidates,
            })
    bar.close()
    return path


def build_pairs(out_dir: Path, settings: dict | None = None) -> dict:
    """
    Turn `candidates.jsonl` into the two pair files.

    Separate from generation on purpose: sampling is the slow part, and the
    thresholds in `config.DPO` can be changed and the pairs rebuilt from the
    saved candidates in seconds.

    `settings["pairing"]` decides which questions each adapter trains on:

      "own"      every question that gave a pair under THAT source. How many
                 that is, and how many of them prefer a correct answer, is a
                 property of the evidence and part of what is being compared.
      "matched"  only questions that gave a pair under BOTH sources, so the
                 two adapters see the same questions. On the first full run
                 that left 49 of 162 biomedical questions and 9 of 90
                 citation ones, most of them a choice between two wrong
                 answers.
    """
    settings = settings or config.DPO
    out_dir = Path(out_dir)
    pairs: dict[str, dict] = {source: {} for source in SOURCES}
    reasons: dict[str, dict] = {source: {} for source in SOURCES}

    for record in _read_jsonl(out_dir / "candidates.jsonl"):
        source = record["source"]
        found, reason = select_pairs(record["candidates"], settings["within_tier_gap"],
                                     settings.get("pairs_per_question", 1))
        reasons[source][reason] = reasons[source].get(reason, 0) + 1
        if found:
            pairs[source][record["qid"]] = [{
                "qid": record["qid"], "pair_id": f"{record['qid']}#{i}",
                "source": source, "level": record["level"],
                "prompt": record["prompt"],
                "chosen": pair["chosen"]["text"],
                "rejected": pair["rejected"]["text"],
                "chosen_tier": pair["chosen"]["tier"],
                "rejected_tier": pair["rejected"]["tier"],
                "chosen_correct": pair["chosen"]["correct"],
                "rejected_correct": pair["rejected"]["correct"],
                "chosen_entailment": pair["chosen"]["entailment_fraction"],
                "rejected_entailment": pair["rejected"]["entailment_fraction"],
            } for i, pair in enumerate(found)]

    vector, graph, attrition = symmetric_pairs(pairs["vector"], pairs["graph"])
    pairing = settings.get("pairing", "matched")
    kept = ({"vector": vector, "graph": graph} if pairing == "matched" else pairs)
    attrition["pairing"] = pairing
    attrition["selection_reasons"] = reasons
    attrition["training_pairs"] = {}
    for source in SOURCES:
        rows = [pair for group in kept[source].values() for pair in group]
        attrition["training_pairs"][source] = {
            "questions": len(kept[source]), "pairs": len(rows),
            "chosen_correct": sum(p["chosen_correct"] for p in rows),
            "correct_over_wrong": sum(p["chosen_correct"] and not p["rejected_correct"]
                                      for p in rows),
            "both_wrong": sum(not p["chosen_correct"] for p in rows),
        }
        (out_dir / f"pairs_{source}.json").write_text(
            json.dumps(rows, indent=2), encoding="utf-8")
    (out_dir / "attrition.json").write_text(json.dumps(attrition, indent=2),
                                            encoding="utf-8")
    return attrition


def load_pairs(out_dir: Path, source: str) -> list[dict]:
    return json.loads((Path(out_dir) / f"pairs_{source}.json").read_text(encoding="utf-8"))


# --- reporting -------------------------------------------------------------

def report(out_dir: Path) -> dict:
    """Per-source candidate statistics, saved as `preference_report.json`."""
    out_dir = Path(out_dir)
    stats: dict = {}
    for record in _read_jsonl(out_dir / "candidates.jsonl"):
        entry = stats.setdefault(record["source"], {
            "questions": 0, "candidates": 0, "correct": 0, "no_final_answer": 0,
            "truncated": 0, "entailment_sum": 0.0, "entailment_n": 0,
            "tiers": {"0": 0, "1": 0, "2": 0, "3": 0}, "prompt_tokens": 0})
        entry["questions"] += 1
        entry["prompt_tokens"] += record["prompt_tokens"]
        for c in record["candidates"]:
            entry["candidates"] += 1
            entry["correct"] += c["correct"]
            entry["no_final_answer"] += not c["parse_ok"]
            entry["truncated"] += c["truncated"]
            if c["entailment_fraction"] is not None:
                entry["entailment_sum"] += c["entailment_fraction"]
                entry["entailment_n"] += 1
            if c["tier"] is not None:
                entry["tiers"][str(c["tier"])] += 1

    for entry in stats.values():
        entry["mean_entailment"] = round(
            entry.pop("entailment_sum") / max(1, entry.pop("entailment_n")), 4)
        entry["share_correct"] = round(entry["correct"] / max(1, entry["candidates"]), 4)
        entry["mean_prompt_tokens"] = round(
            entry.pop("prompt_tokens") / max(1, entry["questions"]))

    attrition_path = out_dir / "attrition.json"
    result = {"sources": stats,
              "attrition": (json.loads(attrition_path.read_text(encoding="utf-8"))
                            if attrition_path.exists() else None)}
    (out_dir / "preference_report.json").write_text(json.dumps(result, indent=2),
                                                    encoding="utf-8")
    return result


def render_report(result: dict) -> str:
    lines = ["Preference candidates", "=" * 78, "",
             f"{'source':<8}{'questions':>10}{'answers':>9}{'correct':>9}"
             f"{'grounded':>10}{'no final':>10}{'cut off':>9}"
             f"{'tier 0/1/2/3':>20}", "-" * 78]
    for source, e in result["sources"].items():
        tiers = "/".join(str(e["tiers"][t]) for t in "0123")
        lines.append(
            f"{source:<8}{e['questions']:>10}{e['candidates']:>9}"
            f"{e['share_correct']:>9.3f}{e['mean_entailment']:>10.3f}"
            f"{e['no_final_answer']:>10}{e['truncated']:>9}{tiers:>20}")
    lines += ["",
              "'grounded' is the mean share of an answer's sentences that the",
              "evidence entails. A large gap between the two sources here means",
              "the NLI model reads one evidence format more easily than the",
              "other, and the pairs inherit that bias."]
    attrition = result.get("attrition")
    if attrition:
        lines += ["", "Pairs", "-" * 78,
                  f"vector source : {attrition['vector_pairs']} questions gave a pair",
                  f"graph source  : {attrition['graph_pairs']} questions gave a pair",
                  f"in both       : {attrition['matched']}",
                  f"pairing       : {attrition.get('pairing', 'matched')}"]
        for source, t in (attrition.get("training_pairs") or {}).items():
            lines.append(
                f"{source} trains on : {t['pairs']} pairs from {t['questions']} "
                f"questions - {t['correct_over_wrong']} prefer a correct answer "
                f"to a wrong one, {t['both_wrong']} choose between two wrong ones")
        for source, reasons in attrition["selection_reasons"].items():
            dropped = {k: v for k, v in reasons.items() if k != "retained"}
            if dropped:
                lines.append(f"{source} discarded : {dropped}")
    return "\n".join(lines)
