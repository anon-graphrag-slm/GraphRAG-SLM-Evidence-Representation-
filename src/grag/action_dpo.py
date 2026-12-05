"""
DPO on retrieval ACTIONS: teach the SLM what to retrieve next, not what to say.

WHY A SECOND DPO EXPERIMENT
---------------------------
The first DPO experiment (`dpo.py`) trained the answer the model writes after
retrieval has finished. It changed style, not accuracy: with GraphRAG the base
model already answers most questions, and the ones it misses are mostly
questions whose answer is not in the evidence. No preference over answers can
put a missing fact into the prompt. This module moves the preference one step
earlier, onto the decision of what to retrieve.

THE LOOP
--------
The model starts from the usual GraphRAG evidence and, for at most
`max_steps` steps, replies with exactly one action:

    EXPAND("<entity>", "<RELATIONSHIP>")  every neighbour of that entity by that
                                          relationship (sorted, first
                                          `expand_limit`), plus their total
    SEARCH("<entity>")                    the GraphRAG evidence for another entity
    ANSWER("<answer>")                    stop and answer

The last step must be ANSWER. Names and relationship codes are the ones the
evidence already shows, e.g. EXPAND("Caffeine", "COMPOUND_TREATS_DISEASE").
Actions are a single short line, so the DPO loss covers a handful of tokens
and cannot be lowered by writing less, the shortcut the first experiment
learned.

THE ORACLE (training questions only)
------------------------------------
Every sampled action is executed once and placed in a tier, best first:

    tier  retrieval action                      ANSWER
    0     raises the share of gold answers      correct
          present in the evidence, or is
          followed by a correct answer
    1     adds new evidence, no new gold        -
    2     valid but adds nothing                wrong, and the gold was not
                                                in the evidence
    3     cannot be parsed or executed          wrong although the gold was
                                                in the evidence

"Gold present" is the word-boundary test of `scripts/retrieval_recall.py`
rather than a graph distance to an answer node: about a fifth of the
biomedical training questions have a NUMBER as answer, which is no node at
all. For those the test is an upper bound (a "2" appears in many count
lines); entity answers do not have that problem.

ABSTAIN is deliberately left out: every GRBench question has an answer, so
an abstention is always scored wrong, and rewarding it would teach the model
to give up exactly on the questions the loop exists to rescue.

ROLLOUTS AND PAIRS
------------------
At each state the base model samples K actions; each is executed and scored,
the best one is taken, and the episode continues from there.

Sampled freely, the base model never retrieves: in the first main run
(25 Oct) all 972 samples on 162 training questions were ANSWER at step 0, so
there was nothing to compare an answer with. With `forced_kinds` on, each
state instead gets `k_per_kind` samples for every action kind, drawn with
the opening of that action (`EXPAND("` ...) already written after the
prompt. The model still chooses the entity, relationship or answer itself;
only the kind is imposed. The stored action is the prefix plus the
continuation, cut to its first line, which is what training scores.

Gold recall rarely moves on biomedical (the gold is already in the starting
evidence for 150 of 162 training questions), so "adds new evidence" alone
cannot tell a useful retrieval from 40 lines of noise. With `lookahead` on,
when no sampled ANSWER in a state is correct, every retrieval that added
evidence is followed by one greedy ANSWER from the state it leads to; if that
answer is correct the retrieval moves up to tier 0. It is skipped when an
answer is already correct, since a correct ANSWER wins ties anyway. Every state
gives up to `pairs_per_state` pairs: the best action against strictly worse
ones, closest tier first (an invalid action is an easy negative and teaches
little). States whose best action is no better than tier 2 give none. The
prompt of a pair is the state itself, so chosen and rejected share it, as
DPO requires.

Training reuses `dpo.train_adapter` unchanged: its loss already scores only
the answer tokens, here the action. A second adapter trained on the same
pairs with chosen and rejected swapped at random is the negative control.
"""

from __future__ import annotations

import copy
import json
import random
import re
import time
from dataclasses import dataclass, field
from pathlib import Path

from . import benchmark as bm
from . import config, dpo, slm
from . import preferences as prefs
from .graph_backend import reads_backwards
from .resources import ResourceMeter, latency_probe, render as render_resources

ACTION = {
    "max_steps": 4,          # actions per question, the last one must answer
    "expand_limit": 15,      # neighbours listed per EXPAND
    "search_lines": 40,      # new evidence lines kept per SEARCH
    "max_lines": 220,        # evidence lines in a state
    "k": 6,                  # actions sampled per state (free sampling)
    "forced_kinds": True,    # sample each action kind from its opening instead
    "k_per_kind": 3,         # actions sampled per kind and state when forced
    "lookahead": True,       # answer once after each retrieval when no answer is right
    "temperature": 0.7,
    "top_p": 0.95,
    "max_new_tokens": 96,
    "pairs_per_state": 2,
    "max_length": 4352,      # prompt + action tokens a pair may have
    "train_seed": 42,        # adapter initialisation and order; the split keeps config.DPO's seed
    "stop_on_repeat": True,  # a retrieval already made ends the search (evaluation)
    "answer_pairs": True,    # a correct ANSWER is compared with a wrong one first
}

ACTION_INSTRUCTION = (
    "You may gather more evidence before you answer. Reply with exactly one "
    "line, which must be one of these actions:\n"
    '  EXPAND("<entity>", "<RELATIONSHIP>")  list the entities linked to '
    "<entity> by <RELATIONSHIP>, and how many there are\n"
    '  SEARCH("<entity>")  retrieve the facts about another entity\n'
    '  ANSWER("<answer>")  give the final answer, containing only the answer\n'
    "Use entity names and RELATIONSHIP codes exactly as they appear in the "
    'evidence, for example EXPAND("Caffeine", "COMPOUND_TREATS_DISEASE"). '
    "Answer as soon as the evidence is enough."
)
LAST_STEP = "This is your last step: reply with ANSWER(\"<answer>\")."
OPENINGS = {"expand": 'EXPAND("', "search": 'SEARCH("', "answer": 'ANSWER("'}

_ACTION_RE = re.compile(r"\b(EXPAND|SEARCH|ANSWER)\s*\(", re.IGNORECASE)


# --- actions ---------------------------------------------------------------

@dataclass
class Action:
    kind: str                       # "expand" | "search" | "answer" | "invalid"
    args: tuple[str, ...] = ()
    text: str = ""

    @property
    def label(self) -> str:
        if self.kind == "invalid":
            return "INVALID"
        quoted = ", ".join(f'"{a}"' for a in self.args)
        return f"{self.kind.upper()}({quoted})"


def _unquote(text: str) -> str:
    return text.strip().strip("\"'“”‘’`").strip()


def parse_action(text: str) -> Action:
    """
    The first action in a reply. Lenient about quoting and spacing, strict
    about the action names: anything else is `invalid`.
    """
    match = _ACTION_RE.search(text or "")
    if not match:
        return Action("invalid", text=text)
    kind = match.group(1).lower()
    rest = text[match.end():]
    # An answer may itself contain brackets and run over several lines; the
    # other two are one line long.
    if kind != "answer":
        rest = rest.splitlines()[0] if rest else ""
    body = rest[:rest.rfind(")")] if ")" in rest else rest
    if kind == "expand":
        quoted = re.findall(r'"([^"]*)"', body)
        if len(quoted) >= 2:
            entity, relation = quoted[0], quoted[1]
        elif "," in body:
            entity, _, relation = body.rpartition(",")
        else:
            return Action("invalid", text=text)
        entity, relation = _unquote(entity), _unquote(relation)
        if not entity or not relation:
            return Action("invalid", text=text)
        return Action("expand", (entity, relation), text)
    argument = _unquote(body)
    if not argument:
        return Action("invalid", text=text)
    return Action(kind, (argument,), text)


def relation_code(relation: str) -> str:
    """The code a relation is written under in the evidence (see linearize_triples)."""
    return str(relation).replace(" ", "_").replace("-", "_").upper()


# --- environment -----------------------------------------------------------

@dataclass
class State:
    question: str
    lines: list[str]
    history: list[str] = field(default_factory=list)
    steps: int = 0

    @property
    def evidence(self) -> str:
        return "\n".join(self.lines)


class GraphEnv:
    """
    Executes actions against the in-memory graph (`NetworkXBackend`).

    Deterministic by construction: neighbours are sorted by name, so the same
    action in the same state always adds the same lines. The first DPO
    experiment found that retrieval order otherwise followed Python's string
    hashing between processes; that would make the oracle's tiers drift.
    """

    def __init__(self, backend, retriever, settings: dict | None = None):
        if not hasattr(backend, "graph"):
            raise NotImplementedError(
                "the action environment needs the in-memory graph backend; "
                "legal and citation (Neo4j) are not supported yet")
        self.backend = backend
        self.retriever = retriever
        self.settings = settings or ACTION
        self._names: dict[str, list[str]] | None = None

    # names ------------------------------------------------------------------
    @property
    def names(self) -> dict[str, list[str]]:
        """normalised name -> node ids, built once."""
        if self._names is None:
            index: dict[str, list[str]] = {}
            for node, attrs in self.backend.graph.nodes(data=True):
                key = bm.normalise(str(attrs.get("name", node)))
                index.setdefault(key, []).append(node)
            self._names = {k: sorted(v, key=str) for k, v in index.items()}
        return self._names

    def _label(self, node) -> str:
        attrs = self.backend.graph.nodes[node]
        name = attrs.get("name", node)
        kind = attrs.get("node_type")
        return f"{kind}: {name}" if kind else str(name)

    def resolve(self, entity: str):
        """A node for a name, written either 'Name' or 'Type: Name'."""
        entity = entity.strip().strip("()")
        wanted_type = None
        if ":" in entity:
            wanted_type, _, rest = entity.partition(":")
            if bm.normalise(rest):
                entity = rest
        candidates = self.names.get(bm.normalise(entity), [])
        if wanted_type and len(candidates) > 1:
            typed = [c for c in candidates
                     if bm.normalise(str(self.backend.graph.nodes[c].get("node_type", "")))
                     == bm.normalise(wanted_type)]
            candidates = typed or candidates
        return candidates[0] if candidates else None

    def resolve_relation(self, node, relation: str) -> str | None:
        """The node's relation whose code matches, exactly or as its verb."""
        relations = self.backend.relation_counts(node)
        wanted = relation_code(relation)
        exact = [r for r in relations if relation_code(r) == wanted]
        if exact:
            return exact[0]
        partial = sorted(r for r in relations
                         if f"_{wanted}_" in f"_{relation_code(r)}_")
        return partial[0] if len(partial) == 1 else None

    # episode ----------------------------------------------------------------
    def reset(self, question: str) -> State:
        evidence = self.retriever.retrieve(question)
        lines = [l for l in evidence.text.splitlines() if l.strip()]
        return State(question=question, lines=lines[:self.settings["max_lines"]])

    def _expand(self, entity: str, relation: str) -> tuple[list[str] | None, str]:
        node = self.resolve(entity)
        if node is None:
            return None, f"no entity named {entity!r}"
        resolved = self.resolve_relation(node, relation)
        if resolved is None:
            return None, f"{entity!r} has no relationship {relation!r}"
        graph = self.backend.graph
        neighbours = sorted(
            (n for n in graph.neighbors(node)
             if resolved in self.backend.relations_between(node, n)),
            key=lambda n: (str(graph.nodes[n].get("name", n)).lower(), str(n)))
        shown = neighbours[:self.settings["expand_limit"]]
        head_type = graph.nodes[node].get("node_type", "")
        lines = [f"({self._label(node)}) has {len(neighbours)} "
                 f"{relation_code(resolved)} relationships"
                 + (f"; the first {len(shown)} by name:" if len(shown) < len(neighbours)
                    else ":")]
        for other in shown:
            head, tail = node, other
            if reads_backwards(resolved, head_type, graph.nodes[other].get("node_type", "")):
                head, tail = other, node
            lines.append(f"({self._label(head)}) --[{relation_code(resolved)}]--> "
                         f"({self._label(tail)})")
        return lines, f"{len(neighbours)} found"

    def _search(self, entity: str) -> tuple[list[str] | None, str]:
        try:
            evidence = self.retriever.retrieve(entity)
        except Exception as exc:  # noqa: BLE001 - a failed lookup is an invalid action
            return None, f"search failed: {exc}"
        lines = [l for l in evidence.text.splitlines() if l.strip()]
        if not lines:
            return None, f"nothing found for {entity!r}"
        return lines, f"{len(lines)} facts"

    def step(self, state: State, action: Action) -> tuple[State, dict]:
        """A new state (the old one is not changed) and what happened."""
        new = copy.deepcopy(state)
        new.steps += 1
        info = {"valid": action.kind != "invalid", "added": 0, "note": ""}
        if action.kind == "invalid":
            info["note"] = "not a valid action"
        elif action.kind == "answer":
            info["note"] = "answered"
        else:
            run = self._expand if action.kind == "expand" else self._search
            lines, note = run(*action.args)
            info["note"] = note
            if lines is None:
                info["valid"] = False
            else:
                known = set(new.lines)
                fresh = [l for l in lines if l not in known]
                if action.kind == "search":
                    fresh = fresh[:self.settings["search_lines"]]
                room = self.settings["max_lines"] - len(new.lines)
                fresh = fresh[:max(0, room)]
                new.lines += fresh
                info["added"] = len(fresh)
        new.history.append(f"{action.label} -> {info['note']}"
                           + (f", {info['added']} new lines" if info["added"] else ""))
        return new, info


# --- prompts ---------------------------------------------------------------

def render_state(state: State, generator, steps_left: int) -> str:
    system = f"{slm.SYSTEM_PROMPTS['graph_rag']}\n\n{ACTION_INSTRUCTION}"
    history = "\n".join(f"{i}. {h}" for i, h in enumerate(state.history, 1)) or "none"
    tail = LAST_STEP if steps_left <= 1 else (
        f"Steps left: {steps_left}. Reply with one action.")
    user = (f"Evidence:\n{state.evidence}\n\nQuestion: {state.question}\n\n"
            f"Actions so far:\n{history}\n\n{tail}")
    return generator.render(system, user)


def final_answer(action: Action, raw: str) -> str:
    """The answer an episode ends with; a reply that is not ANSWER(...) is
    taken as the answer itself, so a format slip still gets scored."""
    if action.kind == "answer":
        return action.args[0]
    return (raw or "").strip()


# --- the oracle ------------------------------------------------------------

def gold_recall(evidence: str, question: bm.Question) -> float:
    """Share of the gold answers present in the evidence, on word boundaries."""
    golds = [bm.normalise(g) for g in question.gold_answers]
    golds = [g for g in golds if g]
    if not golds:
        return 0.0
    text = bm.normalise(evidence)
    hits = sum(bool(re.search(rf"(?<!\w){re.escape(g)}(?!\w)", text)) for g in golds)
    return hits / len(golds)


def oracle_recall(evidence: str, question: bm.Question) -> float:
    """
    `gold_recall` for the oracle, which gives no credit for a number: a "2"
    stands somewhere in nearly any evidence, so a retrieval "bringing it in"
    means nothing. A retrieval earns a number only through a correct answer.
    """
    if all(re.fullmatch(r"[\d.,]+", g.strip()) for g in question.gold_answers):
        return 0.0
    return gold_recall(evidence, question)


def action_tier(action: Action, info: dict, recall_before: float,
                recall_after: float, correct: bool, leads_to_correct: bool = False) -> int:
    if not info["valid"]:
        return 3
    if action.kind == "answer":
        return 0 if correct else (3 if recall_before > 0 else 2)
    if recall_after > recall_before or leads_to_correct:
        return 0
    return 1 if info["added"] > 0 else 2


# --- rollouts --------------------------------------------------------------

def sample_actions(prompt: str, generator, steps_left: int, settings: dict,
                   seed: int) -> list[dict]:
    """
    Candidate replies for one state, as [{'text', 'forced'}]. Free sampling,
    or `k_per_kind` per action kind with the kind's opening written for the
    model (only ANSWER on the last step).
    """
    args = (settings["temperature"], settings["top_p"], settings["max_new_tokens"])
    if not settings.get("forced_kinds"):
        return [{"text": s["text"], "forced": None}
                for s in generator.sample(prompt, settings["k"], *args, seed=seed)]
    # ANSWER first: ties go to the earlier sample, and a correct answer
    # should beat an equally good retrieval ("answer as soon as ... enough").
    kinds = ("answer",) if steps_left <= 1 else ("answer", "expand", "search")
    out = []
    for offset, kind in enumerate(kinds):
        opening = OPENINGS[kind]
        for s in generator.sample(prompt + opening, settings["k_per_kind"], *args,
                                  seed=seed + 1000 * offset):
            text = opening + s["text"]
            if kind != "answer":
                text = text.splitlines()[0]
            out.append({"text": text, "forced": kind})
    return out


def lookahead(candidates: list[dict], question: bm.Question, generator,
              steps_left: int, max_new_tokens: int = 96) -> None:
    """
    When no answer in the state is correct, answer once (greedy) after every
    retrieval that added evidence and move it to tier 0 if that answer is
    correct. Changes `candidates` in place.
    """
    if any(c["kind"] == "answer" and c["correct"] for c in candidates):
        return
    todo = [c for c in candidates if c["kind"] in ("expand", "search") and c["added"]]
    if not todo:
        return
    prompts = [render_state(c["_state"], generator, steps_left - 1) + OPENINGS["answer"]
               for c in todo]
    replies = generator.greedy(prompts, max_new_tokens=max_new_tokens)
    for c, reply in zip(todo, replies):
        action = parse_action(OPENINGS["answer"] + reply["text"])
        answer = final_answer(action, reply["text"])
        c["lookahead_answer"] = answer
        c["lookahead_correct"] = bool(bm.contains(answer, question))
        if c["lookahead_correct"]:
            c["tier"] = 0


def rollout(question: bm.Question, env: GraphEnv, generator,
            settings: dict | None = None, seed: int = 42) -> dict:
    """One episode on a TRAINING question, scoring K sampled actions per state."""
    settings = settings or ACTION
    state = env.reset(question.question)
    steps = []
    for t in range(settings["max_steps"]):
        steps_left = settings["max_steps"] - t
        prompt = render_state(state, generator, steps_left)
        recall_before = oracle_recall(state.evidence, question)
        samples = sample_actions(prompt, generator, steps_left, settings, seed=seed + t)
        candidates, seen = [], {}
        for i, sample in enumerate(samples):
            action = parse_action(sample["text"])
            if steps_left <= 1 and action.kind not in ("answer", "invalid"):
                action = Action("invalid", text=sample["text"])
            key = action.label if action.kind != "invalid" else f"invalid:{sample['text']}"
            if key in seen:                     # same action: same outcome, score once
                candidates[seen[key]]["count"] += 1
                continue
            new_state, info = env.step(state, action)
            correct = (action.kind == "answer"
                       and bool(bm.contains(action.args[0], question)))
            recall_after = oracle_recall(new_state.evidence, question)
            seen[key] = len(candidates)
            candidates.append({
                "sample_index": i, "text": sample["text"].strip(),
                "action": action.label, "kind": action.kind, "valid": info["valid"],
                "added": info["added"], "recall_before": round(recall_before, 4),
                "recall_after": round(recall_after, 4), "correct": correct,
                "tier": action_tier(action, info, recall_before, recall_after, correct),
                "forced": sample["forced"], "count": 1, "_state": new_state})
        if settings.get("lookahead") and steps_left > 1:
            lookahead(candidates, question, generator, steps_left,
                      settings["max_new_tokens"])
        best = min(candidates, key=lambda c: (c["tier"], c["sample_index"]))
        steps.append({"t": t, "prompt": prompt,
                      "chosen_index": candidates.index(best),
                      "candidates": [{k: v for k, v in c.items() if k != "_state"}
                                     for c in candidates]})
        if best["kind"] in ("answer", "invalid"):
            break
        state = best["_state"]
    return {"qid": question.qid, "level": question.level, "steps": steps}


def generate_rollouts(questions, env: GraphEnv, generator, out_dir: Path,
                      settings: dict | None = None, progress: bool = True) -> Path:
    """Rollouts for every question, appended to rollouts.jsonl; resumes."""
    from tqdm.auto import tqdm

    path = Path(out_dir) / "rollouts.jsonl"
    done = {r["qid"] for r in prefs._read_jsonl(path)} if path.exists() else set()
    todo = [q for q in questions if q.qid not in done]
    for question in tqdm(todo, desc="rollouts", unit="question", disable=not progress):
        prefs._append_jsonl(path, rollout(question, env, generator, settings,
                                          seed=config.DPO["seed"]))
    return path


def build_pairs(out_dir: Path, settings: dict | None = None) -> list[dict]:
    """Step-level pairs from rollouts.jsonl, written to pairs_action.json."""
    settings = settings or ACTION
    out_dir = Path(out_dir)
    pairs = []
    for record in prefs._read_jsonl(out_dir / "rollouts.jsonl"):
        for step in record["steps"]:
            candidates = step["candidates"]
            best = candidates[step["chosen_index"]]
            if best["tier"] > 1:
                continue
            # After a correct ANSWER, a wrong ANSWER comes first: reading the
            # evidence correctly is what that pair teaches.
            same_kind = settings.get("answer_pairs") and best["kind"] == "answer"
            worse = sorted((c for c in candidates if c["tier"] > best["tier"]),
                           key=lambda c: (not (same_kind and c["kind"] == "answer"),
                                          c["tier"], c["sample_index"]))
            for j, rejected in enumerate(worse[:settings["pairs_per_state"]]):
                pairs.append({
                    "qid": record["qid"], "pair_id": f"{record['qid']}#{step['t']}#{j}",
                    "source": "action", "level": record["level"], "step": step["t"],
                    "prompt": step["prompt"], "chosen": best["text"],
                    "rejected": rejected["text"],
                    "chosen_tier": best["tier"], "rejected_tier": rejected["tier"],
                    "chosen_kind": best["kind"], "rejected_kind": rejected["kind"]})
    (out_dir / "pairs_action.json").write_text(json.dumps(pairs, indent=2),
                                               encoding="utf-8")
    return pairs


def rescue_pairs(pairs: list[dict]) -> list[dict]:
    """
    Only the pairs whose chosen action is a retrieval in tier 0: it raised
    gold recall or was followed by a correct answer. The other retrieval pairs
    (tier 1) reward adding evidence that was never shown to help.
    """
    return [p for p in pairs if p["chosen_kind"] in ("expand", "search")
            and p["chosen_tier"] == 0]


def balanced_pairs(pairs: list[dict], seed: int = 42) -> list[dict]:
    """
    Pairs that teach both sides of the decision. `main2` was 61% "answer now"
    and hardly retrieved; `rescue_pairs` are all "retrieve" and retrieved on
    over half the questions, nearly always for nothing. Kept here: every rescue
    pair, every correct ANSWER over a wrong one, and one correct ANSWER over a
    retrieval per rescue pair, from different questions where possible. Pairs
    whose chosen action merely added evidence (tier 1) are left out.
    """
    rescue = rescue_pairs(pairs)
    reading = [p for p in pairs if p["chosen_kind"] == "answer" and p["chosen_tier"] == 0
               and p["rejected_kind"] == "answer"]
    stopping = [p for p in pairs if p["chosen_kind"] == "answer" and p["chosen_tier"] == 0
                and p["rejected_kind"] in ("expand", "search")]
    rng = random.Random(seed)
    rng.shuffle(stopping)
    # First pair of each question before any second one.
    seen: set[str] = set()
    first, later = [], []
    for pair in stopping:
        (later if pair["qid"] in seen else first).append(pair)
        seen.add(pair["qid"])
    return rescue + reading + (first + later)[:max(len(rescue), 1)]


def shuffled_pairs(pairs: list[dict], seed: int = 42) -> list[dict]:
    """The negative control: chosen and rejected swapped for a random half."""
    rng = random.Random(seed)
    out = []
    for pair in pairs:
        pair = dict(pair, source="shuffled")
        if rng.random() < 0.5:
            pair["chosen"], pair["rejected"] = pair["rejected"], pair["chosen"]
        out.append(pair)
    return out


def fit_length(pairs: list[dict], tokenizer, max_length: int) -> list[dict]:
    def size(pair):
        prompt = len(tokenizer(pair["prompt"], add_special_tokens=False)["input_ids"])
        return prompt + max(len(tokenizer(pair[k], add_special_tokens=False)["input_ids"])
                            for k in ("chosen", "rejected")) + 1
    return [p for p in pairs if size(p) <= max_length]


def pair_report(pairs: list[dict]) -> dict:
    def tally(key):
        out: dict[str, int] = {}
        for p in pairs:
            out[str(p[key])] = out.get(str(p[key]), 0) + 1
        return dict(sorted(out.items()))
    return {"pairs": len(pairs), "questions": len({p["qid"] for p in pairs}),
            "by_step": tally("step"), "chosen_kind": tally("chosen_kind"),
            "rejected_kind": tally("rejected_kind"),
            "tiers": tally_tiers(pairs)}


def tally_tiers(pairs: list[dict]) -> dict:
    out: dict[str, int] = {}
    for p in pairs:
        key = f"{p['chosen_tier']} over {p['rejected_tier']}"
        out[key] = out.get(key, 0) + 1
    return dict(sorted(out.items()))


def train(out_dir: Path, sources=("action", "shuffled"), settings: dict | None = None):
    """Train the action adapter and, unless left out, the shuffled control."""
    from transformers import AutoTokenizer

    out_dir = Path(out_dir)
    settings = settings or ACTION
    pairs = json.loads((out_dir / "pairs_action.json").read_text(encoding="utf-8"))
    tokenizer = AutoTokenizer.from_pretrained(config.HF_MODEL)
    kept = fit_length(pairs, tokenizer, settings["max_length"])
    if len(kept) < len(pairs):
        print(f"{len(pairs) - len(kept)} pair(s) longer than "
              f"{settings['max_length']} tokens dropped")
    sets = {"action": kept, "shuffled": shuffled_pairs(kept, config.DPO["seed"])}
    dpo_settings = dict(config.DPO, max_length=settings["max_length"],
                        seed=settings["train_seed"])
    return {s: dpo.train_adapter(sets[s], s, out_dir, settings=dpo_settings)
            for s in sources}


# --- evaluation ------------------------------------------------------------

def run_loop(questions, env: GraphEnv, generator, settings: dict | None = None,
             initial: dict | None = None) -> list[dict]:
    """Greedy episodes for many questions at once (one batch per step)."""
    settings = settings or ACTION
    states = {q.qid: copy.deepcopy(initial[q.qid]) if initial else env.reset(q.question)
              for q in questions}
    results = {q.qid: {"actions": [], "invalid": 0, "prompt_tokens": 0,
                       "answer": None} for q in questions}
    made: dict[str, set[str]] = {q.qid: set() for q in questions}
    must_answer: set[str] = set()
    active = [q for q in questions]
    started = time.time()
    for t in range(settings["max_steps"]):
        if not active:
            break
        steps_left = settings["max_steps"] - t
        # A question that repeated itself answers now, opening already written.
        prompts = [render_state(states[q.qid], generator, 1) + OPENINGS["answer"]
                   if q.qid in must_answer
                   else render_state(states[q.qid], generator, steps_left) for q in active]
        replies = generator.greedy(prompts, max_new_tokens=settings["max_new_tokens"])
        still = []
        for q, prompt, reply in zip(active, prompts, replies):
            result = results[q.qid]
            result["prompt_tokens"] += generator.count_tokens(prompt)
            if q.qid in must_answer:
                reply = dict(reply, text=OPENINGS["answer"] + reply["text"])
            action = parse_action(reply["text"])
            result["actions"].append(action.label if action.kind != "invalid"
                                     else f"INVALID: {reply['text'][:80]}")
            if action.kind == "answer" or steps_left <= 1:
                result["answer"] = final_answer(action, reply["text"])
                if action.kind != "answer":
                    result["invalid"] += 1
                continue
            if settings.get("stop_on_repeat") and action.label in made[q.qid]:
                must_answer.add(q.qid)
                still.append(q)
                continue
            made[q.qid].add(action.label)
            states[q.qid], info = env.step(states[q.qid], action)
            if not info["valid"]:
                result["invalid"] += 1
            still.append(q)
        active = still
    seconds = (time.time() - started) / max(1, len(questions))
    rows = []
    for q in questions:
        r = results[q.qid]
        rows.append({"qid": q.qid, "level": q.level, "question": q.question,
                     "gold": q.answer, "final_answer": r["answer"] or "",
                     "actions": r["actions"], "steps": len(r["actions"]),
                     "invalid": r["invalid"], "prompt_tokens": r["prompt_tokens"],
                     "evidence_recall": round(gold_recall(states[q.qid].evidence, q), 4),
                     "seconds_per_question": round(seconds, 2),
                     "response": f'The answer is {r["answer"] or ""}.',
                     "evidence": states[q.qid].evidence})
    return rows


def reason_final(rows: list[dict], questions, generator) -> None:
    """
    Keep the retrievals of `run_loop` and replace its one-line answer with the
    untrained model reasoning over the evidence they gathered. IRCoT shows the
    worth of reasoning on nearly the same evidence, and an action adapter is
    trained to choose actions, not to answer.
    """
    from .retrieval import Evidence

    generator.clear_adapter()
    prompts = [prefs.build_prompt(q.question, Evidence(text=row["evidence"],
                                                       condition="graph_rag"), generator)
               for q, row in zip(questions, rows)]
    replies = generator.greedy(prompts, max_new_tokens=config.DPO["max_new_tokens"])
    for row, prompt, reply in zip(rows, prompts, replies):
        row["final_answer"], _ = prefs.extract_final(reply["text"])
        row["response"] = reply["text"]
        row["prompt_tokens"] += generator.count_tokens(prompt)
        row["steps"] += 1


def run_one_shot(questions, env: GraphEnv, generator, initial: dict) -> list[dict]:
    """Base + GraphRAG as in the first DPO experiment: reason, then 'Final answer:'."""
    from .retrieval import Evidence

    prompts = [prefs.build_prompt(q.question, Evidence(text=initial[q.qid].evidence,
                                                       condition="graph_rag"), generator)
               for q in questions]
    replies = generator.greedy(prompts, max_new_tokens=config.DPO["max_new_tokens"])
    rows = []
    for q, prompt, reply in zip(questions, prompts, replies):
        final, _ = prefs.extract_final(reply["text"])
        rows.append({"qid": q.qid, "level": q.level, "question": q.question,
                     "gold": q.answer, "final_answer": final, "actions": [],
                     "steps": 1, "invalid": 0,
                     "prompt_tokens": generator.count_tokens(prompt),
                     "evidence_recall": round(gold_recall(initial[q.qid].evidence, q), 4),
                     "response": reply["text"], "evidence": initial[q.qid].evidence})
    return rows


def run_ircot(questions, env: GraphEnv, generator, initial: dict,
              max_rounds: int = 3, max_lines: int = 120) -> list[dict]:
    """`reasoning.GraphIRCoT` re-implemented on this generator, so the
    comparison uses the same loaded model and the same first evidence."""
    from .reasoning import IRCOT_INSTRUCTION, SEARCH_MARKER
    from .retrieval import Evidence

    lines = {q.qid: initial[q.qid].lines[:] for q in questions}
    texts = {q.qid: "" for q in questions}
    tokens = {q.qid: 0 for q in questions}
    searches = {q.qid: [] for q in questions}
    active = list(questions)
    for round_number in range(1, max_rounds + 1):
        if not active:
            break
        last = round_number == max_rounds
        instruction = prefs.COT_INSTRUCTION if last else IRCOT_INSTRUCTION
        prompts = [generator.render(
            f"{slm.SYSTEM_PROMPTS['graph_rag']}\n\n{instruction}",
            slm.build_user_prompt(q.question, Evidence(
                text="\n".join(lines[q.qid][:max_lines]), condition="graph_rag")))
            for q in active]
        replies = generator.greedy(prompts, max_new_tokens=config.DPO["max_new_tokens"])
        still = []
        for q, prompt, reply in zip(active, prompts, replies):
            tokens[q.qid] += generator.count_tokens(prompt)
            texts[q.qid] = reply["text"]
            match = re.search(rf"{re.escape(SEARCH_MARKER)}\s*(.+)", reply["text"])
            if prefs.FINAL_MARKER in reply["text"] or not match or last:
                continue
            query = match.group(1).strip()
            searches[q.qid].append(query)
            more, _ = env._search(query)
            known = set(lines[q.qid])
            lines[q.qid] += [l for l in (more or []) if l not in known]
            still.append(q)
        active = still
    rows = []
    for q in questions:
        final, _ = prefs.extract_final(texts[q.qid])
        rows.append({"qid": q.qid, "level": q.level, "question": q.question,
                     "gold": q.answer, "final_answer": final,
                     "actions": [f'SEARCH("{s}")' for s in searches[q.qid]],
                     "steps": len(searches[q.qid]) + 1, "invalid": 0,
                     "prompt_tokens": tokens[q.qid],
                     "evidence_recall": round(gold_recall(
                         "\n".join(lines[q.qid][:max_lines]), q), 4),
                     "response": texts[q.qid],
                     "evidence": "\n".join(lines[q.qid][:max_lines])})
    return rows


CONDITIONS = (("base", "graph_rag"), ("base", "ircot"), ("base", "loop"),
              ("action", "loop"), ("action", "reasoned"), ("shuffled", "loop"))


def add_groundedness(rows: list[dict], nli) -> None:
    """
    Two checks of whether an answer rests on the evidence it was given:

      groundedness      share of the response's sentences the evidence entails
                        (the NLI proxy of the first DPO experiment). A one-line
                        answer is scored as "The answer is X.", which an NLI
                        model can rarely confirm, so compare it with care
                        against a condition that reasons.
      answer_in_evidence  every item of the final answer stands in the evidence. Cannot
                        tell a right use of a number from a chance one.
    """
    premises: dict[str, str] = {}
    for row in rows:
        evidence = row.pop("evidence", "")
        premise = premises.setdefault(evidence, prefs.verbalise_evidence(evidence))
        text = bm.normalise(evidence)
        items = [bm.normalise(i) for i in re.split(r",|;|\band\b", row["final_answer"])]
        items = [i for i in items if i]
        row["answer_in_evidence"] = bool(items) and all(
            re.search(rf"(?<!\w){re.escape(i)}(?!\w)", text) for i in items)
        row["groundedness"] = (nli.score(row["response"], premise,
                                         config.DPO["entailment_probability"]
                                         )["entailment_fraction"]
                               if nli is not None and premise.strip() else None)
        # The same check with every triple written as words on both sides.
        row["groundedness_plain"] = (
            nli.score(prefs.plain_sentences(row["response"]),
                      prefs.verbalise_evidence(prefs.plain_sentences(evidence)),
                      config.DPO["entailment_probability"])["entailment_fraction"]
            if nli is not None and premise.strip() else None)


def evaluate(questions, env: GraphEnv, generator, out_dir: Path,
             tag: str = "test", conditions=CONDITIONS, nli=None) -> list[dict]:
    """Every condition on the same questions and the same first evidence."""
    out_dir = Path(out_dir)
    initial, retrieval_seconds = {}, []
    for q in questions:
        started = time.perf_counter()
        initial[q.qid] = env.reset(q.question)
        retrieval_seconds.append(time.perf_counter() - started)
    rows: list[dict] = []
    readings: dict = {}
    for model, condition in conditions:
        if model == "base":
            generator.clear_adapter()
        else:
            adapter = out_dir / f"adapter_{model}"
            if not adapter.exists():
                print(f"[{model}] no adapter at {adapter} - skipped")
                continue
            generator.set_adapter(adapter)
        runner = {"graph_rag": run_one_shot, "ircot": run_ircot}.get(condition)
        with ResourceMeter() as meter:
            cell = (runner(questions, env, generator, initial) if runner
                    else run_loop(questions, env, generator, initial=initial))
            if condition == "reasoned":
                reason_final(cell, questions, generator)
        readings[f"{model}/{condition}"] = meter.reading(questions=len(questions))
        # Timed before the scoring: the entailment model is not part of answering.
        seconds = meter.seconds / max(1, len(questions))
        add_groundedness(cell, nli)
        for row, q in zip(cell, questions):
            row.update(model=model, condition=condition,
                       contains=bm.contains(row["final_answer"], q),
                       exact_match=bm.exact_match(row["final_answer"], q.answer),
                       exact_set=bm.exact_set(row["final_answer"], q.answer),
                       seconds_per_question=round(seconds, 2))
        rows += cell
        print(f"[{model} / {condition}] contains = "
              f"{sum(r['contains'] for r in cell) / max(1, len(cell)):.3f}")
    generator.clear_adapter()
    (out_dir / f"eval_results_{tag}.json").write_text(json.dumps(rows, indent=2),
                                                      encoding="utf-8")
    from .retrieval import Evidence

    prompts = [prefs.build_prompt(q.question, Evidence(text=initial[q.qid].evidence,
                                                       condition="graph_rag"), generator)
               for q in questions]
    latency = latency_probe(prompts, generator, config.DPO["max_new_tokens"], retrieval_seconds)
    (out_dir / f"eval_resources_{tag}.json").write_text(
        json.dumps({"cells": readings, "latency_base_graph_rag": latency}, indent=2),
        encoding="utf-8")
    print(render_resources(readings))
    print(f"latency, one question at a time (base/graph_rag): {json.dumps(latency)}")
    return rows


COMPARISONS = ((("action", "reasoned"), ("base", "graph_rag")),
               (("action", "reasoned"), ("base", "ircot")),
               (("action", "loop"), ("base", "loop")),
               (("action", "loop"), ("base", "graph_rag")),
               (("action", "loop"), ("shuffled", "loop")),
               (("action", "loop"), ("base", "ircot")),
               (("base", "loop"), ("base", "graph_rag")),
               (("base", "ircot"), ("base", "graph_rag")))


def summarise(rows: list[dict], out_dir: Path | None = None, tag: str = "test") -> dict:
    def cell(model, condition, level=None):
        return sorted((r for r in rows if r["model"] == model and r["condition"] == condition
                       and (level is None or r["level"] == level)), key=lambda r: r["qid"])

    def mean(values):
        values = list(values)
        return round(sum(values) / len(values), 4) if values else None

    present = [(m, c) for m, c in CONDITIONS if cell(m, c)]
    levels = sorted({r["level"] for r in rows})
    scores = {}
    for model, condition in present:
        rs = cell(model, condition)
        scores[f"{model}/{condition}"] = {
            "n": len(rs), "contains": mean(r["contains"] for r in rs),
            "exact_match": mean(r["exact_match"] for r in rs),
            "exact_set": mean(r.get("exact_set", 0.0) for r in rs),
            "evidence_recall": mean(r["evidence_recall"] for r in rs),
            "groundedness": mean(r["groundedness"] for r in rs
                                 if r.get("groundedness") is not None),
            "groundedness_plain": mean(r["groundedness_plain"] for r in rs
                                       if r.get("groundedness_plain") is not None),
            "groundedness_scored": sum(r.get("groundedness") is not None for r in rs),
            "answer_in_evidence": mean(r["answer_in_evidence"] for r in rs
                                       if "answer_in_evidence" in r),
            "mean_steps": mean(r["steps"] for r in rs),
            "invalid_rate": mean(r["invalid"] / max(1, r["steps"]) for r in rs),
            "mean_prompt_tokens": mean(r["prompt_tokens"] for r in rs),
            "seconds_per_question": rs[0].get("seconds_per_question"),
            "by_level": {lv: mean(r["contains"] for r in cell(model, condition, lv))
                         for lv in levels}}
    tests = []
    for a, b in COMPARISONS:
        ra, rb = cell(*a), cell(*b)
        if not ra or len(ra) != len(rb):
            continue
        ha, hb = [r["contains"] for r in ra], [r["contains"] for r in rb]
        tests.append({"a": "/".join(a), "b": "/".join(b),
                      "difference": round((sum(ha) - sum(hb)) / len(ha), 4),
                      "ci95": list(dpo.bootstrap_difference(ha, hb)),
                      **dpo.mcnemar_exact(ha, hb)})
    summary = {"n_questions": len({r["qid"] for r in rows}), "scores": scores,
               "tests": tests}
    if out_dir is not None:
        (Path(out_dir) / f"eval_summary_{tag}.json").write_text(
            json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def render(summary: dict) -> str:
    lines = [f"Action-DPO evaluation - {summary['n_questions']} questions", "=" * 112,
             f"{'model/condition':<20}{'contains':>9}{'exact':>7}{'set':>7}{'recall':>8}"
             f"{'grounded':>9}{'in ev.':>7}"
             f"{'steps':>7}{'invalid':>9}{'tokens':>8}{'s/q':>7}   by level", "-" * 112]
    for key, e in summary["scores"].items():
        levels = "  ".join(f"{k} {v:.3f}" for k, v in e["by_level"].items())
        lines.append(f"{key:<20}{e['contains']:>9.3f}{e['exact_match']:>7.3f}"
                     f"{e['exact_set']:>7.3f}{e['evidence_recall']:>8.3f}"
                     f"{e['groundedness'] if e['groundedness'] is not None else float('nan'):>9.3f}"
                     f"{e['answer_in_evidence'] if e['answer_in_evidence'] is not None else float('nan'):>7.3f}"
                     f"{e['mean_steps']:>7.2f}"
                     f"{e['invalid_rate']:>9.3f}{e['mean_prompt_tokens']:>8.0f}"
                     f"{e['seconds_per_question'] or 0:>7.1f}   {levels}")
    lines += ["", "Paired comparisons on 'contains' (a minus b)", "-" * 96,
              f"{'a':<20}{'b':<20}{'diff':>8}{'95% interval':>20}{'a only':>8}"
              f"{'b only':>8}{'p':>8}"]
    for t in summary["tests"]:
        interval = f"[{t['ci95'][0]:+.3f}, {t['ci95'][1]:+.3f}]"
        lines.append(f"{t['a']:<20}{t['b']:<20}{t['difference']:>+8.3f}{interval:>20}"
                     f"{t['a_only']:>8}{t['b_only']:>8}{t['p_value']:>8.3f}")
    lines += ["", "'recall' is the share of gold answers present in the final evidence",
              "(an upper bound for numeric answers). p is the exact McNemar test,",
              "not corrected for the number of comparisons."]
    return "\n".join(lines)
