"""
The SLM generation layer, shared by every retrieval condition.

One `answer()` function serves all four conditions. It takes a retriever,
runs it, selects the prompt template for that condition, calls Ollama, and
returns a record carrying both the answer and the evidence that produced it.

WHY PER-CONDITION PROMPTS
-------------------------
The conditions present *structurally different* evidence, so a single prompt
cannot be fair to all of them:

  * VectorRAG hands the model prose passages. It needs to be told to ground
    its answer in them and to say when they are insufficient.
  * GraphRAG hands it `(entity) --[RELATION]--> (entity)` triples. That
    notation is not natural language, and a model given prose instructions
    over triples will frequently either ignore them or paraphrase a single
    triple instead of *chaining* several. The template has to state how to
    read the format and to ask explicitly for the chain.
  * Closed-book gets no evidence at all, so an instruction to "use only the
    evidence below" would be actively harmful.

Using one generic prompt would not be "controlling for prompting" - it would
handicap whichever condition the generic prompt happened to suit least, and
that handicap would show up in the results as a difference between retrieval
methods.

DETERMINISM
-----------
`config.SLM_OPTIONS` pins temperature 0 and a fixed seed. Without that,
re-running the same question gives different answers and a small real
difference between conditions is indistinguishable from sampling noise.
"""

from __future__ import annotations

import shutil
import subprocess
import time
from dataclasses import dataclass, field

from . import config
from .retrieval import Evidence, Retriever


# --- Prompt templates ------------------------------------------------------

SYSTEM_PROMPTS = {
    "no_retrieval": (
        "You are a precise assistant answering a factual question from your own "
        "knowledge. Answer concisely. If you are not confident, say so "
        "explicitly rather than guessing - a stated uncertainty is more useful "
        "than a confident error."
    ),
    "vector_rag": (
        "You are answering a question using retrieved reference passages. "
        "Each passage is numbered and describes one entity. "
        "Use ONLY the information in the passages - do not add outside "
        "knowledge. If the passages do not contain enough information to "
        "answer, say so explicitly rather than guessing. "
        "Cite the passage numbers you used, like [2]."
    ),
    "graph_rag": (
        "You are answering a question using evidence retrieved from a knowledge "
        "graph. Each line of the evidence is one of:\n"
        "    (Type: entity) has key: value, ...\n"
        "        properties of an entity named in the question.\n"
        "    (Type: entity) relationship counts: RELATIONSHIP n, ...\n"
        "        how many relationships of each kind that entity has in the "
        "whole graph. Use these numbers for 'how many' questions; the lines "
        "below show only a sample.\n"
        "    (Type: A) --[RELATIONSHIP]--> (Type: B)\n"
        "        one verified relationship, read from A to B: "
        "(Anatomy: brain) --[ANATOMY_EXPRESSES_GENE]--> (Gene: KXD1) means "
        "the brain expresses KXD1.\n"
        "    (Type: entity) via REL1 > REL2: reaches N nodes; linked to the "
        "most ... nodes: name (count), ...\n"
        "        where that chain of relationships leads from the entity, "
        "counted over the whole graph, most linked first. Use these for "
        "'which ... has the most ...' questions, choosing the line whose "
        "chain matches the question.\n"
        "To answer, follow the relationships that connect the entities in the "
        "question - the answer is often two or three links away, not stated "
        "in any single line. "
        "Use ONLY this evidence; do not add outside knowledge. "
        "If it does not connect the entities in the question, say so "
        "explicitly rather than guessing."
    ),
    "hybrid_rag": (
        "You are answering a question using two kinds of retrieved evidence.\n"
        "'Passages' are prose descriptions of individual entities.\n"
        "'Graph facts' are verified relationships in the form "
        "(Type: A) --[RELATIONSHIP]--> (Type: B), read from A to B; follow "
        "chains of these to connect entities that no single line mentions "
        "together. A 'relationship counts' line gives how many relationships "
        "of each kind an entity has in the whole graph (use it for 'how "
        "many'); a 'via ... reaches' line gives where a chain of "
        "relationships leads, most linked first (use it for 'which has the "
        "most').\n"
        "Use ONLY the evidence given. Prefer the graph facts when the question "
        "is about how two things relate, and the passages when it is about what "
        "a single thing is. If the evidence is insufficient, say so explicitly."
    ),
}

# Fallback for a condition with no registered template.
DEFAULT_SYSTEM_PROMPT = SYSTEM_PROMPTS["vector_rag"]

# Conditions whose evidence has the same shape as another's share its prompt:
# the two node2vec retrievers hand over graph lines, chosen differently.
SYSTEM_PROMPTS["node2vec_rag"] = SYSTEM_PROMPTS["graph_rag"]
SYSTEM_PROMPTS["semantic_structural_rag"] = SYSTEM_PROMPTS["graph_rag"]
SYSTEM_PROMPTS["text_rag"] = SYSTEM_PROMPTS["vector_rag"]

# Appended to the system prompt of every condition that answers in one go.
#
# Without it the conditions were scored on different things. A model left to
# answer freely restates its evidence, and `contains` then finds the gold
# answer in a reply whose conclusion was "the evidence does not say"; the
# chain-of-thought conditions, which return one extracted line, got no such
# credit. Asking every condition for the bare answer puts them on the same
# footing and makes exact match mean something.
ANSWER_FORMAT = (
    "Reply with the answer itself and nothing else: a name, a comma-separated "
    "list of names, a number, a date, or True/False. No explanation and no "
    "restating of the question."
)


# ONE TEMPLATE FOR EVERY CONDITION (the experiment fixes, step 6).
#
# The per-condition prompts above were written so that each condition was
# told how to read its own evidence. The cost is that two conditions differ
# in their instructions as well as their evidence, and the serialisation
# sweep (S1-S5) cannot be run with them at all: S2 and S3 have no template.
# From the experiment fixes on, every condition gets this one system prompt,
# and only the evidence block of the user prompt changes. It describes every
# kind of line any condition produces, in neutral terms, so it favours no
# format. `PROMPT_MODE = "per_condition"` restores the old behaviour, which
# the earlier reports were produced with.
UNIFIED_SYSTEM_PROMPT = (
    "You are answering a factual question. Evidence retrieved for the question "
    "may be given with it. When evidence is given, use ONLY that evidence and do "
    "not add outside knowledge; if it does not contain the answer, say so "
    "explicitly rather than guessing. When no evidence is given, answer from "
    "your own knowledge, and say so if you are not confident.\n"
    "The evidence can contain:\n"
    "  - descriptions of entities, or their properties ('has key: value');\n"
    "  - relationships between entities, written as arrows "
    "'(A) --[RELATIONSHIP]--> (B)', as triples '(A | RELATIONSHIP | B)' or as "
    "sentences; each is read from the first entity to the second;\n"
    "  - 'relationship counts': how many relationships of each kind an entity "
    "has in the whole graph (use these for 'how many' questions; the "
    "relationships listed are only a sample);\n"
    "  - 'via ... reaches' lines: where a chain of relationships leads, most "
    "linked first (use these for 'which ... has the most ...' questions).\n"
    "The answer is often two or three links away, not stated in any single line."
)
PROMPT_MODE = "per_condition"


def base_prompt(condition: str) -> str:
    """The instructions for a condition, before any answer format."""
    if PROMPT_MODE == "unified":
        return UNIFIED_SYSTEM_PROMPT
    return SYSTEM_PROMPTS.get(condition, DEFAULT_SYSTEM_PROMPT)


def system_prompt_for(condition: str) -> str:
    """A condition's instructions plus the shared answer format."""
    return f"{base_prompt(condition)}\n\n{ANSWER_FORMAT}"


# The prompts sent on this thread since `reset_prompt_log()`: the benchmark
# loop hashes the first one into each result row.
import threading as _threading  # noqa: E402
_PROMPTS = _threading.local()


def reset_prompt_log() -> None:
    _PROMPTS.items = []


def prompt_log() -> list[str]:
    return list(getattr(_PROMPTS, "items", []))


def build_user_prompt(question: str, evidence: Evidence) -> str:
    if evidence.is_empty:
        return f"Question: {question}\n\nAnswer:"
    return (
        f"Evidence:\n{evidence.text}\n\n"
        f"Question: {question}\n\n"
        f"Answer using only the evidence above:"
    )


# --- Generation ------------------------------------------------------------

@dataclass
class AnswerRecord:
    question: str
    condition: str
    answer: str
    evidence: Evidence
    model: str
    latency_seconds: float
    retrieval_seconds: float
    generation_seconds: float
    error: str | None = None
    raw: dict = field(default_factory=dict)

    def render(self, show_evidence: bool = True) -> str:
        lines = [
            f"=== {self.condition} ({self.model}) ===",
            f"Q: {self.question}",
        ]
        if show_evidence:
            lines.append("")
            lines.append(self.evidence.render())
        lines += [
            "",
            f"A: {self.answer}",
            "",
            f"[retrieval {self.retrieval_seconds:.2f}s | "
            f"generation {self.generation_seconds:.2f}s | "
            f"total {self.latency_seconds:.2f}s]",
        ]
        if self.error:
            lines.append(f"ERROR: {self.error}")
        return "\n".join(lines)

    def as_dict(self) -> dict:
        return {
            "question": self.question,
            "condition": self.condition,
            "answer": self.answer,
            "model": self.model,
            "evidence_text": self.evidence.text,
            "seed_count": self.evidence.seed_count,
            "node_count": self.evidence.node_count,
            "edge_count": self.evidence.edge_count,
            "truncated": self.evidence.truncated,
            "latency_seconds": round(self.latency_seconds, 3),
            "retrieval_seconds": round(self.retrieval_seconds, 3),
            "generation_seconds": round(self.generation_seconds, 3),
            "error": self.error,
        }


def strip_thinking(text: str) -> str:
    """
    Remove a reasoning model's `<think>...</think>` block.

    qwen3 emits one before every answer. Left in, it dominates the output,
    breaks any string-match scoring, and makes answers unreadable in a
    notebook cell. The block is dropped for the returned answer but the raw
    response is kept on the record if it is ever needed.
    """
    if "</think>" in text:
        text = text.split("</think>", 1)[1]
    return text.strip()


def call_slm(system_prompt: str, user_prompt: str,
             model: str | None = None, options: dict | None = None,
             think: bool | None = None) -> tuple[str, dict]:
    merged = dict(config.SLM_OPTIONS)
    if options:
        merged.update(options)
    think = config.SLM_THINK if think is None else think
    if hasattr(_PROMPTS, "items"):
        _PROMPTS.items.append(f"{system_prompt}\n\n{user_prompt}\n\nthink={bool(think)}")

    if config.SLM_BACKEND == "hf":
        from . import hf_slm

        # The Ollama defaults size the reply for a model that always reasons;
        # here the cap follows what was asked for, unless the caller set one.
        cap = (options or {}).get("num_predict") or config.SLM_TOKENS[
            "thinking" if think else "direct"]
        return hf_slm.shared_chat().chat(
            system_prompt, user_prompt, thinking=bool(think),
            temperature=float(merged.get("temperature") or 0.0),
            top_p=float(merged.get("top_p") or 0.95),
            seed=int(merged.get("seed") or 42), max_new_tokens=int(cap))

    import ollama

    model = model or config.SLM_MODEL

    kwargs = {}
    # `think` is only accepted by newer ollama-python builds, and only means
    # anything for a reasoning model. Passing it unconditionally would break
    # on an older client, so it is opt-in and the TypeError is handled below.
    if think is not None:
        kwargs["think"] = think

    try:
        response = ollama.chat(
            model=model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            options=merged,
            **kwargs,
        )
    except TypeError:
        # Older ollama-python: no `think` parameter.
        response = ollama.chat(
            model=model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            options=merged,
        )
    # ollama-python returns an object with `.message.content`; older builds
    # returned a plain dict. Support both so a library bump does not break
    # every experiment run.
    if hasattr(response, "message"):
        content = response.message.content
        raw = response.model_dump() if hasattr(response, "model_dump") else {}
    else:
        content = response["message"]["content"]
        raw = dict(response)
    return content or "", raw


def warm_up() -> None:
    """
    Load the models this process will need, from the calling thread.

    Call it before starting worker threads. Loading a transformers model
    builds it on placeholder ("meta") tensors and swaps the weights in; while
    that is happening, any other model being constructed on another thread -
    the sentence-transformers embedder, on a worker's first retrieval - is
    built on placeholders too and fails for the rest of the run with "Cannot
    copy out of meta tensor".
    """
    try:
        from . import vector_store
        vector_store.get_embedder()
    except Exception:  # noqa: BLE001 - no index, no embedder needed
        pass
    if config.SLM_BACKEND == "hf":
        from . import hf_slm
        hf_slm.shared_chat()


def answer(question: str, retriever: Retriever, model: str | None = None,
           options: dict | None = None, keep_thinking: bool = False) -> AnswerRecord:
    """
    Run one question through one retrieval condition and the SLM.

    Never raises on a generation failure: a failed run is recorded with its
    error so that a batch over many questions completes and the failure is
    visible in the results table rather than aborting the experiment.
    """
    model = model or config.model_label()
    start = time.time()

    retrieval_start = time.time()
    try:
        evidence = retriever.retrieve(question)
    except Exception as exc:  # noqa: BLE001
        evidence = Evidence(text="", condition=getattr(retriever, "name", "unknown"))
        return AnswerRecord(
            question=question, condition=evidence.condition, answer="",
            evidence=evidence, model=model, latency_seconds=time.time() - start,
            retrieval_seconds=time.time() - retrieval_start,
            generation_seconds=0.0,
            error=f"retrieval failed: {type(exc).__name__}: {exc}",
        )
    retrieval_seconds = time.time() - retrieval_start
    if hasattr(retriever, "retrieve_timed"):
        # A cached retrieval returns at once; report what it originally cost.
        retrieval_seconds = retriever.retrieve_timed(question)[1]

    system_prompt = system_prompt_for(evidence.condition)
    user_prompt = build_user_prompt(question, evidence)

    generation_start = time.time()
    try:
        content, raw = call_slm(system_prompt, user_prompt, model=model,
                                options=options)
        error = None
        # An answer cut off by the decode cap is not a valid data point, and
        # a blank one is actively misleading: in a results table it reads as
        # "this retrieval condition produced nothing useful" when the real
        # cause is that evidence lengthened the prompt and the model ran out
        # of output tokens. Record it as an error so it cannot be mistaken
        # for a genuine empty answer.
        if raw.get("done_reason") == "length":
            detail = "answer is empty" if not content.strip() else "answer is cut off"
            error = f"output truncated at the token cap ({detail})"
    except Exception as exc:  # noqa: BLE001
        content, raw, error = "", {}, f"generation failed: {type(exc).__name__}: {exc}"
    generation_seconds = time.time() - generation_start

    return AnswerRecord(
        question=question,
        condition=evidence.condition,
        answer=content if keep_thinking else strip_thinking(content),
        evidence=evidence,
        model=model,
        latency_seconds=retrieval_seconds + generation_seconds,
        retrieval_seconds=retrieval_seconds,
        generation_seconds=generation_seconds,
        error=error,
        raw=raw,
    )


def compare(question: str, retrievers: dict[str, Retriever] | None = None,
            model: str | None = None, domain: str | None = None,
            show_evidence: bool = False) -> list[AnswerRecord]:
    """
    Run one question through every condition and print the answers side by side.

    This is the core experimental loop: same question, same model, same
    decoding parameters, only the retrieval condition varies.
    """
    if retrievers is None:
        from .retrieval import all_retrievers
        retrievers = all_retrievers(domain=domain)

    records = []
    for name, retriever in retrievers.items():
        record = answer(question, retriever, model=model)
        records.append(record)
        print(record.render(show_evidence=show_evidence))
        print()
    return records


def _ollama_reachable() -> bool:
    try:
        import ollama

        ollama.list()
        return True
    except Exception:  # noqa: BLE001
        return False


def _start_ollama(wait_seconds: int = 30) -> bool:
    """
    Start `ollama serve` in the background if it is installed but not running.

    The Linux installer registers a service that is already up; the macOS and
    Windows apps only serve while the app is open, and a fresh install has
    often not been opened yet. Starting it here saves a trip to a terminal.
    """
    launcher = shutil.which("ollama")
    if not launcher:
        return False
    detached = {"stdin": subprocess.DEVNULL, "stdout": subprocess.DEVNULL,
                "stderr": subprocess.DEVNULL}
    if config.IS_WINDOWS:
        detached["creationflags"] = (subprocess.CREATE_NEW_PROCESS_GROUP
                                     | subprocess.DETACHED_PROCESS)
    else:
        detached["start_new_session"] = True
    subprocess.Popen([launcher, "serve"], **detached)

    deadline = time.time() + wait_seconds
    while time.time() < deadline:
        if _ollama_reachable():
            return True
        time.sleep(1)
    return False


def ensure_ollama(model: str | None = None) -> str:
    """
    Make the SLM usable: start Ollama if needed and pull the model if missing.

    Installing Ollama itself is the one step this cannot do. Everything after
    that is handled here, so the notebook runs top to bottom on a computer
    that has never used the model before. The pull is a one-off download of
    a few GB; later runs find the model and return at once.
    """
    import ollama

    model = model or config.SLM_MODEL
    if not _ollama_reachable() and not _start_ollama():
        raise RuntimeError(
            "Ollama is not running and could not be started.\n"
            "Install it from https://ollama.com/download, then run this "
            "cell again."
        )

    if model in [m.model for m in ollama.list().models]:
        return f"Ollama is running and '{model}' is available"

    print(f"Pulling '{model}' - a one-off download, this can take a while...",
          flush=True)
    last = None
    for update in ollama.pull(model, stream=True):
        if update.status != last:
            print(f"  {update.status}", flush=True)
            last = update.status
    return f"Ollama is running and '{model}' has been pulled"


def check_ollama(model: str | None = None) -> tuple[bool, str]:
    """
    Verify Ollama is up and the model is pulled, without raising.

    The original notebook called the model directly in a cell, so a stopped
    Ollama surfaced as a bare ConnectionError with no hint that the fix is
    `ollama serve` in a terminal.
    """
    model = model or config.SLM_MODEL
    try:
        import ollama

        available = [m.model for m in ollama.list().models]
        if model not in available:
            return False, (
                f"Ollama is running but '{model}' is not pulled. "
                f"Available: {available or '(none)'}\n"
                f"Fix: run  ollama pull {model}"
            )
        return True, f"Ollama is running and '{model}' is available"
    except Exception as exc:  # noqa: BLE001
        return False, (
            f"Cannot reach Ollama ({type(exc).__name__}: {exc}).\n"
            f"Fix: start it in a terminal with  ollama serve"
        )
