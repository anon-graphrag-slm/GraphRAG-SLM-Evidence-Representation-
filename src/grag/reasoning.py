"""
Inference-time reasoning on top of GraphRAG.

The retrieval conditions vary what the model is shown. These vary how it is
asked to use it, with the retrieval fixed at GraphRAG:

  `graph_rag`      (in `retrieval.py`) answer straight away, no reasoning.
                   The reference point for everything below.
  `graph_cot`      reason step by step, then answer (chain of thought).
  `graph_cot_sc`   self-consistency: five chain-of-thought answers sampled at
                   temperature 0.7, majority vote on the final answer.
  `graph_ircot`    iterative retrieval: the model may ask for more facts
                   about something, the graph is queried again, and it
                   reasons over the accumulated evidence. Bounded at three
                   rounds. Inspired by IRCoT, not a reproduction of it.
  `graph_think`    the model's own built-in reasoning (a `<think>` block
                   before the answer) in place of a prompted chain of
                   thought.
  `graph_direct`   the same as `graph_rag` with thinking forced off. Only
                   useful when `graph_rag` itself runs with thinking on (the
                   Ollama default); the reported experiment does not run it.

WHAT "NO REASONING" NEEDS
-------------------------
The four prompted conditions switch the model's built-in thinking off, so
that what they measure is the reasoning they ask for. That is only true of a
model whose thinking CAN be switched off. `Qwen/Qwen3-4B` through
transformers can (`GRAG_SLM_BACKEND=hf`, with `GRAG_SLM_THINK=0` so that
`graph_rag` is a real no-reasoning baseline). The Ollama tag `qwen3:4b`
cannot: it is the thinking-only release and reasons in its visible reply
when told not to, so on that backend every condition here is "reasoning
against reasoning" and the comparison means little. See `hf_slm.py`.

All of them reason over the same GraphRAG evidence for a question, retrieved
once (`retrieval.CachedRetriever`). Their reported retrieval time is that one
retrieval, plus any extra rounds for `graph_ircot`.
"""

from __future__ import annotations

import re
import time
from collections import Counter

from . import benchmark as bm
from . import config, slm
from .preferences import COT_INSTRUCTION, FINAL_MARKER, extract_final
from .retrieval import CachedRetriever, Evidence

SEARCH_MARKER = "Search:"

IRCOT_INSTRUCTION = (
    "Work in rounds. If the facts above are enough, reason in a few short "
    f"sentences and end with a line that starts with '{FINAL_MARKER}' and "
    "contains only the answer. If a fact you need is missing, reply instead "
    f"with a single line that starts with '{SEARCH_MARKER}' followed by the "
    "name of the entity you need more facts about."
)


def _generate(system: str, user: str, model: str | None,
              options: dict | None = None, think: bool = False,
              length: str = "reasoned") -> tuple[str, str | None]:
    """(answer text, error). Thinking is off unless asked for."""
    if config.SLM_BACKEND == "hf":
        options = {"num_predict": config.SLM_TOKENS[length], **(options or {})}
    try:
        content, raw = slm.call_slm(system, user, model=model, options=options,
                                    think=think)
    except Exception as exc:  # noqa: BLE001 - recorded on the row, as in slm.answer
        return "", f"generation failed: {type(exc).__name__}: {exc}"
    error = None
    if raw.get("done_reason") == "length":
        error = "output truncated at the token cap"
    return slm.strip_thinking(content), error


class _GraphReasoner:
    """Shared plumbing: one cached GraphRAG retrieval, one result record."""
    name = ""

    def __init__(self, retriever: CachedRetriever):
        self.retriever = retriever

    def _record(self, question, evidence, retrieval_seconds, started, final,
                error, model, raw) -> slm.AnswerRecord:
        generation = time.time() - started
        return slm.AnswerRecord(
            question=question, condition=self.name, answer=final,
            evidence=evidence, model=model or config.model_label(),
            latency_seconds=retrieval_seconds + generation,
            retrieval_seconds=retrieval_seconds,
            generation_seconds=generation, error=error, raw=raw)

    def answer(self, question: str, model: str | None = None) -> slm.AnswerRecord:
        try:
            evidence, seconds = self.retriever.retrieve_timed(question)
        except Exception as exc:  # noqa: BLE001
            return self._record(question, Evidence(text="", condition=self.name),
                                0.0, time.time(), "",
                                f"retrieval failed: {type(exc).__name__}: {exc}",
                                model, {})
        started = time.time()
        final, error, raw = self.reason(question, evidence, model)
        return self._record(question, evidence, seconds, started, final,
                            error, model, raw)

    def reason(self, question, evidence, model) -> tuple[str, str | None, dict]:
        raise NotImplementedError


class GraphDirect(_GraphReasoner):
    name = "graph_direct"

    def reason(self, question, evidence, model):
        text, error = _generate(slm.system_prompt_for("graph_rag"),
                                slm.build_user_prompt(question, evidence), model,
                                length="direct")
        return text, error, {"text": text}


class GraphThink(_GraphReasoner):
    """Built-in reasoning: the `<think>` block is dropped, the answer kept."""
    name = "graph_think"

    def reason(self, question, evidence, model):
        text, error = _generate(slm.system_prompt_for("graph_rag"),
                                slm.build_user_prompt(question, evidence), model,
                                think=True, length="thinking")
        return text, error, {"text": text}


class GraphCoT(_GraphReasoner):
    name = "graph_cot"

    def reason(self, question, evidence, model):
        text, error = _generate(
            f"{slm.base_prompt('graph_rag')}\n\n{COT_INSTRUCTION}",
            slm.build_user_prompt(question, evidence), model)
        final, _ = extract_final(text)
        return final, error, {"text": text}


class GraphSelfConsistency(_GraphReasoner):
    """
    Majority vote over sampled chain-of-thought answers.

    Votes are counted on the normalised final answer, so "Etoposide" and
    "etoposide." agree. A tie goes to the answer sampled first. Answers that
    never reach a final line do not vote.
    """
    name = "graph_cot_sc"

    def __init__(self, retriever, samples: int = 5, temperature: float = 0.7):
        super().__init__(retriever)
        self.samples = samples
        self.temperature = temperature

    def _samples(self, system, user, model, base_seed) -> list[tuple[str, str | None]]:
        """[(text, error)] for each sample."""
        if config.SLM_BACKEND == "hf":
            # One prompt, all samples drawn together.
            from . import hf_slm
            try:
                drawn = hf_slm.shared_chat().samples(
                    system, user, self.samples, temperature=self.temperature,
                    seed=base_seed, max_new_tokens=config.SLM_TOKENS["reasoned"])
            except Exception as exc:  # noqa: BLE001
                return [("", f"generation failed: {type(exc).__name__}: {exc}")]
            return [(d["text"], "output truncated at the token cap"
                     if d["truncated"] else None) for d in drawn]
        return [_generate(system, user, model, options={
            "temperature": self.temperature, "seed": base_seed + i})
            for i in range(self.samples)]

    def reason(self, question, evidence, model):
        system = f"{slm.base_prompt('graph_rag')}\n\n{COT_INSTRUCTION}"
        user = slm.build_user_prompt(question, evidence)
        base_seed = config.SLM_OPTIONS.get("seed", 42)
        finals, texts, errors = [], [], []
        for text, error in self._samples(system, user, model, base_seed):
            texts.append(text)
            final, found = extract_final(text)
            if error:
                errors.append(error)
            elif found:
                finals.append(final)
        raw = {"samples": texts, "votes": {}}
        if not finals:
            return "", (errors[0] if errors else "no sample gave a final answer"), raw
        votes = Counter(bm.normalise(f) for f in finals)
        raw["votes"] = dict(votes)
        top = max(votes.values())
        winner = next(f for f in finals if votes[bm.normalise(f)] == top)
        return winner, None, raw


class GraphIRCoT(_GraphReasoner):
    """
    Retrieve, reason, and retrieve again when the model asks for more.

    Each round the model either answers or names an entity it needs facts
    about; that name is run through the same GraphRAG retriever and the new
    facts are appended. The last round must answer.
    """
    name = "graph_ircot"

    def __init__(self, retriever, max_rounds: int = 3, max_lines: int = 120):
        super().__init__(retriever)
        self.max_rounds = max_rounds
        self.max_lines = max_lines

    def answer(self, question: str, model: str | None = None) -> slm.AnswerRecord:
        record = super().answer(question, model)
        # The extra rounds query the graph too; count them as retrieval.
        extra = record.raw.get("extra_retrieval_seconds", 0.0)
        record.retrieval_seconds += extra
        record.generation_seconds -= extra
        # Report the evidence the answer was actually given, extra rounds
        # included, not just the first retrieval.
        if "evidence_text" in record.raw:
            record.evidence = Evidence(text=record.raw.pop("evidence_text"),
                                       condition=self.name)
        return record

    def reason(self, question, evidence, model):
        lines = evidence.text.splitlines()
        searches, extra_seconds, text, error = [], 0.0, "", None
        for round_number in range(1, self.max_rounds + 1):
            last = round_number == self.max_rounds
            instruction = COT_INSTRUCTION if last else IRCOT_INSTRUCTION
            current = Evidence(text="\n".join(lines[:self.max_lines]),
                               condition="graph_rag")
            text, error = _generate(
                f"{slm.base_prompt('graph_rag')}\n\n{instruction}",
                slm.build_user_prompt(question, current), model)
            if error or FINAL_MARKER in text:
                break
            match = re.search(rf"{re.escape(SEARCH_MARKER)}\s*(.+)", text)
            if not match or last:
                break
            query = match.group(1).strip()
            searches.append(query)
            started = time.time()
            try:
                more = self.retriever.retriever.retrieve(query)
            except Exception:  # noqa: BLE001 - carry on with what we have
                more = Evidence(text="", condition="graph_rag")
            extra_seconds += time.time() - started
            known = set(lines)
            lines += [l for l in more.text.splitlines() if l not in known]

        final, _ = extract_final(text)
        return final, error, {"text": text, "searches": searches,
                              "extra_retrieval_seconds": extra_seconds,
                              "evidence_text": "\n".join(lines[:self.max_lines])}


def graph_reasoners(graph_retriever) -> dict:
    """
    The reasoning conditions over one GraphRAG retriever.

    Which baseline they need depends on `graph_rag`: where it already answers
    without reasoning (`GRAG_SLM_THINK=0`), it is the baseline and
    `graph_think` is added as the built-in alternative; where it reasons by
    default, `graph_direct` is the baseline instead.
    """
    cached = (graph_retriever if isinstance(graph_retriever, CachedRetriever)
              else CachedRetriever(graph_retriever))
    first = GraphDirect(cached) if config.SLM_THINK else None
    last = None if config.SLM_THINK else GraphThink(cached)
    reasoners = (first, GraphCoT(cached), GraphSelfConsistency(cached),
                 GraphIRCoT(cached), last)
    return {r.name: r for r in reasoners if r is not None}
