"""
DPO fine-tuning of the SLM, and the evaluation of the adapted models.

THE EXPERIMENT
--------------
Two LoRA adapters are trained on the same base model with the same settings,
the same questions and the same order. One learns from preferences built with
VectorRAG evidence, the other from preferences built with GraphRAG evidence
(`preferences.py`). Each is then tested twice - with retrieval switched off,
and with GraphRAG evidence in the prompt - next to the un-adapted base model:

                      no retrieval      GraphRAG at test time
    base                   .                    .
    vector-DPO             .                    .
    graph-DPO              .                    .

The no-retrieval column asks whether grounded preferences changed what the
model can do alone; the GraphRAG column asks whether tuning and retrieval
add up. Comparing the two adapter rows asks the project's actual question:
does it matter that the preferences were grounded in a graph?

THE LOSS
--------
For a prompt x with a preferred answer y+ and a rejected answer y-:

    L = -log sigmoid( beta * [ (log pi(y+|x) - log ref(y+|x))
                             - (log pi(y-|x) - log ref(y-|x)) ] )

`pi` is the model being trained and `ref` is the frozen model it started
from. The loss pushes the preferred answer's probability up relative to the
rejected one's, while `beta` limits how far `pi` may move from `ref`.

It is written out here instead of using a trainer library for one practical
reason: `ref` never changes, so its two log-probabilities per pair are
computed once before training and stored. The usual approach keeps a second
copy of the model in memory for the whole run, which does not fit next to
the first on a 16 GB GPU.

At the first step the adapter is still a no-op, `pi` equals `ref`, and the
loss must be log 2 = 0.693. `train_adapter` records it; anything else means
the reference and training passes disagree about the inputs.
"""

from __future__ import annotations

import json
import math
import random
import time
from pathlib import Path

from . import benchmark as bm
from . import config, preferences as prefs
from .resources import ResourceMeter, latency_probe, render as render_resources

MODELS = ("base", "vector", "graph")


# --- data ------------------------------------------------------------------

def length_match(vector: list[dict], graph: list[dict], tokenizer,
                 max_length: int | None = None) -> tuple[list, list, list]:
    """
    Drop every question whose prompt + answer is too long under EITHER source.

    Truncating instead would cut the end of the answer for one source and
    not the other. Dropping from one source only would give the two adapters
    different questions. So a question that does not fit goes from both.
    Returns (vector pairs, graph pairs, removed qids), aligned by qid.
    """
    max_length = max_length or config.DPO["max_length"]

    def fits(pair: dict) -> bool:
        prompt = len(tokenizer(pair["prompt"], add_special_tokens=False)["input_ids"])
        longest = max(len(tokenizer(pair[k], add_special_tokens=False)["input_ids"])
                      for k in ("chosen", "rejected"))
        return prompt + longest + 1 <= max_length      # +1 for the end token

    # A question that does not fit under either source goes from both, in
    # either pairing: the two adapters then never differ by which long
    # prompts happened to fit.
    too_long = {p["qid"] for p in vector + graph if not fits(p)}
    keep_v = {p["qid"] for p in vector} - too_long
    keep_g = {p["qid"] for p in graph} - too_long
    if config.DPO.get("pairing", "matched") == "matched":
        keep_v = keep_g = keep_v & keep_g
    return ([p for p in vector if p["qid"] in keep_v],
            [p for p in graph if p["qid"] in keep_g], sorted(too_long))


def epoch_order(qids: list[str], seed: int, epoch: int) -> list[str]:
    """The order questions are visited in one epoch - a function of the
    question ids only, so both adapters see their pairs in the same order."""
    order = sorted(qids)
    random.Random(f"{seed}:{epoch}").shuffle(order)
    return order


# --- log-probabilities -----------------------------------------------------

def _decoder_and_head(model):
    """The transformer stack and the output layer, through any PEFT wrapper."""
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    return base.get_decoder(), base.get_output_embeddings()


def answer_logps(model, tokenizer, prompt: str, answers: list[str]):
    """
    log p(answer | prompt) for each answer, summed over the answer's tokens
    and its end token. Gradients flow if the model is in a grad context.

    Prompt and answer are tokenised separately and joined, so the boundary
    between them is exact. The output layer is applied to the answer
    positions only: over a 150K-token vocabulary, logits for a whole
    2,000-token prompt would cost more memory than the rest of the pass.
    """
    import torch

    device = next(model.parameters()).device
    prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    rows = [prompt_ids
            + tokenizer(answer, add_special_tokens=False)["input_ids"]
            + [tokenizer.eos_token_id] for answer in answers]
    width = max(len(r) for r in rows)
    input_ids = torch.full((len(rows), width), tokenizer.pad_token_id,
                           dtype=torch.long, device=device)
    mask = torch.zeros((len(rows), width), dtype=torch.long, device=device)
    for i, row in enumerate(rows):
        input_ids[i, :len(row)] = torch.tensor(row, device=device)
        mask[i, :len(row)] = 1

    decoder, head = _decoder_and_head(model)
    hidden = decoder(input_ids=input_ids, attention_mask=mask).last_hidden_state

    # Position t predicts token t+1, so the answer tokens are predicted from
    # the last prompt position onward.
    start = len(prompt_ids) - 1
    logits = head(hidden[:, start:-1]).float()
    targets = input_ids[:, start + 1:]
    token_logps = torch.log_softmax(logits, dim=-1).gather(
        -1, targets.unsqueeze(-1)).squeeze(-1)
    return (token_logps * mask[:, start + 1:]).sum(dim=-1)


def dpo_loss(policy_chosen, policy_rejected, reference_chosen, reference_rejected,
             beta: float):
    """The loss above, and the margin inside the sigmoid (before beta)."""
    import torch.nn.functional as F

    margin = ((policy_chosen - reference_chosen)
              - (policy_rejected - reference_rejected))
    return -F.logsigmoid(beta * margin), margin


# --- training --------------------------------------------------------------

def train_adapter(pairs: list[dict], source: str, out_dir: Path,
                  settings: dict | None = None, model_id: str | None = None,
                  progress: bool = True) -> Path:
    """
    Train one LoRA adapter with DPO and save it to `<out_dir>/adapter_<source>`.

    Loads its own fresh copy of the base model, so the two adapters start
    from identical weights whichever is trained first.
    """
    import torch
    from peft import LoraConfig, get_peft_model
    from tqdm.auto import tqdm
    from transformers import AutoModelForCausalLM, AutoTokenizer

    settings = settings or config.DPO
    model_id = model_id or config.HF_MODEL
    if not pairs:
        raise ValueError(f"No preference pairs for source '{source}' - nothing to train on")
    if any(p["source"] != source for p in pairs):
        raise ValueError(f"Pairs from another source were passed as '{source}'")

    seed = settings["seed"]
    random.seed(seed)
    torch.manual_seed(seed)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype).to(device)
    model.eval()
    started = time.time()

    # Keyed by pair, not question: a question can contribute several pairs.
    by_qid = {p.get("pair_id", p["qid"]): p for p in pairs}
    bar = tqdm(total=len(pairs), desc=f"reference log-probs ({source})",
               unit="pair", disable=not progress)
    reference: dict[str, tuple[float, float]] = {}
    with torch.no_grad():
        for qid, pair in by_qid.items():
            logps = answer_logps(model, tokenizer, pair["prompt"],
                                 [pair["chosen"], pair["rejected"]])
            reference[qid] = (logps[0].item(), logps[1].item())
            bar.update(1)
    bar.close()

    model = get_peft_model(model, LoraConfig(
        r=settings["lora_rank"], lora_alpha=settings["lora_alpha"],
        lora_dropout=settings["lora_dropout"],
        target_modules=settings["lora_targets"], bias="none",
        task_type="CAUSAL_LM"))
    # Recompute activations in the backward pass instead of storing them for
    # every layer: slower, but a 2,000-token prompt otherwise does not fit.
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    model.train()

    accumulate = settings["gradient_accumulation"]
    total_updates = math.ceil(len(pairs) / accumulate) * settings["epochs"]
    warmup = max(1, int(total_updates * settings["warmup_fraction"]))
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=settings["learning_rate"], weight_decay=0.0)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: (
        (step + 1) / warmup if step < warmup
        else max(0.0, (total_updates - step) / max(1, total_updates - warmup))))

    log: list[dict] = []
    bar = tqdm(total=len(pairs) * settings["epochs"], desc=f"DPO ({source})",
               unit="pair", disable=not progress)
    for epoch in range(settings["epochs"]):
        order = epoch_order(list(by_qid), seed, epoch)
        for position, qid in enumerate(order, 1):
            pair = by_qid[qid]
            logps = answer_logps(model, tokenizer, pair["prompt"],
                                 [pair["chosen"], pair["rejected"]])
            loss, margin = dpo_loss(logps[0], logps[1], *reference[qid],
                                    beta=settings["beta"])
            (loss / accumulate).backward()
            if position % accumulate == 0 or position == len(order):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
            log.append({"epoch": epoch, "qid": qid, "loss": round(loss.item(), 5),
                        "margin": round(margin.item(), 4)})
            recent = log[-20:]
            bar.update(1)
            bar.set_postfix(loss=f"{sum(r['loss'] for r in recent) / len(recent):.4f}",
                            refresh=False)
    bar.close()

    out_dir = Path(out_dir)
    adapter_dir = out_dir / f"adapter_{source}"
    model.save_pretrained(str(adapter_dir))

    def epoch_mean(epoch: int, key: str) -> float:
        rows = [r[key] for r in log if r["epoch"] == epoch]
        return round(sum(rows) / len(rows), 5)

    summary = {
        "source": source,
        "base_model": model_id,
        "pairs": len(pairs),
        "question_ids": sorted({p["qid"] for p in pairs}),
        "settings": settings,
        "first_step_loss": log[0]["loss"],
        "loss_by_epoch": [epoch_mean(e, "loss") for e in range(settings["epochs"])],
        # Share of pairs where the adapter favours the chosen answer more
        # than the base model did. Zero until the first update: an untrained
        # adapter matches the base model exactly.
        "preferred_share_by_epoch": [
            round(sum(r["margin"] > 0 for r in log if r["epoch"] == e)
                  / len(pairs), 4) for e in range(settings["epochs"])],
        "train_seconds": round(time.time() - started, 1),
        "peak_gpu_gb": (round(torch.cuda.max_memory_allocated() / 1e9, 2)
                        if device == "cuda" else None),
        "steps": log,
    }
    (out_dir / f"training_{source}.json").write_text(json.dumps(summary, indent=2),
                                                     encoding="utf-8")

    del model, optimizer
    if device == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    return adapter_dir


def train_both(out_dir: Path, settings: dict | None = None,
               model_id: str | None = None, progress: bool = True) -> dict:
    """Length-match the two pair files, then train one adapter on each."""
    from transformers import AutoTokenizer

    settings = settings or config.DPO
    out_dir = Path(out_dir)
    tokenizer = AutoTokenizer.from_pretrained(model_id or config.HF_MODEL)
    vector, graph, removed = length_match(
        prefs.load_pairs(out_dir, "vector"), prefs.load_pairs(out_dir, "graph"),
        tokenizer, settings["max_length"])
    if removed:
        print(f"{len(removed)} question(s) dropped from both sources: "
              f"longer than {settings['max_length']} tokens")
    print(f"training on {len(vector)} vector pairs and {len(graph)} graph pairs "
          f"({settings.get('pairing', 'matched')} pairing)")
    return {source: train_adapter(pairs, source, out_dir, settings=settings,
                                  model_id=model_id, progress=progress)
            for source, pairs in (("vector", vector), ("graph", graph))}


def render_training(out_dir: Path) -> str:
    lines = ["DPO training", "=" * 78, "",
             f"{'adapter':<9}{'pairs':>6}{'first loss':>12}"
             f"{'loss by epoch':>30}{'chosen favoured':>20}", "-" * 78]
    for source in prefs.SOURCES:
        path = Path(out_dir) / f"training_{source}.json"
        if not path.exists():
            continue
        s = json.loads(path.read_text(encoding="utf-8"))
        losses = " > ".join(f"{x:.4f}" for x in s["loss_by_epoch"])
        favoured = f"{s['preferred_share_by_epoch'][-1]:.0%} of pairs"
        lines.append(f"{source:<9}{s['pairs']:>6}{s['first_step_loss']:>12.4f}"
                     f"{losses:>30}{favoured:>20}")
    lines += ["",
              "'first loss' must be 0.6931 (log 2): the untrained adapter is a",
              "no-op. A falling loss shows the adapter fitting its TRAINING",
              "pairs; it says nothing about test accuracy - see evaluate()."]
    return "\n".join(lines)


# --- evaluation ------------------------------------------------------------

def evaluate(questions, out_dir: Path, generator=None, retrievers: dict | None = None,
             conditions: tuple = ("no_retrieval", "graph_rag"),
             models: tuple = MODELS, settings: dict | None = None,
             domain: str | None = None, nli=None, tag: str | None = None) -> list[dict]:
    """
    Answer every test question with every model under every condition.

    Evidence is retrieved once per question and condition and reused for all
    three models, so they are compared on byte-identical prompts. Decoding is
    greedy. Adapters that have not been trained are reported and skipped.

    With an `nli` scorer (`preferences.NLIScorer`), each answer given with
    evidence also gets `groundedness`: the share of its sentences that the
    evidence entails. That is the property the preference pairs reward
    beyond correctness, so it is where an adapter's effect would show if
    accuracy does not move.

    `tag` names the question set ("dev"), so its results are saved beside
    the test results instead of over them.
    """
    from . import retrieval
    from .hf_slm import HFGenerator

    settings = settings or config.DPO
    out_dir = Path(out_dir)
    domain = domain or (questions[0].domain if questions else config.ACTIVE_DOMAIN)
    if retrievers is None:
        retrievers = retrieval.all_retrievers(
            domain=domain, backend=prefs.graph_backend_for(domain))
    generator = generator or HFGenerator()

    prompts: dict[str, list[str]] = {}
    premises: dict[str, list[str]] = {}
    plain_premises: dict[str, list[str]] = {}
    retrieval_seconds: dict[str, list[float]] = {}
    readings: dict = {}
    latency: dict = {}
    for condition in conditions:
        retriever = retrievers[condition]
        evidence, retrieval_seconds[condition] = [], []
        for q in questions:
            started = time.perf_counter()
            evidence.append(retriever.retrieve(q.question))
            retrieval_seconds[condition].append(time.perf_counter() - started)
        prompts[condition] = [prefs.build_prompt(q.question, e, generator)
                              for q, e in zip(questions, evidence)]
        premises[condition] = [prefs.verbalise_evidence(e.text) for e in evidence]
        plain_premises[condition] = [prefs.verbalise_evidence(prefs.plain_sentences(e.text))
                                     for e in evidence]

    rows: list[dict] = []
    for model_name in models:
        if model_name == "base":
            generator.clear_adapter()
        else:
            adapter = out_dir / f"adapter_{model_name}"
            if not adapter.exists():
                print(f"[{model_name}] no adapter at {adapter} - skipped")
                continue
            generator.set_adapter(adapter)
        for condition in conditions:
            with ResourceMeter() as meter:
                answers = generator.greedy(prompts[condition],
                                           max_new_tokens=settings["max_new_tokens"])
            readings[f"{model_name}/{condition}"] = meter.reading(questions=len(questions))
            latency[f"{model_name}/{condition}"] = latency_probe(
                prompts[condition], generator, settings["max_new_tokens"],
                retrieval_seconds[condition])
            for question, answer, premise, plain in zip(questions, answers,
                                                        premises[condition],
                                                        plain_premises[condition]):
                final, parse_ok = prefs.extract_final(answer["text"])
                grounded = grounded_plain = None
                if nli is not None and premise.strip():
                    grounded = nli.score(answer["text"], premise,
                                         settings["entailment_probability"]
                                         )["entailment_fraction"]
                    grounded_plain = nli.score(prefs.plain_sentences(answer["text"]), plain,
                                               settings["entailment_probability"]
                                               )["entailment_fraction"]
                rows.append({
                    "groundedness": grounded,
                    "groundedness_plain": grounded_plain,
                    "qid": question.qid, "level": question.level,
                    "model": model_name, "condition": condition,
                    "question": question.question, "gold": question.answer,
                    "prediction": answer["text"], "final_answer": final,
                    "parse_ok": parse_ok, "truncated": answer["truncated"],
                    "contains": bm.contains(final, question),
                    "exact_match": bm.exact_match(final, question.answer),
                    "exact_set": bm.exact_set(final, question.answer),
                    "rouge_l": round(bm.rouge_l(final, question.answer), 4),
                })
            print(f"[{model_name} / {condition}] contains = "
                  f"{sum(r['contains'] for r in rows[-len(questions):]) / len(questions):.3f}")
    generator.clear_adapter()

    name = f"eval_results_{tag}.json" if tag else "eval_results.json"
    (out_dir / name).write_text(json.dumps(rows, indent=2), encoding="utf-8")
    resources = f"eval_resources_{tag}.json" if tag else "eval_resources.json"
    (out_dir / resources).write_text(json.dumps({"cells": readings, "latency": latency},
                                                indent=2), encoding="utf-8")
    print(render_resources(readings))
    print(f"latency, one question at a time: {json.dumps(latency)}")
    return rows


def mcnemar_exact(a: list[float], b: list[float]) -> dict:
    """
    Exact two-sided McNemar test on paired right/wrong outcomes.

    Only the questions the two systems disagree on carry information; under
    "no difference" each such question is a fair coin. Exact rather than the
    chi-squared approximation because the disagreement counts here are small.
    """
    a_only = sum(1 for x, y in zip(a, b) if x and not y)
    b_only = sum(1 for x, y in zip(a, b) if y and not x)
    n = a_only + b_only
    if n == 0:
        return {"a_only": 0, "b_only": 0, "p_value": 1.0}
    tail = sum(math.comb(n, k) for k in range(min(a_only, b_only) + 1)) / 2 ** n
    return {"a_only": a_only, "b_only": b_only, "p_value": min(1.0, 2 * tail)}


def bootstrap_difference(a: list[float], b: list[float], samples: int = 5000,
                         seed: int = 42) -> tuple[float, float]:
    """95% interval for mean(a) - mean(b), resampling questions in pairs."""
    rng = random.Random(seed)
    n = len(a)
    differences = sorted(
        sum(a[i] - b[i] for i in (rng.randrange(n) for _ in range(n))) / n
        for _ in range(samples))
    return (round(differences[int(0.025 * samples)], 4),
            round(differences[int(0.975 * samples) - 1], 4))


# The comparisons the experiment is about, as (a, b): each is "a minus b".
COMPARISONS = (("graph", "vector"), ("graph", "base"), ("vector", "base"))


def summarise(rows: list[dict], out_dir: Path | None = None,
              tag: str | None = None) -> dict:
    """Scores per model and condition, plus the paired tests between models."""
    def cell(model: str, condition: str, level: str | None = None) -> list[dict]:
        return sorted((r for r in rows if r["model"] == model
                       and r["condition"] == condition
                       and (level is None or r["level"] == level)),
                      key=lambda r: r["qid"])

    models = [m for m in MODELS if any(r["model"] == m for r in rows)]
    conditions = sorted({r["condition"] for r in rows},
                        key=lambda c: c != "no_retrieval")
    levels = sorted({r["level"] for r in rows})

    scores: dict = {}
    for model in models:
        for condition in conditions:
            cell_rows = cell(model, condition)
            entry = {"n": len(cell_rows),
                     "no_final_answer": sum(not r["parse_ok"] for r in cell_rows),
                     "truncated": sum(r["truncated"] for r in cell_rows)}
            for metric in bm.METRICS:
                entry[metric] = round(
                    sum(r[metric] for r in cell_rows) / max(1, len(cell_rows)), 4)
            entry["exact_set"] = round(sum(r.get("exact_set", 0.0) for r in cell_rows)
                                       / max(1, len(cell_rows)), 4)
            scored = [r["groundedness"] for r in cell_rows
                      if r.get("groundedness") is not None]
            entry["groundedness"] = (round(sum(scored) / len(scored), 4)
                                     if scored else None)
            entry["groundedness_scored"] = len(scored)
            plain = [r["groundedness_plain"] for r in cell_rows
                     if r.get("groundedness_plain") is not None]
            entry["groundedness_plain"] = round(sum(plain) / len(plain), 4) if plain else None
            entry["by_level"] = {
                level: round(sum(r["contains"] for r in cell(model, condition, level))
                             / max(1, len(cell(model, condition, level))), 4)
                for level in levels}
            scores[f"{model}/{condition}"] = entry

    tests = []
    for condition in conditions:
        for a, b in COMPARISONS:
            rows_a, rows_b = cell(a, condition), cell(b, condition)
            if not rows_a or len(rows_a) != len(rows_b):
                continue
            hits_a = [r["contains"] for r in rows_a]
            hits_b = [r["contains"] for r in rows_b]
            low, high = bootstrap_difference(hits_a, hits_b)
            test = {
                "condition": condition, "a": a, "b": b,
                "difference": round(sum(hits_a) / len(hits_a)
                                    - sum(hits_b) / len(hits_b), 4),
                "ci95": [low, high], **mcnemar_exact(hits_a, hits_b)}
            both = [(x["groundedness"], y["groundedness"])
                    for x, y in zip(rows_a, rows_b)
                    if x.get("groundedness") is not None
                    and y.get("groundedness") is not None]
            if both:
                ga, gb = [x for x, _ in both], [y for _, y in both]
                test["groundedness_difference"] = round(
                    (sum(ga) - sum(gb)) / len(both), 4)
                test["groundedness_ci95"] = list(bootstrap_difference(ga, gb))
            tests.append(test)

    summary = {"models": models, "conditions": conditions,
               "n_questions": len({r["qid"] for r in rows}),
               "scores": scores, "tests": tests}
    if out_dir is not None:
        name = f"eval_summary_{tag}.json" if tag else "eval_summary.json"
        (Path(out_dir) / name).write_text(json.dumps(summary, indent=2),
                                          encoding="utf-8")
    return summary


def render(summary: dict) -> str:
    labels = {"base": "base", "vector": "vector-DPO", "graph": "graph-DPO"}
    lines = [f"DPO evaluation - {summary['n_questions']} held-out questions",
             "=" * 86, "",
             f"{'model':<12}{'condition':<14}{'n':>4}{'contains':>10}{'exact':>8}"
             f"{'rougeL':>8}{'grounded':>10}{'no final':>10}   contains by level",
             "-" * 86]
    for model in summary["models"]:
        for condition in summary["conditions"]:
            e = summary["scores"][f"{model}/{condition}"]
            levels = "  ".join(f"{k} {v:.3f}" for k, v in e["by_level"].items())
            grounded = ("-" if e.get("groundedness") is None
                        else f"{e['groundedness']:.3f}")
            lines.append(
                f"{labels[model]:<12}{condition:<14}{e['n']:>4}{e['contains']:>10.3f}"
                f"{e['exact_match']:>8.3f}{e['rouge_l']:>8.3f}"
                f"{grounded:>10}{e['no_final_answer']:>10}   {levels}")

    lines += ["", "Paired comparisons on 'contains' (a minus b)", "-" * 78,
              f"{'condition':<14}{'a':<12}{'b':<12}{'diff':>8}{'95% interval':>20}"
              f"{'a only':>8}{'b only':>8}{'p':>8}", "-" * 78]
    for t in summary["tests"]:
        interval = f"[{t['ci95'][0]:+.3f}, {t['ci95'][1]:+.3f}]"
        lines.append(
            f"{t['condition']:<14}{labels[t['a']]:<12}{labels[t['b']]:<12}"
            f"{t['difference']:>+8.3f}{interval:>20}{t['a_only']:>8}"
            f"{t['b_only']:>8}{t['p_value']:>8.3f}")
    grounded_tests = [t for t in summary["tests"] if "groundedness_difference" in t]
    if grounded_tests:
        lines += ["", "Paired comparisons on groundedness (a minus b)", "-" * 78]
        for t in grounded_tests:
            low, high = t["groundedness_ci95"]
            lines.append(
                f"{t['condition']:<14}{labels[t['a']]:<12}{labels[t['b']]:<12}"
                f"{t['groundedness_difference']:>+8.3f}"
                f"{f'[{low:+.3f}, {high:+.3f}]':>20}")
    lines += ["",
              "'a only' / 'b only' count the questions one model got right and",
              "the other wrong; p is the exact McNemar test on those counts. The",
              "p-values are not corrected for the number of comparisons made.",
              "",
              "'grounded' is the mean share of an answer's sentences that the",
              "evidence entails (an NLI proxy); blank where there is no evidence.",
              "",
              "All rows answer with written-out reasoning and a final line, as",
              "the preference data does: compare the adapters with `base` here,",
              "and `base` with `graph_cot` in the benchmark."]
    return "\n".join(lines)
