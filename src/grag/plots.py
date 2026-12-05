"""
Charts for following the experiments: what has been done, and what came out.

Everything the pipeline produces is otherwise text - reports, tables, log
lines. That is precise but slow to read, and it does not answer the two
questions asked most often: *where are we?* and *how did it go?*

  * `plot_status()`          - where are we: one grid, pipeline stage x domain.
  * `plot_scores()`          - how did it go: benchmark score per condition.
  * `plot_timing()`          - what it costs: retrieval and generation time.
  * `plot_graph_overview()`  - what the graph is made of.
  * `plot_embedding_map()`   - what node2vec learned, in two dimensions.

Each `plot_*` returns the matplotlib Figure, so a notebook cell shows it and
a script can `fig.savefig(...)` it. The status and benchmark charts read the
reports saved under `data/artifacts/reports/`, so they also work in a fresh
kernel without re-running anything.

ON THE COLOURS
--------------
The four retrieval conditions keep one colour each in every chart, and the
closed-book baseline is grey because it is the reference the others are read
against, not a contender. The three hues stay distinguishable under the
common forms of colour blindness; status colours (done / failed) are a
separate set and always come with a symbol and a word, never colour alone.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Sequence

from . import config

# --- palette ---------------------------------------------------------------
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_SECONDARY = "#52514e"
GRID = "#e4e3df"
NEUTRAL = "#a3a29c"

BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"

# The flat-retrieval control is `vector_rag` where a dense index exists and
# `text_rag` where it does not (see retrieval.all_retrievers). They play the
# same role, so they share a slot and a colour.
CONDITION_SLOTS = [
    ("no retrieval (closed book)", ("no_retrieval",), NEUTRAL),
    ("flat retrieval (vector / text)", ("vector_rag", "text_rag"), BLUE),
    ("graph retrieval", ("graph_rag",), ORANGE),
    ("hybrid (flat + graph)", ("hybrid_rag",), AQUA),
]

STATUS = {
    #  state        symbol  colour
    "done":        ("✓", "#0ca30c"),
    "partial":     ("◐", "#fab219"),
    "failed":      ("✗", "#d03b3b"),
    "todo":        ("○", NEUTRAL),
    "n/a":         ("–", "#c9c8c2"),
}

METRIC_TITLES = {
    "contains": "Share of answers that contain the gold answer",
    "exact_match": "Share of answers that match the gold answer exactly",
    "rouge_l": "Mean ROUGE-L against the gold answer",
}

LEVEL_ORDER = ["easy", "medium", "hard"]


def _pyplot():
    import matplotlib.pyplot as plt

    return plt


def _style(ax, grid_axis: str | None = "y") -> None:
    """Recessive axes: no box, light grid behind the marks, muted ticks."""
    ax.set_facecolor(SURFACE)
    for side in ("top", "right", "left", "bottom"):
        ax.spines[side].set_visible(False)
    ax.tick_params(colors=INK_SECONDARY, length=0, labelsize=9)
    ax.set_axisbelow(True)
    if grid_axis:
        ax.grid(axis=grid_axis, color=GRID, linewidth=0.8)


def _figure(*args, **kwargs):
    fig, axes = _pyplot().subplots(*args, **kwargs)
    fig.patch.set_facecolor(SURFACE)
    return fig, axes


# --- status board ----------------------------------------------------------

def _read_report(name: str) -> dict | None:
    path = config.REPORTS_DIR / name
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def _count(n: int) -> str:
    for size, suffix in ((1e9, "B"), (1e6, "M"), (1e3, "K")):
        if n >= size:
            return f"{n / size:.1f}{suffix}"
    return str(n)


def pipeline_status(domains: Sequence[str] | None = None,
                    check_neo4j: bool = True) -> dict:
    """
    Where each domain stands at each pipeline stage, read from disk.

    Returns {"stages": [...], "domains": [...], "cells": {(stage, domain):
    (state, note)}, "slm": (ok, message)}. `state` is one of the keys of
    `STATUS`. Nothing here trains, embeds or downloads - it only looks.
    """
    from . import corpus_validate, node2vec, slm, vector_store

    domains = list(domains or config.DOMAINS)
    stages = ["Corpus downloaded", "Corpus intact", "Prebuilt graph",
              "Graph matches corpus", "Vector index", "node2vec vectors",
              "Neo4j database", "Benchmark run", "DPO fine-tuning"]
    cells: dict[tuple[str, str], tuple[str, str]] = {}
    model_tag = config.model_tag()

    for domain in domains:
        spec = config.domain_config(domain)
        in_memory = bool(spec.get("in_memory"))

        files = spec["corpus_files"]
        present = [f for f in files if (config.corpus_dir(domain) / f).exists()]
        cells["Corpus downloaded", domain] = (
            ("done", f"{len(files)} file(s)") if len(present) == len(files)
            else ("partial", f"{len(present)} of {len(files)} files") if present
            else ("todo", "not downloaded"))

        report = _read_report(f"corpus_validation_{domain}.json")
        if not present:
            cells["Corpus intact", domain] = ("todo", "nothing to check")
        elif report is None:
            cells["Corpus intact", domain] = ("todo", "not checked yet")
        elif report.get("ok"):
            cells["Corpus intact", domain] = ("done", report.get("total_human", ""))
        else:
            bad = sum(1 for f in report.get("files", []) if not f.get("ok"))
            cells["Corpus intact", domain] = ("failed", f"{bad} file(s) with problems")

        try:
            graph = config.graph_json_path(domain)
            cells["Prebuilt graph", domain] = (
                "done", corpus_validate.human_bytes(graph.stat().st_size))
        except FileNotFoundError:
            cells["Prebuilt graph", domain] = ("todo", "not downloaded")

        report = _read_report(f"alignment_{domain}.json")
        if report is None:
            cells["Graph matches corpus", domain] = ("todo", "not checked yet")
        elif report.get("skipped"):
            cells["Graph matches corpus", domain] = ("n/a", "no check for this corpus")
        elif report.get("ok"):
            coverage = report.get("nodes", {}).get("coverage", 0)
            cells["Graph matches corpus", domain] = ("done", f"{coverage:.0%} of nodes")
        else:
            cells["Graph matches corpus", domain] = ("failed", "mismatches found")

        if not in_memory:
            cells["Vector index", domain] = ("n/a", "too large - Neo4j text search")
            cells["node2vec vectors", domain] = ("n/a", "too large for memory")
        else:
            stats = vector_store.index_stats(domain)
            count = stats.get("count", 0) if stats.get("exists") else 0
            cells["Vector index", domain] = (
                ("done", f"{_count(count)} documents") if count
                else ("todo", "not built yet"))
            cells["node2vec vectors", domain] = (
                ("done", "trained") if node2vec.model_path(domain).exists()
                else ("todo", "not trained yet"))

        if not check_neo4j:
            cells["Neo4j database", domain] = ("n/a", "not checked")
        else:
            from .graph_backend import check_connection

            ok, message = check_connection(domain=domain)
            if ok:
                nodes = message.rsplit("holds", 1)[-1].replace("nodes", "").strip()
                cells["Neo4j database", domain] = ("done", f"{nodes} nodes")
            elif in_memory:
                cells["Neo4j database", domain] = ("n/a", "optional - runs in memory")
            else:
                cells["Neo4j database", domain] = ("todo", "not available")

        report = _read_report(f"benchmark_{domain}_{model_tag}.json")
        cells["Benchmark run", domain] = (
            ("done", f"{report.get('n_results', 0)} answers") if report
            else ("todo", "not run yet"))

        # Only the full run counts; a `--run pilot` trial lives in its own
        # folder and does not mark this stage done.
        dpo_dir = config.DPO_DIR / domain / "main"
        adapters = sum((dpo_dir / f"adapter_{source}").exists()
                       for source in ("vector", "graph"))
        if (dpo_dir / "eval_summary.json").exists():
            cells["DPO fine-tuning", domain] = ("done", "trained and evaluated")
        elif adapters:
            cells["DPO fine-tuning", domain] = (
                "partial", f"{adapters} of 2 adapters trained")
        elif (dpo_dir / "candidates.jsonl").exists():
            cells["DPO fine-tuning", domain] = ("partial", "preference data only")
        else:
            cells["DPO fine-tuning", domain] = ("todo", "not run yet")

    return {"stages": stages, "domains": domains, "cells": cells,
            "slm": slm.check_ollama()}


def plot_status(domains: Sequence[str] | None = None, check_neo4j: bool = True):
    """The whole pipeline at a glance: one row per stage, one column per domain."""
    from matplotlib.patches import FancyBboxPatch

    status = pipeline_status(domains, check_neo4j=check_neo4j)
    stages, domains = status["stages"], status["domains"]

    fig, ax = _figure(figsize=(2.6 + 3.1 * len(domains), 0.62 * len(stages) + 1.9))
    ax.set_xlim(-1.15, len(domains))
    ax.set_ylim(len(stages) + 0.25, -1.0)
    ax.axis("off")

    for col, domain in enumerate(domains):
        ax.text(col + 0.5, -0.45, domain, ha="center", va="center",
                fontsize=11, fontweight="bold", color=INK)

    for row, stage in enumerate(stages):
        ax.text(-0.08, row + 0.5, stage, ha="right", va="center",
                fontsize=10, color=INK)
        for col, domain in enumerate(domains):
            state, note = status["cells"][stage, domain]
            symbol, colour = STATUS[state]
            ax.add_patch(FancyBboxPatch(
                (col + 0.04, row + 0.08), 0.92, 0.84,
                boxstyle="round,pad=0,rounding_size=0.08",
                facecolor=colour, alpha=0.13, edgecolor="none"))
            ax.text(col + 0.13, row + 0.5, symbol, ha="center", va="center",
                    fontsize=13, fontweight="bold", color=colour)
            ax.text(col + 0.23, row + 0.5, note, ha="left", va="center",
                    fontsize=9, color=INK if state != "n/a" else INK_SECONDARY)

    slm_ok, slm_message = status["slm"]
    symbol, colour = STATUS["done" if slm_ok else "failed"]
    ax.text(-1.1, len(stages) + 0.15, symbol, fontsize=12, fontweight="bold",
            color=colour, ha="left", va="center")
    ax.text(-1.02, len(stages) + 0.15, f"SLM: {slm_message.splitlines()[0]}",
            fontsize=9, color=INK_SECONDARY, ha="left", va="center")

    legend = "     ".join(f"{STATUS[s][0]} {label}" for s, label in (
        ("done", "done"), ("partial", "partly"), ("todo", "still to do"),
        ("failed", "failed"), ("n/a", "does not apply")))
    ax.text(len(domains), len(stages) + 0.15, legend, fontsize=9,
            color=INK_SECONDARY, ha="right", va="center")

    fig.suptitle("Experiment status", x=0.02, ha="left", fontsize=13,
                 fontweight="bold", color=INK)
    fig.tight_layout()
    return fig


# --- benchmark results -----------------------------------------------------

def load_saved_runs(domains: Sequence[str] | None = None,
                    model: str | None = None) -> dict:
    """Benchmark runs saved by `BenchmarkRun.save()`, keyed by domain."""
    from . import benchmark as bm

    model_tag = config.model_tag(model)
    known = set(bm.Result.__dataclass_fields__)
    runs = {}
    for domain in domains or config.DOMAINS:
        saved = _read_report(f"benchmark_{domain}_{model_tag}.json")
        if not saved:
            continue
        runs[domain] = bm.BenchmarkRun(
            domain=saved["domain"], model=saved["model"],
            elapsed_seconds=saved.get("elapsed_seconds", 0.0),
            results=[bm.Result(**{k: v for k, v in row.items() if k in known})
                     for row in saved.get("results", [])])
    return runs


def _runs_or_saved(runs) -> dict:
    runs = runs if runs else load_saved_runs()
    if not runs:
        raise FileNotFoundError(
            "No benchmark results to plot - run the benchmark cell first.")
    return runs


def _slot_rows(run, names: tuple[str, ...], level: str | None = None) -> list:
    return [r for r in run.results
            if r.condition in names and (level is None or r.level == level)]


def plot_scores(runs: dict | None = None, metric: str = "contains"):
    """
    Benchmark score per retrieval condition: one panel per domain, overall
    and split by question difficulty.

    Bars are means over few questions when `per_level` is small - the `n`
    under each group says how few. Read a gap of one question's worth
    (1/n) as noise, not as a finding.
    """
    runs = _runs_or_saved(runs)
    # Never narrower than the title and legend above the panels need.
    fig, axes = _figure(1, len(runs), figsize=(max(9.5, 1.2 + 4.6 * len(runs)), 4.6),
                        sharey=True, squeeze=False)
    width = 0.19

    for ax, (domain, run) in zip(axes[0], runs.items()):
        _style(ax)
        levels = [lv for lv in LEVEL_ORDER if any(r.level == lv for r in run.results)]
        levels += sorted({r.level for r in run.results} - set(levels))
        groups = [("all levels", None)] + [(lv, lv) for lv in levels]

        ticks = []
        for g, (label, level) in enumerate(groups):
            slots = [(i, _slot_rows(run, names, level), colour)
                     for i, (_, names, colour) in enumerate(CONDITION_SLOTS)]
            n = max((len(rows) for _, rows, _ in slots), default=0)
            ticks.append(f"{label}\nn={n}")
            for i, rows, colour in slots:
                if not rows:
                    continue
                value = sum(getattr(r, metric) for r in rows) / len(rows)
                x = g + (i - 1.5) * width
                # A score of zero still gets a sliver of bar, so "scored
                # nothing" can be told apart from "was not run".
                stub = value <= 0
                # The surface-coloured edge is the gap that keeps neighbouring
                # bars apart without relying on their colours differing.
                ax.bar(x, 0.014 if stub else value, width * (0.8 if stub else 1),
                       color=colour, edgecolor=SURFACE,
                       linewidth=0 if stub else 2, zorder=2)
                if level is None:
                    ax.text(x, value + 0.02, f"{value:.2f}", ha="center",
                            va="bottom", fontsize=8.5, color=INK)

        ax.set_xticks(range(len(groups)))
        ax.set_xticklabels(ticks)
        ax.set_ylim(0, 1.08)
        ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
        ax.axvline(0.5, color=GRID, linewidth=1.2)
        ax.set_title(domain, loc="left", fontsize=11, fontweight="bold", color=INK)

    handles = [_pyplot().Rectangle((0, 0), 1, 1, color=colour)
               for _, _, colour in CONDITION_SLOTS]
    fig.legend(handles, [label for label, _, _ in CONDITION_SLOTS],
               loc="upper left", ncol=len(CONDITION_SLOTS), frameon=False,
               fontsize=9, labelcolor=INK_SECONDARY, bbox_to_anchor=(0.012, 0.93),
               columnspacing=1.4, handlelength=1.2)
    model = next(iter(runs.values())).model
    fig.suptitle(f"{METRIC_TITLES.get(metric, metric)}  ·  {model}",
                 x=0.02, ha="left", fontsize=13, fontweight="bold", color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.86))
    return fig


def plot_timing(runs: dict | None = None):
    """
    Mean seconds per question, split into retrieval and generation.

    Shows what each condition costs, and where: retrieval is usually a sliver
    next to the SLM's generation time, which grows with the evidence it is
    handed.
    """
    runs = _runs_or_saved(runs)
    fig, axes = _figure(1, len(runs), figsize=(max(7.5, 1.6 + 4.2 * len(runs)), 3.2),
                        sharex=True, squeeze=False)
    parts = [("retrieval", BLUE), ("generation", ORANGE)]

    for col, (ax, (domain, run)) in enumerate(zip(axes[0], runs.items())):
        _style(ax, grid_axis="x")
        labels = []
        for row, (label, names, _) in enumerate(CONDITION_SLOTS):
            labels.append(label.split(" (")[0])
            rows = _slot_rows(run, names)
            if not rows:
                continue
            retrieval = sum(r.retrieval_seconds for r in rows) / len(rows)
            total = sum(r.latency_seconds for r in rows) / len(rows)
            left = 0.0
            for value, (_, colour) in zip((retrieval, max(0.0, total - retrieval)), parts):
                ax.barh(row, value, 0.5, left=left, color=colour,
                        edgecolor=SURFACE, linewidth=2, zorder=2)
                left += value
            ax.text(left, row, f"  {total:.1f}s", va="center", ha="left",
                    fontsize=9, color=INK)
        ax.set_yticks(range(len(labels)))
        ax.set_yticklabels(labels if col == 0 else [""] * len(labels), color=INK)
        ax.invert_yaxis()
        ax.margins(x=0.18)
        ax.set_xlabel("seconds per question (mean)", fontsize=9, color=INK_SECONDARY)
        ax.set_title(domain, loc="left", fontsize=11, fontweight="bold", color=INK)

    handles = [_pyplot().Rectangle((0, 0), 1, 1, color=colour) for _, colour in parts]
    fig.legend(handles, [name for name, _ in parts], loc="upper left", ncol=2,
               frameon=False, fontsize=9, labelcolor=INK_SECONDARY,
               bbox_to_anchor=(0.012, 0.92), handlelength=1.2)
    fig.suptitle("Time per question", x=0.02, ha="left", fontsize=13,
                 fontweight="bold", color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.82))
    return fig


# --- the data itself -------------------------------------------------------

def plot_graph_overview(domain: str | None = None, stats=None, top: int = 12):
    """
    What the graph is made of: nodes per type and edges per relation.

    Scans the graph JSON unless `stats` (a `graph_io.GraphStats`) is passed
    in. Only sensible for a domain small enough to scan - biomedical takes a
    few seconds, the others would take hours.
    """
    from . import graph_io

    domain = domain or config.ACTIVE_DOMAIN
    stats = stats or graph_io.scan_graph(domain=domain, progress_every=0)

    def ranked(counts: dict) -> list[tuple[str, int]]:
        items = sorted(counts.items(), key=lambda kv: kv[1], reverse=True)
        if len(items) > top:
            rest = sum(v for _, v in items[top - 1:])
            items = items[:top - 1] + [(f"{len(items) - top + 1} others", rest)]
        return items

    panels = [("Nodes by type", ranked(stats.nodes_by_type), stats.node_count),
              ("Edges by relation", ranked(stats.edges_by_relation), stats.edge_count)]
    rows = max(len(items) for _, items, _ in panels)
    fig, axes = _figure(1, 2, figsize=(13, 0.34 * rows + 1.7))

    for ax, (title, items, total) in zip(axes, panels):
        _style(ax, grid_axis="x")
        names = [name for name, _ in items]
        values = [value for _, value in items]
        ax.barh(range(len(items)), values, 0.62, color=BLUE, zorder=2)
        for row, value in enumerate(values):
            ax.text(value, row, f"  {_count(value)}", va="center", ha="left",
                    fontsize=9, color=INK)
        ax.set_yticks(range(len(items)))
        ax.set_yticklabels(names, color=INK)
        ax.invert_yaxis()
        ax.margins(x=0.14)
        ax.xaxis.set_major_formatter(lambda v, _: _count(int(v)))
        ax.set_title(f"{title}  ·  {total:,} in total", loc="left",
                     fontsize=11, fontweight="bold", color=INK)

    fig.suptitle(f"The {domain} graph", x=0.02, ha="left", fontsize=13,
                 fontweight="bold", color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    return fig


def plot_embedding_map(domain: str | None = None, sample: int = 6000,
                       highlight: int = 3, seed: int = 42):
    """
    The node2vec vectors flattened to two dimensions (PCA), coloured by type.

    A quick check that the embedding learned structure: if node types that
    occupy different parts of the graph did not separate at all here, the
    walks carried no signal. Only the `highlight` most common types get a
    colour - more hues than that stop being tellable apart in a scatter -
    and the rest are drawn in grey as context.

    PCA keeps only the two directions of greatest variance, so clusters that
    overlap here may still be separate in the full 128 dimensions.
    """
    import numpy as np

    from . import graph_io, node2vec

    domain = domain or config.ACTIVE_DOMAIN
    vectors = node2vec.load(domain)
    types = {node.node_id: node.node_type
             for node in graph_io.iter_nodes(config.graph_json_path(domain))}

    keys = [k for k in vectors.index_to_key if k in types]
    rng = np.random.default_rng(seed)
    if len(keys) > sample:
        keys = [keys[i] for i in rng.choice(len(keys), size=sample, replace=False)]
    matrix = np.stack([vectors[k] for k in keys])
    matrix = matrix - matrix.mean(axis=0)
    _, _, components = np.linalg.svd(matrix, full_matrices=False)
    points = matrix @ components[:2].T

    labels = np.array([types[k] for k in keys])
    names, counts = np.unique(labels, return_counts=True)
    common = [names[i] for i in np.argsort(-counts)[:highlight]]

    fig, ax = _figure(figsize=(8.2, 6.2))
    _style(ax, grid_axis=None)
    other = ~np.isin(labels, common)
    ax.scatter(points[other, 0], points[other, 1], s=9, color=NEUTRAL,
               alpha=0.35, linewidths=0, label=f"other types ({other.sum():,})")
    for name, colour in zip(common, (BLUE, ORANGE, AQUA)):
        mask = labels == name
        ax.scatter(points[mask, 0], points[mask, 1], s=11, color=colour,
                   alpha=0.7, linewidths=0, label=f"{name} ({mask.sum():,})")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_xlabel("first principal component", fontsize=9, color=INK_SECONDARY)
    ax.set_ylabel("second principal component", fontsize=9, color=INK_SECONDARY)
    legend = ax.legend(frameon=False, fontsize=9, labelcolor=INK_SECONDARY,
                       markerscale=2.2, loc="best")
    for handle in legend.legend_handles:
        handle.set_alpha(1)
    ax.set_title(f"node2vec map of the {domain} graph  ·  "
                 f"{len(keys):,} sampled nodes", loc="left", fontsize=12,
                 fontweight="bold", color=INK)
    fig.tight_layout()
    return fig
