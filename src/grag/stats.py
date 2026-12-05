"""
Statistical tests on the benchmark: is one condition better than another,
and do the conditions fall in the order they were expected to?

Every question is answered under every condition, so all tests are PAIRED:
they compare the two answers to the same question, which removes the large
question-to-question variation that would drown an unpaired comparison.

THE PREDICTIONS (`LADDERS`)
---------------------------
Written down before the full sweep was run, and tested as written:

  retrieval   no retrieval < flat text < [node2vec < semantic+structural <]
              GraphRAG <= hybrid.
              Graph structure should help, and adding flat passages to graph
              evidence should not hurt. The two node2vec conditions exist
              only for biomedical.

  reasoning   GraphRAG answered directly < chain of thought <
              self-consistency.
              `graph_ircot` (more retrieval) and `graph_think` (the model's
              built-in reasoning) are compared with the direct baseline but
              have no predicted place in the order.

THE TESTS
---------
  pairwise    exact McNemar test on the questions two conditions disagree
              on, with a bootstrap interval for the difference in accuracy.
              P-values are Holm-corrected within each ladder, so that
              testing several steps does not manufacture a finding.
  omnibus     Cochran's Q: do the conditions of a ladder differ at all?
  trend       Page's L: do they increase IN THE PREDICTED ORDER? This is the
              test of "the right order". It can come out significant while
              one adjacent step is flat or reversed, which is why the
              pairwise table is printed beside it and `ordered` reports
              whether the observed means are monotone.

A prediction that fails is reported as failing. Nothing here chooses the
comparisons after seeing the results.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

from . import config
from .dpo import bootstrap_difference, mcnemar_exact

FLAT = ("vector_rag", "text_rag")

# Each ladder lists its conditions from predicted-worst to predicted-best.
# `flat` stands for whichever flat retriever the domain has.
LADDERS = {
    "retrieval": ("no_retrieval", "flat", "node2vec_rag",
                  "semantic_structural_rag", "graph_rag", "hybrid_rag"),
    "reasoning": ("graph_rag", "graph_cot", "graph_cot_sc"),
}
# Compared with the direct baseline, no predicted rank.
EXTRAS = {"reasoning": ("graph_ircot", "graph_think")}

METRICS = ("contains", "exact_match")


# Runs kept in their own report because they cover only part of the
# questions; their rows are added to the domain's main report.
SUPPLEMENTS = ("think",)


def load_results(domain: str, model: str | None = None,
                 path: Path | None = None) -> list[dict]:
    stem = f"benchmark_{domain}_{config.model_tag(model)}"
    rows = json.loads(Path(path or config.REPORTS_DIR / f"{stem}.json").read_text())["results"]
    if path is None:
        for tag in SUPPLEMENTS:
            extra = config.REPORTS_DIR / f"{stem}.{tag}.json"
            if extra.exists():
                rows += json.loads(extra.read_text())["results"]
    return rows


def score_table(results: list[dict], metric: str = "contains",
                level: str | None = None) -> dict[str, dict[str, float]]:
    """{condition: {qid: score}}, optionally for one difficulty level."""
    table: dict[str, dict[str, float]] = {}
    for row in results:
        if level and row["level"] != level:
            continue
        name = "flat" if row["condition"] in FLAT else row["condition"]
        table.setdefault(name, {})[row["qid"]] = float(row[metric])
    return table


def _paired(table: dict, a: str, b: str) -> tuple[list[float], list[float]]:
    shared = sorted(set(table[a]) & set(table[b]))
    return [table[a][q] for q in shared], [table[b][q] for q in shared]


def holm(p_values: list[float]) -> list[float]:
    """Holm step-down adjusted p-values, in the order given."""
    order = sorted(range(len(p_values)), key=lambda i: p_values[i])
    adjusted = [0.0] * len(p_values)
    running = 0.0
    for rank, index in enumerate(order):
        running = max(running, (len(p_values) - rank) * p_values[index])
        adjusted[index] = min(1.0, running)
    return adjusted


def compare(table: dict, better: str, worse: str) -> dict:
    """`better` minus `worse` on the questions both answered."""
    a, b = _paired(table, better, worse)
    binary = [float(x > 0) for x in a], [float(x > 0) for x in b]
    test = mcnemar_exact(*binary)
    low, high = bootstrap_difference(a, b)
    return {"a": better, "b": worse, "n": len(a),
            "mean_a": round(sum(a) / len(a), 4), "mean_b": round(sum(b) / len(b), 4),
            "difference": round((sum(a) - sum(b)) / len(a), 4),
            "ci95": [low, high], "a_only": test["a_only"],
            "b_only": test["b_only"], "p_value": test["p_value"]}


def cochran_q(columns: list[list[float]]) -> dict:
    """Cochran's Q across k paired binary conditions (rows = questions)."""
    from scipy.stats import chi2

    k, n = len(columns), len(columns[0])
    rows = [[float(col[i] > 0) for col in columns] for i in range(n)]
    column_totals = [sum(r[j] for r in rows) for j in range(k)]
    row_totals = [sum(r) for r in rows]
    total = sum(row_totals)
    denominator = k * total - sum(t * t for t in row_totals)
    if denominator == 0:
        return {"q": 0.0, "df": k - 1, "p_value": 1.0}
    q = (k - 1) * (k * sum(t * t for t in column_totals) - total * total) / denominator
    return {"q": round(q, 3), "df": k - 1, "p_value": float(chi2.sf(q, k - 1))}


def page_trend(columns: list[list[float]]) -> dict:
    """
    Page's L test that scores rise across the columns as ordered.

    One-sided: the alternative is the predicted order, so a strong trend the
    other way gives a p-value near 1, not near 0.
    """
    from scipy.stats import page_trend_test

    rows = [[col[i] for col in columns] for i in range(len(columns[0]))]
    if len(columns) < 3 or len(rows) < 2:
        return {"L": None, "p_value": None}
    result = page_trend_test(rows, method="asymptotic")
    return {"L": float(result.statistic), "p_value": float(result.pvalue)}


def analyse_ladder(table: dict, ladder: str) -> dict:
    """Everything about one ladder for one table of scores."""
    order = [c for c in LADDERS[ladder] if c in table]
    if len(order) < 2:
        return {}
    shared = sorted(set.intersection(*(set(table[c]) for c in order)))
    columns = [[table[c][q] for q in shared] for c in order]
    means = [round(sum(col) / len(col), 4) for col in columns]

    steps = [compare(table, order[i + 1], order[i]) for i in range(len(order) - 1)]
    # The headline contrasts, when they are not already adjacent steps.
    for better, worse in (("graph_rag", "flat"), ("graph_rag", "no_retrieval")):
        if better in order and worse in order and not any(
                s["a"] == better and s["b"] == worse for s in steps):
            steps.append(compare(table, better, worse))
    extras = [compare(table, name, order[0])
              for name in EXTRAS.get(ladder, ()) if name in table]
    for row, adjusted in zip(steps + extras,
                             holm([r["p_value"] for r in steps + extras])):
        row["p_holm"] = adjusted

    return {
        "order": order, "n": len(shared), "means": means,
        # Each condition at least as good as the one before it.
        "ordered": all(later >= earlier for earlier, later in zip(means, means[1:])),
        "strictly_ordered": all(later > earlier
                                for earlier, later in zip(means, means[1:])),
        "omnibus": cochran_q(columns),
        "trend": page_trend(columns),
        "pairwise": steps, "extras": extras,
    }


def analyse(domains=None, model: str | None = None, metrics=METRICS,
            results: dict[str, list[dict]] | None = None) -> dict:
    """
    Every ladder, for every domain and difficulty level, on every metric.

    `results` ({domain: rows}) replaces reading the saved reports.
    """
    domains = list(domains or config.DOMAINS)
    out: dict = {"model": model or config.model_label(), "domains": {}}
    for domain in domains:
        try:
            rows = (results or {}).get(domain) or load_results(domain, model)
        except FileNotFoundError:
            continue
        levels = [None] + sorted({r["level"] for r in rows})
        entry: dict = {}
        for metric in metrics:
            for level in levels:
                table = score_table(rows, metric, level)
                entry.setdefault(metric, {})[level or "all"] = {
                    ladder: analyse_ladder(table, ladder) for ladder in LADDERS}
        out["domains"][domain] = entry
    return out


def _p(value) -> str:
    if value is None:
        return "   -   "
    return "<0.0001" if value < 0.0001 else f"{value:7.4f}"


def render(analysis: dict, metric: str = "contains") -> str:
    lines = [f"Statistical tests - {analysis['model']} - metric: {metric}", "=" * 100]
    for domain, entry in analysis["domains"].items():
        for level, ladders in entry.get(metric, {}).items():
            for ladder, result in ladders.items():
                if not result:
                    continue
                # Predicted order left to right; the sign between two
                # neighbours is what was observed.
                chain = f"{result['order'][0]} {result['means'][0]:.3f}"
                for i in range(1, len(result["order"])):
                    before, after = result["means"][i - 1], result["means"][i]
                    sign = "<" if after > before else "=" if after == before else ">"
                    chain += f"  {sign}  {result['order'][i]} {after:.3f}"
                verdict = ("in the predicted order" if result["strictly_ordered"]
                           else "in the predicted order (with ties)" if result["ordered"]
                           else "NOT in the predicted order")
                lines += ["", f"[{domain} / {level} / {ladder}]  n={result['n']}",
                          f"  {chain}", f"  observed means are {verdict}",
                          f"  Page's L trend test (predicted order): p = "
                          f"{_p(result['trend']['p_value']).strip()}",
                          f"  Cochran's Q (any difference): Q = {result['omnibus']['q']}, "
                          f"p = {_p(result['omnibus']['p_value']).strip()}",
                          f"  {'A':<26}{'B':<26}{'A-B':>8}  {'95% interval':<20}"
                          f"{'A only':>7}{'B only':>7}{'p':>9}{'p (Holm)':>10}"]
                for row in result["pairwise"] + result["extras"]:
                    interval = f"[{row['ci95'][0]:+.3f}, {row['ci95'][1]:+.3f}]"
                    lines.append(
                        f"  {row['a']:<26}{row['b']:<26}{row['difference']:>+8.3f}  "
                        f"{interval:<20}{row['a_only']:>7}{row['b_only']:>7}"
                        f"{_p(row['p_value']):>9}{_p(row['p_holm']):>10}")
    lines += ["", "A-B is the difference in accuracy; 'A only' is the number of "
              "questions A got right and B wrong.",
              "p is the exact McNemar test; p (Holm) is corrected for the "
              "comparisons in that block."]
    return "\n".join(lines)


def save(analysis: dict, path: Path | None = None) -> Path:
    config.ensure_artifact_dirs()
    path = path or config.REPORTS_DIR / "statistics.json"
    path.write_text(json.dumps(analysis, indent=2))
    return path


# --- The experiment-fixes statistics (one module for every table) -----------
#
# Each condition is an array of 0/1 correctness, one entry per question, in
# MANIFEST order (`grag.manifest`). `paired` takes two such arrays over the
# same questions; `test_family` runs a pre-registered family of comparisons
# and Holm-corrects within it; `mde` says how large an effect a null result
# could have detected.

def wilson(correct, z: float = 1.959964) -> dict:
    """Accuracy with its 95% Wilson score interval."""
    correct = [float(bool(x)) for x in correct]
    n = len(correct)
    if n == 0:
        return {"acc": None, "ci95": [None, None], "k": 0, "n": 0}
    k = sum(correct)
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / (1 + z * z / n)
    return {"acc": round(p, 4), "ci95": [round(max(0.0, centre - half), 4),
                                         round(min(1.0, centre + half), 4)],
            "k": int(k), "n": n}


def paired(a, b, n_boot: int = 5000, seed: int = 0) -> dict:
    """
    a minus b over the SAME questions in the SAME order: exact McNemar on
    the discordant questions, bootstrap 95% interval for the difference.
    The discordant counts are reported with every p-value.
    """
    if len(a) != len(b):
        raise ValueError(f"unpaired arrays: {len(a)} against {len(b)}")
    a = [float(bool(x)) for x in a]
    b = [float(bool(x)) for x in b]
    test = mcnemar_exact(a, b)
    low, high = bootstrap_difference(a, b, samples=n_boot, seed=seed)
    n = len(a)
    return {"n": n, "acc_a": round(sum(a) / n, 4), "acc_b": round(sum(b) / n, 4),
            "diff": round((sum(a) - sum(b)) / n, 4), "ci95": [low, high],
            "a_only": test["a_only"], "b_only": test["b_only"],
            "p": test["p_value"]}


def min_discordant(alpha: float = 0.05) -> int:
    """Fewest discordant questions, all one way, that reach p < alpha (exact McNemar)."""
    m = 1
    while 2 * 0.5 ** m >= alpha:
        m += 1
    return m


def mde(n: int, discordant: int, alpha: float = 0.05, power: float = 0.8) -> float:
    """
    Minimum detectable difference in accuracy for a paired comparison.

    Given the number of discordant questions observed (`discordant` out of
    `n`), the smallest split b_only : a_only that the exact two-sided McNemar
    test would detect with probability `power` is found by simulation-free
    search over the binomial; the difference it implies, (a_only - b_only) / n,
    is returned. With no discordant questions nothing can be detected, and
    the floor `min_discordant() / n` is returned.
    """
    from scipy.stats import binom

    if discordant < min_discordant(alpha):
        # Too few disagreements for any split to reach significance: the
        # floor is the smallest difference that could be detected at all,
        # every one of `min_discordant` questions going one way.
        return round(min_discordant(alpha) / max(1, n), 4)

    def reject(k: int, m: int) -> bool:
        tail = sum(math.comb(m, i) for i in range(min(k, m - k) + 1)) / 2 ** m
        return 2 * tail < alpha

    m = discordant
    region = [k for k in range(m + 1) if reject(k, m) and k > m / 2]
    if not region:
        return round(1.0, 4)
    k_min = min(region)
    for share in [i / 1000 for i in range(500, 1001)]:
        if 1 - binom.cdf(k_min - 1, m, share) >= power:
            return round(m * (2 * share - 1) / n, 4)
    return round(m / n, 4)


def test_family(arrays: dict[str, list], pairs: list[tuple[str, str]],
                name: str = "") -> list[dict]:
    """
    One pre-registered family: `paired` on each (a, b), Holm-corrected
    within the family, an MDE attached to every comparison that is not
    significant after correction.
    """
    rows = [{"family": name, "a": a, "b": b, **paired(arrays[a], arrays[b])}
            for a, b in pairs]
    for row, adjusted in zip(rows, holm([r["p"] for r in rows])):
        row["p_holm"] = adjusted
        row["significant"] = adjusted < 0.05
        row["mde"] = (None if row["significant"] else
                      mde(row["n"], row["a_only"] + row["b_only"]))
    return rows
