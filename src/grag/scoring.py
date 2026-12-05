"""
Strict answer containment, used for every table from the experiment fixes on.

`benchmark.contains` (kept unchanged, so the earlier reports can be
reproduced) is lenient in three ways that can credit a wrong answer:

  * a list answer scores if ANY gold item appears;
  * a number is matched as text, after a normalisation that turns "1,000"
    into "1 000" and "2.5" into "2 5", so gold "2" matches "2.5";
  * for short answers it searches the last 160 characters, so a model that
    lists several candidates is credited if one of them is right.

`contains` here:

  * matches on word boundaries after normalisation (lower case, punctuation
    and articles removed);
  * matches a numeric gold answer as a NUMBER: gold "3" matches "3" and
    "3.0", never "13", "2023" or "3.5"; "three" counts as 3;
  * requires EVERY item of a comma-separated gold answer;
  * reads a yes/no answer from the first yes/no/true/false word of the
    prediction, so "No. ... it is not known" is a No and
    "The evidence does not say, no information" is not credited for "No"
    unless "no" is the first such word;
  * where a prompt asked for a final line ("Final answer: ..."), scores that
    line only (`final_line`).

`flips` compares the two scorers row by row.
"""

from __future__ import annotations

import re

from . import benchmark as bm

FINAL_MARKER = "Final answer:"

_NUM_RE = re.compile(r"(?<![\w.])-?\d+(?:\.\d+)?(?![\w])")
_WORD_NUMBERS = {w: i for i, w in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve "
    "thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty".split())}
_BOOL = {"yes": "yes", "true": "yes", "no": "no", "false": "no"}
_BOOL_RE = re.compile(r"\b(yes|no|true|false)\b")


# Legal "attorneys" answers are the raw text of the court record:
# "George H. Troutman, with him L. W. DeWitt, and Edward A. Lynch, for
# appellants.-". Split on commas, its items carry words no answer repeats
# ("with him", "for appellants", "insisted"), so a correct list of the three
# names would fail. Those connective words are removed from each gold item,
# items are split again on "and", and an item left with nothing else is
# dropped. Splitting only makes each part shorter, and every part is still
# required, so an answer that holds the whole name still matches.
_LEAD_RE = re.compile(r"^(?:and|with (?:him|her|them))\s+")
_ROLE_RE = re.compile(
    r"\s*\bfor (?:the )?(?:appellants?|appellees?|plaintiffs?|defendants?|"
    r"petitioners?|respondents?|complainants?|relators?|libellants?|claimants?)\b.*$")
# Judges answers end in a title ("Rendell, Ambro and Jordan, Circuit
# Judges"; "BROOKS, JUDGE."), which is dropped the same way.
_FILLER = {"insisted", "contended", "argued", "and", "contra", "judge", "judges",
           "circuit judge", "circuit judges", "district judge", "district judges",
           "chief judge", "senior circuit judge", "justice", "justices", "j", "jj"}


def _clean_items(item: str) -> list[str]:
    """One comma-separated gold item as the parts an answer must contain."""
    text = _ROLE_RE.sub("", bm.normalise(item)).strip()
    out = []
    for part in re.split(r"\band\b", text):
        part = _LEAD_RE.sub("", part.strip()).strip()
        if part and part not in _FILLER:
            out.append(part)
    return out


def gold_items(gold) -> list[str]:
    """
    The items a prediction must contain. A numeric or yes/no gold answer is
    one item; anything else is split on commas and cleaned (`_clean_item`).
    """
    parts = (list(gold) if isinstance(gold, (list, tuple))
             else str(gold).split(","))
    if not isinstance(gold, (list, tuple)) and is_number(str(gold)):
        parts = [str(gold)]
    out = []
    for part in parts:
        part = str(part).strip()
        if not part:
            continue
        if is_number(part) or bm.normalise(part) in _BOOL:
            out.append(part)
        else:
            out.extend(_clean_items(part))
    return out


def is_number(text: str) -> bool:
    return re.fullmatch(r"-?\d+(?:\.\d+)?", str(text).strip().replace(",", "")) is not None


def numbers_in(text: str) -> set[float]:
    """Every number written in `text`, as a float. "1,234" is one number."""
    text = re.sub(r"(?<=\d),(?=\d{3}\b)", "", str(text))
    found = {float(x) for x in _NUM_RE.findall(text)}
    for word in re.findall(r"[a-z]+", text.lower()):
        if word in _WORD_NUMBERS:
            found.add(float(_WORD_NUMBERS[word]))
    return found


def final_line(text: str) -> tuple[str, bool]:
    """(what follows the last "Final answer:", whether it was there)."""
    index = str(text).rfind(FINAL_MARKER)
    if index < 0:
        return str(text).strip(), False
    return str(text)[index + len(FINAL_MARKER):].strip(), True


def _first_boolean(text: str) -> str | None:
    match = _BOOL_RE.search(bm.normalise(text))
    return _BOOL[match.group(1)] if match else None


def contains_one(prediction: str, gold: str) -> bool:
    if is_number(gold):
        return float(gold.replace(",", "")) in numbers_in(prediction)
    g = bm.normalise(gold)
    if g in _BOOL:
        return _first_boolean(prediction) == _BOOL[g]
    p = bm.normalise(prediction)
    return bool(g) and re.search(rf"(?<!\w){re.escape(g)}(?!\w)", p) is not None


def contains(prediction: str, gold) -> float:
    """1.0 if every gold item is in the prediction (see the module docstring)."""
    items = gold_items(gold)
    if not items or not str(prediction).strip():
        return 0.0
    if len(items) == 1 and bm.normalise(items[0]) in _BOOL:
        return float(contains_one(prediction, items[0]))
    return float(all(contains_one(prediction, g) for g in items))


def item_recall(prediction: str, gold) -> float:
    """Share of gold items found: a softer view of list answers, for reference."""
    items = gold_items(gold)
    if not items:
        return 0.0
    return sum(contains_one(prediction, g) for g in items) / len(items)


def score(prediction: str, gold, final_only: bool = False) -> dict:
    """Every strict metric for one answer."""
    text, found = final_line(prediction) if final_only else (prediction, True)
    return {"contains_strict": contains(text, gold),
            "exact_match": bm.exact_match(text, str(gold)),
            "exact_set": bm.exact_set(text, str(gold)),
            "item_recall": round(item_recall(text, gold), 4),
            "final_found": found}


def flips(rows: list[dict], old_key: str = "contains",
          new_key: str = "contains_strict") -> dict:
    """{condition: {"old_to_new_wrong": n, "old_wrong_to_right": n, "n": n}}."""
    out: dict[str, dict] = {}
    for row in rows:
        cell = out.setdefault(row["condition"], {"right_to_wrong": 0,
                                                 "wrong_to_right": 0, "n": 0})
        cell["n"] += 1
        old, new = bool(row[old_key]), bool(row[new_key])
        cell["right_to_wrong"] += old and not new
        cell["wrong_to_right"] += new and not old
    return out
