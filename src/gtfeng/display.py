# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Jiayu Feng
"""Readable views of a Result: the summary printed by print(result), and result.explain()."""
from __future__ import annotations

import pandas as pd

from .report import VERSION, standard_report
from .rules import CORRECT, UNMATCHED


class Text(str):
    """A string that shows as plain text in a terminal and in Jupyter."""

    def __repr__(self) -> str:
        return str(self)


def level_name(level) -> str:
    return f"R{level}"


def _value(v) -> str:
    """40.0 -> "40"; everything else as written."""
    if isinstance(v, float) and v.is_integer():
        return str(int(v))
    return str(v)


def _and(words: list) -> str:
    return words[0] if len(words) == 1 else ", ".join(words[:-1]) + " and " + words[-1]


def _plural(n: int, word: str) -> str:
    return f"{n} {word}" if n == 1 else f"{n} {word}s"


def summary(result) -> Text:
    """A short header, the main counts per group and level, and a key to the labels."""
    items, groups = result.items, list(result.groups)
    if items.empty:
        return Text(f"GT-FENG v{VERSION} · no stable items · {len(result.unstable)} unstable")
    levels = sorted(items.level.unique())
    head = [f"GT-FENG v{VERSION}"]
    if groups:
        n_groups = len(items.drop_duplicates(groups))
        head.append(_plural(n_groups, groups[0] if len(groups) == 1 else "group"))
    head.append(_plural(items.drop_duplicates(groups + result._context["coordinates"]).shape[0], "stable item"))
    head.append("reference level " + level_name(levels[0]) if len(levels) == 1
                else f"reference levels {level_name(levels[0])} to {level_name(levels[-1])}")
    if len(result.unstable):
        head.append(f"{len(result.unstable)} unstable")

    report = standard_report(items, groups, None)
    shift_columns = [c for c in report.columns if c.startswith("shift_") and c != "shift_ambiguous"]
    table = report[groups + ["level", "items", "correct", "wrong", "U"] + shift_columns + ["shift_ambiguous"]]
    table = table.rename(columns={**{c: c[len("shift_"):] for c in shift_columns}, "shift_ambiguous": "ambiguous"})
    table["level"] = table["level"].map(level_name)
    if len(levels) == 1:
        table = table.drop(columns="level")

    return Text("\n".join([" · ".join(head), "", table.to_string(index=False)]))


def explain(result, n: int | None = 10, level=None, **where) -> Text:
    """One sentence per wrong answer: the answer, the correct value, and every documented rule it matches."""
    items, groups = result.items, list(result.groups)
    context = result._context
    coordinates, initials, references = context["coordinates"], context["initials"], context["references"]
    for column in where:
        if column not in items.columns:
            raise KeyError(f"result.items lacks column {column!r}")
    if items.empty:
        return Text("No stable items.")
    level = max(items.level) if level is None else level
    rows = items[(items.level == level) & (items.label != CORRECT)]
    for column, wanted in where.items():
        rows = rows[rows[column] == wanted]
    total = len(rows)
    if n is not None:
        rows = rows.head(n)

    position = {letter: i for i, letter in enumerate(initials[c] for c in coordinates)}
    lines = []
    for row in rows.to_dict("records"):
        asked = tuple(row[c] for c in coordinates)
        where_text = ", ".join(_value(v) for v in asked)
        prefix = f"[{', '.join(_value(row[g]) for g in groups)}] " if groups else ""
        gold = " or ".join(dict.fromkeys(_value(v) for v in references.gold_values(asked)))
        sentence = f"{prefix}{where_text}: answered {_value(row['answer'])}, correct {gold}."
        if row["label"] == UNMATCHED:
            sentence += " No documented rule has this value (U)."
        else:
            by_shift = {}
            for index in dict.fromkeys(row["matches"]):
                differs = [(c, theirs) for c, theirs, mine in zip(coordinates, index, asked) if theirs != mine]
                shift = "".join(initials[c] for c, _ in differs)
                names = " and ".join(c for c, _ in differs)
                by_shift.setdefault((shift, names), []).append("/".join(_value(v) for _, v in differs))
            parts = []
            for (shift, names), values in sorted(by_shift.items(), key=lambda kv: [position[x] for x in kv[0][0]]):
                values = list(dict.fromkeys(values))
                shown = values if len(values) <= 5 else values[:4] + [f"{len(values) - 4} more"]
                parts.append(f"{names} {_and(shown)} ({shift})")
            sentence += f" {_value(row['answer'])} is the documented value for {'; '.join(parts)}."
        lines.append(sentence)
    if not lines:
        return Text(f"No wrong answers at {level_name(level)}.")
    header = f"{_plural(total, 'wrong answer')} at {level_name(level)}"
    header += f", first {len(lines)}:" if len(lines) < total else ":"
    return Text("\n".join([header, ""] + lines))
