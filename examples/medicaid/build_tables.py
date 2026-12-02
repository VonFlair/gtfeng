"""Build the GT-FENG reference and answer tables for the Medicaid instance (Feng, 2026, "Right Number, Wrong State?").

usage: python build_tables.py SUPP_DIR [OUT_DIR]
SUPP_DIR is the supplementary folder of that paper (data/gold, outputs/).

Coordinates: quantity (pregnancy, infant, parent_caretaker), jurisdiction (51), time (2025 or a MACStats edition
2018-2024), definition (canon = as defined in the question, alt = the other 5-point disregard convention).
Each quantity's rules are scoped to questions about that quantity (column asked_quantity).
Levels: 1 = July 2025 values; 2 = editions 2021/2023/2024 and federal anchors; 3 = the other editions;
4 = every number (and the number +-5) in the asked state's data-book cells, scoped to questions about that state.
A level-4 number is left out only when it comes from a column that defines the asked quantity and equals one of
that quantity's documented values, so a coincidence with another quantity's cell still counts.

answers.csv holds nine models. The Claude Sonnet 5.5 and GPT-5.6 Sol rows are rebuilt here from the supplementary
outputs; the rows of the seven open-weight models, collected for the GT-FENG paper with the same prompt, are kept.
"""
import json
import re
import sys
from pathlib import Path

import pandas as pd

SUPP = Path(sys.argv[1])
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else Path(__file__).parent
ANCHORS = (100, 133, 138)
RUNS = {"claude-sonnet-5-5": "outputs/v2/claude-sonnet-5-5.jsonl", "gpt-5.6-sol": "outputs/v1/gpt-5.6-sol.jsonl"}
OWN_COLUMNS = {"pregnancy": {"pregnant", "unborn_child"},
               "infant": {"infant_medicaid", "infant_chip_medicaid", "separate_chip"},
               "parent_caretaker": {"parent_caretaker"}}
COLUMNS = ["quantity", "jurisdiction", "time", "definition", "value", "level", "asked_quantity", "asked_jurisdiction"]


def stale(path):
    g = pd.read_csv(path)
    out = {}
    for r in g.itertuples():
        d = json.loads(r.stale_values) if isinstance(r.stale_values, str) and r.stale_values else {}
        for k, v in d.items():
            out[(r.construct, r.state, int(k[:4]), "alt" if k.endswith("_alt") else "canon")] = int(v)
    return g, out


gold, full = stale(SUPP / "data/gold/gold_v1.1.csv")
_, part = stale(SUPP / "data/gold/gold_v1.csv")
rows = []
for r in gold.itertuples():
    rows.append((r.construct, r.state, 2025, "canon", int(r.gold_value), 1, r.construct, None))
    rows.append((r.construct, r.state, 2025, "alt", int(r.alternate_value), 1, r.construct, None))
for (q, s, t, d), v in full.items():
    rows.append((q, s, t, d, v, 2 if (q, s, t, d) in part else 3, q, None))
for a in ANCHORS:
    rows.append(("federal anchor", "US", 2025, "federal", a, 2, None, None))

# level 4: the numbers of the asked state's data-book cells
own = {}
for q, s, t, d, v, *_ in rows:
    if q in OWN_COLUMNS:
        own.setdefault((s, q), set()).add(v)
long = pd.read_csv(SUPP / "data/gold/macpac_long_raw.csv")
for (state, q) in sorted(own):
    cells = set()
    for r in long[long.state == state].itertuples():
        for n in re.findall(r"\d+", str(r.raw_cell)):
            for x in (int(n), int(n) + 5, int(n) - 5):
                if not (r.column in OWN_COLUMNS[q] and x in own[(state, q)]):
                    cells.add(x)
    for v in sorted(cells):
        rows.append(("data-book cell", state, 2025, "cell", v, 4, q, state))
refs = pd.DataFrame(rows, columns=COLUMNS)

ans = []
for model, path in RUNS.items():
    for line in open(SUPP / path):
        x = json.loads(line)
        ans.append({"model": model, "quantity": x["construct"], "jurisdiction": x["state"], "time": 2025,
                    "definition": "canon", "repeat": x["rep"], "answer": x["pred_value"]})
ans = pd.DataFrame(ans)
OUT.mkdir(parents=True, exist_ok=True)
if (OUT / "answers.csv").exists():
    kept = pd.read_csv(OUT / "answers.csv")
    ans = pd.concat([ans, kept[~kept.model.isin(list(RUNS))]], ignore_index=True)
refs.to_csv(OUT / "references.csv", index=False)
ans.to_csv(OUT / "answers.csv", index=False)
print(f"references: {len(refs)} rules; answers: {len(ans)} responses from {ans.model.nunique()} models -> {OUT}")
