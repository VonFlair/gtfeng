# gtfeng

[![PyPI](https://img.shields.io/pypi/v/gtfeng)](https://pypi.org/project/gtfeng/) [![Python](https://img.shields.io/pypi/pyversions/gtfeng)](https://pypi.org/project/gtfeng/) [![License](https://img.shields.io/badge/license-Apache%202.0-blue)](https://github.com/VonFlair/gtfeng/blob/main/LICENSE)

When a language model gets a rule-governed fact wrong (an income limit, a deadline, a tax rate), the wrong answer is often the right value somewhere else: another state, an earlier year, or another definition. `gtfeng` scores each answer and lists every documented rule a wrong answer matches. It implements **GT-FENG** (General Theory of Factual Evaluation and Normative Grounding), [arXiv:2611.18279](https://arxiv.org/abs/2611.18279).

```bash
pip install gtfeng
```

## Quick start

Give `gtfeng` two tables: the documented rules, and the model’s answers.

```python
import pandas as pd
import gtfeng

references = pd.DataFrame(
    [("income_limit", "A", 2025, "standard", 50),
     ("income_limit", "A", 2018, "standard", 40),
     ("income_limit", "B", 2025, "standard", 40),
     ("income_limit", "C", 2025, "standard", 60)],
    columns=["quantity", "jurisdiction", "time", "definition", "value"])

answers = pd.DataFrame(
    [("my-model", "income_limit", "A", 2025, "standard", 40),
     ("my-model", "income_limit", "B", 2025, "standard", 45),
     ("my-model", "income_limit", "C", 2025, "standard", 50)],
    columns=["model", "quantity", "jurisdiction", "time", "definition", "answer"])

result = gtfeng.evaluate(answers, references, groups=["model"])
print(result)
```

```
GT-FENG v0.2.0 · 1 model · 3 stable items · reference level R1

   model  items  correct  wrong  U  J  ambiguous
my-model      3        0      3  1  1          1
```

`explain()` describes each wrong answer:

```python
print(result.explain())
```

```
3 wrong answers at R1:

[my-model] income_limit, A, 2025, standard: answered 40, correct 50. 40 is the documented value for jurisdiction B (J); time 2018 (T).
[my-model] income_limit, B, 2025, standard: answered 45, correct 40. No documented rule has this value (U).
[my-model] income_limit, C, 2025, standard: answered 50, correct 60. 50 is the documented value for jurisdiction A (J).
```

## Reading the labels

| Label | Meaning |
|---|---|
| `correct` | the answer equals the value of the rule the question asks about |
| `U` | wrong, and no documented rule has this value |
| `J`, `T`, `D`, `Q` | wrong, and every matching rule differs from the question in one coordinate: **J**urisdiction, **T**ime, **D**efinition, or **Q**uantity |
| `JD`, `JT`, … | the matching rule differs in two coordinates at once, e.g. another state *and* another definition |
| `ambiguous {J, T}` | the value matches rules that differ in different ways, so the answer alone cannot tell which rule the model used |

Answers can be numbers, Booleans, text, or lists (compared as sets). When a question is asked several times, `gtfeng` keeps it only if every repeat gives the same answer; the others are in `result.unstable`.

## Your own data

| Table | One row per | Columns |
|---|---|---|
| `references` | documented rule | `quantity`, `jurisdiction`, `time`, `definition`, `value`; optional `level` |
| `answers` | model response | the same four coordinates, `answer`, and grouping columns such as `model` |

Every question needs a rule at its own coordinates, which gives the correct value. You can rename the coordinates with `coordinates=[...]`, as long as their initials differ.

```python
result.explain(model="my-model", jurisdiction="A")    # filter by any column
result.items                                          # one row per answer: label, shifts, matched rules
```

## Going further

### Reference levels

Whether a wrong answer matches anything depends on which rules you check it against. GT-FENG reports labels at nested reference levels R1, R2, …, each adding rules. Give each rule a `level`, or let the kind of match decide:

```python
gtfeng.evaluate(answers, references, groups=["model"],
                level_by_shift={"T": 2, "JT": "never"})
# another state's current rule counts from R1, the asked state's earlier years from R2,
# another state's earlier years never
```

### Precision

If the source publishes whole numbers, compare at that precision: `decimals=0, rounding="half_up"` rounds 40.5 to 41. For anything else, pass `compare=` a function that turns a value into a comparison key.

### Scope

`scope={"asked_quantity": "quantity"}` limits a rule to questions whose `quantity` equals the rule’s `asked_quantity` column.

### Standard report

`result.report(families={"cross_jurisdiction": ["J", "JD"]})` gives, per group and level: correct, U, single-shift labels, shift-ambiguous and source-ambiguous items, mean sources, and O, the wrong answers whose every match lies in the family. `result.report_markdown()` returns it as a Markdown table.

### FENG value

Some wrong answers match another state’s rule by coincidence. The FENG value corrects for this by checking how often nearby numbers would match (the answer ±1 to ±4 by default; set `increments=` to leave out any known definition shift):

```python
result.feng_value(["J", "JD"], bootstrap=10000, cluster="jurisdiction")
```

It is 0 when wrong answers match the family as often as nearby numbers do, 1 when every wrong answer does, and negative when nearby numbers match more often. Columns: `W` wrong items, `O` grounded items, `N` the nearby-value baseline, `E = O − N`, `feng_value = (O − N) / (W − N)`, the permutation `p`, and with `bootstrap` a 95% interval (`ci_low`, `ci_high`). `result.feng_bootstrap(...)` returns the resamples, e.g. for the change between two levels.

## Examples

- [`examples/medicaid/`](https://github.com/VonFlair/gtfeng/tree/main/examples/medicaid): Medicaid income limits, nine models, 51 jurisdictions, four reference levels (paper Tables 2 and 3). Questions, gold values, and the Claude and GPT answers come from [*Right Number, Wrong State?*](https://arxiv.org/abs/2610.09458) (Feng, 2026); please cite it too if you use them.
- [`examples/unemployment_insurance/`](https://github.com/VonFlair/gtfeng/tree/main/examples/unemployment_insurance): state unemployment insurance benefit amounts and taxable wage bases, documented by the U.S. Department of Labor, 2018 to 2026.
- [`examples/situatedqa/`](https://github.com/VonFlair/gtfeng/tree/main/examples/situatedqa): text answers on the geographic questions of SituatedQA (Zhang and Choi, 2021), with several accepted spellings per answer.

## How the package maps to the paper

| Paper | `gtfeng` |
|---|---|
| Stability | an item enters only when all repeats agree; the rest are in `result.unstable` |
| Rule 1, correct | `label == "correct"`; several rows at the asked index are all accepted |
| Rules 2 and 3, matches and U | `matches`; `label == "U"` when nothing matches |
| Rule 4, shift | `shifts`, e.g. `J`, `T`, `JD` |
| Rule 5, label and ambiguity | one shift, or `ambiguous {...}`; source ambiguity is `n_sources >= 2` (rules that differ only in time are one source) |
| Rule 6, reference levels | the `level` column; extension `level_by_shift` |
| Rule 7, local perturbation baseline | `result.feng_value(family)` |
| Standard report | `result.report(families=...)` |

## Citation

```bibtex
@article{feng2026gtfeng,
  title   = {GT-FENG: General Theory of Factual Evaluation and Normative Grounding in Language Models},
  author  = {Feng, Jiayu},
  journal = {arXiv preprint arXiv:2611.18279},
  year    = {2026},
  url     = {https://arxiv.org/abs/2611.18279}
}
```

`gtfeng.cite()` returns this entry, and `gtfeng.cite("text")` a plain reference.

## License

Code: [Apache License 2.0](https://github.com/VonFlair/gtfeng/blob/main/LICENSE). Example data in `examples/medicaid/`: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), with gold values derived from MACPAC MACStats Exhibits 35 and 36.
