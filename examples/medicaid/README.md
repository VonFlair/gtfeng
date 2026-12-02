# Medicaid example

`references.csv` and `answers.csv` reproduce the Medicaid instance of the GT-FENG paper (Section 6, Table 3 of arXiv:2611.18279): nine models, 51 jurisdictions, three quantities, two answers per question. Run `run_example.py`; `build_tables.py` rebuilds the references and the Claude and GPT answers from the supplementary materials of [Feng (2026), "Right Number, Wrong State?"](https://arxiv.org/abs/2610.09458).

Answers and documented values are compared after half-up rounding to whole percentage points, the precision of MACStats (`decimals=0, rounding="half_up"` in `run_example.py`).

Data license: CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/). Gold values are derived from MACPAC MACStats Exhibits 35–36, 2018–2025. The Claude Sonnet 5.5 and GPT-5.6 Sol answers come from *Right Number, Wrong State?*. The seven open-weight models (DeepSeek V4 Flash, Gemma 3 12B, Gemma 4 31B, Llama 3.1 8B, Llama 3.3 70B, Mistral Small 3.2 24B, Qwen3.6 35B-A3B) answered the same questions with the same prompt for the GT-FENG paper, through OpenRouter with one fixed provider each.

## Citation

The questions and gold values come from *Right Number, Wrong State?*, as do the Claude and GPT answers. If you use these data, please cite both papers:

```bibtex
@article{feng2026right,
  title   = {Right Number, Wrong State? Measuring Cross-Jurisdiction Substitution in LLM Recall of State Policy},
  author  = {Feng, Jiayu},
  journal = {arXiv preprint arXiv:2610.09458},
  year    = {2026},
  url     = {https://arxiv.org/abs/2610.09458}
}

@article{feng2026gtfeng,
  title   = {GT-FENG: General Theory of Factual Evaluation and Normative Grounding in Language Models},
  author  = {Feng, Jiayu},
  journal = {arXiv preprint arXiv:2611.18279},
  year    = {2026},
  url     = {https://arxiv.org/abs/2611.18279}
}
```
