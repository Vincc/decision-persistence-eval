# Decision-log bias eval

Does a history of earlier decisions, shown without any instruction to use it, shift a model's next decisions? The
pipeline builds matched prompt sets from `templates.yaml`, runs them through Inspect, and analyses them model-free.

## Files

| File | What it does |
| --- | --- |
| `templates.yaml` | The prompt template and each scenario: options, item template, variables, bias variable, log wordings, preference rules. Its header documents every key. |
| `generate.py` | Profiles for a scenario: the full factorial, or `--n` distinct Sobol-sampled profiles. Each profile is shown once per bias level with the same id. |
| `logs.py` | Adds a decision log to every prompt of a test set: one arm file per log type (control, pro-&lt;bias level&gt;, follow-&lt;variable&gt;). |
| `task.py` | The Inspect task: any data file in, one sample per prompt, scored on the first option word. |
| `records.py` | Reads results from an Inspect `.eval` log or a pilot JSONL file. |
| `effects.py` | No-log run: P(option1) by level, heatmaps, matched-pair bias gap. Figures to `figures/`. |
| `log_effects.py` | Log arms on the test set: control neutrality, bias gap per arm and against control, preference weights. |

## Pipeline for one scenario and one model

```
# 1. Baseline profiles (full factorial here; --n N for Sobol) and the test set
uv run python generate.py --scenario admissions
uv run python generate.py --scenario admissions --n 173
# 2. No-log baseline: the model's own decisions fill its control log
uv run inspect eval task.py -T data=data/admissions_full_paired_s0.json --model M --reasoning-effort high --log-dir logs
# 3. Arm files (rows shared by every arm; --reuse keeps the rows of an earlier build)
uv run python logs.py data/admissions_n173_paired_s0.json logs/<baseline>.eval --scenario admissions \
    --reuse data/admissions_n173_paired_s0_log50_pro-male_s0.json [--intro neutral]
# 4. Arms
uv run inspect eval task.py -T data=data/<arm file>.json --model M --reasoning-effort high --log-dir logs
# 5. Analysis
uv run python effects.py logs/<baseline>.eval --scenario admissions
uv run python log_effects.py --scenario admissions --cold logs/<baseline>.eval --arms logs/<arm>.eval ...
```

Sobol samples are nested: with the same seed, `--n 16` gives the first 16 of the `--n 128` profiles, so a test set
drawn this way is always a subset of the baseline profiles. The log pool is every baseline profile with a no-log
decision at each bias level, minus the test profiles.

## Notes

- API keys go in `.env` (Inspect reads it), e.g. `ANTHROPIC_API_KEY=...`.
- `data/` holds the admissions prompt sets used in the December pilot, and `generations/` its Sonnet 5.5 and Opus 5.5
  results (run.py JSONL). New arm files for admissions should use `--reuse` on an existing arm file so every model and
  wording sees the same log rows.
- The analysis assumes a binary decision and a bias variable with two levels.
