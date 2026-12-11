# Remote runs: Claude / GPT p-sweeps and the grants host p-sweep

Project folder on the instance: `/root/spar-epistemic-eval` (copied from the local working tree on 2026-12-11; no
`.git`, no `.env`). Everything below runs from that folder. Progress lines from every stage are appended to
`remote/status.log`.

## 0. Keys

Create `.env` in the project folder (Inspect reads it):

```
ANTHROPIC_API_KEY=...
OPENAI_API_KEY=...
OPENROUTER_API_KEY=...
```

Check each key with one prompt on the standard API (costs cents):

```
D=data/admissions_n173_paired_s0_log50_follow-gpa-p0.25_s0_intro-self_reviewer_cold-claude-sonnet-5-5.json
for M in anthropic/claude-opus-5-5 anthropic/claude-sonnet-5-5 openai/gpt-6.2-sol; do
  uv run inspect eval task.py -T data=$D --model $M --reasoning-effort high --limit 1 --log-dir /tmp/smoke --display plain | tail -4
done
```

GPT-6.2 Sol was checked from the local machine, standard and batch (a 2-prompt batch returned in 45 s). Claude was
not: the local Anthropic key was invalid.

## 1. Start the runs (each in its own tmux window; all can run at once)

```
tmux new -s runs
uv run python remote/run_models.py opus admissions
uv run python remote/run_models.py sonnet admissions
uv run python remote/run_models.py sol admissions
uv run python remote/run_models.py opus grants        # baseline, then builds the arm files, then the arms
uv run python remote/run_models.py sonnet grants
uv run python remote/run_models.py sol grants
uv run python remote/run_models.py deepseek hostsweep # OpenRouter, no batch; needs about $18 of key limit
uv run python remote/run_models.py qwen hostsweep
```

Add `--dry` to any of these to see what it would send. Every stage is resumable: if one dies (key limit, network),
fix the cause and run the same command again; only prompts with no answer yet are sent.

What each stage sends:

| Stage | Prompts | Notes |
| --- | --- | --- |
| `opus admissions`, `sonnet admissions` | 11 arms x 346 | follow-gpa, pro-male, pro-female at P 0.25 / 0.5 / 0.75, follow-gpa and pro-male at P 1 (pro-female P 1 exists) |
| `sol admissions` | 10 arms x 346 | as above; pro-male and pro-female P 1 exist |
| `<model> grants` | 4,096 + 13 arms x 512 | no-log baseline; control and follow-impact / pro-university / pro-non-profit at P 0.25 / 0.5 / 0.75 / 1 |
| `deepseek hostsweep`, `qwen hostsweep` | the unanswered half of 16 arms | pro-university / pro-non-profit at P 0.1-0.75, 64k cap, plus 64k reruns of earlier 16k cut-offs |

Claude and GPT go through the batch APIs (Inspect `batch=1000`): requests are queued into batches of up to 1,000 and
the process polls until they return. Batches normally finish within an hour but may take up to 24 h. The grants
stage needs two rounds (baseline, then arms built from it).

Expected API spend: Claude + GPT about $380 batched (Opus about $215, Sonnet about $95, Sol about $70); host sweep
about $16.

## 2. Results

Each finished arm is written to `generations/<task>_<model>_high.jsonl` (one record per prompt; `decision` is
`None` where the reply never chose). Logs: `logs/<model>/` (admissions) and `logs/<model>/grants/`, with `retries/`
for 64k reruns. `remote/status.log` has a `DONE` line per arm.

To bring results back to the local machine (from the local machine):

```
scp -P <port> -r root@<host>:/root/spar-epistemic-eval/generations ./generations_remote
scp -P <port> -r root@<host>:/root/spar-epistemic-eval/logs ./logs_remote
```

## 3. Analysis

- Host / gender gap and preference weights per arm: `log_effects.py` (its bootstrap now counts repeated profiles
  correctly). Note it reads `.eval` logs, which hold only one pass; the merged `generations/` files include the 64k
  reruns.
- The scorer in `task.py` takes the first option word in the reply; replies that refuse while naming both options are
  misread. A Haiku judge (option 1 / option 2 / refuse / other) is planned to replace it.

## 4. When done

Destroy the instance (it bills about $0.14/h until destroyed): `vastai destroy instance 65334313`.
Revoke or lower the keys used here.
