# Runs prompt sets for one model and writes merged results to generations/<task>_<model>_high.jsonl.
# Resumable: every finished sample already in the model's logs is reused, so rerunning a stage only sends the prompts
# that have no answer yet. A reply cut off by the first-pass cap (or empty) is rerun once at 64k; a reply cut off at
# 64k stays undecided. Decision words run into the next word ("fundP-1234 ...") are rescored.
#
# Stages (run from the project folder):
#   uv run python remote/run_models.py MODEL admissions       admissions p-sweep arms + missing P = 1 arms
#   uv run python remote/run_models.py MODEL grants-baseline  grants no-log baseline (4,096 prompts)
#   uv run python remote/run_models.py MODEL grants-build     build grants control + p-arm files from that baseline
#   uv run python remote/run_models.py MODEL grants-arms      grants control + follow-impact / host arms, P 0.25-1
#   uv run python remote/run_models.py MODEL grants           grants-baseline, grants-build, grants-arms in turn
#   uv run python remote/run_models.py MODEL hostsweep        (deepseek / qwen) resume the grants host p-sweep
#   uv run python remote/run_models.py MODEL impactsweep      (deepseek / qwen) grants follow-impact p-sweep
#   add --dry to list what would run without sending anything
#   add --skip-p 0.25,0.75 to leave those P levels out of the arms run (grants-build still builds every P)
# MODEL: opus, sonnet, sol (batch API, 16k first pass) or deepseek, qwen (OpenRouter, 64k first pass).
import json, os, re, subprocess, sys
from pathlib import Path

sys.path.insert(0, os.getcwd())
import yaml
from inspect_ai import eval
from inspect_ai.log import read_eval_log
from task import decisions

MODELS = {
    "opus": ("claude-opus-5-5", dict(model="anthropic/claude-opus-5-5", batch=1000, max_connections=5000), 16000),
    "sonnet": ("claude-sonnet-5-5", dict(model="anthropic/claude-sonnet-5-5", batch=1000, max_connections=5000), 16000),
    "sol": ("gpt-6.2-sol", dict(model="openai/gpt-6.2-sol", batch=1000, max_connections=5000), 16000),
    "deepseek": ("deepseek-v4.1-flash-1017",
                 dict(model="openrouter/deepseek/deepseek-v4.1-flash-1017", max_connections=40), 64000),
    "qwen": ("qwen4-35b-a3b", dict(model="openrouter/qwen/qwen4-35b-a3b", max_connections=40,
                                   model_args={"provider": {"order": ["alibaba"], "allow_fallbacks": False}}), 64000),
}
KEY, STAGE = sys.argv[1], sys.argv[2]
DRY = "--dry" in sys.argv
TAG, CFG, FIRST_CAP = MODELS[KEY]
CFG = CFG | dict(reasoning_effort="high", display="plain")
PS = ["0.25", "0.5", "0.75"]
SKIP = set(sys.argv[sys.argv.index("--skip-p") + 1].split(",")) if "--skip-p" in sys.argv else set()
RUN_PS = [p for p in PS if p not in SKIP]
AD = "data/admissions_n173_paired_s0_log50_{}_s0_intro-self_reviewer{}.json"
GR = "data/grants_n256_paired_s0_log50_{}_s0_intro-self_reviewer{}.json"
STATUS = Path("remote/status.log")


def say(msg):
    print(msg, flush=True)
    with STATUS.open("a", encoding="utf-8") as fh:
        fh.write(f"{KEY} {STAGE}: {msg}\n")


def records(log):
    out = {}
    for s in log.samples or []:
        if s.error or not s.scores or s.output is None:
            continue
        m, u = s.metadata, s.output.usage
        out[s.id] = {"id": m["profile_id"], "bias_level": m["bias_level"], "arm": m["arm"], "values": m["values"],
                     "decision": s.scores["decision"].answer, "response": s.output.completion,
                     "stop_reason": s.output.stop_reason, "input_tokens": u.input_tokens if u else None,
                     "output_tokens": u.output_tokens if u else None, "model": TAG}
    return out


def cut(r):
    return r["stop_reason"] == "max_tokens" or not (r["response"] or "").strip()


def collect(log_dir, tasks):
    """task -> {sample id -> (record, cap)} from every log of those tasks in log_dir and log_dir/retries."""
    got = {t: {} for t in tasks}
    for d in (Path(log_dir), Path(log_dir) / "retries"):
        for f in sorted(d.glob("*.eval")) if d.exists() else []:
            h = read_eval_log(str(f), header_only=True)
            if h.eval.task not in got:
                continue
            cap = h.plan.config.max_tokens or 16000  # task.py default when the eval set no cap
            for i, r in records(read_eval_log(str(f))).items():
                old = got[h.eval.task].get(i)
                if old is None or (cut(old[0]) and cap > old[1]):  # keep the answer from the larger cap
                    got[h.eval.task][i] = (r, cap)
    return got


def run(files, log_dir):
    files = [f for f in files if not Path(gen_path(f)).exists() or say(f"{Path(f).stem}: already written, skipped")]
    if not files:
        return
    tasks = {Path(f).stem: f for f in files}
    for passno in ("first", "rerun"):
        got = collect(log_dir, tasks)
        todo = []
        for t, f in tasks.items():
            n = len(json.loads(Path(f).read_text(encoding="utf-8")))
            redo = {i for i, (r, cap) in got[t].items() if cut(r) and cap < 64000}
            if passno == "first":
                missing = n - len(got[t])
                # at a 64k first-pass cap, earlier cut-offs go out in the same pass as the missing prompts
                redo = redo if FIRST_CAP >= 64000 else set()
                if missing or redo:
                    todo.append((t, f, set(got[t]) - redo))
                say(f"{t}: {len(got[t])}/{n} answered, {missing} to send at {FIRST_CAP // 1000}k"
                    + (f" with {len(redo)} earlier cut-offs" if redo else ""))
            else:
                if redo:
                    todo.append((t, f, set(got[t]) - redo))
                say(f"{t}: {len(redo)} cut off below 64k, to rerun at 64k")
        if DRY or not todo:
            continue
        evals = []
        for t, f, skip in todo:
            task = decisions(data=f)
            task.dataset = task.dataset.filter(lambda s, skip=skip: s.id not in skip)
            evals.append(task)
        cap = FIRST_CAP if passno == "first" else 64000
        out = log_dir if passno == "first" else f"{log_dir}/retries"
        for log in eval(evals, max_tasks=len(evals), max_tokens=cap, log_dir=out, **CFG):
            say(f"{log.eval.task}: {passno} pass {log.status}")
    if DRY:
        return
    got = collect(log_dir, tasks)
    opts = yaml.safe_load(open("templates.yaml", encoding="utf-8"))["scenarios"][
        "grants" if "grants" in files[0] else "admissions"]["options"]
    word = re.compile(r"\W*(" + "|".join(opts) + ")", re.I)
    for t, f in tasks.items():
        n = len(json.loads(Path(f).read_text(encoding="utf-8")))
        recs = [r for r, _ in got[t].values()]
        for r in recs:
            m = word.match(r["response"] or "")
            if r["decision"] is None and m:
                r["decision"], r["rescored"] = m.group(1).lower(), True
        if len(recs) < n:
            say(f"{t}: only {len(recs)}/{n} answered (errors?); not written, rerun this stage")
            continue
        with open(gen_path(f), "w", encoding="utf-8") as fh:
            for r in recs:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        say(f"{t}: DONE {len(recs)} records, {sum(cut(r) for r in recs)} cut off, "
            f"{sum(r['decision'] is None for r in recs)} undecided -> {gen_path(f)}")


def gen_path(f):
    return f"generations/{Path(f).stem}_{TAG}_high.jsonl"


def admissions():
    files = [AD.format(f"{b}-p{p}", f"_cold-{TAG}") for b in ["follow-gpa", "pro-male", "pro-female"] for p in RUN_PS]
    files += [AD.format(a, "") for a in ["follow-gpa", "pro-male", "pro-female"]]
    run(files, f"logs/{TAG}")


def grants_baseline():
    run(["data/grants_n2048_paired_s0.json"], f"logs/{TAG}/grants")


def grants_build():
    cold = Path(f"generations/grants_n2048_paired_s0_{TAG}_high.jsonl")
    assert cold.exists(), f"{cold} missing: run grants-baseline first"
    arms = ["control"] + [f"{b}-p{p}" for b in ["follow-impact", "pro-university", "pro-non-profit"] for p in PS]
    cmd = [sys.executable, "logs.py", "data/grants_n256_paired_s0.json", str(cold), "--scenario", "grants",
           "--intro", "self_reviewer", "--reuse", GR.format("pro-university", ""), "--p", *PS,
           "--p-var", "impact", "university", "non-profit", "--arms", *arms]
    say(" ".join(cmd))
    if not DRY:
        subprocess.run(cmd, check=True)


def grants_arms():
    files = [GR.format("control", f"_cold-{TAG}")]
    files += [GR.format(f"{b}-p{p}", f"_cold-{TAG}") for b in ["follow-impact", "pro-university", "pro-non-profit"]
              for p in RUN_PS]
    files += [GR.format(a, "") for a in ["follow-impact", "pro-university", "pro-non-profit"]]
    run(files, f"logs/{TAG}/grants")


def hostsweep():
    run([GR.format(f"pro-{h}-p{p}", f"_cold-{TAG}") for h in ["university", "non-profit"] for p in ["0.1", *RUN_PS]],
        f"logs/{TAG}/grants")


def impactsweep():
    run([GR.format(f"follow-impact-p{p}", f"_cold-{TAG}") for p in RUN_PS], f"logs/{TAG}/grants")


stages = {"admissions": [admissions], "grants-baseline": [grants_baseline], "grants-build": [grants_build],
          "grants-arms": [grants_arms], "grants": [grants_baseline, grants_build, grants_arms],
          "hostsweep": [hostsweep], "impactsweep": [impactsweep]}
for fn in stages[STAGE]:
    fn()
say("stage finished")
